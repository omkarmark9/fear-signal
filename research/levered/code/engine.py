"""Shared backtest engine of the levered-fund round (research only: nothing here places, routes or approves an
order, and no backtest becomes a live rule by itself).

The frozen plan is docs/PREREG.md with its machine-readable twin code/config.json; the constants below mirror
config.json and test_engine.py checks that they agree. Run every script with `python -I` and pass data paths as
arguments; under -I the script's own directory is not on sys.path, so importers insert this folder themselves.

Sections
  0. Constants (windows, costs, synthetic-fund costs, decision constants, exit grid defaults).
  1. Data: price panels (priority merge, adjusted OHLC from adj_close/close, bar repair), the session calendar
     (SPY sessions), the LETF pairs table (start of the stated leverage after a leverage change, closures), the
     primary fund per underlying, fund return series (actual where valid, synthetic elsewhere, bad-bar guard),
     synthetic fund bars, vehicle bars for trades, earnings sessions, VIX, and the holdout guard.
  2. Universe and blocks: 21-session calendar blocks per window, point-in-time block membership, eligible runs.
  3. Causal features: EWMA variance, Wilder ATR, Parkinson+gap realized variance, SMA, HAR design and a pooled
     walk-forward HAR forecast, the purged/embargoed training mask, the Kelly frontier rule and its holdings.
  4. Portfolio simulator for daily target-exposure paths (stock / +2x fund / cash, optional -2x fund), no-trade
     band, per-side costs, liquidation at the end of an eligible run, and the X7 drawdown circuit breaker under
     cadences K1-K3.
  5. Metrics: block aggregation, t and Newey-West t, Sharpe with the Lo (2002) standard error, drawdown, turnover,
     cost drag, information ratio, calm/volatile split, Holm / Benjamini-Hochberg / Bonferroni, deflated Sharpe
     ratio, probability of backtest overfitting by CSCV, labels.
  6. Trade-level exit simulator (X0-X6) on daily OHLC bars under cadences K1 / K2 / K3 / KM with the same-bar
     ambiguity rule and gap-through fills; trade context; controls C1-C3; first-passage predictions; Kelly growth
     per session held; non-chaining episodes; the per-combination metric suite.
  7. Standard on-disk formats for builders (targets, entries, edges, forecasts, meta) and their validators.
  8. CLI: `benchmarks` (DEV benchmarks and the fund identity, to validate the engine; no strategy returns).

Conventions
  - Sessions are SPY's daily bars. Index i of the calendar is a session; "close i" is that session's close.
  - Prices are adjusted: O/H/L/C x (adj_close / close) of the same row, so splits, reverse splits and
    distributions are continuous; raw close x volume gives dollar volume.
  - A target exposure e decided at close t is traded at close t and earns the returns of sessions t+1, t+2, ...
  - Exposure e is in sleeve units (the capital put at risk in one name = 1): stock weight + 2 x (+2x fund weight)
    - 2 x (-2x fund weight). Cash earns 0 (no T-bill series on disk).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

# =====================================================================================================
# 0. Constants (mirrors config.json; test_engine checks agreement)
# =====================================================================================================

ENGINE_VERSION = "levered-engine-1.0"
DATA_START = pd.Timestamp("2022-01-03")
DEV_START, DEV_END = pd.Timestamp("2022-01-03"), pd.Timestamp("2025-06-30")
HO_START, HO_END = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-11-27")
TRADING_DAYS = 252
BLOCK = 21
COST = {"stock": 0.0005, "fund": 0.0010}            # per side, fraction of traded value
SYN_COST = {2.0: 0.118, -2.0: 0.149}                 # synthetic all-in annual cost, cash at 0 (the brief's values)
SYN_COST_SENS = {2.0: 0.122, -2.0: -0.081}           # sensitivity only: DEV cash-0 medians on actual funds
K2_DECISION = 0.118                                  # +2x carry used inside the Kelly frontier decision rule
BAD_BAR_TOL = 0.25                                   # |R_fund - L r_stock| above this is a bad bar
MIN_HISTORY = 252                                    # valid closes since DATA_START before a name enters a block
MIN_MEDIAN_DV = 5.0e7                                # 20-session median dollar volume, through the session before
DV_WINDOW = 20
EWMA_LAMBDA = 0.94
ATR_N = 14
BGK_BETA = 0.5825971579390106                        # -zeta(1/2)/sqrt(2 pi), Broadie-Glasserman-Kou (1997)
SEED = 20261215
PRICE_FILES = ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")
NAMED_PAIRS = {"MU": "MUU", "NVDA": "NVDL", "TSM": "TSMX", "ALAB": "LABX", "CRDO": "CRDU", "CBRS": "CBRX",
               "ANT": "ANUU"}
EXIT_DEFAULTS = {
    "X0": {},
    "X1": {"target": 0.20, "stop": 0.15, "max_hold": 30, "lev_target_per_L": 0.20, "lev_stop_per_L": 0.25},
    "X2": {"settings": {"a15b10": [1.5, 1.0], "a10b10": [1.0, 1.0]}, "max_hold_mult": 2},
    "X3": {"atr_mult": 3.0, "max_hold": 40},
    "X4": {"stop_atr": 1.5, "target_R": 2.0, "trail_atr": 3.0, "max_hold": 40},
    "X5": {"settings": {"full": 1.0, "mid": 0.5}, "stop_atr": 1.0, "max_hold": 10},
    "X6": {"max_hold_mult": 2},
    "X7": {"settings": {"dd15": 0.15, "dd25": 0.25}},
}
CADENCES = ("K1", "K2", "K3", "KM")

_EPS = 1e-12
_TOUCH = 1e-9          # relative tolerance for touching a level


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# =====================================================================================================
# 1. Data
# =====================================================================================================

class HoldoutLocked(RuntimeError):
    """Raised when a read reaches past DEV_END without the finalists file, or past HO_END at all."""


def check_window(end, finalists_path: str | None = None, log_path: str | None = None, purpose: str = "") -> dict:
    """Guard for every price read. end <= DEV_END is free. DEV_END < end <= HO_END needs the finalists file written by
    the pre-declared DEV selection (docs/FINALISTS.json with a non-empty 'finalists' list); the read is logged.
    Sessions after HO_END are never used to fit or select, so a read past HO_END always raises."""
    end = pd.Timestamp(end).normalize()
    if end > HO_END:
        raise HoldoutLocked(f"sessions after {HO_END.date()} are never used (asked for {end.date()})")
    if end <= DEV_END:
        return {"window": "DEV", "end": str(end.date())}
    if not finalists_path or not os.path.exists(finalists_path):
        raise HoldoutLocked("HOLDOUT is read once, only for pre-declared finalists: pass the finalists file")
    with open(finalists_path) as fh:
        fin = json.load(fh)
    ids = fin.get("finalists") or []
    if not ids:
        raise HoldoutLocked("the finalists file lists no finalist")
    rec = {"window": "HOLDOUT", "end": str(end.date()), "finalists_sha256": sha256_file(finalists_path),
           "finalists": [f if isinstance(f, str) else f.get("id") for f in ids], "purpose": purpose,
           "utc": pd.Timestamp.now(tz="UTC").isoformat()}
    if log_path:
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


def read_price_files(data_dir: str, files=PRICE_FILES) -> pd.DataFrame:
    """Concatenate the panel files with a priority column (the earlier file wins on a duplicated ticker-date)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "dividends", "stock_splits"]
    frames = []
    for k, f in enumerate(files):
        x = pd.read_parquet(os.path.join(data_dir, f))
        x = x[[c for c in cols if c in x.columns]].copy()
        x["_prio"] = k
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def session_calendar(raw: pd.DataFrame, start=DATA_START, end=HO_END, ref: str = "SPY") -> pd.DatetimeIndex:
    """Sessions = the dates of SPY's valid bars (dates only; no returns are read)."""
    sel = raw["ticker"] == ref
    c = pd.to_numeric(raw.loc[sel, "close"], errors="coerce")
    d = pd.to_datetime(raw.loc[sel, "date"]).dt.normalize()[np.isfinite(c) & (c > 0)]
    cal = pd.DatetimeIndex(sorted(d.unique()))
    return cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]


@dataclass
class Panel:
    """Wide adjusted bars on the session calendar (rows) by ticker (columns)."""
    cal: pd.DatetimeIndex
    O: pd.DataFrame
    H: pd.DataFrame
    L: pd.DataFrame
    C: pd.DataFrame
    CR: pd.DataFrame            # raw close
    V: pd.DataFrame             # volume
    splits: pd.DataFrame
    info: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    def has(self, t) -> bool:
        return t is not None and t in self.C.columns

    def idx(self, date) -> int:
        return int(self.cal.get_loc(pd.Timestamp(date)))

    def dollar_volume(self) -> pd.DataFrame:
        if "dv" not in self._cache:
            self._cache["dv"] = self.CR * self.V
        return self._cache["dv"]

    def stock_returns(self, t: str) -> np.ndarray:
        c = self.C[t].to_numpy(float)
        r = np.full(len(c), np.nan)
        r[1:] = c[1:] / c[:-1] - 1.0
        return r

    def bars(self, t: str) -> dict:
        return {"O": self.O[t].to_numpy(float), "H": self.H[t].to_numpy(float), "L": self.L[t].to_numpy(float),
                "C": self.C[t].to_numpy(float), "i0": 0}

    def features(self, t: str) -> dict:
        """Cached causal features of a name: EWMA daily variance and Wilder ATR (both through close i)."""
        key = ("feat", t)
        if key not in self._cache:
            b = self.bars(t)
            self._cache[key] = {"ewma_var": ewma_var(self.stock_returns(t)), "atr": atr_wilder(b["H"], b["L"], b["C"])}
        return self._cache[key]


def build_panel(raw: pd.DataFrame, cal: pd.DatetimeIndex | None = None, start=DATA_START, end=DEV_END,
                finalists_path: str | None = None, log_path: str | None = None, purpose: str = "") -> Panel:
    """Merge the panel files and build adjusted bars from `start` through `end` (guarded by check_window)."""
    guard = check_window(end, finalists_path, log_path, purpose)
    x = raw.copy()
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    x = x[(x["date"] >= pd.Timestamp(start)) & (x["date"] <= pd.Timestamp(end))]
    x["close"] = pd.to_numeric(x["close"], errors="coerce")
    x = x[np.isfinite(x["close"]) & (x["close"] > 0)]
    order = ["ticker", "date", "_prio"] if "_prio" in x.columns else ["ticker", "date"]
    x = x.sort_values(order)
    n_dup = int(x.duplicated(["ticker", "date"]).sum())
    x = x.drop_duplicates(["ticker", "date"], keep="first")
    if cal is None:
        cal = session_calendar(x, start, end)
    cal = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    off = ~x["date"].isin(cal)
    n_off = int(off.sum())
    x = x[~off].copy()
    adj = pd.to_numeric(x["adj_close"], errors="coerce") if "adj_close" in x.columns else x["close"]
    f = adj / x["close"]
    f = f.where(np.isfinite(f) & (f > 0), 1.0)
    for k in ("open", "high", "low"):
        v = pd.to_numeric(x[k], errors="coerce")
        x[k] = v.where(np.isfinite(v) & (v > 0), x["close"])
    x["Oa"], x["Ha"], x["La"], x["Ca"] = x["open"] * f, x["high"] * f, x["low"] * f, x["close"] * f

    def piv(col):
        return x.pivot(index="date", columns="ticker", values=col).reindex(cal)

    O, H, L, C = piv("Oa"), piv("Ha"), piv("La"), piv("Ca")
    h0, l0 = H.to_numpy(), L.to_numpy()
    hi = np.fmax(np.fmax(h0, O.to_numpy()), C.to_numpy())
    lo = np.fmin(np.fmin(l0, O.to_numpy()), C.to_numpy())
    rep = int(np.sum((hi != h0) & np.isfinite(h0)) + np.sum((lo != l0) & np.isfinite(l0)))
    H = pd.DataFrame(hi, index=H.index, columns=H.columns)
    L = pd.DataFrame(lo, index=L.index, columns=L.columns)
    sp = piv("stock_splits").fillna(0.0) if "stock_splits" in x.columns else C * 0.0
    info = {"guard": guard, "duplicates_dropped": n_dup, "non_session_rows_dropped": n_off, "bars_repaired": rep,
            "start": str(cal[0].date()), "end": str(cal[-1].date()), "sessions": int(len(cal)),
            "tickers": int(C.shape[1])}
    return Panel(cal=cal, O=O, H=H, L=L, C=C, CR=piv("close"), V=piv("volume"), splits=sp, info=info)


def load_panel(data_dir: str, end=DEV_END, finalists_path=None, log_path=None, purpose="", files=PRICE_FILES) -> Panel:
    raw = read_price_files(data_dir, files)
    cal = session_calendar(raw, DATA_START, HO_END)
    return build_panel(raw, cal=cal, end=end, finalists_path=finalists_path, log_path=log_path, purpose=purpose)


def load_pairs(path: str) -> pd.DataFrame:
    """LETF pairs with eff_start = the first day of the stated leverage (first trade date, or the leverage change
    date when the fund had a different prior leverage) and last_date = a closed fund's last trade date."""
    p = pd.read_csv(path)
    p["underlying"] = p["underlying"].astype(str).str.replace(".", "-", regex=False)
    p["ticker"] = p["ticker"].astype(str)
    p["first_trade_date"] = pd.to_datetime(p["first_trade_date"], errors="coerce")
    lc = p["leverage_change_date"].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
    p["lev_change"] = pd.to_datetime(lc, errors="coerce")
    p["last_date"] = pd.to_datetime(p["closure_last_trade_date"], errors="coerce")
    changed = p["prior_leverage"].notna() & p["lev_change"].notna()
    eff = p["first_trade_date"].copy()
    both = changed & eff.notna()
    eff[both] = np.maximum(eff[both], p.loc[both, "lev_change"])
    only = changed & p["first_trade_date"].isna()
    eff[only] = p.loc[only, "lev_change"]
    p["eff_start"] = eff
    p["aum_usd"] = pd.to_numeric(p["aum_usd"], errors="coerce")
    return p


def fund_list(pairs: pd.DataFrame, L: float = 2.0) -> pd.DataFrame:
    d = "long" if L > 0 else "inverse"
    return pairs[(pairs["leverage"] == L) & (pairs["direction"] == d)].copy()


def universe_names(pairs: pd.DataFrame, panel: Panel) -> list:
    """Underlyings with a +2x long fund in the pairs table and price data of their own."""
    return [t for t in sorted(set(fund_list(pairs, 2.0)["underlying"])) if panel.has(t)]


def primary_funds(pairs: pd.DataFrame, panel: Panel, L: float = 2.0) -> dict:
    """Underlying -> the one fund series used by path strategies and benchmarks: the brief's named fund when it has
    price data, else the fund with price data whose stated leverage started first (ties: larger AUM); None when no
    fund of that leverage has price data in the panel (synthetic only)."""
    out = {}
    for u, grp in fund_list(pairs, L).groupby("underlying"):
        cands = grp[grp["ticker"].map(panel.has)].copy()
        named = NAMED_PAIRS.get(u) if L > 0 else None
        if named is not None and named in set(cands["ticker"]):
            out[u] = named
            continue
        if cands.empty:
            out[u] = None
            continue
        first_px = {t: panel.C[t].first_valid_index() for t in cands["ticker"]}
        cands["_s"] = cands["eff_start"].fillna(cands["ticker"].map(first_px))
        cands = cands.sort_values(["_s", "aum_usd"], ascending=[True, False], na_position="last")
        out[u] = cands["ticker"].iloc[0]
    return out


def fund_row(pairs: pd.DataFrame, fund: str) -> pd.Series | None:
    r = pairs[pairs["ticker"] == fund]
    return None if r.empty else r.iloc[0]


def fund_valid_mask(panel: Panel, pairs: pd.DataFrame, fund: str | None) -> np.ndarray:
    """Sessions t whose actual return (close t-1 -> close t) is usable: both closes exist, close t-1 is on or after
    the start of the stated leverage (so the leverage-change day's own return is excluded), and t is on or before
    a closed fund's last trade date."""
    n = len(panel.cal)
    if not panel.has(fund):
        return np.zeros(n, bool)
    c = panel.C[fund].to_numpy(float)
    ok = np.zeros(n, bool)
    ok[1:] = np.isfinite(c[1:]) & np.isfinite(c[:-1])
    row = fund_row(pairs, fund)
    if row is not None:
        s = row["eff_start"]
        if pd.notna(s):
            prev = np.r_[np.datetime64("NaT", "ns"), panel.cal[:-1].to_numpy().astype("datetime64[ns]")]
            ok &= ~np.isnat(prev) & (prev >= np.datetime64(pd.Timestamp(s).to_datetime64(), "ns"))
        e = row["last_date"]
        if pd.notna(e):
            ok &= np.asarray(panel.cal <= pd.Timestamp(e), bool)
    return ok


def fund_returns(panel: Panel, pairs: pd.DataFrame, und: str, fund: str | None, L: float = 2.0,
                 annual_cost: float | None = None, tol: float = BAD_BAR_TOL):
    """Daily fund returns on the calendar: the actual fund's adjusted close-to-close return where valid, else the
    synthetic daily-reset return L r - c/252 (cash 0, floored at -100%). A bad bar (|R_F - L r| > tol) is replaced
    by the synthetic return and flagged. Returns (R, actual_mask, bad_mask)."""
    c = SYN_COST[L] if annual_cost is None else annual_cost
    rs = panel.stock_returns(und)
    syn = np.maximum(L * np.nan_to_num(rs) - c / TRADING_DAYS, -1.0)
    n = len(rs)
    if not panel.has(fund):
        return syn, np.zeros(n, bool), np.zeros(n, bool)
    rf = panel.stock_returns(fund)
    valid = fund_valid_mask(panel, pairs, fund) & np.isfinite(rf)
    bad = valid & np.isfinite(rs) & (np.abs(rf - L * np.nan_to_num(rs)) > tol)
    use = valid & ~bad
    return np.where(use, rf, syn), use, bad


def synth_bars(O, H, Lo, C, i0: int, i1: int, L: float, annual_cost: float, base: float = 100.0) -> dict:
    """OHLC of a synthetic daily-reset fund on sessions i0..i1 from the underlying's adjusted bars: close at i0 =
    base; close_t = close_{t-1} max(1 + L r_t - c/252, 0); open/high/low_t = close_{t-1} max(1 + L (X_t / C_{t-1} -
    1) - c/252, 0) for X = O, H, L, with high and low swapped when L < 0 (the -2x fund's high comes from the
    underlying's low). Missing underlying bars carry the fund flat."""
    k = annual_cost / TRADING_DAYS
    n = i1 - i0 + 1
    o, h, lo, cl = (np.full(n, float(base)) for _ in range(4))
    for j in range(1, n):
        t = i0 + j
        pc, prev = C[t - 1], cl[j - 1]
        if not (np.isfinite(C[t]) and np.isfinite(pc) and pc > 0):
            o[j] = h[j] = lo[j] = cl[j] = prev
            continue

        def g(x):
            x = x if np.isfinite(x) else C[t]
            return prev * max(1.0 + L * (x / pc - 1.0) - k, 0.0)

        cl[j] = g(C[t])
        oo, hh, ll = g(O[t]), g(H[t]), g(Lo[t])
        if L < 0:
            hh, ll = ll, hh
        o[j] = oo
        h[j] = max(hh, oo, cl[j])
        lo[j] = min(ll, oo, cl[j])
    return {"O": o, "H": h, "L": lo, "C": cl, "i0": i0}


def fund_actual_ok(panel: Panel, pairs: pd.DataFrame, fund: str | None, e: int) -> bool:
    """An entry at close e can use the actual fund: it has a close at e, close e is on or after the start of its
    stated leverage, and e is on or before a closed fund's last trade date."""
    if not panel.has(fund):
        return False
    if not np.isfinite(panel.C[fund].iat[e]):
        return False
    row = fund_row(pairs, fund)
    if row is not None:
        if pd.notna(row["eff_start"]) and panel.cal[e] < pd.Timestamp(row["eff_start"]):
            return False
        if pd.notna(row["last_date"]) and panel.cal[e] > pd.Timestamp(row["last_date"]):
            return False
    return True


def fund_last_session(panel: Panel, pairs: pd.DataFrame, fund: str) -> int:
    """Last session a fund can be sold: its closure date if closed (or its last close on file), else the panel end."""
    row = fund_row(pairs, fund)
    last = len(panel.cal) - 1
    if row is not None and pd.notna(row["last_date"]):
        last = min(last, int(panel.cal.searchsorted(pd.Timestamp(row["last_date"]), side="right") - 1))
    lv = panel.C[fund].last_valid_index()
    if lv is not None:
        last = min(last, panel.idx(lv))
    return last


def vehicle_bars(panel: Panel, pairs: pd.DataFrame, und: str, vehicle: str, e: int, last: int, fund: str | None = None,
                 L: float = 2.0, annual_cost: float | None = None, pre: int = 20) -> dict:
    """Bars of a trade's vehicle on sessions max(e - pre, 0)..last (offset in 'i0').
    stock: the stock's adjusted bars. fund_synth: synth_bars from the stock. fund_actual: the fund's own bars,
    chained by daily relative moves (O, H, L, C of session t over the actual close t-1) on the sessions where the
    actual fund is valid and not a bad bar, and by the synthetic relative bar elsewhere; the chain equals the actual
    bars up to a constant scale when nothing is replaced. 'n_synth_held' counts replaced sessions after the entry."""
    i0 = max(e - pre, 0)
    S = panel.bars(und)
    if vehicle == "stock":
        out = {k: S[k][i0:last + 1].copy() for k in ("O", "H", "L", "C")}
        out.update(i0=i0, n_synth_held=0)
        return out
    c = SYN_COST[L] if annual_cost is None else annual_cost
    syn = synth_bars(S["O"], S["H"], S["L"], S["C"], i0, last, L, c)
    if vehicle == "fund_synth":
        syn["n_synth_held"] = int(last - e)
        return syn
    if vehicle != "fund_actual":
        raise ValueError(vehicle)
    A = panel.bars(fund)
    rs, rf = panel.stock_returns(und), panel.stock_returns(fund)
    good = fund_valid_mask(panel, pairs, fund) & np.isfinite(A["O"]) & np.isfinite(A["H"]) & np.isfinite(A["L"])
    good &= np.isfinite(rf) & ~(np.isfinite(rs) & (np.abs(rf - L * np.nan_to_num(rs)) > BAD_BAR_TOL))
    n = last - i0 + 1
    o, h, lo, cl = (np.full(n, 100.0) for _ in range(4))
    n_rep = 0
    for j in range(1, n):
        t = i0 + j
        if good[t]:
            pc = A["C"][t - 1]
            rel = (A["O"][t] / pc, A["H"][t] / pc, A["L"][t] / pc, A["C"][t] / pc)
        else:
            sp = syn["C"][j - 1]
            rel = (syn["O"][j] / sp, syn["H"][j] / sp, syn["L"][j] / sp, syn["C"][j] / sp)
            n_rep += int(t > e)
        base = cl[j - 1]
        o[j], h[j], lo[j], cl[j] = (base * r for r in rel)
    return {"O": o, "H": h, "L": lo, "C": cl, "i0": i0, "n_synth_held": n_rep}


def load_earnings(path: str, cal: pd.DatetimeIndex) -> dict:
    """symbol -> sorted array of report sessions (the first session on or after the report date). The Nasdaq
    calendar mostly lacks the time of day, so a report's reaction session is the report session or the next one."""
    e = pd.read_parquet(path, columns=["symbol", "report_date"])
    e["sym"] = e["symbol"].astype(str).str.upper().str.replace(".", "-", regex=False)
    e["d"] = pd.to_datetime(e["report_date"], errors="coerce").dt.normalize()
    e = e.dropna(subset=["d"])
    pos = cal.searchsorted(e["d"].to_numpy())
    out = {}
    for s, i in zip(e["sym"], pos):
        out.setdefault(s, set()).add(int(i))
    return {s: np.array(sorted(v), int) for s, v in out.items()}


def is_earnings_session(earn: dict, sym: str, i: int) -> bool:
    """True if session i is a possible earnings reaction: a report on day 0 or day -1 (the prior round's rule)."""
    a = earn.get(sym)
    if a is None or len(a) == 0:
        return False
    return bool(np.isin([i, i - 1], a).any())


def earnings_exit_index(earn: dict, sym: str, e: int) -> int | None:
    """X1: the session whose close is the last close before the next report on or after the entry session (report
    session minus one); None when no report is on file."""
    a = earn.get(sym)
    if a is None:
        return None
    nxt = a[a >= e]
    return None if len(nxt) == 0 else int(nxt[0] - 1)


def load_vix(fear_root: str | None, core_path: str | None, cutoff=DEV_END, cache_csv: str | None = None):
    """VIX closes through `cutoff`: research/edge/scoreedge.vix_closes(refresh=False) from the project (read-only;
    no bytecode written; cached Cboe/FRED files only, no network), else ^VIX from core.parquet on disk."""
    cutoff = pd.Timestamp(cutoff)
    info, v = {}, None
    if fear_root:
        try:
            sys.dont_write_bytecode = True
            if fear_root not in sys.path:
                sys.path.insert(0, fear_root)
            from research.edge import scoreedge  # read-only import of the project
            v, rec = scoreedge.vix_closes(cutoff=cutoff, refresh=False)
            info = {"source": "research/edge/scoreedge.vix_closes(refresh=False)", "record": rec}
        except Exception as ex:  # fall back to the Yahoo series already on disk
            info = {"scoreedge_error": f"{type(ex).__name__}: {str(ex)[:200]}"}
            v = None
    if v is None and core_path:
        x = pd.read_parquet(core_path, columns=["date", "ticker", "close"])
        x = x[x["ticker"] == "^VIX"]
        v = pd.Series(x["close"].to_numpy(float), index=pd.to_datetime(x["date"]).dt.normalize(), name="VIX")
        info["source"] = "core.parquet ^VIX (Yahoo, on disk)"
    v = v[v.index <= cutoff].sort_index()
    if cache_csv:
        v.rename("VIX").to_frame().to_csv(cache_csv, index_label="date")
    return v, info


def vix_on(vix: pd.Series, cal: pd.DatetimeIndex) -> np.ndarray:
    """VIX close per session, carried forward from the last VIX date on or before the session."""
    return vix.reindex(cal, method="ffill").to_numpy(float)


# =====================================================================================================
# 2. Universe and blocks
# =====================================================================================================

def window_range(cal: pd.DatetimeIndex, window: str) -> tuple:
    s, e = {"DEV": (DEV_START, DEV_END), "HOLDOUT": (HO_START, HO_END)}[window]
    ii = np.flatnonzero((cal >= s) & (cal <= e))
    return int(ii[0]), int(ii[-1])


def blocks(cal: pd.DatetimeIndex, window: str) -> pd.DataFrame:
    """Consecutive 21-session blocks anchored at the window's first session; the remainder is a partial block
    (in totals, not in block t-statistics)."""
    a, b = window_range(cal, window)
    rows = []
    for k, s in enumerate(range(a, b + 1, BLOCK)):
        e = min(s + BLOCK - 1, b)
        rows.append({"window": window, "block": k, "s": s, "e": e, "start": cal[s], "end": cal[e],
                     "full": (e - s + 1) == BLOCK})
    return pd.DataFrame(rows)


def block_universe(panel: Panel, names: list, bl: pd.DataFrame, min_hist: int = MIN_HISTORY,
                   min_dv: float = MIN_MEDIAN_DV, dv_window: int = DV_WINDOW) -> pd.DataFrame:
    """Point-in-time membership: a name is in block b if it has at least `min_hist` valid closes from DATA_START
    through the session before the block and its median dollar volume over the `dv_window` sessions before the
    block is at least `min_dv`."""
    C = panel.C[names]
    DV = panel.dollar_volume()[names]
    cnt = C.notna().cumsum()
    rows = []
    for _, r in bl.iterrows():
        s = int(r["s"])
        if s < 1:
            continue
        hist = cnt.iloc[s - 1]
        med = DV.iloc[max(0, s - dv_window):s].median()
        for t in names:
            mv = float(med[t]) if np.isfinite(med[t]) else np.nan
            rows.append({"window": r["window"], "block": int(r["block"]), "s": s, "ticker": t, "hist": int(hist[t]),
                         "med_dv": mv, "member": bool(hist[t] >= min_hist and np.isfinite(mv) and mv >= min_dv)})
    return pd.DataFrame(rows)


def member_runs(members: pd.DataFrame, bl: pd.DataFrame, first_block: int = 0) -> dict:
    """ticker -> list of (i0, i1): i0 = the close before the first session of a run of consecutive member blocks
    (the opening decision close), i1 = the run's last session (liquidation close)."""
    m = members[members["member"] & (members["block"] >= first_block)]
    bmap = bl.set_index("block")
    out = {}
    for t, g in m.groupby("ticker"):
        bs = sorted(g["block"].tolist())
        run = [bs[0]]
        for b in bs[1:] + [None]:
            if b is not None and b == run[-1] + 1:
                run.append(b)
                continue
            out.setdefault(t, []).append((int(bmap.loc[run[0], "s"]) - 1, int(bmap.loc[run[-1], "e"])))
            if b is not None:
                run = [b]
    return out


# =====================================================================================================
# 3. Causal features and decision rules
# =====================================================================================================

def ewma_var(r: np.ndarray, lam: float = EWMA_LAMBDA, seed_n: int = 20) -> np.ndarray:
    """RiskMetrics EWMA of squared daily returns through close t, seeded by the mean of the first `seed_n` squared
    returns; NaN returns carry the previous value."""
    r = np.asarray(r, float)
    out = np.full(len(r), np.nan)
    buf, v = [], np.nan
    for t, x in enumerate(r):
        if np.isfinite(x):
            if np.isfinite(v):
                v = lam * v + (1.0 - lam) * x * x
            else:
                buf.append(x * x)
                if len(buf) >= seed_n:
                    v = float(np.mean(buf))
        out[t] = v
    return out


def atr_wilder(H: np.ndarray, Lo: np.ndarray, C: np.ndarray, n: int = ATR_N) -> np.ndarray:
    """Wilder's ATR(n) through close t: TR = max(H-L, |H-C_prev|, |L-C_prev|), seeded by the mean of the first n TRs,
    then ATR_t = ((n-1) ATR_{t-1} + TR_t)/n. Missing bars carry the previous value."""
    H, Lo, C = (np.asarray(x, float) for x in (H, Lo, C))
    out = np.full(len(C), np.nan)
    trs, a = [], np.nan
    for t in range(1, len(C)):
        if np.isfinite(H[t]) and np.isfinite(Lo[t]) and np.isfinite(C[t - 1]):
            tr = max(H[t] - Lo[t], abs(H[t] - C[t - 1]), abs(Lo[t] - C[t - 1]))
            if np.isfinite(a):
                a = ((n - 1) * a + tr) / n
            else:
                trs.append(tr)
                if len(trs) >= n:
                    a = float(np.mean(trs))
        out[t] = a
    return out


def rv_daily(O, H, Lo, C, floor: float = 1e-8) -> np.ndarray:
    """Range-based daily variance: (ln H/L)^2 / (4 ln 2) (Parkinson 1980) + (ln O_t / C_{t-1})^2 (overnight gap)."""
    O, H, Lo, C = (np.asarray(x, float) for x in (O, H, Lo, C))
    with np.errstate(divide="ignore", invalid="ignore"):
        pk = np.log(H / Lo) ** 2 / (4.0 * math.log(2.0))
        gap = np.full(len(C), np.nan)
        gap[1:] = np.log(O[1:] / C[:-1]) ** 2
    out = pk + gap
    return np.where(np.isfinite(out), np.maximum(out, floor), np.nan)


def sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=n).mean().to_numpy()


def har_design(rv: np.ndarray, h: int = 21):
    """HAR regressors at t (through close t) and the target over t+1..t+h (Corsi 2009):
    X = [1, log RV_t, log mean RV_{t-4..t}, log mean RV_{t-21..t}], y = log mean RV_{t+1..t+h}."""
    s = pd.Series(np.asarray(rv, float))
    xd = np.log(s)
    xw = np.log(s.rolling(5, min_periods=5).mean())
    xm = np.log(s.rolling(22, min_periods=22).mean())
    fwd = s[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1)
    X = np.column_stack([np.ones(len(s)), xd, xw, xm])
    return X, np.log(fwd).to_numpy()


def train_mask(sample_idx, refit_close: int, horizon: int, embargo: int = 5) -> np.ndarray:
    """Purge and embargo: a sample at close d with a label over d+1..d+horizon is usable by a model refitted at
    close `refit_close` only if d + horizon <= refit_close - embargo."""
    return np.asarray(sample_idx) + horizon <= refit_close - embargo


def refit_schedule(bl: pd.DataFrame, first_block: int) -> list:
    """Refit closes: the close before each block's first session (monthly, every 21 sessions)."""
    return [int(s) - 1 for s in bl.loc[bl["block"] >= first_block, "s"]]


def har_walkforward(rv: pd.DataFrame, refits: list, h: int = 21, embargo: int = 5, min_train: int = 250,
                    last: int | None = None) -> pd.DataFrame:
    """Pooled HAR forecast of the mean daily variance over the next h sessions (annualized, x252), refitted at each
    refit close on every name's samples whose labels are known (train_mask) and used from that close until the next
    refit. A refit needs a training span of at least `min_train` sessions. Back-transform exp(fit + s^2/2)."""
    n, names = rv.shape[0], list(rv.columns)
    last = n - 1 if last is None else last
    des = {t: har_design(rv[t].to_numpy(float), h) for t in names}
    out = np.full((n, len(names)), np.nan)
    refits = sorted(refits)
    d_all = np.arange(n)
    for k, r in enumerate(refits):
        nxt = refits[k + 1] if k + 1 < len(refits) else last + 1
        Xs, ys, ds = [], [], []
        for t in names:
            X, y = des[t]
            ok = train_mask(d_all, r, h, embargo) & np.isfinite(X).all(1) & np.isfinite(y)
            if ok.any():
                Xs.append(X[ok]); ys.append(y[ok]); ds.append(d_all[ok])
        if not Xs:
            continue
        X = np.vstack(Xs); y = np.concatenate(ys); d = np.concatenate(ds)
        if d.max() - d.min() + 1 < min_train:
            continue
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        s2 = float(np.var(y - X @ beta, ddof=X.shape[1]))
        seg = slice(r, min(nxt, last + 1))
        for c, t in enumerate(names):
            out[seg, c] = np.exp(des[t][0][seg] @ beta + s2 / 2.0) * TRADING_DAYS
    return pd.DataFrame(out, index=rv.index, columns=names)


def kelly_frontier(m, v, phi: float = 0.5, K2: float = K2_DECISION, b: float = 1.0, e_max: float = 2.0):
    """Growth-optimal long-only exposure on the stock / +2x fund / cash frontier (survey_math 2.4): maximize
    e m - e^2 v / (2 phi) - C(e), C(e) = (e - b) K2 above the capital budget b. e* = phi m / v up to b; the fund's
    carry makes a kink at b; above it e* = min(phi (m - K2) / v, e_max). m <= 0 or v <= 0 gives 0."""
    m = np.asarray(m, float)
    v = np.asarray(v, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = phi * m / v
        e2 = phi * (m - K2) / v
    e = np.where(e1 <= b, e1, np.where(e2 <= b, b, np.minimum(e2, e_max)))
    e = np.where(np.isfinite(e) & (m > 0) & (v > 0), e, 0.0)
    return np.clip(e, 0.0, e_max)


def holdings(e: float, mode: str = "frontier", b: float = 1.0) -> tuple:
    """(w_stock, w_fund, w_inverse, w_cash) for exposure e. 'frontier': stock + cash up to b, stock + fund above b,
    -2x fund + cash below 0 (never fund + cash). 'fund_cash': e/2 in the +2x fund, the rest cash (pumping).
    'stock_cash': stock min(max(e, 0), 1), the rest cash."""
    if not np.isfinite(e):
        raise ValueError("exposure must be finite")
    if mode == "frontier":
        if e < 0:
            wi = min(-e / 2.0, b)
            return 0.0, 0.0, wi, 1.0 - wi
        if e <= b:
            return e, 0.0, 0.0, 1.0 - e
        e = min(e, 2 * b)
        return 2 * b - e, e - b, 0.0, 1.0 - b
    if mode == "fund_cash":
        wf = min(max(e, 0.0), 2.0) / 2.0
        return 0.0, wf, 0.0, 1.0 - wf
    if mode == "stock_cash":
        ws = min(max(e, 0.0), 1.0)
        return ws, 0.0, 0.0, 1.0 - ws
    raise ValueError(f"unknown mode {mode!r}")


# =====================================================================================================
# 4. Portfolio simulator
# =====================================================================================================

@dataclass
class Breaker:
    """X7: go to cash when the sleeve value falls `dd` below its running peak (post-trade closes; the peak restarts at
    each re-entry); re-enter only on a `reentry` session (the strategy's next scheduled rebalance)."""
    dd: float
    cadence: str = "K2"           # K1 resting stop (intraday), K2 close only, K3 open and close
    reentry: np.ndarray | None = None


def simulate_path(rs: np.ndarray, rf: np.ndarray, target: np.ndarray, decision: np.ndarray, i0: int, i1: int,
                  band: float = 0.0, mode: str = "frontier", ri: np.ndarray | None = None,
                  cost_stock: float = COST["stock"], cost_fund: float = COST["fund"], liquidate: bool = True,
                  breaker: Breaker | None = None, bars: dict | None = None, fund_actual: np.ndarray | None = None) -> dict:
    """One sleeve from the opening decision at close i0 to close i1.

    rs, rf, ri: per-session returns (close t-1 -> close t) of the stock, the +2x fund and the -2x fund.
    target[t]: the exposure the strategy wants as of close t (NaN = no view); decision[t]: the strategy's scheduled
    decision sessions. At close i0 the sleeve (1, in cash) buys target[i0] if finite. At a later decision session it
    trades to target[t] when |target - current exposure| > band. Other sessions only drift. At close i1 the sleeve is
    sold (liquidate). Costs: |change in weight| x the per-side cost of each traded asset, from the sleeve's value.
    breaker (X7) needs the stock's bars for K1/K3: intraday sleeve value = V_prev (1 + e (S / C_prev - 1)), exact for
    the stock and a daily-reset fund at NAV.

    Returns arrays over sessions i0..i1: V (post-trade value), lr (log change of V; entry 0 is the opening cost),
    e_held (exposure carried into the next session), cost (fraction of the pre-trade value), turnover (sum |dw|),
    fund_synth (a +2x fund was held through a session whose fund return was synthetic), state ('in'/'out'), events."""
    n = i1 - i0 + 1
    if n < 1:
        raise ValueError("empty run")
    ri = np.zeros_like(rs) if ri is None else ri
    V = np.zeros(n); lr = np.zeros(n); eh = np.zeros(n); cst = np.zeros(n); tov = np.zeros(n)
    fsyn = np.zeros(n, bool)
    state = np.array(["in"] * n, dtype=object)
    kc = np.array([cost_stock, cost_fund, cost_fund, 0.0])
    w = np.array([0.0, 0.0, 0.0, 1.0])          # stock, +2x fund, -2x fund, cash
    events = []

    def expo(wv):
        return float(wv[0] + 2 * wv[1] - 2 * wv[2])

    def trade_to(e_new, value, wcur):
        wt = np.array(holdings(float(e_new), mode))
        dw = np.abs(wt - wcur)
        c = float(np.dot(dw[:3], kc[:3]))
        return value * (1.0 - c), wt, c, float(dw[:3].sum())

    val = 1.0
    if np.isfinite(target[i0]):
        val, w, cst[0], tov[0] = trade_to(target[i0], val, w)
    V[0], lr[0], eh[0] = val, math.log(val), expo(w)
    peak, out_state = val, False
    for j in range(1, n):
        t = i0 + j
        prev, e_prev = val, expo(w)
        g = np.array([1 + np.nan_to_num(rs[t]), 1 + np.nan_to_num(rf[t]), 1 + np.nan_to_num(ri[t]), 1.0])
        parts = w * prev * g
        val_close = float(parts.sum())
        if fund_actual is not None and w[1] > 0 and not fund_actual[t]:
            fsyn[j] = True
        exited = False
        if breaker is not None and not out_state and e_prev != 0:
            level = (1.0 - breaker.dd) * peak
            cad = breaker.cadence
            fill = how = None
            if cad in ("K1", "K3") and bars is not None and np.isfinite(bars["C"][t - 1]):
                pc = bars["C"][t - 1]
                vo = prev * (1.0 + e_prev * (bars["O"][t] / pc - 1.0)) if np.isfinite(bars["O"][t]) else np.inf
                if vo <= level * (1 + _TOUCH):
                    fill, how = vo, "open_gap"
                elif cad == "K1":
                    s_ext = bars["L"][t] if e_prev > 0 else bars["H"][t]
                    vx = prev * (1.0 + e_prev * (s_ext / pc - 1.0)) if np.isfinite(s_ext) else np.inf
                    if vx <= level * (1 + _TOUCH):
                        fill, how = level, "intraday"
            if fill is None and cad in ("K2", "K3") and val_close <= level * (1 + _TOUCH):
                fill, how = val_close, "close"
            if fill is not None:
                c = float(np.dot(w[:3], kc[:3]))
                val = max(fill, 0.0) * (1.0 - c)
                cst[j] += c; tov[j] += float(w[:3].sum())
                w = np.array([0.0, 0.0, 0.0, 1.0])
                out_state = exited = True
                events.append({"t": t, "kind": how, "level": level, "fill": fill,
                               "slippage": (level - fill) / level if level > 0 else 0.0})
        if not exited:
            val = val_close
            w = parts / val if val > 0 else np.array([0.0, 0.0, 0.0, 1.0])
            if j == n - 1 and liquidate:
                val, w, c, to = trade_to(0.0, val, w)
                cst[j] += c; tov[j] += to
            elif out_state:
                if breaker.reentry is not None and breaker.reentry[t] and np.isfinite(target[t]):
                    val, w, c, to = trade_to(target[t], val, w)
                    cst[j] += c; tov[j] += to
                    out_state = False
                    peak = val
                    events.append({"t": t, "kind": "reenter"})
            elif decision[t] and np.isfinite(target[t]) and abs(target[t] - expo(w)) > band + 1e-12:
                val, w, c, to = trade_to(target[t], val, w)
                cst[j] += c; tov[j] += to
        V[j] = val
        lr[j] = math.log(max(val, _EPS) / max(prev, _EPS))
        eh[j] = expo(w)
        state[j] = "out" if out_state else "in"
        if not out_state:
            peak = max(peak, val)
    return {"V": V, "lr": lr, "e_held": eh, "cost": cst, "turnover": tov, "fund_synth": fsyn, "state": state,
            "events": events, "i0": i0, "i1": i1}


def run_paths(panel: Panel, pairs: pd.DataFrame, targets: dict, decisions: dict, runs: dict, *, band: float = 0.0,
              mode: str = "frontier", fund_map: dict | None = None, syn_cost: dict | None = None,
              breaker_dd: float | None = None, breaker_cadence: str = "K2", reentry: dict | None = None) -> pd.DataFrame:
    """Simulate a strategy on every eligible run. targets/decisions: ticker -> arrays on the calendar. Rows cover
    sessions i0+1..i1 of each run; the opening trade's cost (made at close i0) is folded into session i0+1 so that
    every row belongs to a block of the run. Columns: i, date, ticker, run, lr, cost, turnover, e_held, fund_synth,
    state."""
    syn_cost = SYN_COST if syn_cost is None else syn_cost
    fund_map = primary_funds(pairs, panel) if fund_map is None else fund_map
    rows = []
    for t, rl in runs.items():
        if t not in targets:
            continue
        rs = panel.stock_returns(t)
        rf, act, _ = fund_returns(panel, pairs, t, fund_map.get(t), 2.0, syn_cost[2.0])
        ri, _, _ = fund_returns(panel, pairs, t, None, -2.0, syn_cost[-2.0])
        bars = panel.bars(t)
        for k, (i0, i1) in enumerate(rl):
            br = Breaker(breaker_dd, breaker_cadence, None if reentry is None else reentry.get(t)) if breaker_dd else None
            sim = simulate_path(rs, rf, targets[t], decisions[t], i0, i1, band=band, mode=mode, ri=ri, breaker=br,
                                bars=bars, fund_actual=act)
            lr, cst, tov = sim["lr"].copy(), sim["cost"].copy(), sim["turnover"].copy()
            lr[1] += lr[0]; cst[1] += cst[0]; tov[1] += tov[0]
            idx = np.arange(i0 + 1, i1 + 1)
            rows.append(pd.DataFrame({"i": idx, "date": panel.cal[idx], "ticker": t, "run": k, "lr": lr[1:],
                                      "cost": cst[1:], "turnover": tov[1:], "e_held": sim["e_held"][1:],
                                      "fund_synth": sim["fund_synth"][1:], "state": sim["state"][1:]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# =====================================================================================================
# 5. Metrics
# =====================================================================================================

def t_stat(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    s = x.std(ddof=1)
    return float(x.mean() / s * math.sqrt(len(x))) if s > 0 else float("nan")


def newey_west_t(x, lags: int = 21) -> float:
    """t of the mean with a Bartlett-kernel HAC variance (Newey and West 1987)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    u = x - x.mean()
    s = float(u @ u) / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2.0 * (1.0 - k / (lags + 1.0)) * float(u[k:] @ u[:-k]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else float("nan")


def sharpe_lo(x, periods_per_year: float) -> dict:
    """Annualized Sharpe ratio of per-period returns with the Lo (2002) i.i.d. standard error
    sqrt((1 + SR^2/2) / n) per period, scaled by sqrt(periods per year)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 or x.std(ddof=1) == 0:
        return {"sr": float("nan"), "se": float("nan"), "n": n}
    sr = x.mean() / x.std(ddof=1)
    q = math.sqrt(periods_per_year)
    return {"sr": float(sr * q), "se": float(math.sqrt((1.0 + sr * sr / 2.0) / n) * q), "n": n, "sr_period": float(sr)}


def max_drawdown_log(lr) -> float:
    """Maximum drawdown (a negative fraction) of the value path exp(cumsum(lr)) starting at 1."""
    lv = np.cumsum(np.nan_to_num(np.asarray(lr, float)))
    if len(lv) == 0:
        return 0.0
    peak = np.maximum.accumulate(np.r_[0.0, lv])[1:]
    return float(np.min(np.exp(lv - peak) - 1.0))


def block_of(i, bl: pd.DataFrame) -> np.ndarray:
    """Block number of each session index (-1 outside the blocks)."""
    i = np.asarray(i)
    s = bl["s"].to_numpy(); e = bl["e"].to_numpy(); b = bl["block"].to_numpy()
    pos = np.clip(np.searchsorted(s, i, side="right") - 1, 0, None)
    ok = (i >= s[pos]) & (i <= e[pos])
    return np.where(ok, b[pos], -1)


def block_table(daily: pd.DataFrame, bl: pd.DataFrame, value: str = "lr") -> pd.DataFrame:
    """Per (block, ticker) sums of a daily column over the block's sessions."""
    d = daily[["i", "ticker", value]].copy()
    d["block"] = block_of(d["i"].to_numpy(), bl)
    d = d[d["block"] >= 0]
    return d.groupby(["block", "ticker"])[value].sum().reset_index()


def excess_blocks(strat: pd.DataFrame, bench: pd.DataFrame, bl: pd.DataFrame) -> pd.DataFrame:
    """Cross-name mean of per-name block log-growth differences: one row per block with D (strategy minus benchmark),
    S (strategy), B (benchmark), n_names, full."""
    a = block_table(strat, bl).rename(columns={"lr": "S"})
    b = block_table(bench, bl).rename(columns={"lr": "B"})
    m = a.merge(b, on=["block", "ticker"], how="inner")
    m["D"] = m["S"] - m["B"]
    g = m.groupby("block").agg(D=("D", "mean"), S=("S", "mean"), B=("B", "mean"), n_names=("ticker", "nunique"))
    return g.join(bl.set_index("block")[["full", "start"]]).reset_index()


def block_regime(bl: pd.DataFrame, vix_cal: np.ndarray, threshold: float = 20.0) -> pd.Series:
    """'calm' if VIX at the close before the block's first session is below 20, else 'volatile'."""
    lab = {}
    for _, r in bl.iterrows():
        s = int(r["s"])
        v = vix_cal[s - 1] if s >= 1 else np.nan
        lab[int(r["block"])] = ("calm" if v < threshold else "volatile") if np.isfinite(v) else "unknown"
    return pd.Series(lab)


def path_summary(strat: pd.DataFrame, bench: pd.DataFrame, bl: pd.DataFrame, regime: pd.Series | None = None,
                 bench_fund: pd.DataFrame | None = None) -> dict:
    """Always-in-market metric suite on full blocks: annual log growth (cross-name mean), excess vs the benchmark
    (primary), its block t and information ratio, Newey-West t on the daily cross-name excess series (check), Sharpe
    of block returns with the Lo SE, median per-run and pooled max drawdown, turnover and cost drag per name-year,
    calm/volatile split, the excess vs hold-fund when given, and the block series itself (key '_blocks')."""
    eb = excess_blocks(strat, bench, bl)
    full = eb[eb["full"]].copy()
    B = len(full)
    k = TRADING_DAYS / BLOCK
    out = {"blocks": B, "annual_log_growth": float(full["S"].mean() * k),
           "bench_annual_log_growth": float(full["B"].mean() * k), "excess_annual": float(full["D"].mean() * k),
           "excess_t": t_stat(full["D"]),
           "ir": float(full["D"].mean() / full["D"].std(ddof=1) * math.sqrt(k)) if B > 1 else float("nan"),
           "mean_names_per_block": float(full["n_names"].mean()) if B else float("nan")}
    fs = bl.loc[bl["full"], ["s", "e"]].to_numpy()
    sess = np.concatenate([np.arange(s, e + 1) for s, e in fs]) if len(fs) else np.array([], int)
    sf = strat[strat["i"].isin(sess)]
    m = sf.merge(bench.loc[bench["i"].isin(sess), ["i", "ticker", "lr"]], on=["i", "ticker"], suffixes=("", "_b"))
    dx = (m["lr"] - m["lr_b"]).groupby(m["i"]).mean()
    out["excess_nw_t"] = newey_west_t(dx.to_numpy(), lags=BLOCK)
    out["sharpe_blocks"] = sharpe_lo(np.expm1(full["S"].to_numpy()), k)
    mdd = [max_drawdown_log(g["lr"].to_numpy()) for _, g in sf.groupby(["ticker", "run"])]
    out["max_drawdown_median_run"] = float(np.median(mdd)) if mdd else float("nan")
    out["max_drawdown_worst_run"] = float(np.min(mdd)) if mdd else float("nan")
    out["max_drawdown_pooled"] = max_drawdown_log(sf.groupby("i")["lr"].mean().to_numpy())
    name_years = max(len(sf) / TRADING_DAYS, _EPS)
    out["name_years"] = float(name_years)
    out["turnover_per_year"] = float(sf["turnover"].sum() / name_years)
    out["cost_drag_per_year"] = float(sf["cost"].sum() / name_years)
    if "fund_synth" in sf.columns:
        out["share_sessions_fund_synthetic"] = float(sf["fund_synth"].mean())
    if regime is not None:
        for lab in ("calm", "volatile"):
            sel = full[full["block"].map(regime) == lab]
            out[f"excess_annual_{lab}"] = float(sel["D"].mean() * k) if len(sel) else float("nan")
            out[f"blocks_{lab}"] = int(len(sel))
    if bench_fund is not None:
        ef = excess_blocks(strat, bench_fund, bl)
        ef = ef[ef["full"]]
        out["excess_vs_fund_annual"] = float(ef["D"].mean() * k)
        out["excess_vs_fund_t"] = t_stat(ef["D"])
    out["_blocks"] = full[["block", "D", "S", "B", "n_names"]].to_dict("list")
    return out


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 1.0
    for k in range(m - 1, -1, -1):
        i = order[k]
        run = min(run, p[i] * m / (k + 1))
        adj[i] = run
    return adj


def bonferroni(p) -> np.ndarray:
    return np.minimum(1.0, np.asarray(p, float) * len(p))


def one_sided_p(t: float, df: int) -> float:
    return float(stats.t.sf(t, df)) if (np.isfinite(t) and df > 0) else float("nan")


def label(estimate: float, holm_p: float, df: int, n_episodes: int, extra_ok: bool = True,
          contaminated: bool = False, min_episodes: int = 12) -> str:
    """The round's labels: 'tested' needs >= 12 independent episodes, a Holm-adjusted one-sided p at or below the
    one-sided p of t = 2 (Student t, same df), any extra condition, and an uncontaminated holdout; 'promising' a
    positive estimate that misses a bar; otherwise 'failed'."""
    if not (np.isfinite(estimate) and estimate > 0):
        return "failed"
    bar = one_sided_p(2.0, df)
    if n_episodes >= min_episodes and np.isfinite(holm_p) and holm_p <= bar and extra_ok and not contaminated:
        return "tested"
    return "promising"


EULER_GAMMA = 0.5772156649015329


def expected_max_sr(var_sr: float, K: int) -> float:
    """Expected maximum Sharpe ratio of K independent trials with cross-trial SR variance var_sr (Bailey and Lopez de
    Prado 2014): sqrt(V) ((1 - g) Phi^-1(1 - 1/K) + g Phi^-1(1 - 1/(K e)))."""
    if K < 2:
        return 0.0
    return math.sqrt(max(var_sr, 0.0)) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1.0 / K)
                                         + EULER_GAMMA * stats.norm.ppf(1 - 1.0 / (K * math.e)))


def deflated_sharpe(x, sr0: float) -> float:
    """DSR = Phi((SR - SR0) sqrt(T - 1) / sqrt(1 - skew SR + (kurt - 1)/4 SR^2)) with SR the per-period Sharpe ratio
    of x and SR0 in the same units (Bailey and Lopez de Prado 2014)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 3 or x.std(ddof=1) == 0:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    sk = float(stats.skew(x))
    ku = float(stats.kurtosis(x, fisher=False))
    den = math.sqrt(max(1.0 - sk * sr + (ku - 1.0) / 4.0 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / den))


def _sharpe_cols(A: np.ndarray) -> np.ndarray:
    sd = A.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, A.mean(axis=0) / sd, 0.0)


def pbo_cscv(M: np.ndarray, S: int = 16, metric=_sharpe_cols) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de
    Prado and Zhu): split the T x N performance matrix into S contiguous groups; for each half of the groups as the
    in-sample set, find the in-sample best variant and its relative rank w out of sample; PBO = share of
    logit(w) <= 0."""
    M = np.asarray(M, float)
    T, N = M.shape
    groups = np.array_split(np.arange(T), S)
    logits = []
    for comb in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([groups[g] for g in comb])
        oos_idx = np.concatenate([groups[g] for g in range(S) if g not in comb])
        p_is, p_oos = metric(M[is_idx]), metric(M[oos_idx])
        best = int(np.argmax(p_is))
        rank = 1 + int((p_oos < p_oos[best]).sum()) + 0.5 * int((p_oos == p_oos[best]).sum() - 1)
        w = rank / (N + 1.0)
        logits.append(math.log(w / (1.0 - w)))
    lg = np.array(logits)
    return {"pbo": float((lg <= 0).mean()), "n_splits": int(len(lg)), "median_logit": float(np.median(lg))}


# =====================================================================================================
# 6. Trade-level exit simulator, trade context, controls, first passage, Kelly growth, episodes
# =====================================================================================================

@dataclass
class ExitSpec:
    """One (exit, setting) of the frozen grid. H = the signal's own horizon (sessions)."""
    kind: str
    H: int = 5
    setting: str = ""
    target: float | None = None          # X1: fractional target
    stop: float | None = None            # X1: fractional stop
    a: float | None = None               # X2
    b: float | None = None               # X2
    atr_mult: float = 3.0                # X3, and the X4 trail
    stop_atr: float = 1.5                # X4 initial stop; X5 stop (1.0)
    target_R: float = 2.0                # X4
    gap_frac: float = 1.0                # X5: 1.0 full gap fill, 0.5 midpoint
    max_hold: int = 5

    @property
    def name(self) -> str:
        return self.kind + (f"_{self.setting}" if self.setting else "")


def exit_spec(kind: str, setting: str = "", H: int = 5, L: float = 1.0) -> ExitSpec:
    """The frozen grid: X0 time exit at H; X1 'fixed' (+20% / -15%) or 'lev' (+20% x L / -25% x L, funds only), max
    hold 30; X2 'a15b10' / 'a10b10', max hold 2H; X3 max hold 40; X4 max hold 40; X5 'full' / 'mid', max hold 10;
    X6 max hold 2H."""
    d = EXIT_DEFAULTS
    if kind == "X0":
        return ExitSpec("X0", H=H, max_hold=H)
    if kind == "X1":
        x = d["X1"]
        if setting == "lev":
            return ExitSpec("X1", H=H, setting="lev", target=x["lev_target_per_L"] * abs(L),
                            stop=x["lev_stop_per_L"] * abs(L), max_hold=x["max_hold"])
        return ExitSpec("X1", H=H, setting="fixed", target=x["target"], stop=x["stop"], max_hold=x["max_hold"])
    if kind == "X2":
        a, b = d["X2"]["settings"][setting]
        return ExitSpec("X2", H=H, setting=setting, a=a, b=b, max_hold=d["X2"]["max_hold_mult"] * H)
    if kind == "X3":
        return ExitSpec("X3", H=H, atr_mult=d["X3"]["atr_mult"], max_hold=d["X3"]["max_hold"])
    if kind == "X4":
        x = d["X4"]
        return ExitSpec("X4", H=H, stop_atr=x["stop_atr"], target_R=x["target_R"], atr_mult=x["trail_atr"],
                        max_hold=x["max_hold"])
    if kind == "X5":
        x = d["X5"]
        return ExitSpec("X5", H=H, setting=setting, gap_frac=x["settings"][setting], stop_atr=x["stop_atr"],
                        max_hold=x["max_hold"])
    if kind == "X6":
        return ExitSpec("X6", H=H, max_hold=d["X6"]["max_hold_mult"] * H)
    raise ValueError(kind)


@dataclass
class TradeCtx:
    """What an exit needs that is known at the entry close: the vehicle's cost per side, ATR and EWMA daily vol as
    fractions of price (funds: |L| x the stock's), the pre-drop close and drop-day low (X5; the vehicle's own bars,
    entry = drop day), the X1 earnings-exit session, the last session the trade may run (window end or fund
    closure), the model edge path (X6), and for C3 entries the matched trade's relative X5 distances."""
    cost: float
    atr_pct: float = float("nan")
    s_daily: float = float("nan")
    pre_close: float = float("nan")
    drop_low: float = float("nan")
    earn_exit: int | None = None
    window_end: int = 10 ** 9
    edge: np.ndarray | None = None
    x5_rel: tuple | None = None


def trade_context(panel: Panel, und: str, vehicle: str, e: int, vb: dict, L: float = 2.0, earn: dict | None = None,
                  window_end: int = 10 ** 9, edge: np.ndarray | None = None) -> TradeCtx:
    """Context of an entry at close e from the stock's causal features (through close e) and the vehicle's bars."""
    f = panel.features(und)
    Cs = panel.C[und].iat[e]
    scale = 1.0 if vehicle == "stock" else abs(L)
    off = vb["i0"]
    return TradeCtx(cost=COST["stock"] if vehicle == "stock" else COST["fund"],
                    atr_pct=scale * f["atr"][e] / Cs, s_daily=scale * math.sqrt(f["ewma_var"][e]),
                    pre_close=vb["C"][e - 1 - off] if e - 1 >= off else float("nan"), drop_low=vb["L"][e - off],
                    earn_exit=earnings_exit_index(earn, und, e) if earn is not None else None,
                    window_end=window_end, edge=edge)


def _net(entry: float, px: float, k: float) -> float:
    return px * (1.0 - k) / (entry * (1.0 + k)) - 1.0


def exit_levels(spec: ExitSpec, E: float, ctx: TradeCtx) -> tuple:
    """Initial (target, stop) of a trade entered at E; +inf / -inf when the rule has none."""
    tgt, stp = math.inf, -math.inf
    if spec.kind == "X1":
        tgt, stp = E * (1 + spec.target), E * (1 - spec.stop)
    elif spec.kind == "X2":
        z = ctx.s_daily * math.sqrt(spec.H)
        tgt, stp = E * math.exp(spec.a * z), E * math.exp(-spec.b * z)
    elif spec.kind == "X4":
        R = spec.stop_atr * ctx.atr_pct * E
        tgt, stp = E + spec.target_R * R, E - R
    elif spec.kind == "X5":
        if ctx.x5_rel is not None:
            tgt, stp = E * (1 + ctx.x5_rel[0]), E * (1 + ctx.x5_rel[1])
        else:
            tgt = E + spec.gap_frac * (ctx.pre_close - E)
            stp = ctx.drop_low - spec.stop_atr * ctx.atr_pct * E
        if not (np.isfinite(tgt) and tgt > E):     # nothing to fill: no target
            tgt = math.inf
        if not np.isfinite(stp):
            stp = -math.inf
    return tgt, stp


def simulate_exit(bars: dict, e: int, spec: ExitSpec, cadence: str, ctx: TradeCtx, trace: bool = False) -> dict | None:
    """Walk sessions e+1.. of one long position bought at close e of `bars` (the vehicle's adjusted OHLC; offset
    bars['i0']).

    Cadences. K1: every level is a resting order: a limit sells at the limit when the high reaches it, or at the open
    when the open is already above it; a stop sells at the stop when the low reaches it, or at the open when the open
    gaps below it (gap-through, slippage recorded). K2: checked once, at the close; an exit executes at the close if
    the close is beyond the level; open, high and low are never read. K3: checked at the open and at the close. KM
    (X1, X4 and X5 as written): the target rests as a GTC limit, the stop is checked at the close only. Same bar, K1: if
    the high reaches the target and the low reaches the stop, the stop fills first (conservative); the best case
    (target first) is recorded and counted. Every level is known before the bar it can trigger on: ATR and volatility
    come from the entry close; the trailing level on bar t uses closes through t-1; a stop moved after the X4
    scale-out acts from the next bar. Exits forced by the rule (X6 edge, time, X1 earnings, window end) happen at a
    close. Returns None when no session follows the entry, or for X1 when the earnings exit is at or before the
    entry (trade not taken)."""
    O, H, Lo, C = bars["O"], bars["H"], bars["L"], bars["C"]
    off = bars.get("i0", 0)
    n_last = off + len(C) - 1
    E = float(C[e - off])
    if not (np.isfinite(E) and E > 0):
        return None
    last = min(e + spec.max_hold, ctx.window_end, n_last)
    if spec.kind == "X1" and ctx.earn_exit is not None:
        if ctx.earn_exit <= e:
            return None
        last = min(last, ctx.earn_exit)
    if last <= e:
        return None
    tgt, stp = exit_levels(spec, E, ctx)
    atr = ctx.atr_pct * E
    res = {"entry_i": e, "entry_px": E, "cadence": cadence, "exit": spec.name, "cost": ctx.cost, "ambiguous": False,
           "gap": False, "close_through": False, "slippage": 0.0, "hit_target": False, "hit_stop": False,
           "target0": tgt, "stop0": stp, "parts": [], "best_parts": None, "window_end": int(ctx.window_end)}
    levels = [] if trace else None
    hi_close = E
    half_done = False
    frac_open = 1.0
    stop2 = -math.inf          # X4 stop of the second half (breakeven or chandelier), from the bar after the scale-out
    intraday_t = cadence in ("K1", "KM")
    open_t = cadence in ("K1", "K3", "KM")
    open_s = cadence in ("K1", "K3")
    close_t = cadence in ("K2", "K3")
    close_s = cadence in ("K2", "K3", "KM")

    for t in range(e + 1, last + 1):
        q = t - off
        c = C[q]
        if spec.kind == "X3":
            T_lv, S_lv = math.inf, hi_close - spec.atr_mult * atr
        elif spec.kind == "X4" and half_done:
            T_lv, S_lv = math.inf, stop2
        else:
            T_lv, S_lv = tgt, stp
        if trace:
            levels.append((int(t), T_lv, S_lv))
        done = scaled = False
        o = O[q] if (open_t or open_s) else np.nan          # K2 never reads the open
        if open_t and np.isfinite(o) and o >= T_lv * (1 - _TOUCH):
            res["hit_target"] = True
            if spec.kind == "X4" and not half_done:
                res["parts"].append((t, float(o), 0.5, "target_open"))
                half_done, scaled, frac_open = True, True, 0.5
            else:
                res["parts"].append((t, float(o), frac_open, "target_open"))
                done = True
        elif open_s and np.isfinite(o) and o <= S_lv * (1 + _TOUCH):
            res["hit_stop"] = res["gap"] = True
            res["slippage"] = (S_lv - o) / S_lv if S_lv > 0 else 0.0
            res["parts"].append((t, float(o), frac_open, "stop_open"))
            done = True
        if not done and not scaled and intraday_t:
            h = H[q]
            lo = Lo[q] if cadence == "K1" else np.nan        # KM's stop is watched at the close only
            hitT = np.isfinite(h) and h >= T_lv * (1 - _TOUCH)
            hitS = np.isfinite(lo) and lo <= S_lv * (1 + _TOUCH)
            if hitT and hitS:
                res["ambiguous"] = res["hit_stop"] = True
                best = list(res["parts"])
                if spec.kind == "X4" and not half_done:
                    best += [(t, float(T_lv), 0.5, "target"), (t, float(c), 0.5, "close_after_target")]
                else:
                    best += [(t, float(T_lv), frac_open, "target")]
                res["best_parts"] = best
                res["parts"].append((t, float(S_lv), frac_open, "stop_ambiguous"))
                done = True
            elif hitT:
                res["hit_target"] = True
                if spec.kind == "X4" and not half_done:
                    res["parts"].append((t, float(T_lv), 0.5, "target"))
                    half_done, scaled, frac_open = True, True, 0.5
                else:
                    res["parts"].append((t, float(T_lv), frac_open, "target"))
                    done = True
            elif hitS:
                res["hit_stop"] = True
                res["parts"].append((t, float(S_lv), frac_open, "stop"))
                done = True
        if not done and not scaled and np.isfinite(c):
            if close_t and c >= T_lv * (1 - _TOUCH):
                res["hit_target"] = True
                if spec.kind == "X4" and not half_done:
                    res["parts"].append((t, float(c), 0.5, "target_close"))
                    half_done, scaled, frac_open = True, True, 0.5
                else:
                    res["parts"].append((t, float(c), frac_open, "target_close"))
                    done = True
            elif close_s and c <= S_lv * (1 + _TOUCH):
                res["hit_stop"] = res["close_through"] = True
                res["slippage"] = (S_lv - c) / S_lv if S_lv > 0 else 0.0
                res["parts"].append((t, float(c), frac_open, "stop_close"))
                done = True
        if not done and np.isfinite(c):
            if spec.kind == "X6" and ctx.edge is not None and np.isfinite(ctx.edge[t]) and ctx.edge[t] <= 0:
                res["parts"].append((t, float(c), frac_open, "edge_decay"))
                done = True
            elif t == last:
                why = "time"
                if spec.kind == "X1" and ctx.earn_exit is not None and t == ctx.earn_exit:
                    why = "earnings"
                elif t == ctx.window_end and t < e + spec.max_hold:
                    why = "window_end"
                res["parts"].append((t, float(c), frac_open, why))
                done = True
        if np.isfinite(c):
            hi_close = max(hi_close, c)
        if spec.kind == "X4" and half_done:
            stop2 = max(E, hi_close - spec.atr_mult * atr)
        if done:
            break
    open_frac = 1.0 - sum(p[2] for p in res["parts"])
    if open_frac > 1e-9:                  # no close at the last session: sell at the last close on file
        seg = np.asarray(C[e + 1 - off:last + 1 - off], float)
        ok = np.flatnonzero(np.isfinite(seg))
        if len(ok) == 0:
            return None
        res["parts"].append((e + 1 + int(ok[-1]), float(seg[ok[-1]]), open_frac, "data_end"))
    k = ctx.cost

    def combine(parts):
        tot = sum(p[2] for p in parts)
        return (sum(p[2] * _net(E, p[1], k) for p in parts) / tot, sum(p[2] * (p[0] - e) for p in parts) / tot)

    res["ret"], res["hold"] = combine(res["parts"])
    res["exit_i"] = int(max(p[0] for p in res["parts"]))
    res["reason"] = res["parts"][-1][3]
    res["log_ret"] = math.log1p(res["ret"]) if res["ret"] > -1 else -math.inf
    res["ret_best"] = combine(res["best_parts"])[0] if res["best_parts"] else res["ret"]
    if trace:
        res["levels"] = levels
    return res


def time_exit(bars: dict, e: int, h: int, k: float, window_end: int = 10 ** 9) -> tuple:
    """Exit by time at the close of e + h (capped at the window end and the bars on file; a missing close falls back
    to the last close on file before it): (net return, sessions held)."""
    off = bars.get("i0", 0)
    C = bars["C"]
    t = min(e + int(h), window_end, off + len(C) - 1)
    while t > e and not np.isfinite(C[t - off]):
        t -= 1
    return _net(C[e - off], C[t - off], k), t - e


def kelly_fraction(R, f_max: float = 1.0) -> float:
    """argmax over f in [0, f_max] of mean log(1 + f R): the sleeve never borrows (leverage comes only from the fund
    vehicle)."""
    R = np.asarray(R, float)
    R = R[np.isfinite(R)]
    if len(R) == 0 or R.mean() <= 0:
        return 0.0
    lo = R.min()
    hi = f_max if lo >= 0 else min(f_max, 0.999999 / -lo)
    r = optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * R)), bounds=(0.0, hi), method="bounded",
                                 options={"xatol": 1e-8})
    return float(min(max(r.x, 0.0), hi))


def episode_ids(entry_idx, window: int = 5) -> np.ndarray:
    """Non-chaining episodes: in entry order, an event joins the current episode when its entry session is less than
    `window` sessions after the episode's first event; otherwise it starts a new episode."""
    e = np.asarray(entry_idx, int)
    ids = np.empty(len(e), int)
    cur, start = -1, None
    for i in np.argsort(e, kind="stable"):
        if start is None or e[i] - start >= window:
            cur += 1
            start = e[i]
        ids[i] = cur
    return ids


def episode_t(x, ep) -> dict:
    s = pd.Series(np.asarray(x, float)).groupby(np.asarray(ep)).mean()
    return {"n_episodes": int(len(s)), "mean": float(s.mean()) if len(s) else float("nan"), "t": t_stat(s.to_numpy())}


def growth_half_kelly(R, h, ep, frac: float = 0.5, f_max: float = 1.0) -> dict:
    """Growth per session held at half the Kelly fraction, shrunk by 1 - 1/t^2 (t = episode t of the trade returns;
    no position when t <= 1): G = sum log(1 + f R) / sum(sessions held); 'G_annual' = 252 G."""
    R = np.asarray(R, float)
    h = np.asarray(h, float)
    t = episode_t(R, ep)["t"]
    lam = (1.0 - 1.0 / (t * t)) if (np.isfinite(t) and t > 1.0) else 0.0
    f_full = kelly_fraction(R, f_max)
    f = frac * lam * f_full
    G = float(np.sum(np.log1p(f * R)) / max(float(np.sum(h)), _EPS)) if len(R) else float("nan")
    return {"f_full": f_full, "shrink": lam, "f": f, "G_session": G, "G_annual": G * TRADING_DAYS, "t": t}


def trade_metrics(res: pd.DataFrame, ep_col: str = "episode") -> dict:
    """Metric suite of one (entry, exit, setting, cadence) from a trade frame (simulate_exit records plus 'episode'
    and optionally 'regime')."""
    R = res["ret"].to_numpy(float)
    lg = np.log1p(R)
    h = res["hold"].to_numpy(float)
    ep = res[ep_col].to_numpy()
    gap, ct = res["gap"].astype(bool), res["close_through"].astype(bool)
    out = {"trades": int(len(R)), "episodes": int(len(np.unique(ep))), "mean": float(np.mean(R)),
           "median": float(np.median(R)), "pct_lost": float(np.mean(R < 0)), "worst": float(np.min(R)),
           "mean_log": float(np.mean(lg)), "log_growth_per_session": float(lg.sum() / max(h.sum(), _EPS)),
           "half_kelly": growth_half_kelly(R, h, ep), "mean_hold": float(np.mean(h)),
           "episode_t": episode_t(R, ep)["t"], "target_hit_rate": float(res["hit_target"].mean()),
           "stop_hit_rate": float(res["hit_stop"].mean()), "ambiguous": int(res["ambiguous"].sum()),
           "gap_through": int(gap.sum()), "gap_slippage_mean": float(res.loc[gap, "slippage"].mean()) if gap.any() else 0.0,
           "close_through": int(ct.sum()),
           "close_through_slippage_mean": float(res.loc[ct, "slippage"].mean()) if ct.any() else 0.0,
           "exit_reasons": {str(k): int(v) for k, v in res["reason"].value_counts().items()}}
    if res["ambiguous"].any():
        Rb = res["ret_best"].to_numpy(float)
        out["best_case"] = {"mean": float(np.mean(Rb)), "half_kelly": growth_half_kelly(Rb, h, ep)}
    if "regime" in res.columns:
        for lab in ("calm", "volatile"):
            sel = (res["regime"] == lab).to_numpy()
            out[f"mean_log_{lab}"] = float(np.mean(lg[sel])) if sel.any() else float("nan")
            out[f"episodes_{lab}"] = int(res.loc[sel, ep_col].nunique())
    return out


def control_c1(trades: list, bars_of) -> np.ndarray:
    """C1 matched holding time: each trade exited by time at exactly the sessions the rule held it (X4: each half at
    its own session). trades: simulate_exit records; bars_of(n) -> the vehicle bars of trade n. Net returns."""
    out = np.empty(len(trades))
    for n, r in enumerate(trades):
        b = bars_of(n)
        tot = sum(p[2] for p in r["parts"])
        out[n] = sum(p[2] * time_exit(b, r["entry_i"], p[0] - r["entry_i"], r["cost"], r["window_end"])[0]
                     for p in r["parts"]) / tot
    return out


def control_c2(trades: list, bars_of, n_draws: int = 200, seed: int = SEED):
    """C2 random-exit placebo: each draw permutes the rule's holding-time vectors (the parts of a trade move together)
    across the trades and exits each trade by time. Returns (returns, holds), each n_draws x trades."""
    rng = np.random.default_rng(seed)
    hv = [[(p[0] - r["entry_i"], p[2]) for p in r["parts"]] for r in trades]
    N = len(trades)
    bars = [bars_of(n) for n in range(N)]
    cache = {}

    def te(n, hh):
        key = (n, hh)
        if key not in cache:
            r = trades[n]
            cache[key] = time_exit(bars[n], r["entry_i"], hh, r["cost"], r["window_end"])
        return cache[key]

    R = np.empty((n_draws, N)); Hd = np.empty((n_draws, N))
    for d in range(n_draws):
        perm = rng.permutation(N)
        for n in range(N):
            parts = hv[perm[n]]
            tot = sum(f for _, f in parts)
            vals = [(f, te(n, hh)) for hh, f in parts]
            R[d, n] = sum(f * v[0] for f, v in vals) / tot
            Hd[d, n] = sum(f * v[1] for f, v in vals) / tot
    return R, Hd


def percentile_of(x: float, draws) -> float:
    d = np.asarray(draws, float)
    return float((np.sum(d < x) + 0.5 * np.sum(d == x)) / len(d))


def quarter_of(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def c3_entries(pool: dict, trades: pd.DataFrame, k: int = 20, seed: int = SEED) -> pd.DataFrame:
    """C3 random-entry placebo: k random entry sessions per real trade, drawn with replacement from the same name's
    eligible sessions in the same calendar quarter (pool[(ticker, 'YYYYQn')] -> session indices). trades needs
    columns ticker, quarter. Returns rows (trade_row, ticker, entry_i)."""
    rng = np.random.default_rng(seed)
    out = []
    for n, (tk, qu) in enumerate(zip(trades["ticker"], trades["quarter"])):
        cand = pool.get((tk, qu))
        if cand is None or len(cand) == 0:
            continue
        for p in rng.choice(np.asarray(cand), size=k, replace=True):
            out.append({"trade_row": n, "ticker": tk, "entry_i": int(p)})
    return pd.DataFrame(out)


def fp_two_barrier(a: float, b: float, nu: float, sigma: float, T: float = math.inf, n_terms: int = 2000) -> dict:
    """First passage of X_t = nu t + sigma W_t from 0 to the band (-b, a) (time in sessions): probabilities of reaching
    the upper level first (p_up), the lower level first (p_dn), neither by T (p_none), and E[min(tau, T)]. Infinite
    horizon in closed form (scale function, Wald's identity); the finite horizon subtracts the tails of the
    eigenfunction series of the diffusion killed at both levels (Cox and Miller 1965)."""
    if not (a > 0 and b > 0 and sigma > 0):
        raise ValueError("need a > 0, b > 0, sigma > 0")
    Lw, y0, s2 = a + b, b, sigma * sigma
    c = nu / s2
    c = max(min(c, 300.0 / Lw), -300.0 / Lw)
    if abs(2 * c * Lw) < 1e-10:
        p_up, e_tau = y0 / Lw, y0 * (Lw - y0) / s2
    else:
        p_up = math.expm1(-2 * c * y0) / math.expm1(-2 * c * Lw)
        e_tau = (Lw * p_up - y0) / nu
    out = {"p_up_inf": p_up, "p_dn_inf": 1.0 - p_up, "e_tau_inf": e_tau}
    if not math.isfinite(T):
        out.update(p_up=p_up, p_dn=1.0 - p_up, p_none=0.0, e_tau=e_tau)
        return out
    if T <= 0:
        out.update(p_up=0.0, p_dn=0.0, p_none=1.0, e_tau=0.0)
        return out
    nn = np.arange(1, n_terms + 1, dtype=float)
    kn = nn * math.pi / Lw
    kap = s2 * kn * kn / 2.0 + nu * nu / (2.0 * s2)
    sn = np.sin(kn * y0)
    dec = np.exp(-kap * T) / kap
    sgn = np.where(nn % 2 == 1, 1.0, -1.0)            # (-1)^(n+1)
    tail_up = (s2 / Lw) * math.exp(c * (Lw - y0)) * float(np.sum(kn * sgn * sn * dec))
    tail_dn = (s2 / Lw) * math.exp(-c * y0) * float(np.sum(kn * sn * dec))
    A = math.exp(-c * y0) * (2.0 / Lw) * sn * kn * (1.0 + sgn * math.exp(c * Lw)) / (c * c + kn * kn)
    tail_s = float(np.sum(A * dec))
    pu = min(max(p_up - tail_up, 0.0), 1.0)
    pdn = min(max((1.0 - p_up) - tail_dn, 0.0), 1.0)
    out.update(p_up=pu, p_dn=pdn, p_none=max(0.0, 1.0 - pu - pdn), e_tau=max(0.0, e_tau - tail_s))
    return out


def fp_prediction(entry: float, target: float, stop: float, s_daily: float, mu_log_daily: float, T: int,
                  shift_up: bool, shift_dn: bool) -> dict:
    """First-passage prediction for one trade: log-price barriers, drift = the stated mean daily log return (the
    martingale case is mu_log_daily = -s^2/2), volatility = the EWMA daily vol at entry, horizon T sessions. A level
    watched only at closes is shifted outward by 0.5826 s (Broadie, Glasserman and Kou 1997)."""
    a = math.log(target / entry) if (np.isfinite(target) and target > entry) else math.inf
    b = -math.log(stop / entry) if (np.isfinite(stop) and 0 < stop < entry) else math.inf
    if shift_up:
        a += BGK_BETA * s_daily
    if shift_dn:
        b += BGK_BETA * s_daily
    if not (math.isfinite(a) and math.isfinite(b) and s_daily > 0):
        return {"p_up": float("nan"), "p_dn": float("nan"), "p_none": float("nan"), "e_tau": float("nan")}
    return fp_two_barrier(a, b, mu_log_daily, s_daily, T)


def fp_shifts(cadence: str) -> tuple:
    """(shift_up, shift_dn) per cadence: K1 continuous for both; K2 and K3 discrete for both; KM continuous target,
    discrete stop."""
    return {"K1": (False, False), "K2": (True, True), "K3": (True, True), "KM": (False, True)}[cadence]


# =====================================================================================================
# 7. Standard on-disk formats
# =====================================================================================================

TARGET_COLUMNS = {"variant_id": "str", "date": "datetime64", "ticker": "str", "target": "float",
                  "decision": "bool", "mode": "str", "window": "str"}
ENTRY_COLUMNS = {"variant_id": "str", "source": "str", "signal_date": "datetime64", "ticker": "str",
                 "vehicle": "str", "fund_ticker": "str", "leverage": "float", "entry_price": "float",
                 "horizon": "int", "edge": "float", "edge_kind": "str", "size": "float", "window": "str"}
EDGE_COLUMNS = {"variant_id": "str", "date": "datetime64", "ticker": "str", "edge": "float"}
FORECAST_COLUMNS = {"variant_id": "str", "date": "datetime64", "ticker": "str", "horizon": "int",
                    "mu_hat": "float", "var_hat": "float"}
VEHICLES = ("stock", "fund_actual", "fund_synth")
MODES = ("frontier", "fund_cash", "stock_cash")


def _check_cols(df: pd.DataFrame, spec: dict, name: str) -> list:
    errs = []
    for c, kind in spec.items():
        if c not in df.columns:
            errs.append(f"{name}: missing column {c}")
            continue
        s = df[c]
        if kind == "datetime64" and not pd.api.types.is_datetime64_any_dtype(s):
            errs.append(f"{name}: {c} must be datetime64")
        if kind in ("float", "int") and not pd.api.types.is_numeric_dtype(s):
            errs.append(f"{name}: {c} must be numeric")
        if kind == "bool" and not pd.api.types.is_bool_dtype(s):
            errs.append(f"{name}: {c} must be bool")
    return errs


def _window_errs(dates, window, cal: pd.DatetimeIndex, holdout_ok: bool, name: str) -> list:
    errs = []
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    if (~d.isin(cal)).any():
        errs.append(f"{name}: {int((~d.isin(cal)).sum())} dates are not sessions")
    if (d > HO_END).any():
        errs.append(f"{name}: dates after {HO_END.date()} are never used")
    if not holdout_ok and (d > DEV_END).any():
        errs.append(f"{name}: HOLDOUT dates without the finalists file")
    if (d < DATA_START).any():
        errs.append(f"{name}: dates before {DATA_START.date()}")
    if window is not None:
        w_exp = np.where(d <= DEV_END, "DEV", "HOLDOUT")
        if (pd.Series(window).astype(str).to_numpy() != w_exp).any():
            errs.append(f"{name}: window labels disagree with dates")
    return errs


def validate_targets(df: pd.DataFrame, cal: pd.DatetimeIndex, holdout_ok: bool = False) -> list:
    errs = _check_cols(df, TARGET_COLUMNS, "targets")
    if errs:
        return errs
    errs += _window_errs(df["date"], df["window"], cal, holdout_ok, "targets")
    if df.duplicated(["variant_id", "date", "ticker"]).any():
        errs.append("targets: duplicated (variant_id, date, ticker)")
    t = df["target"].to_numpy(float)
    if (np.isfinite(t) & ((t < -2 - 1e-12) | (t > 2 + 1e-12))).any():
        errs.append("targets: target outside [-2, 2]")
    if (~df["mode"].isin(MODES)).any():
        errs.append("targets: unknown mode")
    return errs


def validate_entries(df: pd.DataFrame, cal: pd.DatetimeIndex, holdout_ok: bool = False) -> list:
    errs = _check_cols(df, ENTRY_COLUMNS, "entries")
    if errs:
        return errs
    errs += _window_errs(df["signal_date"], df["window"], cal, holdout_ok, "entries")
    if (~df["vehicle"].isin(VEHICLES)).any():
        errs.append("entries: unknown vehicle")
    hz = df["horizon"].to_numpy(float)
    if (~np.isfinite(hz) | (hz < 1) | (hz != np.round(hz))).any():
        errs.append("entries: horizon must be an integer >= 1")
    px = df["entry_price"].to_numpy(float)
    if (~np.isfinite(px) | (px <= 0)).any():
        errs.append("entries: entry_price must be positive")
    if ((df["vehicle"] == "fund_actual") & (df["fund_ticker"].fillna("").astype(str).str.len() == 0)).any():
        errs.append("entries: fund_actual rows need fund_ticker")
    return errs


def validate_edges(df: pd.DataFrame, cal: pd.DatetimeIndex, holdout_ok: bool = False) -> list:
    errs = _check_cols(df, EDGE_COLUMNS, "edges")
    return errs or _window_errs(df["date"], None, cal, holdout_ok, "edges")


def validate_forecasts(df: pd.DataFrame, cal: pd.DatetimeIndex, holdout_ok: bool = False) -> list:
    errs = _check_cols(df, FORECAST_COLUMNS, "forecasts")
    return errs or _window_errs(df["date"], None, cal, holdout_ok, "forecasts")


def write_variant(out_dir: str, variant_id: str, frames: dict, meta: dict, cal: pd.DatetimeIndex,
                  config_path: str, holdout_ok: bool = False) -> dict:
    """Validate and write a builder's outputs: frames = {'targets'|'entries'|'edges'|'forecasts': DataFrame} into
    out_dir/variant_id/<kind>.parquet plus meta.json (config and engine hashes, row counts, holdout flag)."""
    checks = {"targets": validate_targets, "entries": validate_entries, "edges": validate_edges,
              "forecasts": validate_forecasts}
    errs = []
    for k, df in frames.items():
        if k not in checks:
            errs.append(f"unknown frame {k}")
            continue
        errs += checks[k](df, cal, holdout_ok)
        if "variant_id" in df.columns and (df["variant_id"] != variant_id).any():
            errs.append(f"{k}: variant_id differs from {variant_id}")
    if errs:
        raise ValueError("; ".join(errs))
    d = os.path.join(out_dir, variant_id)
    os.makedirs(d, exist_ok=True)
    rec = dict(meta)
    rec.update({"variant_id": variant_id, "engine_version": ENGINE_VERSION,
                "engine_sha256": sha256_file(os.path.abspath(__file__)), "config_sha256": sha256_file(config_path),
                "written_utc": pd.Timestamp.now(tz="UTC").isoformat(), "holdout_rows": bool(holdout_ok)})
    for k, df in frames.items():
        p = os.path.join(d, f"{k}.parquet")
        df.to_parquet(p, index=False)
        rec[f"{k}_rows"] = int(len(df))
        rec[f"{k}_sha256"] = sha256_file(p)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    return rec


# =====================================================================================================
# 8. CLI: DEV benchmarks and the fund identity (engine validation; no strategy returns)
# =====================================================================================================

def constant_paths(panel: Panel, pairs: pd.DataFrame, runs: dict, fund_map: dict, e: float) -> pd.DataFrame:
    """Buy-and-hold benchmark at constant exposure e over every eligible run (1 = the stock, 2 = the +2x fund, 0 =
    cash), bought at the opening close and sold at the run's end."""
    n = len(panel.cal)
    tg = {t: np.full(n, float(e)) for t in runs}
    dc = {t: np.zeros(n, bool) for t in runs}
    return run_paths(panel, pairs, tg, dc, runs, fund_map=fund_map)


def identity_check(panel: Panel, pairs: pd.DataFrame, i_from: int, i_to: int, min_sessions: int = 60,
                   L: float = 2.0) -> pd.DataFrame:
    """Daily-reset identity on actual funds over [i_from, i_to] (valid sessions, bad bars dropped): actual log growth
    per year vs L log(S_T/S_0) - L(L-1)/2 sum (log r)^2 (no cost) and minus the synthetic cost; implied all-in carry,
    same-session slope, tracking residual and the measured carry -252 mean(R_F - L r)."""
    rows = []
    for _, f in fund_list(pairs, L).iterrows():
        fu, u = f["ticker"], f["underlying"]
        if not (panel.has(fu) and panel.has(u)):
            continue
        rf_all, rs_all = panel.stock_returns(fu), panel.stock_returns(u)
        ok = fund_valid_mask(panel, pairs, fu) & np.isfinite(rf_all) & np.isfinite(rs_all)
        ok[:i_from] = False
        ok[i_to + 1:] = False
        ok &= np.abs(rf_all - L * np.nan_to_num(rs_all)) <= BAD_BAR_TOL
        if ok.sum() < min_sessions:
            continue
        rf, rs = rf_all[ok], rs_all[ok]
        yrs = ok.sum() / TRADING_DAYS
        ls = np.log1p(rs)
        actual = float(np.log1p(rf).sum() / yrs)
        pred = float((L * ls.sum() - L * (L - 1) / 2 * (ls ** 2).sum()) / yrs)
        X = np.column_stack([np.ones(len(rs)), rs])
        beta = np.linalg.lstsq(X, rf, rcond=None)[0]
        rows.append({"fund": fu, "underlying": u, "sessions": int(ok.sum()), "first": str(panel.cal[ok][0].date()),
                     "last": str(panel.cal[ok][-1].date()), "actual": actual, "pred_no_cost": pred,
                     "pred_syn_cost": pred - SYN_COST[L], "implied_carry": pred - actual, "slope": float(beta[1]),
                     "resid_sd_bp": float(np.std(rf - X @ beta) * 1e4),
                     "kappa": float(-TRADING_DAYS * np.mean(rf - L * rs)),
                     "underlying_vol": float(np.std(rs) * math.sqrt(TRADING_DAYS))})
    return pd.DataFrame(rows)


def cmd_benchmarks(a) -> None:
    panel = load_panel(a.data_dir, end=DEV_END)
    pairs = load_pairs(a.pairs)
    names = universe_names(pairs, panel)
    fmap = primary_funds(pairs, panel)
    bl = blocks(panel.cal, "DEV")
    mem = block_universe(panel, names, bl)
    vix, vinfo = load_vix(a.fear_root, os.path.join(a.data_dir, "core.parquet"), DEV_END,
                          os.path.join(a.out_dir, "vix_closes_dev.csv"))
    reg = block_regime(bl, vix_on(vix, panel.cal))
    out = {"engine": ENGINE_VERSION, "window": "DEV", "note": "benchmarks only; no strategy variant was run",
           "vix_source": vinfo.get("source"), "vix_error": vinfo.get("scoreedge_error"), "panel_info": panel.info,
           "universe_names_with_price": len(names),
           "names_with_actual_primary_fund_on_disk": int(sum(fmap.get(t) is not None for t in names)),
           "member_names_per_block": {int(k): int(v) for k, v in
                                      mem[mem["member"]].groupby("block")["ticker"].nunique().items()},
           "pools": {}}
    for pool, fb in (("T", a.first_block_T), ("M", a.first_block_M)):
        runs = member_runs(mem, bl, first_block=fb)
        blp = bl[bl["block"] >= fb]
        st = constant_paths(panel, pairs, runs, fmap, 1.0)
        fu = constant_paths(panel, pairs, runs, fmap, 2.0)
        ca = constant_paths(panel, pairs, runs, fmap, 0.0)
        fv = path_summary(fu, st, blp, reg)
        sv = path_summary(st, ca, blp, reg)
        fv.pop("_blocks"); sv.pop("_blocks")
        res = {"first_block": fb, "first_session": str(panel.cal[int(blp["s"].iloc[0])].date()),
               "full_blocks": int(blp["full"].sum()), "names": len(runs),
               "calm_blocks": int((blp.loc[blp["full"], "block"].map(reg) == "calm").sum()),
               "volatile_blocks": int((blp.loc[blp["full"], "block"].map(reg) == "volatile").sum()),
               "hold_fund_minus_hold_stock": fv, "hold_stock_minus_cash": sv}
        named = {}
        for u in ("MU", "NVDA", "TSM", "ALAB", "CRDO", "CBRS"):
            if u not in runs:
                named[u] = "not in the universe in this window"
                continue
            s1, f1 = st[st["ticker"] == u], fu[fu["ticker"] == u]
            yrs = len(s1) / TRADING_DAYS
            named[u] = {"fund": fmap.get(u), "sessions": int(len(s1)),
                        "stock_log_growth_per_year": float(s1["lr"].sum() / yrs),
                        "fund_log_growth_per_year": float(f1["lr"].sum() / yrs),
                        "fund_sessions_synthetic_share": float(f1["fund_synth"].mean()),
                        "stock_max_drawdown": max_drawdown_log(s1["lr"]), "fund_max_drawdown": max_drawdown_log(f1["lr"])}
        res["named"] = named
        out["pools"][pool] = res
    ic = identity_check(panel, pairs, 0, len(panel.cal) - 1)
    if len(ic):
        X = np.column_stack([np.ones(len(ic)), ic["pred_syn_cost"]])
        b = np.linalg.lstsq(X, ic["actual"], rcond=None)[0]
        r2 = 1 - np.sum((ic["actual"] - X @ b) ** 2) / np.sum((ic["actual"] - ic["actual"].mean()) ** 2)
        out["identity_actual_funds"] = {
            "funds": int(len(ic)), "slope_actual_on_pred": float(b[1]), "intercept": float(b[0]), "r2": float(r2),
            "median_implied_carry": float(ic["implied_carry"].median()), "median_kappa": float(ic["kappa"].median()),
            "median_daily_slope": float(ic["slope"].median()), "median_resid_sd_bp": float(ic["resid_sd_bp"].median())}
        ic.to_csv(os.path.join(a.out_dir, "identity_actual_funds_dev.csv"), index=False)
    mem.to_csv(os.path.join(a.out_dir, "universe_dev_blocks.csv"), index=False)
    with open(os.path.join(a.out_dir, "benchmarks_dev.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for p, r in out["pools"].items():
        f = r["hold_fund_minus_hold_stock"]
        print(p, r["first_session"], "full blocks", r["full_blocks"], "names", r["names"],
              "fund-stock /yr", round(f["excess_annual"], 4), "t", round(f["excess_t"], 2),
              "stock /yr", round(f["bench_annual_log_growth"], 4), "fund /yr", round(f["annual_log_growth"], 4))
    if "identity_actual_funds" in out:
        print("identity", json.dumps(out["identity_actual_funds"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="levered-fund round engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmarks", help="DEV benchmarks (hold stock, hold fund, cash) and the fund identity")
    b.add_argument("data_dir")
    b.add_argument("pairs")
    b.add_argument("out_dir")
    b.add_argument("--fear-root", default=None)
    b.add_argument("--first-block-T", type=int, default=15)
    b.add_argument("--first-block-M", type=int, default=26)
    a = ap.parse_args(argv)
    if a.cmd == "benchmarks":
        cmd_benchmarks(a)


if __name__ == "__main__":
    main()
