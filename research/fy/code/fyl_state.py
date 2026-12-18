"""The forecast-only state read (LIVE_LETF section 12): the one module of the runner that reads post-2018 market data
for forecasting (fyl_resolve reads outcomes). It reads raw files and saved Robinhood results directly, never through a
guarded loader, and appends one line per read call to research/fy/results/live_state_reads.jsonl before the data are
used (O_APPEND under a flock, then fsync).

It returns scalars only: per underlying the U row of 18.3 (h, q, ss62, sigma_c_d from fy_model.filter_state, which
consumes the returns in memory), the proxy's last close and date, u_trend200, u_dd252 and the pm partial; per fund
the last close and date, splits and distributions in the window, identity-check flags, px_ref and its source, the
spread; the market header; per single-stock underlying the next report and react_k. No series of returns and no
return of a fund, an underlying or a rule over any period other than the one-session provisional move leaves it.

Caps (fyl_config.json "caps"): u_hist 1260, f_state 63, rates 10, vix 60, rh_hist 100 sessions, universe 63. A request
beyond a cap raises (CapError); it never truncates.

Robinhood's price basis (LIVE_LETF.md 21 A1, P8; fyl_basis): the am fetches day bars on both bases, "all" (H calls,
distributions applied additively) and "split" (S calls, raw split-adjusted prices). Robinhood returns are total
returns (P_t + D_t) / P_{t-1} - 1 on the split closes, D_t the step of (split - all) at ex-date t, as Yahoo's
(close + dividend) / previous close - 1: the merge compares like with like. A symbol without both bases (or whose bases
do not fit) has no Robinhood bars in the state (warning rh_basis_missing); the "all" bars are never used alone.

Declared approximations: the live state uses the proxy ETF's total-return chain (13.5); the trend and drawdown use
Yahoo's price closes extended past Yahoo's last row by Robinhood's split-basis close ratios (raw prices, as Yahoo's
closes); rf is the latest rate for every session of the filter window
(18.3); letf_data.BAR_REPAIRS (seven historical fund-bar repairs) are not applied to live state reads; past reaction
sessions for the filter's mask come from the newest Yahoo earnings history (weekly) only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import fyl_basis as B
import fyl_common as C
from letf_data import BAR_COLS                     # 12.4: constants only, never a loader

CAPS = C.cfg()["caps"]
MERGE = C.cfg()["merge"]
RHC = C.cfg()["rh"]
UNI = C.cfg()["universe"]
VIXC = C.cfg()["vix"]
_ = BAR_COLS


class CapError(ValueError):
    """A read asked for more than its cap."""


def _num(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _day(x) -> str | None:
    try:
        return C.ds(pd.Timestamp(str(x)[:10]))
    except (ValueError, TypeError):
        return None


# --------------------------------------------------------------------------- the reader and its log

class Reader:
    """One run's reads. Each method is one read call: one purpose, one log line, appended before the data are used."""

    def __init__(self, ctx: C.Ctx, run_id: str):
        self.ctx, self.run_id = ctx, run_id
        self.code_sha = C.git_blob_sha(Path(__file__))[:8]
        self.lines: list[int] = []
        self.files: dict[tuple, dict] = {}         # (path, sha256) -> the manifest's inputs entry (9.5; A1 P9)

    def _note(self, purpose: str, p, first, last, rows, sha: str) -> None:
        """One entry per file version read: path, full sha256, the widest span read (first, last, rows), purposes."""
        key = (self.ctx.rel(Path(p)), sha)
        f = self.files.get(key)
        if f is None:
            self.files[key] = {"path": key[0], "sha256": sha, "first": first, "last": last, "rows": rows,
                               "purposes": [purpose]}
            return
        if first is not None and (f["first"] is None or first < f["first"]):
            f["first"] = first
        if last is not None and (f["last"] is None or last > f["last"]):
            f["last"] = last
        if rows is not None and (f["rows"] is None or rows > f["rows"]):
            f["rows"] = rows
        if purpose not in f["purposes"]:
            f["purposes"].append(purpose)

    def note(self, purpose: str, path, rows: int | None = None) -> None:
        """A file the run reads outside the read calls (no market data: the parameter files, the universe summary):
        listed in the manifest's inputs, no read-log line."""
        p = Path(path)
        if p.exists():
            self._note(purpose, p, None, None, rows, C.sha256_file(p))

    def add(self, purpose: str, files) -> None:
        """Files another module read and logged itself (fyl_yahoo): [path, first, last, rows, sha256]."""
        for path, first, last, rows, sha in files or []:
            key = (path, sha)
            if key not in self.files:
                self.files[key] = {"path": path, "sha256": sha, "first": first, "last": last, "rows": rows,
                                   "purposes": [purpose]}
            elif purpose not in self.files[key]["purposes"]:
                self.files[key]["purposes"].append(purpose)

    def inputs_files(self) -> list[dict]:
        """The manifest's inputs.files: every file read, sorted by path (several versions of a rewritten file in the
        order they were read)."""
        order = {k: i for i, k in enumerate(self.files)}
        return [dict(self.files[k]) for k in sorted(self.files, key=lambda k: (k[0], order[k]))]

    def log(self, purpose: str, cap: int | None, files: list) -> int:
        n = C.append_jsonl(self.ctx.state_log, {"utc": C.iso(self.ctx.now()), "run_id": self.run_id,
                                                "reader": "fyl_state", "code_sha": self.code_sha, "purpose": purpose,
                                                "cap_sessions": cap, "files": files})
        self.lines.append(n)
        return n

    def line_range(self) -> list[int] | None:
        return [min(self.lines), max(self.lines)] if self.lines else None

    # bars of the data set (Yahoo's refresh files)
    def bars(self, purpose: str, symbols, n: int, cap_key: str, before, cols) -> dict[str, pd.DataFrame]:
        cap = int(CAPS[cap_key])
        if n > cap:
            raise CapError(f"{purpose}: {n} sessions requested, cap {cap}")
        out, files = {}, []
        for s in dict.fromkeys(symbols):
            p = self.ctx.bars / f"{s}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p, columns=["date"] + [c for c in cols if c != "date"])
            df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
            df = df[df["date"] < pd.Timestamp(before)].dropna(subset=["close"]).sort_values("date")
            df = df.tail(n).reset_index(drop=True)
            sha = C.sha256_file(p)
            if df.empty:                                  # opened, nothing before the cutoff: logged with n 0
                files.append([self.ctx.rel(p), None, None, 0, sha[:8]])
                self._note(purpose, p, None, None, 0, sha)
                continue
            files.append([self.ctx.rel(p), C.ds(df["date"].iloc[0]), C.ds(df["date"].iloc[-1]), int(len(df)),
                          sha[:8]])
            self._note(purpose, p, *files[-1][1:4], sha)
            out[s] = df
        self.log(purpose, cap, files)
        return out

    def table(self, purpose: str, path, cap: int | None = None, before=None) -> pd.DataFrame:
        """rates.parquet / vix.parquet: the last ``cap`` rows dated before ``before``."""
        p = Path(path)
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        if before is not None:
            df = df[df["date"] < pd.Timestamp(before)]
        df = df.sort_values("date").tail(int(cap)).reset_index(drop=True)
        sha = C.sha256_file(p)
        files = [[self.ctx.rel(p), C.ds(df["date"].iloc[0]) if len(df) else None,
                  C.ds(df["date"].iloc[-1]) if len(df) else None, int(len(df)), sha[:8]]]
        self._note(purpose, p, *files[0][1:4], sha)
        self.log(purpose, cap, files)
        return df

    def docs(self, purpose: str, paths, cap: int | None = None) -> dict[str, dict]:
        """JSON files (Robinhood saves, earnings histories, the am snapshot); first/last = the dates they hold."""
        out, files = {}, []
        for p in paths:
            p = Path(p)
            if not p.exists():
                continue
            doc = json.loads(p.read_text())
            first, last, rows = _span(doc)
            if cap is not None and rows > cap:
                raise CapError(f"{purpose}: {p.name} holds {rows} sessions, cap {cap}")
            sha = C.sha256_file(p)
            files.append([self.ctx.rel(p), first, last, rows, sha[:8]])
            self._note(purpose, p, first, last, rows, sha)
            out[str(p)] = doc
        self.log(purpose, cap, files)
        return out

    def csvs(self, purpose: str, paths) -> dict[str, pd.DataFrame]:
        out, files = {}, []
        for p in paths:
            p = Path(p)
            if not p.exists():
                continue
            df = pd.read_csv(p)
            sha = C.sha256_file(p)
            files.append([self.ctx.rel(p), None, None, int(len(df)), sha[:8]])
            self._note(purpose, p, None, None, int(len(df)), sha)
            out[str(p)] = df
        self.log(purpose, None, files)
        return out


def _span(doc: dict) -> tuple[str | None, str | None, int]:
    """Dates and size of a saved result (or another JSON file of the run) for the read log."""
    tool = doc.get("tool")
    data = (doc.get("data") or {}).get("data") if isinstance(doc.get("data"), dict) else None
    dates, rows = [], 0
    if tool in ("get_equity_historicals", "get_index_historicals") and isinstance(data, dict):
        for r in data.get("results") or []:
            ds_ = [_day(b.get("begins_at")) for b in r.get("bars") or []]
            ds_ = [d for d in ds_ if d]
            dates += ds_
            rows = max(rows, len(ds_))
    elif tool == "get_equity_quotes" and isinstance(data, dict):
        for r in data.get("results") or []:
            q = r.get("quote") or {}
            d = _day(q.get("previous_close_date"))
            dates += [d] if d else []
            rows += 1
    elif tool == "get_index_quotes" and isinstance(data, dict):
        for q in data.get("quotes") or []:
            d = _day(C.ds(C.utc(q["venue_timestamp"]))) if q.get("venue_timestamp") else None
            dates += [d] if d else []
            rows += 1
    elif tool == "get_earnings_calendar" and isinstance(data, dict):
        for r in data.get("results") or []:
            d = _day((r.get("report") or {}).get("date"))
            dates += [d] if d else []
            rows += 1
    elif tool == "get_equity_fundamentals" and isinstance(data, dict):
        for r in data.get("results") or []:
            d = _day(r.get("market_date"))
            dates += [d] if d else []
            rows += 1
    elif "symbols" in doc and "saturday" in doc:                   # Yahoo earnings history
        for rows_ in doc["symbols"].values():
            dates += [r["date"] for r in rows_]
            rows += len(rows_)
    elif "prices" in doc:                                           # Yahoo intraday
        rows = len(doc["prices"])
        dates = [doc.get("T")] if doc.get("T") else []
    elif "underlyings" in doc:                                      # the am snapshot
        rows = len(doc["underlyings"]) + len(doc.get("funds", {}))
        dates = [d for d in (doc.get("asof"), doc.get("T")) if d]
    return (min(dates) if dates else None), (max(dates) if dates else None), rows


# --------------------------------------------------------------------------- Robinhood saves (parsed in memory)

def rh_bars(doc: dict, before: str | None = None) -> dict[str, pd.DataFrame]:
    """symbol -> real day bars (interpolated bars dropped), adjustment as requested. A symbol the validator marks
    "symbol unused" (C.hist_symbol_problem: a bar outside the call's [start_time, end_time), out of order, not at
    00:00:00Z, a non-positive price or a non-regular session) is left out whole, and no bar dated on or after
    ``before`` is used (the am state's cutoff is T-1's close; review R1)."""
    out = {}
    data = (doc.get("data") or {}).get("data") or {}
    inp = doc.get("input") or {}
    start, end = _day(inp.get("start_time")), _day(inp.get("end_time"))
    cut = _day(before) if before is not None else None
    for r in data.get("results") or []:
        bad, _good = C.hist_symbol_problem(r.get("bars") or [], start, end)
        if bad:
            continue
        rows = []
        for b in r.get("bars") or []:
            if b.get("interpolated") or b.get("session", "reg") != "reg":
                continue
            px = [_num(b.get(k)) for k in ("open_price", "high_price", "low_price", "close_price")]
            d = _day(b.get("begins_at"))
            if d is None or any(x is None or x <= 0 for x in px) or (cut is not None and d >= cut):
                continue
            rows.append((pd.Timestamp(d), *px, _num(b.get("volume")) or 0.0))
        if rows:
            df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
            out[str(r.get("symbol"))] = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return out


def rh_index_closes(doc: dict) -> pd.Series:
    data = (doc.get("data") or {}).get("data") or {}
    vals = {}
    for r in data.get("results") or []:
        for b in r.get("bars") or []:
            if b.get("interpolated"):
                continue
            v, d = _num(b.get("close_value")), _day(b.get("begins_at"))
            if v and d:
                vals[pd.Timestamp(d)] = v
    return pd.Series(vals, dtype=float).sort_index()


def rh_quotes(doc: dict) -> dict[str, dict]:
    data = (doc.get("data") or {}).get("data") or {}
    out = {}
    for r in data.get("results") or []:
        q = r.get("quote") or {}
        sym = str(r.get("symbol"))
        out[sym] = {"last": _num(q.get("last_trade_price")), "last_time": q.get("venue_last_trade_time"),
                    "bid": _num(q.get("bid_price")), "ask": _num(q.get("ask_price")),
                    "bid_time": q.get("venue_bid_time"), "ask_time": q.get("venue_ask_time"),
                    "prev_close": _num(q.get("previous_close")), "adj_prev_close": _num(q.get("adjusted_previous_close")),
                    "prev_close_date": _day(q.get("previous_close_date")), "has_traded": q.get("has_traded")}
    return out


def rh_index_quotes(doc: dict) -> dict[str, dict]:
    data = (doc.get("data") or {}).get("data") or {}
    inv = {v: k for k, v in RHC["index_ids"].items()}
    out = {}
    for q in data.get("quotes") or []:
        sym = q.get("symbol") or inv.get(q.get("instrument_id"))
        v = _num(q.get("value"))
        if sym and v:
            out[str(sym)] = {"value": v, "time": C.iso(q["venue_timestamp"]) if q.get("venue_timestamp") else None}
    return out


def rh_earnings(docs) -> dict[str, list[dict]]:
    out: dict[str, list] = {}
    for path, doc in docs:
        data = (doc.get("data") or {}).get("data") or {}
        for r in data.get("results") or []:
            rep = r.get("report") or {}
            d = _day(rep.get("date"))
            if not d:
                continue
            t = rep.get("timing") if rep.get("timing") in ("am", "pm") else ""
            out.setdefault(str(r.get("symbol")), []).append(
                {"date": d, "timing": t, "verified": bool(rep.get("verified")),
                 "src": f"{Path(path).name}@{doc.get('fetched_utc')}"})
    for s in out:
        out[s] = sorted({(r["date"], r["timing"]): r for r in out[s]}.values(), key=lambda r: r["date"])
    return out


def rh_fundamentals(docs) -> dict[str, dict]:
    out = {}
    for path, doc in docs:
        data = (doc.get("data") or {}).get("data") or {}
        for r in data.get("results") or []:
            out[str(r.get("symbol"))] = {"market_cap": _num(r.get("market_cap")), "market_date": _day(r.get(
                "market_date")), "src": f"{Path(path).name}@{doc.get('fetched_utc')}"}
    return out


# --------------------------------------------------------------------------- merging Yahoo history and Robinhood bars

def _empty() -> pd.Series:
    return pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def _yahoo_returns(y: pd.DataFrame) -> pd.Series:
    c = y["close"].to_numpy(float)
    div = y["dividend"].to_numpy(float) if "dividend" in y else np.zeros(len(y))
    r = (c[1:] + div[1:]) / c[:-1] - 1.0                 # total return, never adj_close (13.5)
    return pd.Series(r, index=pd.DatetimeIndex(y["date"].iloc[1:]))


def _rh_returns(b: pd.DataFrame) -> pd.Series:
    """Robinhood total returns: (P_t + D_t) / P_{t-1} - 1 on split-basis bars with a `dist` column (A1, P8)."""
    return B.tr_returns(b)


def _yahoo_missing_dists(y: pd.DataFrame | None, rh: pd.DataFrame | None, ov) -> tuple[list, dict]:
    """(missing, differs) over the overlap sessions where Robinhood's two bases show a distribution D. missing: Yahoo's
    dividend column lacks it (about 0; HIBL 2026-12-10, A1 P8): Yahoo's total return is wrong there. differs: Yahoo
    states one whose amount differs beyond the tolerance (an ADR: Robinhood's step is the dividend net of withholding,
    Yahoo's the gross one; TSM 2026-12-10, review P8-2), as {session: (D_yahoo - D) / Robinhood's previous close}, the
    term that puts Robinhood's total return on Yahoo's amount."""
    if y is None or rh is None or "dist" not in rh or "dividend" not in y or not len(ov):
        return [], {}
    pb = RHC["price_basis"]
    rd = pd.Series(rh["dist"].to_numpy(float), index=pd.DatetimeIndex(rh["date"]))
    rp = pd.Series(rh["close"].to_numpy(float), index=pd.DatetimeIndex(rh["date"])).shift(1)
    yd = pd.Series(pd.to_numeric(y["dividend"], errors="coerce").fillna(0.0).to_numpy(float),
                   index=pd.DatetimeIndex(y["date"]))
    missing, differs = [], {}
    for d in ov:
        D, Dy = float(rd.get(d, 0.0)), float(yd.get(d, 0.0))
        if D <= pb["dist_tol"] or abs(Dy - D) <= max(pb["dist_tol"], pb["yahoo_dist_rel_tol"] * D):
            continue
        if Dy <= pb["dist_tol"]:
            missing.append(d)
        else:
            differs[d] = (Dy - D) / float(rp.get(d))
    return missing, differs


def merge(y: pd.DataFrame | None, rh: pd.DataFrame | None, last_needed: str, rh_expected: bool = True) -> dict:
    """Splice Yahoo's total returns with Robinhood's total returns (split-basis bars plus the distributions their
    "all" call shows; A1, P8) (13.5). Returns {r: Series of simple total returns by date, flags: set, last: last date,
    price: Series of price closes (trend, drawdown), src_last, overlap: n, agree: share}. Levels are never mixed: only
    returns are spliced. Where Robinhood shows a distribution Yahoo's dividend column lacks, Robinhood's return is used
    for that session (flag yahoo_dist_missing). Where both show one with different amounts (an ADR's net and gross
    dividend), Yahoo's return stays (the gross amount, the DEV basis), the sources are compared on Yahoo's amount, and
    the flag is yahoo_dist_differs (review P8-2)."""
    flags: set[str] = set()
    yr = _yahoo_returns(y) if y is not None and len(y) > 1 else _empty()
    rr = _rh_returns(rh) if rh is not None and len(rh) > 1 else _empty()
    ov = yr.index.intersection(rr.index)
    share = None
    if len(ov):
        miss, differs = _yahoo_missing_dists(y, rh, ov)
        if miss:
            yr = yr.copy()
            yr.loc[miss] = rr.loc[miss]
            flags.add("yahoo_dist_missing")
        cmp = rr.loc[ov].copy()
        if differs:
            for d, adj in differs.items():
                cmp.loc[d] = cmp.loc[d] + adj                  # Robinhood's return on Yahoo's amount
            flags.add("yahoo_dist_differs")
        agree = (np.abs(yr.loc[ov] - cmp) <= MERGE["ret_tol"]).to_numpy()
        share = float(agree.mean())
        if share < MERGE["agree_share"] or not agree[-MERGE["agree_last"]:].all():
            flags.add("source_conflict")
            yr = yr.copy()
            yr.loc[ov] = rr.loc[ov]                       # Robinhood for the overlap
    y_last = yr.index.max() if len(yr) else (pd.Timestamp(y["date"].iloc[-1]) if y is not None and len(y) else None)
    after = rr[rr.index > y_last] if y_last is not None else rr
    r = pd.concat([yr, after]).sort_index()
    r = r[~r.index.duplicated(keep="last")]
    last = r.index.max() if len(r) else (y_last if y_last is not None else None)
    need = pd.Timestamp(last_needed)
    rh_has_need = rh is not None and len(rh) and bool((pd.DatetimeIndex(rh["date"]) == need).any())
    if last is None or last < need:
        flags.add("state_stale")
        src_last = None
    elif rh_has_need:
        src_last = "rh"
    else:
        src_last = "yahoo"
        if rh_expected:
            flags.add("src_yahoo_last")
    # price closes: Yahoo's (split-adjusted as of download), extended by Robinhood's close ratios after Yahoo's end
    price = _empty()
    if y is not None and len(y):
        price = pd.Series(y["close"].to_numpy(float), index=pd.DatetimeIndex(y["date"]))
    if rh is not None and len(rh):
        rc = pd.Series(rh["close"].to_numpy(float), index=pd.DatetimeIndex(rh["date"]))
        if len(price):
            ext = rc[rc.index > price.index.max()]
            base_d = price.index.max()
            if len(ext) and base_d in rc.index:
                price = pd.concat([price, price.iloc[-1] * ext / rc.loc[base_d]])
            elif len(ext):
                price = pd.concat([price, price.iloc[-1] * (1 + after.reindex(ext.index).fillna(0)).cumprod()])
        else:
            price = rc
    return {"r": r, "flags": flags, "last": last, "price": price, "src_last": src_last, "overlap": int(len(ov)),
            "agree": share}


def trend_dd(price: pd.Series) -> tuple[float | None, float | None]:
    p = price.dropna()
    t = float(p.iloc[-1] / p.iloc[-200:].mean() - 1.0) if len(p) >= 200 else None
    d = float(p.iloc[-1] / p.iloc[-252:].max() - 1.0) if len(p) >= 1 else None
    return t, d


def rh_split_factor(cur: pd.DataFrame | None, prev: pd.DataFrame | None) -> float | None:
    """A split between two saved Robinhood calls of the same symbol: the common factor of their closes on the common
    dates (13.5, second way); None when no factor outside [0.8, 1.25]."""
    if cur is None or prev is None:
        return None
    m = cur.merge(prev, on="date", suffixes=("_c", "_p"))
    if len(m) < 2:
        return None
    f = float(np.median(m["close_c"] / m["close_p"]))
    lo, hi = RHC["split_ratio_band"]
    return f if not (lo <= f <= hi) else None


# --------------------------------------------------------------------------- universe of the run

def snapshot_path(ctx: C.Ctx, T: str) -> Path | None:
    d = ctx.universe_dir
    if not d.exists():
        return None
    cands = sorted(p for p in d.glob("*.csv") if _day(p.stem) and p.stem <= T)
    return cands[-1] if cands else None


def read_universe(rd: Reader, T: str) -> tuple[pd.DataFrame, dict]:
    """The week's snapshot (latest <monday> on or before T) and the committed tables. Returns (snapshot, info)."""
    ctx = rd.ctx
    snap = snapshot_path(ctx, T)
    if snap is None:
        raise C.FylStop(C.STOP, f"no universe snapshot in {ctx.rel(ctx.universe_dir)}: run the weekly build "
                                f"first{' (weekly --rehearsal)' if ctx.mode == 'rehearsal' else ''}")
    t = rd.csvs("universe", [snap, ctx.universe_csv, ctx.costs_csv, ctx.members_csv])
    df = t[str(snap)]
    info = {"snapshot": ctx.rel(snap), "sha256": C.sha256_file(snap), "monday": snap.stem}
    return df, info


# --------------------------------------------------------------------------- the am state

def _rates(rd: Reader, T: str) -> dict:
    df = rd.table("rates", rd.ctx.raw / "rates.parquet", CAPS["rates"], before=T)
    if df.empty:
        return {"rf": float("nan"), "rf_date": None, "rf_stale": True}
    last = pd.Timestamp(df["date"].iloc[-1])
    try:
        stale = last < pd.Timestamp(C.sessions_before(T, C.cfg()["yahoo"]["rf_stale_sessions"])[0])
    except Exception:
        stale = False
    return {"rf": float(df["rf"].iloc[-1]), "rf_date": C.ds(last), "rf_stale": bool(stale)}


def vix_band(v) -> str:
    if v is None or not math.isfinite(v):
        return ""
    return "calm" if v < VIXC["calm_below"] else ("volatile" if v > VIXC["volatile_above"] else "middle")


def _market_am(rd: Reader, T: str, ix_doc: dict | None, now) -> tuple[dict, list[dict]]:
    v = rd.table("vix", rd.ctx.raw / "vix.parquet", CAPS["vix"], before=T)
    closes = pd.Series(v["vix"].to_numpy(float), index=pd.DatetimeIndex(v["date"]))
    src = pd.Series("yahoo", index=closes.index, dtype=object)
    if ix_doc is not None:
        rhc = rh_index_closes(ix_doc)
        rhc = rhc[(rhc.index < pd.Timestamp(T)) & (rhc.index > (closes.index.min() if len(closes) else
                                                                 pd.Timestamp("1900-01-01")))]
        add = rhc[~rhc.index.isin(closes.index)]
        if len(add):
            closes = pd.concat([closes, add]).sort_index()
            src = pd.concat([src, pd.Series("rh_index_bar", index=add.index, dtype=object)]).sort_index()
            closes, src = closes.tail(CAPS["vix"]), src.tail(CAPS["vix"])
    base = VIXC["base"]
    rows = []
    vals = closes.to_numpy(float)
    for i in range(base, len(vals)):
        s = closes.index[i]
        m = float(np.mean(vals[i - base:i]))
        ratio = vals[i] / m
        if C.final(s, now):
            rows.append({"session": C.ds(s), "vix_close": round(float(vals[i]), 4), "vix_ratio50": round(ratio, 4),
                         "selloff_day": int(ratio >= VIXC["ratio"]), "vix_src": src.iloc[i]})
    last_sell = [r["session"] for r in rows if r["selloff_day"]]
    prev = C.session_before(T)
    have_prev = len(closes) and C.ds(closes.index[-1]) == prev
    vv = float(vals[-1]) if len(vals) else float("nan")
    m50 = float(np.mean(vals[-base - 1:-1])) if len(vals) > base else float("nan")
    base50_next = float(np.mean(vals[-base:])) if len(vals) >= base else float("nan")
    ratio = vv / m50 if math.isfinite(m50) else float("nan")

    def _last(col):
        s = v[["date", col]].dropna()
        return (float(s[col].iloc[-1]), C.ds(s["date"].iloc[-1])) if len(s) else (float("nan"), None)

    v3, v3d = _last("vix3m")
    vn, vnd = _last("vxn")
    mk = {"vix": vv, "vix_time": C.iso(C.close_utc(closes.index[-1])) if len(closes) else None,
          "vix_src": "close", "vix_band": vix_band(vv), "vix_ratio50": ratio,
          "selloff_state": "day" if (math.isfinite(ratio) and ratio >= VIXC["ratio"] and have_prev) else "none",
          "vix3m": v3, "vix_vix3m": vv / v3 if v3 and math.isfinite(v3) else float("nan"), "vix3m_asof": v3d,
          "vxn": vn, "vxn_asof": vnd, "vix_asof": C.ds(closes.index[-1]) if len(closes) else None,
          "vix_base50_next": base50_next, "last_selloff_day": last_sell[-1] if last_sell else None}
    return mk, rows


def _earnings_for(model, T: str, singles: list[str], rh_e: dict, hist: dict) -> dict:
    sess = C.sessions_between(pd.Timestamp(T) - pd.Timedelta(days=12), pd.Timestamp(T) + pd.Timedelta(days=75))
    out = {}
    for s in singles:
        fut = [r for r in rh_e.get(s, []) if r["date"] >= T]
        past = [(r["date"], r.get("timing", "")) for r in hist.get(s, []) if r["date"] < T]
        reports = [(r["date"], r["timing"]) for r in fut] + past[-2:]
        try:
            react_k, today = model.next_reaction(T, reports, sess)
        except Exception:
            react_k, today = float("nan"), False
        # 8.2: the next report comes from the three calendar windows only; none there is `none_found` (the model
        # flags earn_unknown, no cut). Yahoo's weekly history serves the filter's past reaction days, never the next
        # report: a date from it would show as an unverified report that cuts nothing (review R8).
        nxt = fut[0] if fut else None
        status = "none_found" if nxt is None else ("confirmed" if nxt.get("verified") else "unverified")
        flags = []
        if status == "unverified":
            flags.append("earn_unverified")
        if nxt is not None and not nxt.get("timing"):
            flags.append("earn_timing_unknown")
        react_date = None
        if react_k is not None and math.isfinite(react_k):
            react_date = C.sessions_from(T, int(react_k) + 1)[int(react_k)]
        out[s] = {"next": nxt["date"] if nxt else None, "timing": (nxt.get("timing") or "unknown") if nxt else None,
                  "verified": bool(nxt.get("verified")) if nxt else None, "react_k": react_k,
                  "react_today": bool(today), "react_date": react_date, "earn_status": status, "flags": flags,
                  "src": nxt.get("src") if nxt else None}
    return out


def state_accrual(dates, next_session) -> np.ndarray:
    """d_t for the state's returns (LIVE_LETF 6.1; the fit's letf_data.accrual_master, timing "fwd"): calendar days
    from each date to the next one, the last date to `next_session`, over 360, so a Friday carries the weekend.
    (Review (statistics) S2: the state used the days since the previous session, the backward count.)"""
    dd = pd.DatetimeIndex(dates).normalize()
    if len(dd) == 0:
        return np.zeros(0)
    last = float((pd.Timestamp(next_session).normalize() - dd[-1]).days)
    gaps = np.r_[np.diff(dd.values).astype("timedelta64[D]").astype(float), last]
    return gaps / 360.0


def _reaction_mask(model, dates: pd.DatetimeIndex, reports: list[dict], T: str) -> np.ndarray:
    sess = [C.ds(d) for d in dates] + [T]
    mask = np.zeros(len(dates), bool)
    pos = {s: i for i, s in enumerate(sess[:-1])}
    for r in reports:
        if not (sess[0] <= r["date"] < T):
            continue
        for c in model.reaction_sessions(r["date"], r.get("timing", ""), sess):
            if c in pos:
                mask[pos[c]] = True
    return mask


def _newest_earnings_history(ctx: C.Ctx, T: str) -> Path | None:
    d = ctx.live / "yahoo" / "earnings"
    if not d.exists():
        return None
    c = sorted(p for p in d.glob("*.json") if p.stem < T)
    return c[-1] if c else None


def am_state(ctx: C.Ctx, rd: Reader, T: str, uni: pd.DataFrame, saves: dict[str, Path], params, model, *,
             no_rh: bool = False, n_paths: int | None = None, yahoo_rep: dict | None = None) -> dict:
    """The am state for entry session T (state through T-1's close): the snapshot the run writes to
    runs/<run_id>/state_snapshot.json and the pm reads back."""
    now = ctx.now()
    prev = C.session_before(T)
    n_paths = int(n_paths or C.cfg()["run"]["n_paths"])
    warnings: list[dict] = []
    funds = uni[uni["pass"].astype(int) == 1].copy()
    proxies = list(dict.fromkeys(funds["u_proxy"].astype(str)))
    tickers = list(funds["ticker"].astype(str))
    singles = sorted(set(funds.loc[funds["model_group"] == "single", "underlying_key"].astype(str)))
    # Robinhood saves of the run: the same bars on the "all" (H) and "split" (S) bases; the state uses the split
    # bars with the distributions their difference shows, never the "all" bars alone (A1, P8)
    hk = hist_keys(saves)
    hdocs = rd.docs("rh_hist", [saves[k] for k in hk], cap=CAPS["rh_hist"]) if hk else {}
    all_b, split_b, _other = hist_bases(hdocs.values(), before=T)
    rh, rh_why = B.combine(split_b, all_b)
    if rh_why and not no_rh:
        warnings.append({"code": "rh_basis_missing",
                         "detail": "; ".join(f"{k}: {v}" for k, v in sorted(rh_why.items()))[:300]})
    if not rh and not no_rh:
        no_rh = True                                       # nothing on a total-return basis: Yahoo-only, flagged
        warnings.append({"code": "no_rh", "detail": "no Robinhood bars on both bases (split and all): Yahoo-only "
                                                    "state"})
    rh_ok = bool(rh) and not no_rh
    ix = rd.docs("rh_index_hist", [saves["IX"]], cap=CAPS["rh_hist"]) if "IX" in saves else {}
    ix_doc = next(iter(ix.values()), None)
    ek = sorted(k for k in saves if k.startswith("E"))
    edocs = rd.docs("earnings", [saves[k] for k in ek]) if ek else {}
    rh_e = rh_earnings(list(edocs.items()))
    eh_path = _newest_earnings_history(ctx, T)
    ehist = {}
    if eh_path is not None:
        ehist = next(iter(rd.docs("earn_hist", [eh_path]).values()), {}).get("symbols", {})
    # the data set
    u = rd.bars("u_hist", proxies, CAPS["u_hist"], "u_hist", T, ["close", "dividend", "split"])
    f = rd.bars("f_state", tickers, CAPS["f_state"], "f_state", T, ["close", "volume", "dividend", "split"])
    rates = _rates(rd, T)
    market, sell_rows = _market_am(rd, T, ix_doc, now)
    earn = _earnings_for(model, T, singles, rh_e, ehist)
    if not edocs and singles:
        warnings.append({"code": "earnings_calendar_missing", "detail": "no earnings calendar saved; Yahoo history"})
    # underlyings
    U: dict[str, dict] = {}
    pmerge: dict[str, dict] = {}
    for key, g in funds.groupby("underlying_key", sort=False):
        key = str(key)
        proxy = str(g["u_proxy"].iloc[0])
        mg = str(g["model_group"].iloc[0])
        y = u.get(proxy)
        mres = merge(y, rh.get(proxy), prev, rh_expected=rh_ok)
        pmerge[proxy] = mres
        uflags = set(mres["flags"]) - {"yahoo_dist_missing", "yahoo_dist_differs"}
        if "yahoo_dist_missing" in mres["flags"]:
            warnings.append({"code": "yahoo_dist_missing", "detail": f"{proxy}: Robinhood's distribution used"})
        if "yahoo_dist_differs" in mres["flags"]:
            warnings.append({"code": "yahoo_dist_differs", "detail": f"{proxy}: Yahoo's and Robinhood's distribution "
                                                                     f"amounts differ; Yahoo's (gross) used"})
        if no_rh:
            uflags.add("no_rh")
        if y is not None and len(y) and C.ds(y["date"].iloc[-1]) < prev:
            uflags.add("yahoo_stale")
        r = mres["r"]
        R = np.log1p(r.to_numpy(float))[-CAPS["u_hist"]:]
        dates = r.index[-CAPS["u_hist"]:]
        ok = np.isfinite(R)
        rf = rates["rf"]
        d = state_accrual(dates, C.sessions_after(dates[-1], 1)[0]) if len(dates) else np.zeros(0)
        rfd = np.full(len(R), (rf if math.isfinite(rf) else 0.0)) * d
        e = earn.get(key) if mg == "single" else None
        mask = _reaction_mask(model, dates, ehist.get(key, []), T) if mg == "single" else np.zeros(len(R), bool)
        st = {"h": float("nan"), "q": float("nan"), "ss62": float("nan"), "sigma_c_d": float("nan"),
              "n_used": int(len(R)), "params_src": params.underlying_info(key, mg)["params_src"],
              "start_rule": None, "flags": ""}
        err = None
        if len(R) >= MERGE["min_sessions"] and ok.all():
            try:
                st = model.filter_state(params, key, mg, R, rfd, mask)
            except Exception as exc:                         # noqa: BLE001 - this underlying gets no forecast
                err = f"{type(exc).__name__}: {exc}"
        elif not ok.all():
            err = "non-finite returns in the state window"
        else:
            err = "too_new"
        for x in str(st.get("flags") or "").split(";"):
            if x:
                uflags.add(x)
        price = mres["price"]
        tr200, dd252 = trend_dd(price) if len(price) else (None, None)
        U[key] = {"U": {"underlying_key": key, "model_group": mg,
                        "asof": C.ds(mres["last"]) if mres["last"] is not None else None, "n_hist": int(len(R)),
                        "h": st["h"], "q": st["q"], "ss62": st["ss62"], "sigma_c_d": st["sigma_c_d"],
                        "partial": float("nan"), "react_today": bool(e["react_today"]) if e else False,
                        "react_k": float(e["react_k"]) if e else float("nan"),
                        "earn_status": e["earn_status"] if e else "not_single", "rf": rf, "n_paths": n_paths,
                        "flags": ";".join(sorted(uflags))},
                  "proxy": proxy, "u_close": float(price.iloc[-1]) if len(price) else None,
                  "u_close_date": C.ds(price.index[-1]) if len(price) else None, "u_trend200": tr200,
                  "u_dd252": dd252, "params_src": st.get("params_src"), "start_rule": st.get("start_rule"),
                  "n_used": st.get("n_used"), "earn": e, "error": err, "overlap": mres["overlap"],
                  "agree": mres["agree"], "src_last": mres["src_last"]}
        if err:
            warnings.append({"code": "no_state", "detail": f"{key}: {err}"})
    # funds
    F: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    prev_saves = _previous_hist_saves(ctx, T)
    prev_all: dict[str, pd.DataFrame] = {}
    prev_split: dict[str, pd.DataFrame] = {}
    if prev_saves:
        prev_all, prev_split, _ = hist_bases(rd.docs("rh_hist", prev_saves, cap=CAPS["rh_hist"]).values(), before=T)
    sess63 = C.sessions_before(T, CAPS["f_state"])
    for row in funds.itertuples(index=False):
        tk, L = str(row.ticker), int(row.leverage)
        y = f.get(tk)
        b = rh.get(tk)
        mres = merge(y, b, prev, rh_expected=rh_ok)
        fl = set(x for x in mres["flags"] if x in ("state_stale", "src_yahoo_last", "source_conflict"))
        if "yahoo_dist_missing" in mres["flags"]:
            warnings.append({"code": "yahoo_dist_missing", "detail": f"{tk}: Robinhood's distribution used"})
        if "yahoo_dist_differs" in mres["flags"]:
            warnings.append({"code": "yahoo_dist_differs", "detail": f"{tk}: Yahoo's and Robinhood's distribution "
                                                                  f"amounts differ; Yahoo's (gross) used"})
        if no_rh:
            fl.add("no_rh")
        dates_any = set()
        if y is not None:
            dates_any |= {C.ds(x) for x in y["date"]}
        if b is not None:
            dates_any |= {C.ds(x) for x in b["date"]}
        last3 = sess63[-MERGE["halted_sessions"]:]
        if not any(s in dates_any for s in last3):
            skipped[tk] = "halted"
            continue
        splits = []
        dists = []
        if y is not None:
            for x in y.itertuples(index=False):
                if float(x.split) != 1.0:
                    splits.append([C.ds(x.date), float(x.split)])
                if float(x.dividend) > 0:
                    dists.append([C.ds(x.date), float(x.dividend)])
        if b is not None and "dist" in b:                  # distributions Robinhood shows and Yahoo lacks (A1, P8)
            have = {d_ for d_, _ in dists}
            for d_, D_ in zip(b["date"], b["dist"]):
                if D_ > RHC["price_basis"]["dist_tol"] and C.ds(d_) not in have:
                    dists.append([C.ds(d_), round(float(D_), 6)])
            dists.sort()
        # a split between two saved calls: like with like (split bars, else all bars; 13.5 second way)
        if b is not None and tk in prev_split:
            fct = rh_split_factor(b, prev_split.get(tk))
        else:
            fct = rh_split_factor(all_b.get(tk), prev_all.get(tk))
        if fct is not None:
            splits.append(["rh_factor", fct])
        # last close: Yahoo's T-1 row, else Robinhood's T-1 bar (split bars: the raw close)
        lc, lcd, src = None, None, None
        if y is not None and len(y):
            lc, lcd, src = float(y["close"].iloc[-1]), C.ds(y["date"].iloc[-1]), "yahoo"
        if b is not None and len(b) and (lcd is None or C.ds(b["date"].iloc[-1]) > lcd):
            lc, lcd, src = float(b["close"].iloc[-1]), C.ds(b["date"].iloc[-1]), "rh"
        # identity check over the fund's window (one-session moves only, in memory)
        ur = pmerge.get(str(row.u_proxy), {}).get("r", _empty())
        fr = mres["r"].iloc[-CAPS["f_state"]:]
        common = fr.index.intersection(ur.index)
        jump = False
        if len(common):
            dev = np.abs(fr.loc[common].to_numpy() - L * ur.loc[common].to_numpy())
            split_days = {s[0] for s in splits}
            bad = [C.ds(d_) for d_, x in zip(common, dev) if x > MERGE["identity_tol"] and C.ds(d_) not in split_days]
            jump = bool(bad) and not any(s[0] == "rh_factor" for s in splits)
        F[tk] = {"last_close": lc, "last_close_date": lcd, "src": src, "splits": splits, "dists": dists,
                 "flags": sorted(fl), "suspect_jump": jump, "leverage": L, "key": str(row.underlying_key),
                 "u_proxy": str(row.u_proxy)}
        if jump:
            warnings.append({"code": "suspect_jump", "detail": tk})
    snap = {"run_id": rd.run_id, "T": T, "asof": prev, "created_utc": C.iso(now), "spec": C.cfg()["spec"],
            "rf": rates["rf"], "rf_date": rates["rf_date"], "rf_stale": rates["rf_stale"], "market": market,
            "selloff_rows": sell_rows, "underlyings": U, "funds": F, "skipped": skipped, "warnings": warnings,
            "no_rh": bool(no_rh), "earnings": earn}
    if rates["rf_stale"]:
        warnings.append({"code": "rf_stale", "detail": f"rf from {rates['rf_date']}"})
    return C.clean(snap)


def _previous_hist_saves(ctx: C.Ctx, T: str) -> list[Path]:
    """The previous session's am historicals saves, both bases (for the Robinhood common-factor split check)."""
    try:
        p = C.session_before(T)
    except Exception:
        return []
    d = ctx.rh_dir / p / f"{p}_am"
    if not d.exists():
        return []
    return sorted(x for x in d.glob("[HS]*_get_equity_historicals*.json")
                  if "_r" not in x.stem.split("historicals")[-1] and _is_hist_key(x.name.split("_")[0]))


def _is_hist_key(k: str) -> bool:
    """H1.. ("all" bars) and S1.. ("split" bars; A1, P8)."""
    return len(k) > 1 and k[0] in "HS" and k[1:].isdigit()


def hist_keys(saves: dict) -> list[str]:
    return sorted(k for k in saves if _is_hist_key(k))


def hist_bases(docs, before: str | None = None) -> tuple[dict, dict, list]:
    """(all bars, split bars, other) by symbol from historicals saves, sorted by the adjustment_type each save
    records (never by its name)."""
    all_b: dict[str, pd.DataFrame] = {}
    split_b: dict[str, pd.DataFrame] = {}
    other = []
    want = RHC["price_basis"]["split_adjustment"]
    for doc in docs:
        adj = (doc.get("input") or {}).get("adjustment_type")
        if adj == "all":
            all_b.update(rh_bars(doc, before=before))
        elif adj == want:
            split_b.update(rh_bars(doc, before=before))
        else:
            other.append(adj)
    return all_b, split_b, other


def read_am_snapshot(rd: Reader, T: str) -> dict | None:
    p = rd.ctx.run_dir(f"{T}_am") / "state_snapshot.json"
    if not p.exists():
        return None
    return next(iter(rd.docs("am_state", [p]).values()))


# --------------------------------------------------------------------------- the pm's provisional prices (13.4)

def px_ref(q: dict | None, now, prev_close: float | None) -> dict:
    """{px, src, time, spread_bps, flags}: rh_last within 5 minutes of ``now``, else the mid when the spread is at most
    2% (stale_quote), else the previous close (no_live_quote). pm_state passes the quote's read time (the save's
    fetched_utc), not the time the state is built (13.4; review R4)."""
    flags = []
    spread = None
    if q:
        bid, ask = q.get("bid"), q.get("ask")
        if bid and ask and bid > 0 and ask >= bid:
            mid = (bid + ask) / 2
            spread = (ask - bid) / mid * 1e4
        last, t = q.get("last"), q.get("last_time")
        if last and t:
            age = abs((C.utc(now) - C.utc(t)).total_seconds())
            if age <= RHC["quote_fresh_minutes"] * 60:
                return {"px": last, "src": "rh_last", "time": C.iso(t), "spread_bps": spread, "flags": flags}
        if bid and ask and bid > 0 and ask >= bid and (ask - bid) / ((ask + bid) / 2) <= RHC["mid_spread_max"]:
            tt = q.get("bid_time") or q.get("ask_time")
            return {"px": (bid + ask) / 2, "src": "rh_mid", "time": C.iso(tt) if tt else None, "spread_bps": spread,
                    "flags": ["stale_quote"]}
    return {"px": prev_close, "src": "prev_close", "time": None, "spread_bps": spread, "flags": ["no_live_quote"]}


def pm_state(ctx: C.Ctx, rd: Reader, T: str, snap: dict, saves: dict[str, Path], yahoo_prices: dict | None) -> dict:
    """The pm's state: the am snapshot plus quotes (Robinhood; else Yahoo intraday; else previous closes)."""
    now = ctx.now()
    prev_s = C.session_before(T)
    qk = sorted(k for k in saves if k.startswith("Q"))
    quotes: dict[str, dict] = {}
    read_at: dict[str, object] = {}                 # 13.4: a quote's age is measured at its read (the save's fetch)
    if qk:
        for doc in rd.docs("rh_quotes", [saves[k] for k in qk]).values():
            got = rh_quotes(doc)
            quotes.update(got)
            for sym in got:
                read_at[sym] = doc.get("fetched_utc") or now
    src_kind = "rh" if quotes else None
    yq = {}
    if not quotes and yahoo_prices:
        p = yahoo_prices.get("path")
        if p:
            yq = next(iter(rd.docs("yahoo_intraday", [p]).values()), {}).get("prices", {})
        if yq:
            src_kind = "yahoo"
    iq = {}
    if "IQ" in saves:
        iq = rh_index_quotes(next(iter(rd.docs("rh_index_quotes", [saves["IQ"]]).values())))
    warnings = []
    funds_out: dict[str, dict] = {}
    skipped: dict[str, str] = dict(snap.get("skipped", {}))
    lo, hi = RHC["split_ratio_band"]
    u_ret: dict[str, dict] = {}
    proxies = {k: v["proxy"] for k, v in snap["underlyings"].items()}
    for key, proxy in proxies.items():
        uu = snap["underlyings"][key]
        prev_c = uu.get("u_close")
        q = quotes.get(proxy)
        u_fl = []
        if src_kind == "rh" and q:
            adj = q.get("adj_prev_close") or q.get("prev_close") or prev_c
            if q.get("prev_close_date") and q["prev_close_date"] != prev_s and prev_c:
                adj = prev_c                        # the quote's previous close is not T-1's (review R7)
                u_fl.append("prev_close_date")
            pr = px_ref(q, read_at.get(proxy, now), adj)
        elif src_kind == "yahoo" and proxy in yq:
            pr = {"px": yq[proxy]["price"], "src": "yahoo_quote", "time": yq[proxy]["time"], "spread_bps": None,
                  "flags": []}
            adj = prev_c
        else:
            pr = {"px": prev_c, "src": "prev_close", "time": None, "spread_bps": None, "flags": ["no_live_quote"]}
            adj = prev_c
        ret = (pr["px"] / adj - 1.0) if (pr["px"] and adj) else 0.0
        u_ret[key] = {"px": pr["px"], "src": pr["src"], "time": pr["time"], "u_ret_today": ret,
                      "partial": math.log1p(ret), "flags": list(pr["flags"]) + u_fl}
    cost_side = C.cfg()["run"]["cost_side_bps"]
    for tk, fs in snap["funds"].items():
        L = int(fs["leverage"])
        key = fs["key"]
        fl = list(fs["flags"])
        note = ""
        q = quotes.get(tk) if src_kind == "rh" else None
        prev_close = fs["last_close"]
        if src_kind == "rh" and q is None:
            skipped[tk] = "no_quote"
            continue
        if src_kind == "yahoo" and tk not in yq:
            skipped[tk] = "no_quote"
            continue
        split_today = None
        if q:
            pc, apc = q.get("prev_close"), q.get("adj_prev_close")
            stale_pc = bool(q.get("prev_close_date")) and q["prev_close_date"] != prev_s
            if pc and apc:
                ratio = apc / pc
                if not (lo <= ratio <= hi):
                    split_today = ratio
                    note = f"split effective today (adjusted/previous close {ratio:.6g})"
                elif not stale_pc and prev_close and abs(pc / prev_close - 1.0) > RHC["close_revised_tol"]:
                    fl.append("close_revised")
            base_prev = apc or prev_close
            if stale_pc and prev_close and split_today is None:
                base_prev = prev_close              # the quote's previous close is not T-1's (review R7)
                fl.append("prev_close_date")
            pr = px_ref(q, read_at.get(tk, now), base_prev)
        elif src_kind == "yahoo":
            pr = {"px": yq[tk]["price"], "src": "yahoo_quote", "time": yq[tk]["time"], "spread_bps": None, "flags": []}
            base_prev = prev_close
        else:
            pr = px_ref(None, now, prev_close)
            base_prev = prev_close
        fl += pr["flags"]
        ur = u_ret.get(key, {})
        fl += [x for x in ur.get("flags", []) if x not in fl]
        if "no_live_quote" in fl:                   # one quote state a row, the worse of the fund's and its proxy's:
            fl = [x for x in fl if x != "stale_quote"]       # a row on prev_close is no_live_quote only (13.4; A1 P10)
        sp = pr["spread_bps"]
        if sp is not None and (sp / 2 > cost_side or sp > 50):
            fl.append("wide_spread")
        live = pr["src"] in ("rh_last", "rh_mid", "yahoo_quote") and ur.get("src") in ("rh_last", "rh_mid",
                                                                                          "yahoo_quote")
        if live and pr["px"] and base_prev and split_today is None:
            gap = abs(pr["px"] / base_prev - 1.0 - L * ur.get("u_ret_today", 0.0))
            if gap > max(0.01, 3 * (sp or 0.0) / 1e4):
                fl.append("quote_mismatch")
        funds_out[tk] = {"px_ref": pr["px"], "px_ref_src": pr["src"], "px_ref_time": pr["time"],
                         "spread_bps": sp, "prev_close": base_prev, "split_today": split_today,
                         "flags": list(dict.fromkeys(fl)), "note": note, "key": key}
    # VIX: the intraday index quote, ratio to the mean of the 50 closes before T
    mk = dict(snap["market"])
    base50 = mk.get("vix_base50_next")
    if "VIX" in iq:
        v = iq["VIX"]["value"]
        mk.update({"vix": v, "vix_time": iq["VIX"]["time"], "vix_src": "rh_index_quote", "vix_band": vix_band(v)})
        r = v / base50 if base50 else float("nan")
        mk["vix_ratio50"] = r
        mk["selloff_state"] = "provisional" if (math.isfinite(r) and r >= VIXC["ratio"]) else "none"
    else:
        warnings.append({"code": "no_index_quote", "detail": "VIX from the previous close"})
        mk["selloff_state"] = "none"
    mk["episode_level"] = VIXC["ratio"] * base50 if base50 else None
    if src_kind is None:
        warnings.append({"code": "no_live_quotes", "detail": "previous closes used"})
    return C.clean({"funds": funds_out, "u": u_ret, "market": mk, "skipped": skipped, "warnings": warnings,
                    "quote_src": src_kind or "none", "index_quotes": iq})


# --------------------------------------------------------------------------- the weekly universe read

def universe_inputs(rd: Reader, friday: str, candidates: pd.DataFrame, proxies: list[str], fu_paths) -> dict:
    """Per candidate fund: sessions (up to 63), last close and date, ADV60 (median close x volume of the last 60
    sessions through Friday), halted; per proxy: has bars; Robinhood market caps. Purpose `universe`, cap 63."""
    before = C.ds(pd.Timestamp(friday) + pd.Timedelta(days=1))
    f = rd.bars("universe", list(candidates["ticker"].astype(str)), CAPS["universe"], "universe", before,
                ["close", "volume"])
    p = rd.bars("universe", proxies, CAPS["universe"], "universe", before, ["close"])
    fu = rh_fundamentals(list(rd.docs("universe", fu_paths).items())) if fu_paths else {}
    sess = C.sessions_before(before, CAPS["universe"])
    last3 = sess[-MERGE["halted_sessions"]:]
    out = {}
    n_adv = UNI["adv_sessions"]
    for tk in candidates["ticker"].astype(str):
        df = f.get(tk)
        if df is None or df.empty:
            out[tk] = {"sessions_own": 0, "last_close": None, "last_close_date": None, "adv60_usd": None,
                       "halted": True}
            continue
        dv = (df["close"] * df["volume"]).tail(n_adv)
        have = {C.ds(x) for x in df["date"]}
        out[tk] = {"sessions_own": int(len(df)), "last_close": float(df["close"].iloc[-1]),
                   "last_close_date": C.ds(df["date"].iloc[-1]),
                   "adv60_usd": float(np.median(dv)) if len(dv) else None,
                   "halted": not any(s in have for s in last3)}
    has = {s: bool(s in p and len(p[s]) and C.ds(p[s]["date"].iloc[-1]) >= sess[-MERGE["halted_sessions"]])
           for s in proxies}
    return {"funds": out, "proxy_has_bars": has, "fundamentals": fu}
