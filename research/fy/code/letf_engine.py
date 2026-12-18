"""Backtest engine of the fy leveraged-fund program: F (be in a position or not) + y (sell at +x after buying) on
daily-reset leveraged funds, one fund at a time or spread over a basket ("spray"), with controls, metrics, multiple
testing and a trial registry.

Research only: nothing here places, routes, reviews or approves an order. No option data and no option pricing.
Until research/fy/docs/PREREG_LETF.md is frozen the engine is run on SYNTHETIC data only; on real data it refuses
dates past DEV_END while the holdout lock is closed (guard.window_allowed), and the data loaders log holdout reads.

Sections
   1. Fund path: the daily-reset identity with financing, expense ratio and the zero floor; OHLC mapping; bar repair.
   2. Market: session calendar, ACT/360 accrual, T-bill cash index, funds (synthetic or actual bars), underlyings,
      other series (VIX levels ...), and the adapter to research/fy/code/letf_data.py.
   3. Causal features (SMA, EWMA variance, realized volatility, drawdown, rising edges, hysteresis, schedules).
   4. Policies: functions of information up to the close of day t that return a target weight per fund (a sleeve);
      exit specs; staging over time; baskets.
   5. Position life cycle on one fund: entry at a close, take-profit (resting limit), stop on the close, time exit,
      signal exit, re-entry rules, zero floor; the conservative order when both levels trigger on one day.
   6. Portfolio (event-driven): per-fund cap, total weight and exposure caps, cash at the T-bill rate, rebalancing
      schedules with a no-trade band, costs per side; the daily equity curve in log terms.
   7. Controls: the same fund held throughout, buy-and-hold 1x, a constant mix with the same average weight, random
      entries with matched time in market and holding times, time exits matched to a take-profit's holding time.
   8. Metrics: annualized log growth, excess over a control (Newey-West t, stationary-bootstrap CI), Sharpe with the
      Lo (2002) SE, maximum drawdown, ulcer index, worst calendar year, time in market, turnover, cost sensitivity,
      the episode table, regime splits.
   9. Multiple testing: Holm, Benjamini-Hochberg, DSR, PBO by CSCV, White's Reality Check / Hansen's SPA, StepM
      (imported from growth.py / research/levered/code/engine.py, src/fearsignal/trading/multitest.py and
      src/fearsignal/spa.py; nothing copied).
  10. Trial registry (research/fy/results/trials.jsonl) and evaluate_trial.
  11. The future-perturbation check (signals never see the future).
  12. Synthetic markets (tests and power checks).

Conventions (details and the tests that guard them: research/fy/docs/ENGINE_LETF.md)
  - Sessions are the calendar of the Market. A target decided at close t is traded at close t + exec_lag
    (exec_lag 0: the signal day's close; 1: the next session's close) and earns the returns from then on.
  - Prices are total-return adjusted (actual bars: O/H/L/C x adj_close / close). A take-profit at +x rests on the
    fund: it fills at the open when the open is at or above the limit, else at the limit when the high reaches it.
    The stop is checked on the close and fills at that close or at the next open (a parameter). If the take-profit
    is touched and the close is at or below the stop on the same day, the stop path is taken (conservative) and the
    trade is flagged 'ambiguous' with the take-profit price as its best case.
  - Cash earns the T-bill rate: over (t-1, t] it grows by rf(t-1) x d(t), d(t) = calendar days since the previous
    session / 360 (Market accrual_timing 'bwd', the default); 'fwd' books rf(t) x the days to the next session at t
    (the data set's convention; synthetic funds built by the engine follow the same timing). Proceeds of an
    intraday or opening fill earn from the close of the fill session.
  - Costs are per side, a fraction of the traded value, from the per-fund table (FundSpec.cost_bps), times
    Book.cost_mult (2.0 for the cost sensitivity).
  - A fund whose close, or whose intraday low, reaches zero is worth zero from then on; a position in it is lost.
  - No margin and no short sale: weights are >= 0 and sum to at most 1; inverse funds are long positions.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FY = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(FY))
RESULTS = os.path.join(FY, "results")
REGISTRY_PATH = os.path.join(RESULTS, "trials.jsonl")
for _p in (HERE, os.path.join(REPO, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import guard                                                    # noqa: E402
import growth as G                                              # noqa: E402  (loads the levered engine)

_old_bc = sys.dont_write_bytecode
sys.dont_write_bytecode = True                                  # never write caches into src/
try:
    from fearsignal import spa as SPA                           # noqa: E402
    from fearsignal.trading import multitest as MT              # noqa: E402
finally:
    sys.dont_write_bytecode = _old_bc

ENGINE_VERSION = "letf-engine-1.1"      # 1.1: the review fixes of 2026-12-18 (ENGINE_LETF.md, Review)
TRADING_DAYS = 252
DAY_BASIS = G.DAY_BASIS
PER_STAKE = 10_000.0
SEED = 20261218
DEFAULT_COST_BPS = 10.0                 # per side; the levered study's fund cost (research/levered/code/engine.py)
DEFAULT_NW_LAGS = 21                    # one month of sessions
DEFAULT_BLOCK = 21.0                    # mean block length of the stationary bootstrap
_TOL = 1e-9                             # relative tolerance for touching a level
_ZERO = 1e-12                           # a daily growth factor at or below this is a wipe-out
_EPS = 1e-12
_DUST = 1e-12                           # cash within this share of the book after a trade is rounding: 0
SCHEDULES = ("daily", "weekly", "monthly", "quarterly", "none")

holm = G.holm
benjamini_hochberg = G.benjamini_hochberg
newey_west_t = G.newey_west_t
sharpe_lo = G.sharpe_lo
sharpe_se_hac = G.sharpe_se_hac
max_drawdown_log = G.max_drawdown_log
t_stat = G.t_stat
episode_ids = G.episode_ids


def _shift(x, k: int, fill):
    """x delayed by k sessions (k > 0: out[t] = x[t - k]); the first k entries are `fill`."""
    x = np.asarray(x)
    out = np.empty_like(x)
    n = len(x)
    if k <= 0:
        return x.copy()
    out[:min(k, n)] = fill
    if k < n:
        out[k:] = x[:n - k]
    return out


# =====================================================================================================================
# 1. Fund path
# =====================================================================================================================

def fund_path(open_u, high_u, low_u, close_u, rf, d, L: float, expense: float = 0.0, *, base: float = 100.0,
              rate_lag: int = 1, intraday_carry: bool = True, intraday_ruin: bool = True) -> dict:
    """Daily-reset fund bars from the underlying's daily OHLC.

    close:  F(t) = F(t-1) (1 + r_fund(t)), r_fund(t) = L r_u(t) - (L - 1) rf(t - rate_lag) d(t) - c d(t)
            (the same formula for L < 0: an inverse fund earns (1 + |L|) rf on its cash), with the zero floor: once
            1 + r_fund(t) <= 0 the fund is 0 from t on.
    open/high/low: F(t-1) (1 + L (X_u(t) / C_u(t-1) - 1) - k(t)), X = open, high, low for L > 0, with high and low
            swapped for L < 0 (the inverse fund's high comes from the underlying's low); k(t) = the day's carry
            (L - 1) rf d + c d when intraday_carry (the data set's convention, and the conservative one for a
            take-profit), else 0 (the bare mapping). Then high = max(high, open, close), low = min(low, open, close),
            all floored at 0.
    intraday_ruin: a session whose mapped low is <= 0 also kills the fund (close 0, zero from then on).
    rf: decimal per year per session; d: accrual fractions per session, backward (days since the previous session,
    with rate_lag 1) or forward (days to the next session, with rate_lag 0: Market accrual_timing 'fwd'); the carry
    of the first session is 0 either way; expense c: decimal per year.
    Returns arrays open, high, low, close, ret (close-to-close), carry k, and dead_from (first dead session, -1)."""
    C = np.asarray(close_u, float)
    n = len(C)
    if n == 0:
        raise ValueError("empty underlying")
    if not np.all(np.isfinite(C)) or np.any(C <= 0):
        raise ValueError("the underlying needs a positive close on every session of the path")
    O = np.asarray(open_u, float)
    H = np.asarray(high_u, float)
    Lo = np.asarray(low_u, float)
    O = np.where(np.isfinite(O) & (O > 0), O, C)
    H = np.where(np.isfinite(H) & (H > 0), H, np.maximum(O, C))
    Lo = np.where(np.isfinite(Lo) & (Lo > 0), Lo, np.minimum(O, C))
    H = np.maximum(H, np.maximum(O, C))
    Lo = np.minimum(Lo, np.minimum(O, C))
    rf = np.nan_to_num(np.broadcast_to(np.asarray(rf, float), (n,)).astype(float))
    d = np.asarray(d, float)
    rfl = _shift(rf, rate_lag, 0.0) if rate_lag else rf
    k = ((L - 1.0) * rfl + expense) * d
    k[0] = 0.0
    pc = np.r_[C[0], C[:-1]]
    kk = k if intraday_carry else np.zeros(n)
    hi_src, lo_src = (H, Lo) if L >= 0 else (Lo, H)
    g_c = 1.0 + L * (C / pc - 1.0) - k
    g_o = 1.0 + L * (O / pc - 1.0) - kk
    g_h = 1.0 + L * (hi_src / pc - 1.0) - kk
    g_l = 1.0 + L * (lo_src / pc - 1.0) - kk
    g_c[0] = g_o[0] = g_h[0] = g_l[0] = 1.0
    dead = g_c <= _ZERO                                  # a -1/L day (to rounding) leaves nothing
    if intraday_ruin:
        dead |= g_l <= _ZERO
    g_c = np.where(dead, 0.0, g_c)
    Cf = base * np.cumprod(g_c)
    prev = np.r_[base, Cf[:-1]]
    Of = prev * np.maximum(g_o, 0.0)
    Hf = prev * np.maximum(g_h, 0.0)
    Lf = prev * np.maximum(g_l, 0.0)
    Hf = np.maximum(Hf, np.maximum(Of, Cf))
    Lf = np.minimum(Lf, np.minimum(Of, Cf))
    Lf[dead] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.where(prev > 0, Cf / prev - 1.0, 0.0)
    first = int(np.argmax(dead)) if dead.any() else -1
    return {"open": Of, "high": Hf, "low": Lf, "close": Cf, "ret": ret, "carry": k, "dead_from": first}


def adjusted_bars(df: pd.DataFrame, total_return: bool | None = None) -> pd.DataFrame:
    """date, open, high, low, close of a bars frame, total-return adjusted when it carries adj_close (O/H/L/C x
    adj_close / close; a synthetic file without adj_close is used as is), repaired so that low <= open, close <= high
    (a missing open/high/low is taken from the close). Rows without a positive close are dropped."""
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    for c in ("open", "high", "low", "close"):
        x[c] = pd.to_numeric(x[c], errors="coerce").astype(float) if c in x else np.nan
    use_adj = ("adj_close" in x.columns) if total_return is None else bool(total_return)
    if use_adj:
        if "adj_close" not in x.columns:
            raise ValueError("total_return=True needs an adj_close column")
        f = pd.to_numeric(x["adj_close"], errors="coerce") / x["close"]
        f = f.where(np.isfinite(f) & (f > 0))
        for c in ("open", "high", "low", "close"):
            x[c] = x[c] * f
    x = x.sort_values("date").drop_duplicates("date", keep="last")
    x = x[np.isfinite(x["close"]) & (x["close"] > 0)].copy()
    bad_o = ~(np.isfinite(x["open"]) & (x["open"] > 0))
    # a missing open carries no gap: the previous close (so a take-profit can only fill at its limit)
    o = x["open"].where(~bad_o, x["close"].shift(1)).fillna(x["close"])
    bad_h = ~(np.isfinite(x["high"]) & (x["high"] > 0))
    bad_l = ~(np.isfinite(x["low"]) & (x["low"] > 0))
    h = x["high"].where(~bad_h, np.maximum(o, x["close"]))
    lo = x["low"].where(~bad_l, np.minimum(o, x["close"]))
    x["open"] = o
    x["high"] = np.maximum(h, np.maximum(o, x["close"]))
    x["low"] = np.minimum(lo, np.minimum(o, x["close"]))
    out = x[["date", "open", "high", "low", "close"]].reset_index(drop=True)
    out.attrs["filled"] = {"open": int(bad_o.sum()), "high": int(bad_h.sum()), "low": int(bad_l.sum())}
    return out


# =====================================================================================================================
# 2. Market
# =====================================================================================================================

@dataclass
class FundSpec:
    """One fund of a Market. bars: actual bars (date, open, high, low, close[, adj_close]) or a synthetic series
    from the data set; or bars=None with `underlying` set: a synthetic daily-reset path built by fund_path with
    leverage `lev` and annual `expense`. cost_bps: cost per side in basis points of the traded value."""
    lev: float
    bars: pd.DataFrame | None = None
    underlying: str | None = None
    expense: float = 0.0
    cost_bps: float = DEFAULT_COST_BPS
    total_return: bool | None = None


def _raw_open_high(raw: pd.DataFrame, day, total_return) -> tuple:
    """Open and high of the raw row on `day` (a wiped day of a data-set synthetic series: its close is 0, so
    adjusted_bars drops the row); NaN for total-return adjusted bars (no adjustment factor on a zero close)."""
    adj = ("adj_close" in raw.columns) if total_return is None else bool(total_return)
    if adj or "open" not in raw.columns:
        return np.nan, np.nan
    dts = pd.DatetimeIndex(pd.to_datetime(raw["date"])).normalize()
    hit = np.flatnonzero(dts == pd.Timestamp(day))
    if not len(hit):
        return np.nan, np.nan
    row = raw.iloc[int(hit[-1])]
    o = pd.to_numeric(pd.Series([row["open"]]), errors="coerce").iat[0]
    h = pd.to_numeric(pd.Series([row["high"] if "high" in raw.columns else np.nan]), errors="coerce").iat[0]
    return float(o), float(h)


def _align_bars(df: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """Arrays open/high/low/close of an underlying on the calendar by exact date (NaN where the frame has no row).
    Prices as given (an underlying is a price series for signals and synthetic funds; pass a total-return frame to
    build a fund on total returns)."""
    x = adjusted_bars(df, total_return=False).set_index("date").reindex(dates)
    return {c: np.array(x[c].to_numpy(float), dtype=float) for c in ("open", "high", "low", "close")}


def _align_series(s, dates: pd.DatetimeIndex, max_stale_days: int) -> np.ndarray:
    """A series (Series indexed by date, or a frame date + one value column) as of each session: the last value on
    or before the session, NaN when older than max_stale_days (as-of join: never a later value)."""
    if isinstance(s, pd.DataFrame):
        cols = [c for c in s.columns if c != "date"]
        if "date" not in s.columns or len(cols) != 1:
            raise ValueError("a series frame needs a date column and exactly one value column")
        ser = pd.Series(pd.to_numeric(s[cols[0]], errors="coerce").to_numpy(float),
                        index=pd.DatetimeIndex(pd.to_datetime(s["date"])).normalize())
    else:
        ser = pd.Series(pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(float),
                        index=pd.DatetimeIndex(pd.to_datetime(pd.Series(s).index)).normalize())
    ser = ser[np.isfinite(ser.to_numpy())].sort_index()
    ser = ser[~ser.index.duplicated(keep="last")]
    out = np.full(len(dates), np.nan)
    if len(ser) == 0:
        return out
    pos = ser.index.searchsorted(dates, side="right") - 1
    ok = pos >= 0
    out[ok] = ser.to_numpy()[pos[ok]]
    age = np.full(len(dates), np.inf)
    age[ok] = (G._epoch_days(dates)[ok] - G._epoch_days(ser.index)[pos[ok]]).astype(float)
    out[age > max_stale_days] = np.nan
    return out


class Market:
    """Everything a backtest reads, on one session calendar.

    dates: the sessions (increasing, unique). rates: the T-bill rate (decimal per year): a scalar, a Series by date
    or a frame (date, rate|rf); as-of joined. under: underlyings for signals and synthetic funds, name -> frame
    (date, open, high, low, close), exact-date aligned. funds: name -> FundSpec. series: other inputs (VIX levels
    ...), name -> Series or frame, as-of joined (stale beyond max_stale_days -> NaN).
    accrual_timing: how cash and the engine's synthetic funds accrue (ACT/basis). 'bwd' (default): over (t-1, t]
    the days since the previous session at the rate of session t - rate_lag. 'fwd': the days from t to the next
    session at the rate of session t, booked at t (Friday carries the weekend; rate_lag is then 0): the data set's
    convention (letf_data.ACCRUAL_TIMING, favoured by its tracking study). Real fund bars carry their own
    accounting; cash should use the same timing as the funds it is mixed with (Market.from_letf takes the data
    set's).

    Arrays (n sessions x F funds): O, H, L, C (NaN where the fund has no bar; 0 after the fund died), valid
    (a positive close), Cv (closes forward-filled for valuation, 0 after death). Per session: d (accrual), rf (rate
    in force), cash_r (cash simple return over (t-1, t]: rf(t-1) d(t) with 'bwd', rf(t) d(t) with 'fwd'; 0 at the
    first session), G (cash index)."""

    def __init__(self, dates, rates=0.0, *, under: dict | None = None, funds: dict | None = None,
                 series: dict | None = None, basis: float = DAY_BASIS, rate_lag: int = 1,
                 intraday_carry: bool = True, intraday_ruin: bool = True, max_stale_days: int = 10,
                 synthetic: bool = False, accrual_timing: str = "bwd"):
        self.dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize().as_unit("ns")
        if len(self.dates) < 2:
            raise ValueError("a market needs at least two sessions")
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("sessions must be increasing and unique")
        self.n = len(self.dates)
        self.synthetic = bool(synthetic)
        if accrual_timing not in ("bwd", "fwd"):
            raise ValueError("accrual_timing must be 'bwd' or 'fwd'")
        self.accrual_timing = accrual_timing
        self.basis = float(basis)
        self.rate_lag = int(rate_lag) if accrual_timing == "bwd" else 0      # 'fwd': the session's own rate
        rate_lag = self.rate_lag
        self.intraday_carry, self.intraday_ruin = bool(intraday_carry), bool(intraday_ruin)
        self.max_stale_days = int(max_stale_days)
        self.d = G.accrual_fraction(self.dates, basis, accrual_timing)
        self.rf = G.rate_on_sessions(rates, self.dates, max_stale_days)
        self.rf_missing = int(np.sum(~np.isfinite(self.rf)))
        rfl = _shift(self.rf, rate_lag, np.nan) if rate_lag else self.rf
        self.cash_r = np.nan_to_num(rfl) * self.d
        self.cash_r[0] = 0.0                                 # the book starts at the first close
        self.G = np.cumprod(1.0 + self.cash_r)
        self.under = {name: _align_bars(df, self.dates) for name, df in (under or {}).items()}
        self.series = {name: _align_series(s, self.dates, max_stale_days) for name, s in (series or {}).items()}
        self.notes: list[str] = []
        self.fund_names: list[str] = []
        self.specs: dict = {}
        cols = {"open": [], "high": [], "low": [], "close": []}
        for name, spec in (funds or {}).items():
            bars = self._fund_bars(name, spec)
            for c in cols:
                cols[c].append(bars[c])
            self.fund_names.append(name)
            self.specs[name] = spec
        F = len(self.fund_names)
        shape = (self.n, F)
        self.O = np.column_stack(cols["open"]) if F else np.zeros(shape)
        self.H = np.column_stack(cols["high"]) if F else np.zeros(shape)
        self.L = np.column_stack(cols["low"]) if F else np.zeros(shape)
        self.C = np.column_stack(cols["close"]) if F else np.zeros(shape)
        self.lev = np.array([float(self.specs[f].lev) for f in self.fund_names])
        self.cost = np.array([float(self.specs[f].cost_bps) / 1e4 for f in self.fund_names])
        self._finalize()

    # -------------------------------------------------------------------------------------------------------------
    def _fund_bars(self, name: str, spec: FundSpec) -> dict:
        if spec.bars is not None:
            raw = spec.bars
            x = adjusted_bars(raw, spec.total_return)
            fl = x.attrs.get("filled", {})
            if any(fl.values()):
                self.notes.append(f"{name}: filled missing open/high/low on {fl} sessions")
            extra = int((~x["date"].isin(self.dates)).sum())
            if extra:
                self.notes.append(f"{name}: {extra} bar dates are not sessions of the calendar (dropped)")
            out = x.set_index("date").reindex(self.dates)
            out = {c: np.array(out[c].to_numpy(float), dtype=float) for c in ("open", "high", "low", "close")}
            # data-set synthetic series: a wiped day has close 0 (dropped above as 'no positive close'), and an
            # intraday breach of -1/L is flagged; both kill the fund here (the breach only with intraday_ruin)
            kill = np.zeros(self.n, bool)
            for col, on in (("wiped", True), ("breach_intraday", self.intraday_ruin)):
                if on and col in raw.columns:
                    flag = pd.Series(raw[col].astype(bool).to_numpy(),
                                     index=pd.DatetimeIndex(pd.to_datetime(raw["date"])).normalize())
                    flag = flag[~flag.index.duplicated(keep="last")].reindex(self.dates, fill_value=False)
                    kill |= flag.to_numpy(bool)
            if "close" in raw.columns:
                cl = pd.Series(pd.to_numeric(raw["close"], errors="coerce").to_numpy(float),
                               index=pd.DatetimeIndex(pd.to_datetime(raw["date"])).normalize())
                cl = cl[~cl.index.duplicated(keep="last")].reindex(self.dates)
                kill |= (cl.to_numpy() <= 0)
            if kill.any():
                k0 = int(np.argmax(kill))
                o0, h0 = out["open"][k0], out["high"][k0]
                if not (np.isfinite(o0) and o0 > 0):            # a wiped row (close 0) is not in the adjusted frame
                    o0, h0 = _raw_open_high(raw, self.dates[k0], spec.total_return)
                for c in out:
                    out[c][k0:] = 0.0
                if np.isfinite(o0) and o0 > 0:                  # the open of the day it dies is a real price
                    out["open"][k0] = o0
                    out["high"][k0] = max(float(h0), o0) if np.isfinite(h0) else o0
                self.notes.append(f"{name}: worth zero from {self.dates[k0].date()}")
            return out
        if spec.underlying is None or spec.underlying not in self.under:
            raise ValueError(f"{name}: a synthetic fund needs an underlying of the market")
        u = self.under[spec.underlying]
        ok = np.isfinite(u["close"]) & (u["close"] > 0)
        out = {c: np.full(self.n, np.nan) for c in ("open", "high", "low", "close")}
        if not ok.any():
            return out
        a, b = int(np.argmax(ok)), int(self.n - 1 - np.argmax(ok[::-1]))
        if not ok[a:b + 1].all():
            gaps = self.dates[a:b + 1][~ok[a:b + 1]]
            raise ValueError(f"{name}: the underlying {spec.underlying} has {len(gaps)} sessions without a close "
                             f"between its first and last close (first {gaps[0].date()})")
        # the rate in force at each session (as joined); fund_path applies the rate lag itself
        p = fund_path(u["open"][a:b + 1], u["high"][a:b + 1], u["low"][a:b + 1], u["close"][a:b + 1],
                      np.nan_to_num(self.rf[a:b + 1]), self.d[a:b + 1], float(spec.lev), float(spec.expense),
                      rate_lag=self.rate_lag, intraday_carry=self.intraday_carry, intraday_ruin=self.intraday_ruin)
        if p["dead_from"] >= 0:
            self.notes.append(f"{name}: worth zero from {self.dates[a + p['dead_from']].date()}")
        for c in out:
            out[c][a:b + 1] = p[c]
        return out

    def _finalize(self) -> None:
        C = self.C
        # zero floor on actual bars too: once a close is <= 0 the fund is dead
        dead = np.zeros_like(C, bool)
        finite = np.isfinite(C)
        hit = finite & (C <= 0)
        if hit.any():
            dead = np.maximum.accumulate(hit, axis=0)
            first = dead & ~np.vstack([np.zeros((1, C.shape[1]), bool), dead[:-1]])     # the day it dies
            after = dead & ~first
            for A in (self.O, self.H, self.L, self.C):
                A[after] = 0.0
            # the day it dies: the open, a real price before the wipe-out, is kept (a take-profit gap fills there);
            # the high is kept only to flag a trade whose limit was touched before the wipe-out (it is not filled:
            # the conservative order); low and close are zero
            o = np.where(np.isfinite(self.O) & (self.O > 0), self.O, 0.0)
            h = np.where(np.isfinite(self.H), np.maximum(self.H, o), o)
            self.O = np.where(first, o, self.O)
            self.H = np.where(first, h, self.H)
            self.L = np.where(first, 0.0, self.L)
            self.C = np.where(first, 0.0, self.C)
        # bar repair where the close is valid
        v = np.isfinite(self.C) & (self.C > 0)
        self.O = np.where(v & ~(np.isfinite(self.O) & (self.O > 0)), self.C, self.O)
        self.H = np.where(v, np.fmax(np.where(np.isfinite(self.H), self.H, -np.inf), np.fmax(self.O, self.C)),
                          self.H)
        self.L = np.where(v, np.fmin(np.where(np.isfinite(self.L), self.L, np.inf), np.fmin(self.O, self.C)),
                          self.L)
        self.valid = v
        self.dead = dead
        Cv = pd.DataFrame(np.where(np.isfinite(self.C), self.C, np.nan)).ffill().to_numpy()
        self.Cv = np.nan_to_num(Cv, nan=0.0)
        F = self.C.shape[1]
        self.first_valid = np.array([int(np.argmax(v[:, j])) if v[:, j].any() else self.n for j in range(F)], int)
        self.last_valid = np.array([int(self.n - 1 - np.argmax(v[::-1, j])) if v[:, j].any() else -1
                                    for j in range(F)], int)
        known = np.isfinite(self.C)                      # alive or dead (a dead fund's close is 0, not missing)
        self.last_known = np.array([int(self.n - 1 - np.argmax(known[::-1, j])) if known[:, j].any() else -1
                                    for j in range(F)], int)
        self._fidx = {f: j for j, f in enumerate(self.fund_names)}

    # -------------------------------------------------------------------------------------------------------------
    def fund_index(self, name: str) -> int:
        try:
            return self._fidx[name]
        except KeyError:
            raise KeyError(f"unknown fund {name!r}; the market has {self.fund_names}") from None

    def window(self, start=None, end=None) -> tuple:
        """(i0, i1): the first session on or after start and the last on or before end."""
        i0 = 0 if start is None else int(self.dates.searchsorted(pd.Timestamp(start), side="left"))
        i1 = self.n - 1 if end is None else int(self.dates.searchsorted(pd.Timestamp(end), side="right") - 1)
        if not (0 <= i0 < i1 < self.n):
            raise ValueError(f"empty window {start} .. {end}")
        return i0, i1

    def close_of(self, name: str) -> np.ndarray:
        """The close series of an underlying or, failing that, of a fund."""
        if name in self.under:
            return self.under[name]["close"]
        return self.C[:, self.fund_index(name)]

    def cost_table(self) -> dict:
        """Per-fund cost per side in basis points."""
        return {f: float(self.specs[f].cost_bps) for f in self.fund_names}

    def perturbed(self, t: int, rng, scale: float = 0.3) -> "Market":
        """A copy whose every price, rate and series value after session t is changed at random (bars stay
        consistent: each session's O/H/L/C get one common factor); sessions 0..t are untouched. The calendar is the
        same. Used by future_perturbation_check."""
        m = object.__new__(Market)
        m.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()})
        n = self.n
        if t >= n - 1:
            return m
        k = n - t - 1

        def walk():
            return np.exp(np.cumsum(rng.normal(0.0, scale, k)))

        m.under = {}
        for name, b in self.under.items():
            f = walk()                                          # one factor per session: the bar stays consistent
            m.under[name] = {c: np.r_[b[c][:t + 1], b[c][t + 1:] * f] for c in b}
        fac = np.exp(np.cumsum(rng.normal(0.0, scale, (k, self.C.shape[1])), axis=0))
        for A in ("O", "H", "L", "C"):
            arr = getattr(self, A).copy()
            arr[t + 1:] = arr[t + 1:] * fac
            setattr(m, A, arr)
        m.Cv = np.where(m.dead, 0.0, pd.DataFrame(np.where(np.isfinite(m.C), m.C, np.nan)).ffill().fillna(0.0)
                        .to_numpy())
        m.series = {name: np.r_[s[:t + 1], s[t + 1:] * walk()] for name, s in self.series.items()}
        m.rf = np.r_[self.rf[:t + 1], self.rf[t + 1:] * rng.uniform(0.0, 2.0, k)]
        rfl = _shift(m.rf, m.rate_lag, np.nan) if m.rate_lag else m.rf
        m.cash_r = np.nan_to_num(rfl) * m.d
        m.cash_r[0] = 0.0
        m.G = np.cumprod(1.0 + m.cash_r)
        return m

    # -------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_letf(cls, underlyings: dict, funds: dict, start=None, end=None, *, calendar: str | None = None,
                  vix: tuple | list | None = ("VIX",), loader=None, live_forward: bool = False, **kw) -> "Market":
        """Build a Market from research/fy/code/letf_data.py (each loader checks the holdout lock on the last date it
        returns). underlyings: name -> bar symbol (load_bars) or ('synth', underlying, L, cost) for a synthetic
        series (load_synth). funds: name -> dict(kind='bars'|'synth', symbol=..., underlying=..., L=..., cost=...,
        lev=..., cost_bps=...). calendar: the underlying whose sessions define the calendar (default: the first).
        vix: the VIX columns to keep from load_vix (columns are matched case-insensitively, ^ dropped).
        accrual_timing (in kw) defaults to the data set's convention (loader.ACCRUAL_TIMING) so cash accrues like
        the data set's synthetic funds. live_forward=True is passed to every loader (an explicit live-forward read,
        which the lock logs and allows only with the finalists frozen; run() needs live_forward=True as well)."""
        if kw.get("synthetic"):
            raise ValueError("from_letf builds real-data markets: synthetic=True would switch off run()'s window "
                             "check")
        if loader is None:
            import letf_data as loader                          # noqa: F811  (another workflow's module)
        kw.setdefault("accrual_timing", getattr(loader, "ACCRUAL_TIMING", "bwd"))
        lf = {"live_forward": True} if live_forward else {}    # only when asked: older loaders lack the keyword
        frames = {}
        for name, src in underlyings.items():
            if isinstance(src, (tuple, list)) and src and src[0] == "synth":
                frames[name] = loader.load_synth(src[1], src[2], start, end, *(src[3:4] or [None]), **lf)
            else:
                frames[name] = loader.load_bars(src, start, end, **lf)
        cal_name = calendar or next(iter(underlyings))
        dates = pd.DatetimeIndex(pd.to_datetime(frames[cal_name]["date"])).normalize()
        specs = {}
        for name, f in funds.items():
            kind = f.get("kind", "bars")
            if kind == "bars":
                bars = loader.load_bars(f["symbol"], start, end, **lf)
                tr = None
            elif kind == "synth":
                bars = loader.load_synth(f["underlying"], f["L"], start, end, f.get("cost"), **lf)
                tr = False
            else:
                raise ValueError(kind)
            specs[name] = FundSpec(lev=float(f.get("lev", f.get("L"))), bars=bars,
                                   cost_bps=float(f.get("cost_bps", DEFAULT_COST_BPS)), total_return=tr)
        rates = loader.load_rates(start, end, **lf)
        series = {}
        if vix:
            vx = loader.load_vix(start, end, **lf)
            norm = {str(c).upper().lstrip("^"): c for c in vx.columns}
            for want in vix:
                c = norm.get(str(want).upper().lstrip("^"))
                if c is not None:
                    series[str(want).upper().lstrip("^")] = vx[["date", c]]
        return cls(dates, rates, under=frames, funds=specs, series=series, **kw)


def synthetic_market(under: dict, funds: dict, rate=0.0, series: dict | None = None, **kw) -> Market:
    """A Market built from synthetic frames (flagged synthetic: the window guard does not apply, and the registry
    accepts only window 'SYNTH' for it). funds: name -> FundSpec, or (underlying, lev[, expense[, cost_bps]])."""
    specs = {}
    for name, f in funds.items():
        if isinstance(f, FundSpec):
            specs[name] = f
        else:
            u, lev, *rest = f
            specs[name] = FundSpec(lev=float(lev), underlying=u, expense=float(rest[0]) if rest else 0.0,
                                   cost_bps=float(rest[1]) if len(rest) > 1 else DEFAULT_COST_BPS)
    first = next(iter(under.values()))
    return Market(first["date"], rate, under=under, funds=specs, series=series, synthetic=True, **kw)


# =====================================================================================================================
# 3. Causal features (every value at t uses data through t only)
# =====================================================================================================================

def simple_returns(c) -> np.ndarray:
    c = np.asarray(c, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.r_[np.nan, c[1:] / c[:-1] - 1.0]


def sma(x, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rolling(int(n), min_periods=int(n)).mean().to_numpy()


def rolling_max(x, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rolling(int(n), min_periods=1).max().to_numpy()


def ewma_var(r, lam: float = 0.94, min_periods: int = 20) -> np.ndarray:
    """EWMA of squared returns (RiskMetrics), recursive and causal; NaN until min_periods returns."""
    r = pd.Series(np.asarray(r, float))
    return (r * r).ewm(alpha=1.0 - lam, adjust=False, ignore_na=True, min_periods=min_periods).mean().to_numpy()


def realized_vol(r, n: int) -> np.ndarray:
    """Annualized rolling standard deviation of daily returns over n sessions."""
    return pd.Series(np.asarray(r, float)).rolling(int(n), min_periods=int(n)).std().to_numpy() * math.sqrt(
        TRADING_DAYS)


def rising_edge(b) -> np.ndarray:
    b = np.asarray(b, bool)
    return b & ~_shift(b, 1, False)


def hysteresis(on, off) -> np.ndarray:
    """1 from a session where `on` holds until a session where `off` holds (and not on), then 0; 0 before any."""
    on, off = np.asarray(on, bool), np.asarray(off, bool)
    s = np.full(len(on), np.nan)
    s[off & ~on] = 0.0
    s[on] = 1.0
    return pd.Series(s).ffill().fillna(0.0).to_numpy()


def schedule_mask(dates, freq: str) -> np.ndarray:
    """Decision days of a schedule: every session ('daily'), the first session of each week / month / quarter, or
    none. Known at the session's own close (it compares the session with the previous one only)."""
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    if freq == "daily":
        return np.ones(n, bool)
    if freq == "none":
        return np.zeros(n, bool)
    code = {"weekly": "W", "monthly": "M", "quarterly": "Q"}.get(freq)
    if code is None:
        raise ValueError(f"schedule must be one of {SCHEDULES}")
    p = dates.to_period(code).asi8
    out = np.r_[True, p[1:] != p[:-1]]
    return out


def sample_and_hold(x, mask) -> np.ndarray:
    """x read on the mask days and held until the next one (0 before the first)."""
    x = np.asarray(x, float)
    s = np.where(np.asarray(mask, bool), x, np.nan)
    return pd.Series(s).ffill().fillna(0.0).to_numpy()


def month_positions(dates) -> tuple:
    """(k_from_start, k_from_end): 0-based rank of each session within its month, from the first and from the last
    session of the month on the calendar (pass a calendar that covers whole months: calendar_with_margins)."""
    dates = pd.DatetimeIndex(dates)
    per = pd.Series(dates.to_period("M").asi8)
    return per.groupby(per).cumcount().to_numpy(), per.groupby(per).cumcount(ascending=False).to_numpy()


def _nyse_holiday_rules() -> list:
    from pandas.tseries.holiday import (MO, GoodFriday, Holiday, USLaborDay, USMemorialDay, USPresidentsDay,
                                        USThanksgivingDay, nearest_workday, sunday_to_monday)
    from pandas.tseries.offsets import DateOffset
    return [Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),   # Saturday: no make-up day
            Holiday("Martin Luther King Jr. Day", month=1, day=1, offset=DateOffset(weekday=MO(3)),
                    start_date="1998-01-01"),
            USPresidentsDay, GoodFriday, USMemorialDay,
            Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
            Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
            USLaborDay, USThanksgivingDay,
            Holiday("Christmas Day", month=12, day=25, observance=nearest_workday)]


def projected_sessions(start, end) -> pd.DatetimeIndex:
    """Weekdays from start to end less the NYSE's regular holidays (observed dates; Juneteenth from 2022, Martin
    Luther King Jr. Day from 1998). The exchange publishes these years ahead, so the projection is known in advance;
    unscheduled closures (storms, national days of mourning) and half days are not in it. Used only beyond the
    ends of a Market's own calendar."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    days = pd.bdate_range(start, end)
    if not len(days):
        return days
    hol = set()
    for r in _nyse_holiday_rules():
        hol.update(pd.DatetimeIndex(r.dates(start, end)).normalize())
    return days[~days.isin(pd.DatetimeIndex(sorted(hol)))] if hol else days


def calendar_with_margins(dates) -> tuple:
    """The Market's sessions with projected sessions (projected_sessions) from the first day of the month before
    the first one through the last day of the month after the last one, so that a session's place in its month and
    the session after it are the same wherever the data stop. Returns (sessions, index of the first original)."""
    d = pd.DatetimeIndex(dates)
    if not len(d):
        return d, 0
    a = (d[0].to_period("M") - 1).start_time
    b = (d[-1].to_period("M") + 1).end_time.normalize()
    pre = projected_sessions(a, d[0] - pd.Timedelta(days=1))
    post = projected_sessions(d[-1] + pd.Timedelta(days=1), b)
    return pre.append(d).append(post), len(pre)


# =====================================================================================================================
# 4. Policies, exit specs, sleeves
# =====================================================================================================================

@dataclass(frozen=True)
class ExitSpec:
    """Exit and re-entry rules of a position on one fund.

    tp: take-profit at +tp on the fund's entry price (a resting limit), None for none.
    stop: stop at -stop on the entry price, checked on the close; stop_fill 'close' (sell at that close) or
        'next_open' (sell at the next session's open).
    max_hold: time exit at the close of the entry session + max_hold.
    signal_exit: sell at the close when the effective target is 0 (always-on rules); False keeps an episodic position
        until the take-profit, the stop or the time exit.
    reentry: 'level' (enter on any session whose effective target is > 0) or 'edge' (only on a session where it
        turns > 0: one entry per episode of the signal). cooldown: sessions after the exit session before the next
        entry; an exit at a close needs at least 1 (no same-close round trip)."""
    tp: float | None = None
    stop: float | None = None
    stop_fill: str = "close"
    max_hold: int | None = None
    signal_exit: bool = True
    reentry: str = "level"
    cooldown: int = 1

    def __post_init__(self):
        if self.tp is not None and not self.tp > 0:
            raise ValueError("tp must be > 0")
        if self.stop is not None and not 0 < self.stop < 1:
            raise ValueError("stop must be in (0, 1)")
        if self.stop_fill not in ("close", "next_open"):
            raise ValueError("stop_fill must be 'close' or 'next_open'")
        if self.max_hold is not None and int(self.max_hold) < 1:
            raise ValueError("max_hold must be >= 1")
        if self.reentry not in ("level", "edge"):
            raise ValueError("reentry must be 'level' or 'edge'")
        if int(self.cooldown) < 0:
            raise ValueError("cooldown must be >= 0")

    def spec(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class Sleeve:
    """One position slot: a fund and the target weight decided at each close (>= 0; 0 = out). hold 'drift': the
    weight bought at entry drifts with the fund until the exit; 'rebalance': brought back to the target on the
    book's schedule days when it is outside the band. trades: explicit (entry_i, exit_i, weight) rows that bypass
    the life cycle (controls); exits are at the close of exit_i."""
    name: str
    fund: str
    target: np.ndarray
    exit: ExitSpec = field(default_factory=ExitSpec)
    hold: str = "drift"
    trades: pd.DataFrame | None = None

    def __post_init__(self):
        if self.hold not in ("drift", "rebalance"):
            raise ValueError("hold must be 'drift' or 'rebalance'")


def _close(m: Market, under: str) -> np.ndarray:
    return m.close_of(under)


def tgt_constant(m: Market, fund: str, weight: float = 1.0) -> np.ndarray:
    return np.full(m.n, float(weight))


def tgt_trend(m: Market, fund: str, under: str, n: int = 200, weight: float = 1.0, band: float = 0.0) -> np.ndarray:
    """In (weight) while the underlying's close is above its n-session average by more than `band`, out below it by
    more than `band` (hysteresis), from the close of the day the condition is seen."""
    c = _close(m, under)
    s = sma(c, n)
    with np.errstate(invalid="ignore"):
        on = c > s * (1.0 + band)
        off = c < s * (1.0 - band)
    return float(weight) * hysteresis(on, off)


def tgt_volman(m: Market, fund: str, under: str, target_vol: float = 0.20, lam: float | None = 0.94,
               n: int | None = None, power: float = 1.0, cap: float = 1.0, weight: float = 1.0) -> np.ndarray:
    """Volatility-managed weight: weight x min(cap, (target_vol / (|L| sigma_hat))^power), sigma_hat the annualized
    EWMA (lam) or n-session volatility of the underlying (power 2 = inverse variance, Moreira and Muir 2017)."""
    r = simple_returns(_close(m, under))
    if n is not None:
        sig = realized_vol(r, n)
    else:
        sig = np.sqrt(ewma_var(r, lam) * TRADING_DAYS)
    L = abs(m.lev[m.fund_index(fund)])
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.minimum(cap, (target_vol / (L * sig)) ** power)
    return float(weight) * np.nan_to_num(w, nan=0.0, posinf=cap)


def tgt_kelly(m: Market, fund: str, under: str, mu: float = 0.05, prior_days: int = 2520, lookback: int = 2520,
              lam: float = 0.94, fraction: float = 0.5, cap: float = 1.0) -> np.ndarray:
    """Fractional-Kelly weight in an L-times fund: fraction x mu_hat / (L sigma2_hat) (per session), the Merton
    fraction (L (mu - r)) / (L^2 sigma^2) of a daily-reset fund ignoring its expense; mu_hat = the underlying's
    excess return over cash, the trailing mean over `lookback` sessions shrunk to the prior `mu` (a year) with weight
    prior_days; sigma2_hat = EWMA variance. Clipped to [0, cap]."""
    r = simple_returns(_close(m, under))
    ex = pd.Series(r - m.cash_r)
    mean = ex.rolling(int(lookback), min_periods=20).mean().to_numpy()
    nobs = ex.rolling(int(lookback), min_periods=1).count().to_numpy()
    mean = np.where(np.isfinite(mean), mean, 0.0)
    mu_d = (prior_days * mu / TRADING_DAYS + nobs * mean) / (prior_days + nobs)
    v = ewma_var(r, lam)
    L = m.lev[m.fund_index(fund)]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = fraction * mu_d / (L * v)
    return np.clip(np.nan_to_num(w, nan=0.0, posinf=cap, neginf=0.0), 0.0, cap)


def tgt_dip(m: Market, fund: str, under: str, kind: str = "drawdown", threshold: float = 0.10, lookback: int = 20,
            weight: float = 1.0) -> np.ndarray:
    """Dip signal: 'drawdown' (close at least `threshold` below the highest close of the last `lookback` sessions)
    or 'ret' (the lookback-session return at or below -threshold)."""
    c = _close(m, under)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "drawdown":
            x = c / rolling_max(c, lookback) - 1.0
        elif kind == "ret":
            x = c / _shift(c, lookback, np.nan) - 1.0
        else:
            raise ValueError(kind)
        sig = x <= -threshold
    return float(weight) * sig.astype(float)


def tgt_fear(m: Market, fund: str, series: str = "VIX", kind: str = "level", threshold: float = 30.0,
             lookback: int = 20, series2: str | None = None, under: str | None = None,
             weight: float = 1.0) -> np.ndarray:
    """Fear signal on a volatility-index level (or the underlying's realized volatility): 'level' (>= threshold),
    'ratio' (series / series2 >= threshold, e.g. VIX / VIX3M), 'zscore' (vs its trailing lookback mean and sd),
    'spike' (lookback-session change >= threshold), 'rv' (the underlying's annualized realized volatility over
    lookback >= threshold). Sessions where the input is missing give no signal."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "rv":
            x = realized_vol(simple_returns(_close(m, under)), lookback)
        else:
            v = m.series[series]
            if kind == "level":
                x = v
            elif kind == "ratio":
                x = v / m.series[series2]
            elif kind == "zscore":
                s = pd.Series(v)
                x = ((s - s.rolling(lookback, min_periods=lookback).mean())
                     / s.rolling(lookback, min_periods=lookback).std()).to_numpy()
            elif kind == "spike":
                x = v / _shift(v, lookback, np.nan) - 1.0
            else:
                raise ValueError(kind)
        sig = np.nan_to_num(x, nan=-np.inf) >= threshold
    return float(weight) * sig.astype(float)


def tgt_calendar(m: Market, fund: str, kind: str = "turn_of_month", before: int = 1, after: int = 3,
                 months=None, weekdays=None, weight: float = 1.0) -> np.ndarray:
    """Calendar windows. The target at close t is `weight` when session t+1 is in the window (so the position is
    held over the window's sessions): 'turn_of_month' (the last `before` and the first `after` sessions of each
    month), 'months' (calendar months in `months`), 'weekdays' (weekdays in `weekdays`, Monday = 0). The session
    calendar is known in advance; no price is read. Beyond the ends of the Market's calendar the sessions are
    projected (calendar_with_margins): letf-engine-1.0 took the last data session for the last of its month and set
    the last target to 0, so a live run never got a calendar signal (review F4)."""
    ext, k0 = calendar_with_margins(m.dates)
    if kind == "turn_of_month":
        ks, ke = month_positions(ext)
        inwin = (ke < before) | (ks < after)
    elif kind == "months":
        inwin = np.isin(ext.month, list(months or []))
    elif kind == "weekdays":
        inwin = np.isin(ext.day_of_week, list(weekdays or []))
    else:
        raise ValueError(kind)
    nxt = inwin[k0 + 1:k0 + m.n + 1]
    return float(weight) * nxt.astype(float)


def tgt_signal(m: Market, fund: str, fn=None, weight: float = 1.0, name: str = "") -> np.ndarray:
    """A custom signal: fn(m) -> array (bool or weights) computed causally from m; weight x (array > 0) for a bool
    array, weight x array otherwise."""
    x = np.asarray(fn(m))
    if x.dtype == bool:
        return float(weight) * x.astype(float)
    return float(weight) * np.nan_to_num(x.astype(float), nan=0.0)


FAMILIES = {"constant": tgt_constant, "trend": tgt_trend, "volman": tgt_volman, "kelly": tgt_kelly,
            "dip": tgt_dip, "fear": tgt_fear, "calendar": tgt_calendar, "signal": tgt_signal}


def _code_digest(co) -> str:
    """sha256 (16 hex) of a code object: bytecode, constants (nested code objects by their own digest) and names;
    not its line numbers, so the same rule written twice is one trial."""
    h = hashlib.sha256()
    h.update(co.co_code)
    for c in co.co_consts:
        h.update(_const_repr(c).encode())
    h.update(repr((co.co_names, co.co_varnames, co.co_freevars)).encode())
    return h.hexdigest()[:16]


def _const_repr(c) -> str:
    """A code constant as text that is the same in every process: nested code objects by their digest, and the
    elements of a set constant (e.g. `x in {"SSO", "QLD"}`) sorted, since a set of strings prints in hash order,
    which PYTHONHASHSEED salts per process."""
    if hasattr(c, "co_code"):
        return _code_digest(c)
    if isinstance(c, (frozenset, set)):
        return "frozenset(" + ",".join(sorted(_const_repr(x) for x in c)) + ")"
    if isinstance(c, tuple):
        return "(" + ",".join(_const_repr(x) for x in c) + ",)"
    return repr(c)


def _callable_spec(o, _depth: int = 0):
    """A callable in a spec: its name, and for Python functions a digest of the code, the defaults and the closure
    values, so that two lambdas (both named '<lambda>') or two closures over other values are different trials
    (letf-engine-1.0 used the name alone, so K was undercounted: review F8)."""
    name = f"{getattr(o, '__module__', '?')}.{getattr(o, '__qualname__', repr(o))}"
    code = getattr(o, "__code__", None)
    if code is None or _depth > 3:
        return name
    out = {"callable": name, "code": _code_digest(code)}
    if getattr(o, "__defaults__", None):
        out["defaults"] = [_spec_value(v, _depth + 1) for v in o.__defaults__]
    if getattr(o, "__kwdefaults__", None):
        out["kwdefaults"] = {k: _spec_value(v, _depth + 1) for k, v in sorted(o.__kwdefaults__.items())}
    if getattr(o, "__closure__", None):
        cells = []
        for c in o.__closure__:
            try:
                cells.append(_spec_value(c.cell_contents, _depth + 1))
            except ValueError:                                   # an empty cell
                cells.append(None)
        out["closure"] = cells
    return out


def _spec_value(v, depth: int):
    """A default or closure value in a spec: arrays by their digest, callables recursively, the rest by _jsonable
    (or repr)."""
    if isinstance(v, np.ndarray):
        return {"ndarray_sha": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16],
                "shape": list(v.shape)}
    if callable(v) and not isinstance(v, type):
        return _callable_spec(v, depth)
    if isinstance(v, (dict, list, tuple, set, frozenset, str, int, float, bool, np.floating, np.integer,
                      pd.Timestamp)) or v is None:
        return _jsonable(v)
    return f"{type(v).__module__}.{type(v).__qualname__}"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (set, frozenset)):                    # sorted: a set of strings prints in a per-process order
        return sorted((_jsonable(v) for v in o), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if callable(o):
        return _callable_spec(o)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return str(o)


@dataclass
class Policy:
    """A rule on one fund: family (a key of FAMILIES), its params (fund=... and the family's own), the exit spec,
    the hold mode, and optional staging (tranches, spacing): the target split into `tranches` equal sleeves, tranche
    j delayed by j x spacing sessions (each tranche has its own entry price and take-profit)."""
    family: str
    params: dict
    exit: ExitSpec = field(default_factory=ExitSpec)
    hold: str = "drift"
    stage: tuple | None = None
    name: str = ""

    def target(self, m: Market) -> np.ndarray:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        x = np.asarray(FAMILIES[self.family](m, **self.params), float)
        if x.shape != (m.n,):
            raise ValueError(f"{self.family}: target has shape {x.shape}, expected ({m.n},)")
        return np.clip(np.nan_to_num(x, nan=0.0), 0.0, None)

    def sleeves(self, m: Market) -> list:
        tgt = self.target(m)
        fund = self.params["fund"]
        base = self.name or f"{self.family}:{fund}"
        if self.stage:
            k, sp = int(self.stage[0]), int(self.stage[1])
            if k < 1 or sp < 0:
                raise ValueError("stage = (tranches >= 1, spacing >= 0)")
            return [Sleeve(f"{base}#{j}", fund, _shift(tgt, j * sp, 0.0) / k, self.exit, self.hold)
                    for j in range(k)]
        return [Sleeve(base, fund, tgt, self.exit, self.hold)]

    def spec(self) -> dict:
        return _jsonable({"family": self.family, "params": self.params, "exit": self.exit.spec(), "hold": self.hold,
                          "stage": list(self.stage) if self.stage else None, "name": self.name})


@dataclass
class Basket:
    """Spray: several policies (usually on different funds) in one book; the book's caps apply across them."""
    policies: list
    name: str = ""

    def sleeves(self, m: Market) -> list:
        out = []
        for p in self.policies:
            out.extend(p.sleeves(m))
        names = [s.name for s in out]
        if len(set(names)) != len(names):
            raise ValueError("sleeve names must be unique in a basket (give the policies names)")
        return out

    def spec(self) -> dict:
        return {"basket": [p.spec() for p in self.policies], "name": self.name}


def as_sleeves(strategy, m: Market) -> list:
    if isinstance(strategy, (Policy, Basket)):
        return strategy.sleeves(m)
    if isinstance(strategy, Sleeve):
        return [strategy]
    return list(strategy)


def strategy_spec(strategy) -> dict:
    if isinstance(strategy, (Policy, Basket)):
        return strategy.spec()
    return {"sleeves": [{"name": s.name, "fund": s.fund, "exit": s.exit.spec(), "hold": s.hold,
                         "target_sha": hashlib.sha256(np.ascontiguousarray(s.target, float).tobytes()).hexdigest()[:16],
                         "scheduled": s.trades is not None} for s in as_sleeves(strategy, None)]}


# =====================================================================================================================
# 5. Position life cycle on one fund
# =====================================================================================================================

TRADE_COLUMNS = ["sleeve", "fund", "entry_i", "entry_px", "weight", "exit_i", "exit_px", "when", "reason",
                 "ambiguous", "best_px", "tp_level", "stop_level", "tp_hit", "stop_hit", "slippage"]


def _next_known(C, t, last):
    """First index in (t, last] with a close (alive or dead), or -1."""
    if t >= last:
        return -1
    j = np.flatnonzero(np.isfinite(C[t + 1:last + 1]))
    return t + 1 + int(j[0]) if len(j) else -1


def _find_exit(O, H, Lw, C, valid, off, e: int, last: int, sp: ExitSpec) -> tuple:
    """Exit of a position bought at close e (searching sessions e+1..last; `last` is a valid session).
    Returns (exit_i, exit_px, when, reason, ambiguous, best_px, tp_hit, stop_hit, slippage)."""
    E = C[e]
    tp = E * (1.0 + sp.tp) if sp.tp is not None else math.inf
    st = E * (1.0 - sp.stop) if sp.stop is not None else -math.inf
    T = e + int(sp.max_hold) if sp.max_hold else None
    hard = min(T, last) if T is not None else last
    t0, chunk = e + 1, 32
    while t0 <= hard:
        t1 = min(hard, t0 + chunk - 1)
        s = slice(t0, t1 + 1)
        v = valid[s]
        c = C[s]
        ruin = np.isfinite(c) & (c <= 0)                 # the fund is worth zero (close floor or intraday ruin)
        o_ = O[s]
        tpo = np.isfinite(o_) & (o_ > 0) & (o_ >= tp * (1 - _TOL))   # also on the day a fund dies: open first
        tph = v & (H[s] >= tp * (1 - _TOL))
        sth = v & (c <= st * (1 + _TOL))
        so = (v & off[s]) if sp.signal_exit else np.zeros(len(v), bool)
        ev = ruin | tpo | tph | sth | so
        if t1 == hard:
            ev[-1] = True
        if ev.any():
            j = int(np.argmax(ev))
            t = t0 + j
            if tpo[j]:
                return t, float(O[t]), "open", "tp_gap", False, float(O[t]), True, False, 0.0
            if ruin[j]:                        # worth zero: lost, even if the high touched the limit earlier that
                hit = bool(np.isfinite(H[t]) and H[t] >= tp * (1 - _TOL))   # day (conservative; flagged ambiguous)
                return t, 0.0, "intraday", "ruin", hit, float(tp) if hit else 0.0, hit, sp.stop is not None, 1.0
            if not v[j]:                       # the forced exit falls on a session without a bar: the position
                hard = _next_known(C, t, last)  # is still held, with its resting orders, until the next session
                if hard < 0:                    # with a close, where the usual order applies (review F10)
                    raise RuntimeError("exit search: no close after a missing bar")   # unreachable: `last` has one
                t0, chunk = t + 1, 32
                continue
            close_due = (sp.signal_exit and off[t]) or (T is not None and t >= T) or t == last
            close_why = "signal" if (sp.signal_exit and off[t]) else ("time" if (T is not None and t >= T) else "end")
            if sth[j]:
                amb = bool(tph[j])
                best = float(tp) if amb else float("nan")
                if sp.stop_fill == "close" or close_due:
                    why = "stop" if sp.stop_fill == "close" else close_why
                    px = float(C[t])
                    return t, px, "close", why, amb, best if amb else px, amb, True, max((st - px) / st, 0.0)
                t2 = _next_known(C, t, last)
                if t2 < 0:
                    px = float(C[t])
                    return t, px, "close", "stop", amb, best if amb else px, amb, True, max((st - px) / st, 0.0)
                o2 = float(O[t2]) if np.isfinite(O[t2]) and O[t2] > 0 else 0.0     # 0: dead at that open
                return t2, o2, "open", "stop_open" if o2 > 0 else "ruin", amb, best if amb else o2, amb, True, \
                    max((st - o2) / st, 0.0)
            if tph[j]:
                return t, float(tp), "intraday", "tp", False, float(tp), True, False, 0.0
            return t, float(C[t]), "close", close_why, False, float(C[t]), False, False, 0.0
        t0 = t1 + 1
        chunk *= 4
    raise RuntimeError("exit search ran past the last session")       # unreachable: `hard` is always an event


def lifecycle(O, H, Lw, C, valid, want, sp: ExitSpec, i0: int, i1: int) -> list:
    """Trades of one sleeve on arrays: want[t] = the weight wanted at close t (already delayed by the execution
    lag). An entry needs want > 0 and a valid bar (a positive close) at t, t in [i0, last), last = the last session
    <= i1 with a close (a dead fund's 0 included, so a position in a fund that dies is lost, not sold the day
    before); with reentry 'edge' it also needs want[t - 1] == 0. After an exit at session x the next entry is at
    x + cooldown or later (x + max(cooldown, 1) after a close exit). Every position is closed at `last` at the
    latest."""
    want = np.nan_to_num(np.asarray(want, float), nan=0.0)
    eff = want > 0
    vv = np.flatnonzero(np.isfinite(C[:i1 + 1]))          # a dead fund (close 0) still has sessions: ruin, not 'end'
    if len(vv) == 0:
        return []
    last = int(vv[-1])
    if last <= i0:
        return []
    can = eff & valid
    can[:i0] = False
    can[last:] = False
    if sp.reentry == "edge":
        can &= ~_shift(eff, 1, False)
    cand = np.flatnonzero(can)
    off = ~eff
    out = []
    a = i0
    while True:
        k = int(np.searchsorted(cand, a))
        if k >= len(cand):
            break
        e = int(cand[k])
        x = _find_exit(O, H, Lw, C, valid, off, e, last, sp)
        out.append((e, float(C[e]), float(want[e])) + x)
        a = x[0] + (int(sp.cooldown) if x[2] != "close" else max(int(sp.cooldown), 1))
    return out


def sleeve_trades(m: Market, sl: Sleeve, i0: int, i1: int, exec_lag: int = 0) -> pd.DataFrame:
    """The trades of one sleeve in the window [i0, i1] (TRADE_COLUMNS; tp_level / stop_level are the levels on the
    fund's price)."""
    f = m.fund_index(sl.fund)
    if sl.trades is not None:
        return _scheduled_trades(m, sl, f, i0, i1)
    want = _shift(np.nan_to_num(np.asarray(sl.target, float), nan=0.0), int(exec_lag), 0.0)
    rows = lifecycle(m.O[:, f], m.H[:, f], m.L[:, f], m.C[:, f], m.valid[:, f], want, sl.exit, i0, i1)
    df = pd.DataFrame(rows, columns=["entry_i", "entry_px", "weight", "exit_i", "exit_px", "when", "reason",
                                     "ambiguous", "best_px", "tp_hit", "stop_hit", "slippage"])
    df.insert(0, "fund", sl.fund)
    df.insert(0, "sleeve", sl.name)
    sp = sl.exit
    df["tp_level"] = df["entry_px"] * (1 + sp.tp) if sp.tp is not None else np.inf
    df["stop_level"] = df["entry_px"] * (1 - sp.stop) if sp.stop is not None else -np.inf
    return df[TRADE_COLUMNS]


def _scheduled_trades(m: Market, sl: Sleeve, f: int, i0: int, i1: int) -> pd.DataFrame:
    t = sl.trades
    e = t["entry_i"].to_numpy(int)
    x = t["exit_i"].to_numpy(int)
    w = t["weight"].to_numpy(float) if "weight" in t else np.ones(len(t))
    if len(e) and (np.any(x <= e) or np.any(e[1:] < x[:-1]) or e.min() < i0 or x.max() > i1):
        raise ValueError(f"{sl.name}: scheduled trades must be ordered, non-overlapping and inside the window")
    Cv = m.Cv[:, f]
    if len(e) and np.any(Cv[e] <= 0):
        raise ValueError(f"{sl.name}: a scheduled entry has no price")
    df = pd.DataFrame({"sleeve": sl.name, "fund": sl.fund, "entry_i": e, "entry_px": Cv[e], "weight": w,
                       "exit_i": x, "exit_px": Cv[x], "when": "close", "reason": "scheduled", "ambiguous": False,
                       "best_px": Cv[x], "tp_level": np.inf, "stop_level": -np.inf, "tp_hit": False,
                       "stop_hit": False, "slippage": 0.0})
    return df[TRADE_COLUMNS]


# =====================================================================================================================
# 6. Portfolio
# =====================================================================================================================

@dataclass(frozen=True)
class Book:
    """Portfolio settings. fund_cap: the most one fund may hold, as a weight of the book (applied to purchases, and on
    schedule days to every position when trim_on_rebalance); weight_cap: total weight (<= 1: no margin);
    exposure_cap: sum of weight x |leverage|; schedule: the days 'rebalance' sleeves are brought back to target and
    caps re-imposed (daily, weekly, monthly, quarterly, none); band: no-trade band (absolute weight); exec_lag: 0
    trades a decision at its own close, 1 at the next close; cost_mult multiplies every fund's cost."""
    fund_cap: float = 1.0
    weight_cap: float = 1.0
    exposure_cap: float = math.inf
    schedule: str = "none"
    band: float = 0.0
    exec_lag: int = 0
    cost_mult: float = 1.0
    trim_on_rebalance: bool = True

    def __post_init__(self):
        if not 0 < self.weight_cap <= 1.0 + 1e-12:
            raise ValueError("weight_cap must be in (0, 1]: no margin")
        if not self.fund_cap > 0 or not self.exposure_cap > 0:
            raise ValueError("caps must be > 0")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if self.exec_lag not in (0, 1):
            raise ValueError("exec_lag must be 0 or 1")
        if self.band < 0 or self.cost_mult < 0:
            raise ValueError("band and cost_mult must be >= 0")

    def spec(self) -> dict:
        return _jsonable(dataclasses.asdict(self))


@dataclass
class Result:
    """A backtest. dates: sessions i0..i1; book: post-trade value at each close (book[0] after the opening trades,
    from 1.0); lr: log change of the book over sessions i0+1..i1 (the opening cost folded into the first);
    w: post-trade weight per fund at each close; held: exposure sum w |L| carried over each session i0+1..i1;
    held_w: weight carried over each session; turnover / cost: traded value and cost over the pre-trade book at
    each close; cash_lr: log of the cash growth over each session i0+1..i1; trades: one row per trade with the
    allocated weight and the net return after costs."""
    dates: pd.DatetimeIndex
    book: np.ndarray
    lr: np.ndarray
    w: np.ndarray
    held: np.ndarray
    held_w: np.ndarray
    turnover: np.ndarray
    cost: np.ndarray
    cash_lr: np.ndarray
    trades: pd.DataFrame
    funds: list
    lev: np.ndarray
    i0: int
    i1: int
    params: dict
    cfg: Book = field(default_factory=Book)
    seconds: float = 0.0
    ruined_at: int = -1

    @property
    def days(self) -> pd.DatetimeIndex:
        return self.dates[1:]

    def caps(self, **kw) -> Book:
        """The run's book (limits, cost multiplier, and the schedule and band on which the caps trim positions) with
        any field replaced. Controls that replay trades start from this (exec_lag 0: their trades are already at the
        sessions traded); the hold controls replace the schedule and band with their own. letf-engine-1.0 dropped
        the schedule and band, so the replayed controls were never trimmed while the strategy was (review F3)."""
        base = dict(fund_cap=self.cfg.fund_cap, weight_cap=self.cfg.weight_cap, exposure_cap=self.cfg.exposure_cap,
                    schedule=self.cfg.schedule, band=self.cfg.band, cost_mult=self.cfg.cost_mult,
                    trim_on_rebalance=self.cfg.trim_on_rebalance)
        base.update(kw)
        return Book(**base)


def _trims_can_bind(book: Book, levs) -> bool:
    """Whether the schedule-day trims of `book` can ever cut a position in funds of these leverages. A weight is at
    most 1 (no margin), so a fund cap or total-weight cap of 1 and an exposure cap of at least the largest |L|
    never bind."""
    if book.schedule == "none" or not book.trim_on_rebalance:
        return False
    levs = np.abs(np.asarray(levs, float))
    L = float(levs.max()) if levs.size else 0.0
    return book.fund_cap < 1.0 or book.weight_cap < 1.0 or book.exposure_cap < L


def _apply_caps(d, w_cur, buy, fidx, lev_s, bk: Book, trim: bool) -> np.ndarray:
    """Cut the purchases (pro rata to their increments) so that the per-fund, exposure and total-weight caps hold;
    on schedule days (trim) scale every position down when the caps still do not hold."""
    d = d.copy()
    inc = np.where(buy, np.maximum(d - w_cur, 0.0), 0.0)

    def enforce(sel, cap, scale_by):
        nonlocal d, inc
        tot = float((d[sel] * scale_by[sel]).sum())
        if tot <= cap + 1e-12:
            return
        ex = tot - cap
        s = float((inc[sel] * scale_by[sel]).sum())
        if s > 0:
            r = min(ex, s) / s
            d[sel] = d[sel] - inc[sel] * r
            inc[sel] = inc[sel] * (1.0 - r)
            ex -= min(ex, s)
        if ex > 1e-12 and trim:
            tot = float((d[sel] * scale_by[sel]).sum())
            if tot > 0:
                d[sel] = d[sel] * (cap / tot)

    ones = np.ones_like(d)
    if math.isfinite(bk.fund_cap):
        for f in np.unique(fidx):
            enforce(fidx == f, bk.fund_cap, ones)
    allm = np.ones(len(d), bool)
    if math.isfinite(bk.exposure_cap):
        enforce(allm, bk.exposure_cap, np.abs(lev_s))
    enforce(allm, bk.weight_cap, ones)
    return np.maximum(d, 0.0)


def run(m: Market, strategy, book: Book = Book(), start=None, end=None, *, live_forward: bool = False) -> Result:
    """Simulate a strategy (Policy, Basket, Sleeve or list of sleeves) from close i0 (the book starts at 1.0 in cash)
    to close i1 (everything is sold at the last valid close of each fund on or before i1).

    Order at each session t: (1) exits at the open or intraday (take-profit, gap fills, stops at the next open,
    ruin) are sold, the proceeds credited to cash at the close; (2) positions are valued at the close; (3) exits at
    the close (stop, time, signal, end) are sold; (4) entries at the close buy their target weight of the
    pre-trade book, 'rebalance' sleeves on schedule days are brought to target when outside the band; (5) the caps
    are applied to purchases (and on schedule days to every position); (6) purchases are cut if cash would go
    negative (no margin). Between event sessions units are constant and the book is valued in one vector step."""
    t_start = time.perf_counter()
    sleeves = as_sleeves(strategy, m)
    if not sleeves:
        raise ValueError("no sleeves")
    i0, i1 = m.window(start, end)
    if not m.synthetic:
        guard.window_allowed(m.dates[i1], live_forward=live_forward)
    S = len(sleeves)
    F = len(m.fund_names)
    fidx = np.array([m.fund_index(s.fund) for s in sleeves], int)
    k = m.cost[fidx] * book.cost_mult
    lev_s = m.lev[fidx]
    lag = int(book.exec_lag)
    tr = [sleeve_trades(m, s, i0, i1, lag) for s in sleeves]
    want = np.column_stack([_shift(np.nan_to_num(np.asarray(s.target, float), nan=0.0), lag, 0.0)
                            if s.trades is None else np.zeros(m.n) for s in sleeves])
    rb_s = np.array([s.hold == "rebalance" and s.trades is None for s in sleeves])
    if rb_s.any() and book.schedule == "none":
        raise ValueError("'rebalance' sleeves need a rebalancing schedule (Book.schedule daily/weekly/monthly/...)")
    ent, exo, exc = {}, {}, {}
    for s, df in enumerate(tr):
        E_ = df["entry_i"].to_numpy(int)
        X_ = df["exit_i"].to_numpy(int)
        Wh = df["when"].to_numpy()
        for j in range(len(df)):
            ent.setdefault(int(E_[j]), []).append((s, j))
            (exo if Wh[j] != "close" else exc).setdefault(int(X_[j]), []).append((s, j))
    sched = schedule_mask(m.dates, book.schedule)
    use_sched = bool(rb_s.any()) or _trims_can_bind(book, lev_s)     # schedule days matter only then
    reb_days = set(np.flatnonzero(sched[i0:i1 + 1]) + i0) if use_sched else set()
    events = sorted(set(ent) | set(exo) | set(exc) | reb_days | {i0, i1})
    nd = i1 - i0 + 1
    bv = np.zeros(nd)
    W = np.zeros((nd, F))
    tov = np.zeros(nd)
    cst = np.zeros(nd)
    alloc = [np.zeros(len(df)) for df in tr]
    u = np.zeros(S)
    cash_u = 1.0 / m.G[i0]
    entry_w = np.zeros(S)
    in_pos = np.zeros(S, bool)
    Cv, Cf = m.Cv, m.C
    exit_px = [df["exit_px"].to_numpy(float) for df in tr]
    wts = [df["weight"].to_numpy(float) for df in tr]
    prev = None
    ruined_at = -1
    for t in events:
        if prev is not None and t - prev > 1:
            seg = slice(prev + 1, t)
            Uf = np.bincount(fidx, weights=u, minlength=F)
            pv = Cv[seg] * Uf
            vals = pv.sum(axis=1) + cash_u * m.G[seg]
            bv[prev + 1 - i0:t - i0] = vals
            with np.errstate(divide="ignore", invalid="ignore"):
                W[prev + 1 - i0:t - i0] = np.where(vals[:, None] > 0, pv / vals[:, None], 0.0)
        cash_v = cash_u * m.G[t]
        traded = 0.0
        cost_v = 0.0
        for s, j in exo.get(t, ()):
            val = u[s] * exit_px[s][j]
            cost_v += val * k[s]
            cash_v += val * (1.0 - k[s])
            traded += val
            u[s] = 0.0
            in_pos[s] = False
        V = u * Cv[t, fidx]
        B_pre = float(V.sum() + cash_v)                     # the book at the close before any close trade
        for s, j in exc.get(t, ()):
            val = u[s] * exit_px[s][j]
            cost_v += val * k[s]
            cash_v += val * (1.0 - k[s])
            traded += val
            V[s] = 0.0
            u[s] = 0.0
            in_pos[s] = False
        B = float(V.sum() + cash_v)
        if B <= 0:                                           # ruin: nothing left (all-in on a fund that died)
            bv[t - i0:] = 0.0
            tov[t - i0] = traded / B_pre if B_pre > 0 else 0.0
            ruined_at = t
            prev = None
            break
        w_cur = V / B
        dsr = w_cur.copy()
        buy = np.zeros(S, bool)
        trade_mask = np.zeros(S, bool)
        entering = ent.get(t, ())
        for s, j in entering:
            dsr[s] = wts[s][j]
            buy[s] = True
            trade_mask[s] = True
            in_pos[s] = True
            entry_w[s] = wts[s][j]
        is_reb = t in reb_days
        if is_reb:
            ent_s = {s for s, _ in entering}
            for s in np.flatnonzero(rb_s & in_pos):
                if s in ent_s or not m.valid[t, fidx[s]]:
                    continue
                tg = want[t, s] if want[t, s] > 0 else entry_w[s]
                if abs(w_cur[s] - tg) > book.band + 1e-12:
                    dsr[s] = tg
                    buy[s] = tg > w_cur[s]
                    trade_mask[s] = True
        dsr = _apply_caps(dsr, w_cur, buy, fidx, lev_s, book, trim=is_reb and book.trim_on_rebalance)
        trade_mask |= np.abs(dsr - w_cur) > 1e-15
        Vn = np.where(trade_mask, dsr * B, V)
        delta = Vn - V
        c_tr = float(np.abs(delta) @ k)
        cash_n = cash_v - float(delta.sum()) - c_tr
        if cash_n < -1e-12 * B:
            bsel = delta > 0
            per = float((delta[bsel] * (1.0 + k[bsel])).sum())
            alpha = max(0.0, 1.0 + cash_n / per) if per > 0 else 0.0
            delta = np.where(bsel, delta * alpha, delta)
            Vn = V + delta
            c_tr = float(np.abs(delta) @ k)
            cash_n = cash_v - float(delta.sum()) - c_tr
        if abs(cash_n) <= _DUST * B:                        # the rounding left by an all-in purchase is no cash: a
            cash_n = 0.0                                     # fund that then dies takes the book to 0 (a ruin)
        cash_n = max(cash_n, 0.0) if cash_n > -1e-9 * B else cash_n
        traded += float(np.abs(delta).sum())
        cost_v += c_tr
        px = np.where(trade_mask, Cv[t, fidx], 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(trade_mask, np.where(px > 0, Vn / px, 0.0), u)
        for s, j in entering:
            alloc[s][j] = Vn[s] / B
        cash_u = cash_n / m.G[t]
        bt = float(Vn.sum() + cash_n)
        bv[t - i0] = bt
        if bt > 0:
            W[t - i0] = np.bincount(fidx, weights=Vn, minlength=F) / bt
        tov[t - i0] = traded / B_pre
        cst[t - i0] = cost_v / B_pre
        prev = t
    with np.errstate(divide="ignore", invalid="ignore"):
        lb = np.log(np.maximum(bv, 0.0))
        lr = np.diff(np.r_[0.0, lb])
    lr = np.where(np.isnan(lr), 0.0, lr)                    # after a ruin: -inf on the day, 0 afterwards
    lr_days = lr[1:].copy()
    lr_days[0] += lr[0]
    held_w = W[:-1].sum(axis=1)
    held = (W[:-1] * np.abs(m.lev)).sum(axis=1)
    trades = pd.concat(tr, ignore_index=True) if any(len(x) for x in tr) else pd.DataFrame(columns=TRADE_COLUMNS)
    if len(trades):
        trades["alloc"] = np.concatenate(alloc)
        kk = np.repeat(k, [len(x) for x in tr])
        trades["cost"] = kk
        trades["net"] = trades["exit_px"] * (1 - kk) / (trades["entry_px"] * (1 + kk)) - 1.0
        with np.errstate(divide="ignore"):
            trades["log_net"] = np.log(np.maximum(1.0 + trades["net"].to_numpy(float), 0.0))
        trades["hold"] = trades["exit_i"] - trades["entry_i"]
        trades["entry_date"] = m.dates[trades["entry_i"].to_numpy(int)]
        trades["exit_date"] = m.dates[trades["exit_i"].to_numpy(int)]
    params = {"book": book.spec(), "start": str(m.dates[i0].date()), "end": str(m.dates[i1].date()),
              "sleeves": [s.name for s in sleeves]}
    return Result(dates=m.dates[i0:i1 + 1], book=bv, lr=lr_days, w=W, held=held, held_w=held_w, turnover=tov,
                  cost=cst, cash_lr=np.log1p(m.cash_r[i0 + 1:i1 + 1]), trades=trades, funds=list(m.fund_names),
                  lev=m.lev.copy(), i0=i0, i1=i1, params=params, cfg=book, seconds=time.perf_counter() - t_start,
                  ruined_at=ruined_at)


# =====================================================================================================================
# 7. Controls
# =====================================================================================================================

def scheduled_sleeve(name: str, fund: str, entries, exits, weights=1.0, n: int = 0) -> Sleeve:
    """A sleeve with explicit trades: buy at the close of each entry session, sell at the close of the matching exit
    session (controls)."""
    e = np.asarray(entries, int)
    x = np.asarray(exits, int)
    w = np.broadcast_to(np.asarray(weights, float), e.shape).copy()
    o = np.argsort(e, kind="stable")
    tr = pd.DataFrame({"entry_i": e[o], "exit_i": x[o], "weight": w[o]})
    return Sleeve(name, fund, np.zeros(max(n, 1)), ExitSpec(signal_exit=False), "drift", tr)


def control_hold(m: Market, funds: dict, start=None, end=None, *, schedule: str = "none", band: float = 0.0,
                 book: Book | None = None) -> Result:
    """Hold funds at fixed weights from the first close to the last: name -> weight. schedule 'none' lets the
    weights drift (buy and hold); another schedule rebalances them (a constant mix)."""
    hold = "drift" if schedule == "none" else "rebalance"
    sl = [Sleeve(f"hold:{f}", f, np.full(m.n, float(w)), ExitSpec(signal_exit=False), hold)
          for f, w in funds.items()]
    bk = book or Book()
    bk = dataclasses.replace(bk, schedule=schedule, band=band, exec_lag=0)
    return run(m, sl, bk, start, end)


def control_hold_fund(m: Market, res: Result, *, schedule: str = "none", funds=None) -> Result:
    """The same-leverage fund(s) held throughout: every fund the strategy traded (or `funds`), at equal weights
    summing to the book's weight cap, each at most the per-fund cap, bought at the first close of the window and
    held to the last (schedule 'none': buy and hold; another schedule rebalances to those weights)."""
    used = list(funds) if funds is not None else (list(dict.fromkeys(res.trades["fund"])) if len(res.trades)
                                                  else [])
    if not used:
        used = [res.funds[int(np.argmax(res.w.sum(axis=0)))]]
    bk = res.caps()
    w = min(bk.weight_cap / len(used), bk.fund_cap)
    if math.isfinite(bk.exposure_cap):
        w = min(w, bk.exposure_cap / float(sum(abs(m.lev[m.fund_index(f)]) for f in used)))
    return control_hold(m, {f: w for f in used}, res.dates[0], res.dates[-1], schedule=schedule, book=bk)


def constant_mix_weights(res: Result) -> dict:
    """Average weight per fund carried over the sessions of a run (zero periods included)."""
    avg = res.w[:-1].mean(axis=0)
    return {f: float(a) for f, a in zip(res.funds, avg) if a > 0}


def control_constant_mix(m: Market, res: Result, *, schedule: str = "daily", band: float = 0.0) -> Result:
    """A constant mix with the strategy's average weight in each fund (its average exposure), rebalanced on the
    schedule (daily by default: a constant-leverage book)."""
    wts = constant_mix_weights(res)
    if not wts:
        wts = {res.funds[0]: 0.0}
    return control_hold(m, wts, res.dates[0], res.dates[-1], schedule=schedule, band=band, book=res.caps())


def _place_random(rng, holds: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Entries of len(holds) non-overlapping trades with the given holding times (in the given order), placed
    uniformly at random in sessions lo..hi (an exit may share a session with the next entry)."""
    M = len(holds)
    free = (hi - lo) - int(holds.sum())
    if free < 0:
        raise ValueError("the holding times do not fit in the window")
    p = np.sort(rng.choice(free + M, size=M, replace=False))
    return lo + p - np.arange(M) + np.r_[0, np.cumsum(holds)[:-1]]


def random_entry_schedules(rng, holds, weights, lo: int, hi: int, n_draws: int) -> tuple:
    """n_draws schedules: each draw permutes the (hold, weight) pairs and places them at random; returns (entries,
    exits, weights), each n_draws x M."""
    holds = np.asarray(holds, int)
    weights = np.asarray(weights, float)
    M = len(holds)
    E = np.zeros((n_draws, M), int)
    X = np.zeros((n_draws, M), int)
    Wd = np.zeros((n_draws, M))
    for d in range(n_draws):
        o = rng.permutation(M)
        e = _place_random(rng, holds[o], lo, hi)
        E[d], X[d], Wd[d] = e, e + holds[o], weights[o]
    return E, X, Wd


def drift_book_lr(m: Market, fund: str, E, X, Wd, i0: int, i1: int, cost: float) -> np.ndarray:
    """Daily log returns (draws x sessions i0+1..i1) of a one-fund book that buys weight w of the book at the close
    of each entry (cost per side `cost`), lets it drift, sells at the close of each exit and holds cash (T-bill)
    otherwise; the same accounting as run() for scheduled trades, vectorized across draws. E, X, Wd: draws x M,
    each row sorted, non-overlapping."""
    E = np.atleast_2d(np.asarray(E, int))
    X = np.atleast_2d(np.asarray(X, int))
    Wd = np.atleast_2d(np.asarray(Wd, float))
    D, M = E.shape
    f = m.fund_index(fund)
    P = m.Cv[:, f]
    Gc = m.G
    t = np.arange(i0, i1 + 1)
    logG = np.log(Gc[t] / Gc[i0])
    if M == 0:
        lb = np.broadcast_to(logG, (D, len(t)))
        return np.diff(lb, axis=1)
    w = np.minimum(Wd, 1.0 / (1.0 + cost))
    cs = 1.0 - w * (1.0 + cost)                                          # cash share left after the purchase
    cs = np.where(cs <= _DUST, 0.0, cs)                                  # rounding dust: none, as in run()
    rho = P[X] / P[E]
    g = Gc[X] / Gc[E]
    Mlt = w * rho * (1.0 - cost) + cs * g
    with np.errstate(divide="ignore"):
        exc = np.log(np.maximum(Mlt, 0.0)) - np.log(g)
    cum = np.cumsum(exc, axis=1)
    big = (i1 + 2)
    off = (np.arange(D) * big)[:, None]
    Ef = (E + off).ravel()
    Xf = (X + off).ravel()
    tq = (t[None, :] + off).ravel()
    jin = np.searchsorted(Ef, tq, side="right") - 1                     # last entry <= t (flattened)
    ncomp = np.searchsorted(Xf, tq, side="right")                        # exits <= t (flattened)
    row = np.repeat(np.arange(D), len(t))
    base = row * M
    jin_r = jin - base                                                   # index within the row (-1: none)
    nc_r = ncomp - base
    cumf = np.c_[np.zeros(D), cum]
    comp = cumf[row, np.clip(nc_r, 0, M)]
    tt = np.tile(t, D)
    inside = (jin_r >= 0) & (jin_r < M)
    jj = np.clip(jin_r, 0, M - 1)
    e_ = E[row, jj]
    x_ = X[row, jj]
    w_ = w[row, jj]
    cs_ = cs[row, jj]
    inside &= (tt >= e_) & (tt < x_)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = w_ * P[tt] / P[e_] + cs_ * Gc[tt] / Gc[e_]
        term = np.where(inside, np.log(np.maximum(val, 0.0)) - np.log(Gc[tt] / Gc[e_]), 0.0)
    lb = logG[None, :] + (comp + term).reshape(D, len(t))          # log book at each close i0..i1 (from 1)
    with np.errstate(invalid="ignore"):
        out = np.diff(lb, axis=1)
    out[:, 0] += lb[:, 0]                                             # the opening cost, as in run()
    nan = np.isnan(out)
    if (nan & ~(np.cumsum(np.isneginf(out), axis=1) > 0)).any():
        raise ValueError("drift_book_lr: an undefined book value before any ruin (an entry without a price?)")
    return np.where(nan, 0.0, out)                                    # after a ruin: -inf on the day, 0 after (run())


def _alloc(t: pd.DataFrame) -> np.ndarray:
    """The weight each trade actually got at entry (after the book's caps), else its target weight."""
    return (t["alloc"] if "alloc" in t.columns else t["weight"]).to_numpy(float)


def _last_tradable(m: Market, f: int, lo: int, hi: int) -> int:
    """The last session a replayed trade on fund f may use in [lo, hi]: hi, the fund's last close, or the session
    it dies on (worth zero: a position still open there is lost, and nothing can be bought after it)."""
    last = min(int(hi), int(m.last_known[f]))
    d = np.flatnonzero(m.dead[lo:last + 1, f]) if last >= lo else np.array([], int)
    return lo + int(d[0]) if len(d) else last


def control_random_entries(m: Market, res: Result, *, n_draws: int = 200, seed: int = SEED,
                           vectorized: bool | None = None) -> dict:
    """Random entries with the strategy's time in market and holding-time distribution: for each sleeve, its trades'
    holding times (and entry weights) are permuted and placed at random, non-overlapping, inside the fund's sessions
    of the window that can be traded (from its first valid close to the last close, or to the session it dies on:
    a draw still holding it there is lost, as the strategy would be), and exited by time; seeded. Each draw trades
    under the strategy's book (res.caps(): caps, schedule, band). One-sleeve strategies whose book cannot trim a
    position use the vectorized evaluator (drift_book_lr, equal to run()); others run() per draw (vectorized=True
    where trims can bind raises). Returns the draws' daily log returns (draws x sessions), each draw's annualized
    log growth (-inf for a ruined draw), their mean, the strategy's growth and its upper-tail p-value (share of draws
    at or above it, with the +1 correction), and whether the vectorized evaluator was used."""
    rng = np.random.default_rng(seed)
    tr = res.trades
    i0, i1 = res.i0, res.i1
    k_mult = float(res.cfg.cost_mult)
    sleeves = list(dict.fromkeys(tr["sleeve"])) if len(tr) else []
    g_s = float(np.mean(res.lr) * TRADING_DAYS)
    if not sleeves:
        lr = np.tile(res.cash_lr, (n_draws, 1))
        gd = lr.mean(axis=1) * TRADING_DAYS
        return {"lr": lr, "growth": gd, "mean_growth": float(gd.mean()), "strategy_growth": g_s,
                "p_value": float((1 + np.sum(gd >= g_s)) / (n_draws + 1)), "n_draws": n_draws, "vectorized": False,
                "time_in_market": 0.0}
    plans = []
    for sname in sleeves:
        t_ = tr[tr["sleeve"] == sname]
        fund = t_["fund"].iat[0]
        f = m.fund_index(fund)
        lo = max(i0, int(m.first_valid[f]))
        hi = _last_tradable(m, f, lo, i1)
        holds = (t_["exit_i"] - t_["entry_i"]).to_numpy(int)
        E, X, Wd = random_entry_schedules(rng, holds, _alloc(t_), lo, hi, n_draws)
        plans.append((sname, fund, E, X, Wd, float(m.cost[f] * k_mult)))
    bk = res.caps()
    safe = len(plans) == 1 and not _trims_can_bind(bk, [m.lev[m.fund_index(p[1])] for p in plans])
    if vectorized and not safe:
        raise ValueError("the vectorized evaluator replays one fund without trims; this run has "
                         + ("several sleeves" if len(plans) != 1 else f"a '{bk.schedule}' schedule whose caps can trim"))
    vec = safe if vectorized is None else bool(vectorized)
    if vec:
        _, fund, E, X, Wd, c = plans[0]
        lr = drift_book_lr(m, fund, E, X, Wd, i0, i1, c)
    else:
        lr = np.zeros((n_draws, i1 - i0))
        for d in range(n_draws):
            sl = [scheduled_sleeve(f"rand:{p[0]}", p[1], p[2][d], p[3][d], p[4][d], m.n) for p in plans]
            lr[d] = run(m, sl, bk, m.dates[i0], m.dates[i1]).lr
    with np.errstate(invalid="ignore"):
        gd = lr.mean(axis=1) * TRADING_DAYS
    return {"lr": lr, "growth": gd, "mean_growth": float(gd.mean()), "strategy_growth": g_s,
            "p_value": float((1 + np.sum(gd >= g_s)) / (n_draws + 1)), "n_draws": n_draws, "vectorized": vec,
            "time_in_market": float(np.mean([p[3].sum(axis=1).mean() - p[2].sum(axis=1).mean() for p in plans])
                                    / max(i1 - i0, 1))}


def _skip_schedule(e, w, T: int, last: int) -> tuple:
    """The 'skip' time-exit schedule: entries e (sorted) exited at min(e + T, last); an entry before the previous
    kept exit is dropped (an exit and the next entry may share a session). Returns kept (entries, exits, weights)."""
    x = np.minimum(e + int(T), int(last))
    idx, j, n = [], 0, len(e)
    while j < n:
        if x[j] > e[j]:
            idx.append(j)
            j = int(np.searchsorted(e, x[j], side="left"))        # the first entry at or after this exit
        else:
            j += 1
    idx = np.asarray(idx, int)
    return e[idx], x[idx], np.asarray(w, float)[idx]


def _time_exit_held(e, w, T: int, last: int, overlap: str) -> float:
    """Sum of weight x sessions held by a time-exit schedule."""
    if overlap == "skip":
        ke, kx, kw = _skip_schedule(e, w, T, last)
        return float(np.sum(kw * (kx - ke)))
    return float(np.sum(np.asarray(w, float) * np.maximum(np.minimum(e + int(T), int(last)) - e, 0)))


def _matched_T(e, w, held: float, last: int, overlap: str, max_hold: int) -> int:
    """The integer T (1 .. 4 x the longest hold + 20) whose time-exit schedule holds the market closest to `held`
    (sum of weight x sessions; ties: the smaller T). Under 'skip' the held time is not monotone in T, so all are
    tried."""
    top = int(max(1, min(int(last) - int(np.min(e)), 4 * int(max_hold) + 20)))
    best_d, best_T = math.inf, 1
    for T in range(1, top + 1):
        d = abs(_time_exit_held(e, w, T, last, overlap) - held)
        if d < best_d - 1e-9:
            best_d, best_T = d, T
    return best_T


def control_time_exit(m: Market, res: Result, T: int | str | None = "match", *, overlap: str = "skip") -> Result:
    """The strategy's own entries (sessions and the weights they got), each exited by time T sessions later, capped
    at the fund's last close in the window or the session it dies on, traded under the strategy's book
    (res.caps()). T: 'match' (default) picks, per sleeve, the integer T whose schedule holds the market as much as
    the strategy did (sum of entry weight x sessions held, the closest); None the rounded mean holding time of the
    strategy's trades (Wald's T for one trade: under 'skip' it holds the market less than the strategy, so the
    excess over it mixes the exit rule with exposure: review F2); or an int. overlap 'skip' drops an entry that
    falls before the previous control exit; 'stack' gives overlapping trades extra slots (sleeves) on the same fund.
    The result's params['time_exit'] holds T per sleeve and the held sums of the strategy and of the schedule."""
    if overlap not in ("skip", "stack"):
        raise ValueError("overlap must be 'skip' or 'stack'")
    if isinstance(T, str) and T != "match":
        raise ValueError("T must be 'match', None or an int >= 1")
    tr = res.trades
    bk = res.caps()
    info = {"T": {}, "overlap": overlap, "match": isinstance(T, str), "held_strategy": 0.0, "held_control": 0.0}
    if not len(tr):
        r = run(m, [scheduled_sleeve("time:none", res.funds[0], [], [], 1.0, m.n)], bk, res.dates[0],
                res.dates[-1])
        r.params["time_exit"] = info
        return r
    if T is None:
        T_all = max(1, int(round(float((tr["exit_i"] - tr["entry_i"]).mean()))))
    elif isinstance(T, str):
        T_all = None
    else:
        T_all = int(T)
        if T_all < 1:
            raise ValueError("T must be >= 1")
    out = []
    for sname, t_ in tr.groupby("sleeve", sort=False):
        t_ = t_.sort_values("entry_i", kind="stable")
        fund = t_["fund"].iat[0]
        f = m.fund_index(fund)
        e = t_["entry_i"].to_numpy(int)
        w = _alloc(t_)
        h = t_["exit_i"].to_numpy(int) - e
        last = _last_tradable(m, f, int(e.min()), res.i1)
        held = float(np.sum(w * h))
        Tq = T_all if T_all is not None else _matched_T(e, w, held, last, overlap, int(h.max()))
        info["T"][str(sname)] = int(Tq)
        info["held_strategy"] += held
        info["held_control"] += _time_exit_held(e, w, Tq, last, overlap)
        if overlap == "skip":
            ke, kx, kw = _skip_schedule(e, w, Tq, last)
            out.append(scheduled_sleeve(f"time:{sname}", fund, ke, kx, kw, m.n))
        else:
            x = np.minimum(e + int(Tq), last)
            keep = x > e
            slots = []
            for a, b, c in zip(e[keep], x[keep], w[keep]):
                for sl in slots:
                    if a >= sl[-1][1]:
                        sl.append((a, b, c))
                        break
                else:
                    slots.append([(a, b, c)])
            for q, sl in enumerate(slots):
                a_, b_, c_ = zip(*sl)
                out.append(scheduled_sleeve(f"time:{sname}:{q}", fund, a_, b_, c_, m.n))
    r = run(m, out, bk, res.dates[0], res.dates[-1])
    r.params["time_exit"] = info
    return r


def trade_time_exit(m: Market, trades: pd.DataFrame, T=None, cost_mult: float = 1.0) -> np.ndarray:
    """Per-trade control: each trade's entry exited by time at the close of entry + T (an int, or per-trade holds
    when T is an array; default: the trade's own holding time, the levered study's C1), net of costs, capped at
    the fund's last valid session. Returns net simple returns aligned with `trades`."""
    out = np.empty(len(trades))
    holds = (trades["exit_i"] - trades["entry_i"]).to_numpy(int) if T is None else np.broadcast_to(
        np.asarray(T, int), (len(trades),))
    for n_, (fund, e, h) in enumerate(zip(trades["fund"], trades["entry_i"].to_numpy(int), holds)):
        f = m.fund_index(fund)
        x = min(e + int(h), _last_tradable(m, f, int(e), m.n - 1))
        kk = m.cost[f] * cost_mult
        out[n_] = m.Cv[x, f] * (1 - kk) / (m.Cv[e, f] * (1 + kk)) - 1.0
    return out


# =====================================================================================================================
# 8. Metrics
# =====================================================================================================================

def ann_log_growth(lr) -> float:
    lr = np.asarray(lr, float)
    return float(np.mean(lr) * TRADING_DAYS) if len(lr) else float("nan")


def ulcer_index(lr) -> float:
    """sqrt(mean(dd_t^2)), dd_t = V_t / max_{s <= t} V_s - 1 on the value path exp(cumsum(lr)) from 1 (a fraction:
    Martin's index divided by 100)."""
    lv = np.r_[0.0, np.cumsum(np.asarray(lr, float))]
    dd = np.exp(lv - np.maximum.accumulate(lv)) - 1.0
    return float(np.sqrt(np.mean(dd[1:] ** 2))) if len(dd) > 1 else 0.0


def drawdown_duration(lr) -> int:
    """Longest run of sessions spent below a previous peak."""
    lv = np.r_[0.0, np.cumsum(np.asarray(lr, float))]
    under = lv < np.maximum.accumulate(lv) - 1e-15
    best = cur = 0
    for u_ in under:
        cur = cur + 1 if u_ else 0
        best = max(best, cur)
    return int(best)


def calendar_years(lr, days) -> pd.DataFrame:
    """Per calendar year: sessions, log growth and simple return; partial first/last years are flagged."""
    s = pd.Series(np.asarray(lr, float), index=pd.DatetimeIndex(days))
    g = s.groupby(s.index.year)
    out = pd.DataFrame({"sessions": g.size(), "log": g.sum()})
    out["simple"] = np.expm1(out["log"])
    yrs = out.index.to_numpy()
    full = out["sessions"] >= 240
    out["partial"] = ~full
    out.index = yrs
    return out


def excess_stats(lr_s, lr_c, *, nw_lags: int = DEFAULT_NW_LAGS, block=DEFAULT_BLOCK, B: int = 2000,
                 seed: int = SEED, alpha: float = 0.05) -> dict:
    """Excess of a strategy over a control on the same sessions: annualized mean of the daily log difference, its
    Newey-West t (Bartlett, nw_lags), and a stationary-bootstrap (Politis and Romano 1994) percentile confidence
    interval of the annualized mean with mean block length `block` ('auto': Politis-White), its standard error and
    a one-sided bootstrap p-value of H0: excess <= 0."""
    return excess_stats_many(lr_s, {"c": lr_c}, nw_lags=nw_lags, block=block, B=B, seed=seed, alpha=alpha)["c"]


def excess_stats_many(lr_s, lr_cs: dict, *, nw_lags: int = DEFAULT_NW_LAGS, block=DEFAULT_BLOCK, B: int = 2000,
                      seed: int = SEED, alpha: float = 0.05) -> dict:
    """excess_stats of one strategy against several controls (name -> daily log returns on the same sessions). The
    controls share one set of stationary-bootstrap resamples (the resamples depend only on the seed, the number of
    sessions and the block length, so each entry is what a separate excess_stats call gives, for one draw instead
    of one per control). A control whose difference is not finite (a ruin) gets NaN statistics."""
    lr_s = np.asarray(lr_s, float)
    nan = float("nan")
    out, cols = {}, {}
    for k, lr_c in lr_cs.items():
        d = lr_s - np.asarray(lr_c, float)
        if np.all(np.isfinite(d)):
            cols[k] = d
        else:
            out[k] = {"excess_ann": nan, "nw_t": nan, "ci": [nan, nan], "n": int(len(d))}
    groups = [[k] for k in cols] if block == "auto" else ([list(cols)] if cols else [])
    for g in groups:
        D = np.column_stack([cols[k] for k in g])
        n = D.shape[0]
        blk = SPA.pw_block_length(D[:, 0]) if block == "auto" else float(block)
        bm_all = SPA.bootstrap_means(D, max(blk, 1.0), B, np.random.default_rng(seed)) * TRADING_DAYS
        for j, k in enumerate(g):
            d, bm = D[:, j], bm_all[:, j]
            lo, hi = np.quantile(bm, [alpha / 2, 1 - alpha / 2])
            m_hat = float(d.mean() * TRADING_DAYS)
            out[k] = {"excess_ann": m_hat, "nw_t": newey_west_t(d, nw_lags), "nw_lags": nw_lags,
                      "ci": [float(lo), float(hi)], "ci_level": 1 - alpha, "boot_se": float(bm.std(ddof=1)),
                      "block": blk, "B": B, "n": n,
                      # one-sided bootstrap p-value of H0: excess <= 0 (the centred bootstrap at or beyond the estimate)
                      "p_boot": float((1 + np.sum(bm - m_hat >= m_hat)) / (B + 1))}
    return {k: out[k] for k in lr_cs}


def summary(res: Result, *, nw_lags: int = DEFAULT_NW_LAGS) -> dict:
    """The strategy's own metrics (no control)."""
    lr = res.lr
    n = len(lr)
    years = n / TRADING_DAYS
    fin = np.all(np.isfinite(lr))
    x = np.expm1(lr) - np.expm1(res.cash_lr)
    cy = calendar_years(lr, res.days) if fin else None
    out = {"sessions": n, "years": years, "start": str(res.dates[0].date()), "end": str(res.dates[-1].date()),
           "ann_log_growth": ann_log_growth(lr) if fin else -math.inf,
           "terminal_per_10k": float(PER_STAKE * math.exp(np.sum(lr))) if fin else 0.0,
           "ruined": bool(not fin or res.book[-1] <= 0),
           "cash_ann_log_growth": ann_log_growth(res.cash_lr),
           "excess_over_cash_ann": ann_log_growth(lr - res.cash_lr) if fin else -math.inf,
           "sharpe": sharpe_lo(x, TRADING_DAYS) if fin else {}, "sharpe_hac": sharpe_se_hac(x, TRADING_DAYS, nw_lags)
           if fin else {},
           "max_drawdown": max_drawdown_log(lr) if fin else -1.0, "ulcer": ulcer_index(lr) if fin else 1.0,
           "longest_drawdown_sessions": drawdown_duration(lr) if fin else n,
           "time_in_market": float(np.mean(res.held_w > 1e-12)), "avg_weight": float(np.mean(res.held_w)),
           "avg_exposure": float(np.mean(res.held)),
           "turnover_ann": float(res.turnover.sum() / max(years, _EPS)),
           "cost_drag_ann": float(res.cost.sum() / max(years, _EPS))}
    if cy is not None and len(cy):
        full = cy[~cy["partial"]] if (~cy["partial"]).any() else cy
        out["worst_year"] = {"year": int(full["simple"].idxmin()), "simple": float(full["simple"].min()),
                             "partial_years_excluded": int(cy["partial"].sum())}
        out["by_year"] = {int(y): float(v) for y, v in cy["log"].items()}
    out["trades"] = trade_stats(res.trades)
    return out


def trade_stats(tr: pd.DataFrame) -> dict:
    """Per-trade statistics (net of costs): n, mean, median, hit rate, holding times, worst, exit reasons, the
    ambiguous same-day trades (stop or ruin taken although the take-profit was touched) and what the conservative
    order may have cost on those with proceeds (mean best_px / exit_px - 1), gap fills, ruins, stop slippage."""
    if tr is None or not len(tr):
        return {"n": 0}
    r = tr["net"].to_numpy(float)
    reasons = tr["reason"].value_counts()
    amb = tr["ambiguous"].astype(bool).to_numpy()
    ex = tr["exit_px"].to_numpy(float)
    best = tr["best_px"].to_numpy(float)
    ok = amb & (ex > 0)
    sh = tr["stop_hit"].astype(bool).to_numpy()
    return {"n": int(len(tr)), "mean_net": float(r.mean()), "median_net": float(np.median(r)),
            "hit_rate": float(np.mean(r > 0)), "mean_hold": float(tr["hold"].mean()),
            "median_hold": float(tr["hold"].median()), "worst_net": float(r.min()),
            "reasons": {str(k): int(v) for k, v in reasons.items()}, "ambiguous": int(amb.sum()),
            "ambiguous_ruin": int((amb & ~(ex > 0)).sum()),
            "gap_fills": int((tr["reason"] == "tp_gap").sum()), "ruin": int((tr["reason"] == "ruin").sum()),
            "ambiguous_upside_mean": float(np.mean(best[ok] / ex[ok] - 1.0)) if ok.any() else 0.0,
            "stop_slippage_mean": float(tr["slippage"].to_numpy(float)[sh].mean()) if sh.any() else 0.0}


def episode_table(trades: pd.DataFrame, window: int = 5) -> dict:
    """Independent episodes: trades whose entries fall within `window` sessions of an episode's first entry join it
    (non-chaining, research/levered/code/engine.py::episode_ids). Per episode: the mean net return of its trades
    (equal weights) and their mean log return. Over episodes: n, mean, median, share lost, worst, best, the t over
    episodes, and the mean with the most influential episode removed."""
    if trades is None or not len(trades):
        return {"n_episodes": 0, "episodes": pd.DataFrame()}
    ep = episode_ids(trades["entry_i"].to_numpy(int), window)
    t = trades.assign(episode=ep)
    g = t.groupby("episode")
    per = pd.DataFrame({"first_entry": g["entry_date"].min() if "entry_date" in t else g["entry_i"].min(),
                        "n_trades": g.size(), "mean_net": g["net"].mean(), "mean_log": g["log_net"].mean()})
    x = per["mean_net"].to_numpy(float)
    n = len(x)
    infl = int(np.argmax(np.abs(x - x.mean()))) if n else -1
    drop = np.delete(x, infl) if n > 1 else x
    return {"n_episodes": n, "mean": float(x.mean()), "median": float(np.median(x)),
            "share_lost": float(np.mean(x < 0)), "worst": float(x.min()), "best": float(x.max()),
            "t": t_stat(x), "mean_without_most_influential": float(drop.mean()) if len(drop) else float("nan"),
            "most_influential": str(per.index[infl]) if n else None, "episodes": per}


def tercile_cuts(x, start=None, end=None, dates=None, *, full_sample: bool = False) -> tuple:
    """The 1/3 and 2/3 quantiles of a series on a window of its sessions (pass `dates`; `end` defaults to DEV_END,
    so cut points never use HOLDOUT or LIVE values unless asked to), to be passed as fixed cut points to
    regime_labels_vol. Without dates it refuses (letf-engine-1.0 used the whole series: review F5) unless
    full_sample=True."""
    x = np.asarray(x, float)
    if dates is None:
        if not full_sample:
            raise ValueError("tercile_cuts needs the sessions (dates) of x: cut points are estimated on DEV only "
                             "(end defaults to DEV_END); pass full_sample=True to use the whole series")
    else:
        dts = pd.DatetimeIndex(dates)
        if len(dts) != len(x):
            raise ValueError("dates and x differ in length")
        end = guard.DEV_END if end is None else end
        sel = dts <= pd.Timestamp(end)
        if start is not None:
            sel &= dts >= pd.Timestamp(start)
        x = x[sel]
    q = np.nanquantile(x, [1 / 3, 2 / 3])
    return float(q[0]), float(q[1])


def regime_labels_vol(m: Market, res: Result, *, series: str | None = None, under: str | None = None,
                      cuts=(15.0, 25.0), n: int = 21, names=("calm", "mid", "volatile")) -> np.ndarray:
    """A label per session i0+1..i1 from the level at the PREVIOUS close (causal) of a volatility series (VIX) or
    of the underlying's n-session realized volatility (annualized, percent units when cuts look like percent),
    against the cut points (passed in; e.g. DEV terciles). Missing inputs give 'unknown'."""
    if series is not None:
        x = m.series[series]
    else:
        x = realized_vol(simple_returns(m.close_of(under)), n)
        if max(cuts) > 3:
            x = x * 100.0
    prev = x[res.i0:res.i1]
    lab = np.full(len(prev), "unknown", dtype=object)
    ok = np.isfinite(prev)
    b = np.searchsorted(np.asarray(cuts, float), prev[ok], side="right")
    lab[ok] = np.asarray(names, dtype=object)[b]
    return lab


def regime_labels_trend(m: Market, res: Result, under: str, n: int = 200) -> np.ndarray:
    """'up' / 'down' by the underlying's close against its n-session average at the previous close."""
    c = m.close_of(under)
    s = sma(c, n)
    prev_c, prev_s = c[res.i0:res.i1], s[res.i0:res.i1]
    lab = np.full(len(prev_c), "unknown", dtype=object)
    ok = np.isfinite(prev_s)
    lab[ok] = np.where(prev_c[ok] > prev_s[ok], "up", "down")
    return lab


def regime_labels_rate(m: Market, res: Result, *, cuts=None, change_sessions: int = 126,
                       names=("low", "mid", "high")) -> np.ndarray:
    """Rate regime at the previous close: by level against cut points (decimal), or, with cuts=None, 'rising' /
    'falling' by the change of the T-bill rate over change_sessions."""
    rf = m.rf
    prev = rf[res.i0:res.i1]
    lab = np.full(len(prev), "unknown", dtype=object)
    if cuts is not None:
        ok = np.isfinite(prev)
        lab[ok] = np.asarray(names, dtype=object)[np.searchsorted(np.asarray(cuts, float), prev[ok], side="right")]
        return lab
    ch = rf - _shift(rf, change_sessions, np.nan)
    pc = ch[res.i0:res.i1]
    ok = np.isfinite(pc)
    lab[ok] = np.where(pc[ok] > 0, "rising", "falling")
    return lab


def regime_split(lr_s, lr_c, labels, *, nw_lags: int = DEFAULT_NW_LAGS) -> pd.DataFrame:
    """Per label: sessions, annualized log growth of the strategy and of the control, the excess, and the
    Newey-West t of the excess on that label's sessions (concatenated)."""
    lr_s, lr_c = np.asarray(lr_s, float), np.asarray(lr_c, float)
    labels = np.asarray(labels, dtype=object)
    rows = []
    for lab in pd.unique(labels):
        sel = labels == lab
        d = lr_s[sel] - lr_c[sel]
        rows.append({"regime": lab, "sessions": int(sel.sum()), "strategy_ann": ann_log_growth(lr_s[sel]),
                     "control_ann": ann_log_growth(lr_c[sel]), "excess_ann": ann_log_growth(d),
                     "nw_t": newey_west_t(d, nw_lags) if sel.sum() > 3 else float("nan")})
    return pd.DataFrame(rows).set_index("regime")


# =====================================================================================================================
# 9. Multiple testing (imports, not copies)
# =====================================================================================================================

def dsr_from_moments(sr: float, T: int, skew: float, kurt: float, sr0: float) -> float:
    """Deflated / probabilistic Sharpe ratio from moments (Bailey and Lopez de Prado 2014): Phi((SR - SR0) sqrt(T - 1)
    / sqrt(1 - skew SR + (kurt - 1)/4 SR^2)); SR and SR0 per period, kurt not in excess."""
    from scipy.stats import norm
    den = math.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr, 1e-12))
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / den))


def expected_max_sharpe(sr_sd: float, K: float) -> float:
    return MT.expected_max_sharpe(sr_sd, K)


def deflated_sharpe(x, sr_trials, K: float) -> dict:
    """DSR of daily series x against the expected maximum of K null trials whose Sharpe ratios vary like
    sr_trials (src/fearsignal/trading/multitest.py)."""
    return MT.deflated_sharpe(np.asarray(x, float), np.asarray(sr_trials, float), K)


def pbo(M, S: int = 16) -> dict:
    """Probability of backtest overfitting by CSCV on a sessions x trials matrix (multitest.pbo_cscv)."""
    return MT.pbo_cscv(np.asarray(M, float), S)


def reality_check(D, *, block: float = DEFAULT_BLOCK, B: int = 2000, seed: int = SEED, variance: str = "sb",
                  names=None) -> dict:
    """White's (2000) Reality Check and Hansen's (2005) SPA on a sessions x candidates matrix of daily excess log
    returns over the benchmark (positive = candidate better), with the stationary bootstrap (src/fearsignal/spa.py):
    p_white = SPA_u, p_spa = SPA_c (consistent), p_spa_lower = SPA_l."""
    r = SPA.spa(np.asarray(D, float), block=block, B=B, variance=variance, seed=seed, names=names)
    return {"p_white": r["p_u"], "p_spa": r["p_c"], "p_spa_lower": r["p_l"], "T": r["T"],
            "t": np.asarray(r["t"]).tolist(), "n": r["n"], "K": r["K"], "block": block, "B": B}


def stepm(M, *, alpha: float = 0.10, block: float = DEFAULT_BLOCK, B: int = 2000, seed: int = SEED) -> dict:
    return MT.stepm(np.asarray(M, float), alpha=alpha, block=block, B=B, seed=seed)


# =====================================================================================================================
# 10. Trial registry
# =====================================================================================================================

def spec_hash(spec) -> str:
    """sha256 (16 hex) of the canonical JSON of a spec."""
    s = json.dumps(_jsonable(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def register_trial(record: dict, path: str | None = None) -> str:
    """Append one JSON line to the registry (default research/fy/results/trials.jsonl); returns the path."""
    path = REGISTRY_PATH if path is None else path
    for kk in ("timestamp", "spec_hash", "family", "variant", "window", "metrics"):
        if kk not in record:
            raise ValueError(f"a trial record needs {kk!r}")
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    line = json.dumps(_jsonable(record), sort_keys=True)
    with open(path, "a") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path


def read_registry(path: str | None = None) -> list:
    path = REGISTRY_PATH if path is None else path
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(x) for x in fh if x.strip()]


def count_trials(path: str | None = None, *, family: str | None = None, window: str | None = "DEV",
                 distinct: bool = True) -> int:
    """K: the number of trials in the registry (distinct spec hashes by default), optionally for one family and
    one window."""
    recs = [r for r in read_registry(path) if (family is None or r.get("family") == family)
            and (window is None or r.get("window") == window)]
    return len({r["spec_hash"] for r in recs}) if distinct else len(recs)


def _check_trial_window(m: Market, i0: int, i1: int, window: str, live_forward: bool) -> None:
    a, b = m.dates[i0], m.dates[i1]
    if window == "SYNTH":
        if not m.synthetic:
            raise ValueError("window 'SYNTH' is for synthetic markets only")
        return
    if m.synthetic:
        raise ValueError("a synthetic market can only be registered under window 'SYNTH'")
    if window == "DEV":
        if a < guard.DEV_START or b > guard.DEV_END:
            raise ValueError(f"window DEV is {guard.DEV_START.date()}..{guard.DEV_END.date()}; got {a.date()}..{b.date()}")
    elif window == "HOLDOUT":
        if a < guard.HO_START or b > guard.HO_END:
            raise ValueError("window HOLDOUT dates out of range")
        guard.window_allowed(b)
    elif window == "LIVE":
        if a <= guard.HO_END:
            raise ValueError("window LIVE starts after HO_END")
        guard.window_allowed(b, live_forward=live_forward)
    else:
        raise ValueError("window must be DEV, HOLDOUT, LIVE or SYNTH")


def headline(met: dict) -> dict:
    """The flat numbers of a metrics dict that go into the registry. 'sharpe' is annualized; 'sharpe_daily' is per
    session (the units deflated_sharpe's sr_trials and expected_max_sharpe need)."""
    s = met["strategy"]
    out = {k: s.get(k) for k in ("ann_log_growth", "terminal_per_10k", "max_drawdown", "ulcer", "time_in_market",
                                 "avg_exposure", "turnover_ann", "cost_drag_ann", "excess_over_cash_ann", "ruined")}
    out["sharpe"] = s.get("sharpe", {}).get("sr")                # annualized (x sqrt(252))
    out["sharpe_se"] = s.get("sharpe", {}).get("se")
    out["sharpe_daily"] = s.get("sharpe", {}).get("sr_period")    # per session: what deflated_sharpe's sr_trials need
    out["sessions"] = s.get("sessions")
    out["worst_year"] = s.get("worst_year", {}).get("simple")
    out["n_trades"] = s.get("trades", {}).get("n", 0)
    out["ann_log_growth_2x_cost"] = met.get("cost_2x", {}).get("ann_log_growth")
    for name, c in met.get("controls", {}).items():
        out[f"excess_vs_{name}"] = c.get("excess_ann")
        out[f"nw_t_vs_{name}"] = c.get("nw_t")
        if "p_value" in c:
            out[f"p_vs_{name}"] = c["p_value"]
    ep = met.get("episodes", {})
    out["n_episodes"] = ep.get("n_episodes")
    out["episode_t"] = ep.get("t")
    return out


DEFAULT_CONTROLS = ("hold_fund", "constant_mix", "random", "time_exit")


def _evaluate(m: Market, strategy, book: Book, start=None, end=None, *, controls=DEFAULT_CONTROLS,
              one_x: str | None = None, n_draws: int = 200, seed: int = SEED, nw_lags: int = DEFAULT_NW_LAGS,
              block=DEFAULT_BLOCK, B: int = 2000, episode_window: int = 5, regimes: dict | None = None,
              live_forward: bool = False) -> dict:
    """Run a strategy, its 2x-cost twin and the controls, and compute the metric suite. Private: every evaluation
    goes through evaluate_trial, which writes the registry line. one_x: the 1x vehicle of the buy-and-hold-1x
    control (a fund name of the market). regimes: name -> labels per session i0+1..i1, or a function (m, result) ->
    labels (regime_labels_*); each split compares the strategy with the 'hold_fund' control (cash without it)."""
    res = run(m, strategy, book, start, end, live_forward=live_forward)
    res2 = run(m, strategy, dataclasses.replace(book, cost_mult=book.cost_mult * 2.0), start, end,
               live_forward=live_forward)
    out = {"strategy": summary(res, nw_lags=nw_lags), "cost_2x": {"ann_log_growth": ann_log_growth(res2.lr)},
           "controls": {}, "result": res}
    out["cost_2x"]["delta"] = out["cost_2x"]["ann_log_growth"] - out["strategy"]["ann_log_growth"]
    ctl_res, ctl_lr, extra = {}, {}, {}
    for name in controls:
        if name == "hold_fund":
            c = control_hold_fund(m, res)
        elif name == "constant_mix":
            c = control_constant_mix(m, res)
        elif name == "time_exit":
            c = control_time_exit(m, res)
        elif name == "random":
            rnd = control_random_entries(m, res, n_draws=n_draws, seed=seed)
            ctl_res["random"] = rnd
            ctl_lr["random"] = rnd["lr"].mean(axis=0)          # the mean draw, session by session
            extra["random"] = {"p_value": rnd["p_value"], "mean_growth": rnd["mean_growth"], "n_draws": n_draws,
                               "vectorized": rnd["vectorized"], "time_in_market": rnd["time_in_market"]}
            continue
        else:
            raise ValueError(f"unknown control {name!r}")
        ctl_res[name], ctl_lr[name] = c, c.lr
        extra[name] = {"control_ann_log_growth": ann_log_growth(c.lr)}
        if name == "time_exit":                                # T matched to the strategy's time in market (F2)
            te = c.params["time_exit"]
            extra[name].update({"time_exit_T": te["T"], "time_in_market": float(np.mean(c.held_w > 1e-12)),
                                "strategy_time_in_market": float(np.mean(res.held_w > 1e-12)),
                                "held_ratio": te["held_control"] / te["held_strategy"] if te["held_strategy"] > 0
                                else float("nan")})
    if one_x is not None:
        c = control_hold(m, {one_x: 1.0}, res.dates[0], res.dates[-1])
        ctl_res["hold_1x"], ctl_lr["hold_1x"] = c, c.lr
        extra["hold_1x"] = {"control_ann_log_growth": ann_log_growth(c.lr)}
    stats = excess_stats_many(res.lr, ctl_lr, nw_lags=nw_lags, block=block, B=B, seed=seed)
    for name in ctl_lr:
        out["controls"][name] = {**stats[name], **extra[name]}
    out["episodes"] = episode_table(res.trades, episode_window)
    if regimes:
        base = ctl_res.get("hold_fund")
        base_lr = base.lr if base is not None else res.cash_lr
        out["regimes"] = {k: regime_split(res.lr, base_lr, v(m, res) if callable(v) else v, nw_lags=nw_lags)
                          for k, v in regimes.items()}
    out["control_results"] = ctl_res
    return out


def evaluate_trial(m: Market, strategy, book: Book, start=None, end=None, *, family: str, variant: str,
                   window: str, timestamp: str, registry_path: str | None = None, live_forward: bool = False,
                   **kw) -> dict:
    """Evaluate a strategy (run, 2x-cost run, controls, metrics; keyword arguments of _evaluate in **kw) and append
    one registry line: {timestamp (passed in by the caller), engine, spec_hash, family, variant, window, start,
    end, spec, eval, metrics (headline numbers)}. spec (and its hash) is the rule: the strategy and the book; the
    evaluation settings (controls, draws, seeds, block length) go to 'eval' and do not make a new trial. The window
    label must match the data: DEV dates within DEV, HOLDOUT only with the lock open, LIVE only live-forward, SYNTH
    only for synthetic markets."""
    pd.Timestamp(timestamp)                                     # must parse
    i0, i1 = m.window(start, end)
    _check_trial_window(m, i0, i1, window, live_forward)
    met = _evaluate(m, strategy, book, start, end, live_forward=live_forward, **kw)
    spec = {"strategy": strategy_spec(strategy), "book": book.spec()}
    ev = {k: _jsonable(v) for k, v in kw.items() if k != "regimes"}
    ev.setdefault("controls", list(DEFAULT_CONTROLS))
    rec = {"timestamp": str(timestamp), "engine": ENGINE_VERSION, "spec_hash": spec_hash(spec), "family": family,
           "variant": variant, "window": window, "start": str(m.dates[i0].date()), "end": str(m.dates[i1].date()),
           "spec": spec, "eval": ev, "metrics": headline(met)}
    met["registry"] = register_trial(rec, registry_path)
    met["record"] = rec
    return met


# =====================================================================================================================
# 11. Future-perturbation check
# =====================================================================================================================

def future_perturbation_check(strategy, m: Market, cuts=None, *, seed: int = SEED, scale: float = 0.3,
                              book: Book | None = None) -> dict:
    """Signals must never see the future: for each cut t, every price, rate and series value after t is changed at
    random (Market.perturbed); the targets of sessions 0..t must not change, and (with a book) neither may the
    entries the life cycle makes through t. Returns {'ok', 'violations': [(cut, sleeve, first differing session)]}."""
    rng = np.random.default_rng(seed)
    if cuts is None:
        cuts = sorted(set(np.linspace(m.n // 5, m.n - 2, 6).astype(int)))
    base = {s.name: s for s in as_sleeves(strategy, m)}
    bad = []
    for t in cuts:
        mp = m.perturbed(int(t), rng, scale)
        for s in as_sleeves(strategy, mp):
            a = np.asarray(base[s.name].target, float)[:t + 1]
            b = np.asarray(s.target, float)[:t + 1]
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            if not same.all():
                bad.append((int(t), s.name, int(np.argmin(same))))
                continue
            if book is not None and s.trades is None:
                lag = int(book.exec_lag)
                f = m.fund_index(s.fund)
                e1 = [r[0] for r in lifecycle(m.O[:, f], m.H[:, f], m.L[:, f], m.C[:, f], m.valid[:, f],
                                              _shift(base[s.name].target, lag, 0.0), s.exit, 0, m.n - 1) if r[0] <= t]
                e2 = [r[0] for r in lifecycle(mp.O[:, f], mp.H[:, f], mp.L[:, f], mp.C[:, f], mp.valid[:, f],
                                              _shift(s.target, lag, 0.0), s.exit, 0, mp.n - 1) if r[0] <= t]
                if e1 != e2:
                    bad.append((int(t), s.name, -1))
    return {"ok": not bad, "violations": bad, "cuts": [int(c) for c in cuts]}


# =====================================================================================================================
# 12. Synthetic markets (tests and power checks only)
# =====================================================================================================================

def bridge_extremes(a, b, var, rng) -> tuple:
    """Log high and log low of a Brownian bridge from a to b with variance `var` over the session (the maximum
    exactly: P(max >= h) = exp(-2 (h - a)(h - b) / var); the low drawn the same way, independently)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = np.broadcast_to(np.asarray(var, float), a.shape)
    u1 = rng.random(a.shape)
    u2 = rng.random(a.shape)
    hi = 0.5 * (a + b + np.sqrt((b - a) ** 2 - 2.0 * v * np.log(u1)))
    lo = 0.5 * (a + b - np.sqrt((b - a) ** 2 - 2.0 * v * np.log(u2)))
    return hi, lo


def bars_from_log_close(logc, rng, *, sigma_d: float, start="1990-01-02", s0: float = 100.0,
                        gap_share: float = 0.0, dates=None) -> pd.DataFrame:
    """Daily bars from a log-close path, as a Brownian motion observed at the open and the close: the open is the
    bridge from the previous close to the close at time share g = gap_share (overnight), i.e. prev + g (c - prev) +
    sqrt(g (1 - g)) sigma_d z, and the session runs as a Brownian bridge from the open to the close with variance
    (1 - g) sigma_d^2, whose high and low come from bridge_extremes. (Placing the open at exactly g of the day's
    move would make the rest of the day predictable from the open and bias any rule that trades at the open.)"""
    logc = np.asarray(logc, float)
    n = len(logc)
    lc = math.log(s0) + logc - logc[0]
    prev = np.r_[lc[0], lc[:-1]]
    g = float(gap_share)
    lo_ = prev + g * (lc - prev) + math.sqrt(g * (1.0 - g)) * sigma_d * rng.standard_normal(n)
    hi, lw = bridge_extremes(lo_, lc, (1.0 - g) * sigma_d ** 2, rng)
    hi[0] = lw[0] = lo_[0] = lc[0]
    if dates is None:
        dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "open": np.exp(lo_), "high": np.exp(hi),
                         "low": np.exp(lw), "close": np.exp(lc)})


def gbm_log_close(n: int, mu: float, sigma: float, rng) -> np.ndarray:
    """Log closes of GBM(mu, sigma) per year at daily steps (dt = 1/252), starting at 0."""
    z = rng.standard_normal(n - 1)
    return np.r_[0.0, np.cumsum((mu - 0.5 * sigma ** 2) / TRADING_DAYS + sigma / math.sqrt(TRADING_DAYS) * z)]


def ar_log_close(n: int, phi: float, sigma: float, mu: float, rng) -> np.ndarray:
    """Log closes whose daily log returns follow an AR(1): r_t = m + phi (r_{t-1} - m) + e_t, m = mu/252, the
    innovations scaled so the returns' sd is sigma/sqrt(252) (phi > 0 momentum, phi < 0 reversal)."""
    sd = sigma / math.sqrt(TRADING_DAYS) * math.sqrt(1 - phi * phi)
    e = rng.standard_normal(n - 1) * sd
    r = np.empty(n - 1)
    mm = mu / TRADING_DAYS
    prev = mm
    for i in range(n - 1):
        prev = mm + phi * (prev - mm) + e[i]
        r[i] = prev
    return np.r_[0.0, np.cumsum(r)]


def ou_log_close(n: int, phi: float, sigma: float, trend: float, rng) -> np.ndarray:
    """Log closes = trend x t / 252 + y_t with y an AR(1) in levels (y_t = phi y_{t-1} + e_t): mean reversion of the
    price around a trend (phi < 1); e_t has sd sigma/sqrt(252)."""
    e = rng.standard_normal(n) * sigma / math.sqrt(TRADING_DAYS)
    y = np.empty(n)
    y[0] = 0.0
    for i in range(1, n):
        y[i] = phi * y[i - 1] + e[i]
    return trend * np.arange(n) / TRADING_DAYS + y - y[0]
