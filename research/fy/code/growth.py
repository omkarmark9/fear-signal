"""Cycle-level portfolio evaluation, Kelly sizing and shared accrual helpers of the fy program (research only: nothing
here places, routes, reviews or approves an order).

The book holds trades grouped into non-overlapping cycles. In each cycle every position gets a fixed fraction f of
the book's value, at most NAME_CAP (25%) per name and TOTAL_CAP (100%) in total (no margin); idle cash earns the
cycle's T-bill return; the book compounds from cycle to cycle. Optionally the book has a dollar size and positions
marked indivisible come in whole units (one unit = one record's capital, e.g. one share of a fund), which is what a
small account can actually hold.

Statistics: per-cycle and per-year log growth, maximum drawdown, t and Newey-West t across cycles, the Sharpe ratio
with the Lo (2002) standard error (i.i.d., re-exported from the levered engine, and a HAC version), and the
growth-optimal (Kelly) fraction by maximizing mean log(1 + rf + f (r - rf)), with half-Kelly and a Bayesian
shrinkage of the mean.

Accrual (shared with letf_engine.py and the data set, research/fy/code/letf_data.py): the cash rate is a decimal
per year; the accrual fraction of session t is d(t) = calendar days since the previous session / 360 (ACT/360); the
rate applied over (t-1, t] is the one published for session t-1. cash_index() builds the T-bill growth index on a
session calendar; make_cycles() reads cycle T-bill returns off that index.

Re-exported from research/levered/code/engine.py (imported, not copied; the import has no side effects and writes
no bytecode there): holm, benjamini_hochberg, bonferroni, deflated_sharpe, expected_max_sr, pbo_cscv, label,
one_sided_p, t_stat, newey_west_t, sharpe_lo, max_drawdown_log, episode_ids.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LEVERED_ENGINE = os.path.join(REPO, "research", "levered", "code", "engine.py")

NAME_CAP = 0.25
TOTAL_CAP = 1.0
PER_STAKE = 10_000.0             # money is reported per $10,000 staked
DAY_BASIS = 360.0                # ACT/360 accrual of the T-bill rate (money-market convention)


def _load_levered():
    """Import the levered engine by path under a private module name, without writing bytecode next to it."""
    name = "fy_levered_engine"
    if name in sys.modules:
        return sys.modules[name]
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, LEVERED_ENGINE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = old
    return mod


_LE = _load_levered()
holm = _LE.holm
benjamini_hochberg = _LE.benjamini_hochberg
bonferroni = _LE.bonferroni
deflated_sharpe = _LE.deflated_sharpe
expected_max_sr = _LE.expected_max_sr
pbo_cscv = _LE.pbo_cscv
label = _LE.label
one_sided_p = _LE.one_sided_p
t_stat = _LE.t_stat
newey_west_t = _LE.newey_west_t
sharpe_lo = _LE.sharpe_lo
max_drawdown_log = _LE.max_drawdown_log
episode_ids = _LE.episode_ids

__all__ = ["NAME_CAP", "TOTAL_CAP", "DAY_BASIS", "accrual_fraction", "rate_on_sessions", "cash_index",
           "cap_weights", "cycle_table", "make_cycles", "evaluate_cycles", "kelly_fraction", "kelly",
           "kelly_policy", "sharpe_se_hac", "nw_lags_auto", "holm", "benjamini_hochberg", "bonferroni",
           "deflated_sharpe", "expected_max_sr", "pbo_cscv", "label", "one_sided_p", "t_stat", "newey_west_t",
           "sharpe_lo", "max_drawdown_log", "episode_ids"]


# ---------------------------------------------------------------------------------------------------------------------
# Accrual: ACT/360, the rate published for the previous session
# ---------------------------------------------------------------------------------------------------------------------


def _epoch_days(idx) -> np.ndarray:
    """Whole days since 1970-01-01 of each date, whatever the datetime resolution (pandas 3 parses to us)."""
    return np.asarray(pd.DatetimeIndex(idx).values.astype("datetime64[D]").astype(np.int64))


def accrual_fraction(dates, basis: float = DAY_BASIS, timing: str = "bwd", next_date=None) -> np.ndarray:
    """Accrual fraction per session, ACT/basis (ACT/360 by default).

    timing 'bwd': d(t) = calendar days from session t-1 to session t / basis, d(0) = 0 (the days since the previous
    session, accrued at t). 'fwd': d(t) = calendar days from session t to the next session / basis (the days ahead,
    booked at t: Friday carries the weekend; the data set's fund-accounting convention, research/fy/code/letf_data.py
    ACCRUAL_TIMING); the last session runs to next_date (default: the next weekday)."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if len(idx) and not idx.is_monotonic_increasing:
        raise ValueError("dates must be increasing")
    days = np.diff(_epoch_days(idx)).astype(float) if len(idx) > 1 else np.zeros(0)
    if np.any(days <= 0):
        raise ValueError("duplicate session dates")
    if not len(idx):
        return np.zeros(0)
    if timing == "bwd":
        return np.r_[0.0, days / basis]
    if timing == "fwd":
        nxt = pd.Timestamp(next_date).normalize() if next_date is not None else idx[-1] + pd.offsets.BDay(1)
        last = float(_epoch_days(pd.DatetimeIndex([nxt]))[0] - _epoch_days(idx[-1:])[0])
        if last <= 0:
            raise ValueError("next_date must be after the last session")
        return np.r_[days, last] / basis
    raise ValueError("timing must be 'bwd' or 'fwd'")


def rate_on_sessions(rates, dates, max_stale_days: int = 10) -> np.ndarray:
    """The decimal annual rate in force at each session: the last published value on or before the session date
    (as-of join, never a later value). rates: a scalar, a Series indexed by date, or a DataFrame with columns date and
    rate (or rf). Sessions before the first value, or more than max_stale_days after the last one, get NaN. A rate
    above 1 (100% a year) is taken to be in percent and refused."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if np.isscalar(rates):
        out = np.full(len(idx), float(rates))
    else:
        if isinstance(rates, pd.DataFrame):
            col = "rate" if "rate" in rates.columns else ("rf" if "rf" in rates.columns else None)
            if col is None or "date" not in rates.columns:
                raise ValueError("a rates frame needs columns date and rate (or rf)")
            ser = pd.Series(pd.to_numeric(rates[col], errors="coerce").to_numpy(float),
                            index=pd.DatetimeIndex(pd.to_datetime(rates["date"])).normalize())
        else:
            ser = pd.Series(pd.to_numeric(pd.Series(rates), errors="coerce").to_numpy(float),
                            index=pd.DatetimeIndex(pd.to_datetime(pd.Series(rates).index)).normalize())
        ser = ser[np.isfinite(ser.to_numpy())].sort_index()
        ser = ser[~ser.index.duplicated(keep="last")]
        if len(ser) == 0:
            return np.full(len(idx), np.nan)
        pos = ser.index.searchsorted(idx, side="right") - 1
        ok = pos >= 0
        out = np.full(len(idx), np.nan)
        out[ok] = ser.to_numpy()[pos[ok]]
        age = np.full(len(idx), np.inf)
        age[ok] = (_epoch_days(idx)[ok] - _epoch_days(ser.index)[pos[ok]]).astype(float)
        out[age > max_stale_days] = np.nan
    if np.nanmax(np.abs(out), initial=0.0) > 1.0:
        raise ValueError("rates look like percent (above 1.0 a year); pass decimals")
    return out


def cash_index(dates, rates, basis: float = DAY_BASIS, rate_lag: int = 1) -> np.ndarray:
    """T-bill growth index on a session calendar: G(0) = 1, G(t) = G(t-1) (1 + rf(t - rate_lag) d(t)), with d(t) from
    accrual_fraction and rf from rate_on_sessions (a missing rate accrues nothing and is counted by the caller)."""
    d = accrual_fraction(dates, basis)
    rf = rate_on_sessions(rates, dates)
    if rate_lag:
        rf = np.r_[np.full(rate_lag, np.nan), rf[:-rate_lag]] if len(rf) > rate_lag else np.full(len(rf), np.nan)
    step = 1.0 + np.nan_to_num(rf) * d
    step[0] = 1.0
    return np.cumprod(step)


def nw_lags_auto(n: int) -> int:
    """Newey-West (1994) rule of thumb floor(4 (n/100)^(2/9)), at least 1."""
    return max(1, int(4.0 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def cap_weights(names, f: float, name_cap: float = NAME_CAP, total_cap: float = TOTAL_CAP) -> np.ndarray:
    """Weights of one cycle's positions: f each (at most name_cap), scaled down pro rata within a name whose total
    exceeds name_cap, then pro rata across the book when the total exceeds total_cap."""
    names = list(names)
    n = len(names)
    if n == 0:
        return np.zeros(0)
    w = np.full(n, min(max(float(f), 0.0), name_cap))
    arr = np.asarray(names, dtype=object)
    for nm in set(names):
        sel = arr == nm
        s = w[sel].sum()
        if s > name_cap:
            w[sel] *= name_cap / s
    tot = w.sum()
    if tot > total_cap:
        w *= total_cap / tot
    return w


def cycle_table(trades: pd.DataFrame, cycles: pd.DataFrame | None = None, *, cycle_col: str = "cycle",
                start_col: str = "start", end_col: str = "end", rf_col: str = "rf") -> pd.DataFrame:
    """The cycles (cycle, start, end, rf = simple T-bill return over the cycle), sorted by start. Without a cycles
    table they come from the trades (start = first entry, end = last end_date, rf = the trades' rf column or 0),
    which leaves out cycles without trades; pass `cycles` to count all-cash cycles. Overlapping cycles raise."""
    if cycles is None:
        g = trades.groupby(cycle_col)
        cyc = pd.DataFrame({start_col: g["entry_date"].min() if "entry_date" in trades else pd.NaT,
                            end_col: g["end_date"].max() if "end_date" in trades else pd.NaT,
                            rf_col: g[rf_col].first() if rf_col in trades else 0.0}).reset_index()
    else:
        cyc = cycles.copy()
        if rf_col not in cyc.columns:
            cyc[rf_col] = 0.0
    cyc = cyc.rename(columns={cycle_col: "cycle", start_col: "start", end_col: "end", rf_col: "rf"})
    cyc["start"] = pd.to_datetime(cyc["start"])
    cyc["end"] = pd.to_datetime(cyc["end"])
    cyc["rf"] = pd.to_numeric(cyc["rf"], errors="coerce").fillna(0.0)
    cyc = cyc.sort_values(["start", "cycle"]).reset_index(drop=True)
    if cyc["cycle"].duplicated().any():
        raise ValueError("duplicated cycle ids")
    s, e = cyc["start"].to_numpy(), cyc["end"].to_numpy()
    if len(cyc) > 1 and np.any(s[1:] < e[:-1]):
        raise ValueError("cycles overlap: a cycle starts before the previous one ends")
    return cyc[["cycle", "start", "end", "rf"]]


def make_cycles(starts, ends, rates=0.0, ids=None, sessions=None, basis: float = DAY_BASIS) -> pd.DataFrame:
    """A cycles table (cycle, start, end, rf) with rf = the T-bill growth from session `start` to session `end` minus
    1, read off cash_index (ACT/360, the rate of the previous session: no look-ahead). sessions: the session calendar
    (default: business days from the first start to the last end); every start and end must be a session."""
    s = pd.DatetimeIndex(pd.to_datetime(list(starts))).normalize()
    e = pd.DatetimeIndex(pd.to_datetime(list(ends))).normalize()
    if len(s) != len(e):
        raise ValueError("starts and ends differ in length")
    ids = list(range(len(s))) if ids is None else list(ids)
    if len(s) == 0:
        return cycle_table(pd.DataFrame(), pd.DataFrame({"cycle": [], "start": s, "end": e, "rf": []}))
    cal = (pd.bdate_range(min(s.min(), e.min()), max(s.max(), e.max())) if sessions is None
           else pd.DatetimeIndex(pd.to_datetime(sessions)).normalize())
    G = cash_index(cal, rates, basis)
    pos_s, pos_e = cal.get_indexer(s), cal.get_indexer(e)
    if np.any(pos_s < 0) or np.any(pos_e < 0):
        raise ValueError("every cycle start and end must be a session of the calendar")
    rf = G[pos_e] / G[pos_s] - 1.0
    return cycle_table(pd.DataFrame(), pd.DataFrame({"cycle": ids, "start": s, "end": e, "rf": rf}))


def _usable(trades: pd.DataFrame, ret_col: str) -> pd.DataFrame:
    t = trades
    if "status" in t.columns:
        t = t[t["status"] == "ok"]
    r = pd.to_numeric(t[ret_col], errors="coerce")
    return t[np.isfinite(r)]


def _divisible(t: pd.DataFrame, divisible_col: str | None) -> np.ndarray:
    """Positions are divisible (fractional units) unless divisible_col marks them otherwise."""
    if divisible_col is not None:
        return t[divisible_col].astype(bool).to_numpy()
    return np.ones(len(t), bool)


def evaluate_cycles(trades: pd.DataFrame, f: float, *, cycles: pd.DataFrame | None = None,
                    name_cap: float = NAME_CAP, total_cap: float = TOTAL_CAP, book: float | None = None,
                    cycle_col: str = "cycle", name_col: str = "symbol", ret_col: str = "ret",
                    capital_col: str = "capital", divisible_col: str | None = None,
                    cycles_per_year: float | None = None, nw_lags: int | None = None) -> dict:
    """Fixed-fraction book over non-overlapping cycles.

    trades: one row per position: cycle id, name, simple return on the position's capital over the cycle (ret), and
    for whole-unit sizing its capital per unit. Rows whose status is not 'ok' or whose return is not finite are not
    positions. Portfolio return of a cycle: R = sum w_i R_i + (1 - sum w_i) rf, with weights from cap_weights. book
    (dollars, e.g. 10_000): the book's value at the start of each cycle is book x wealth so far; positions that
    divisible_col marks False get floor(w B / unit capital) whole units (zero units = not taken), the others their
    exact weight.

    Returns {'cycles': per-cycle table, 'summary': dict} with log growth per cycle and per year (and by calendar year
    of the cycle end), terminal value per $10,000, maximum drawdown on cycle closes, t and Newey-West t of the
    cycle log growth and of its excess over cash, and the Sharpe ratio of excess simple returns (Lo i.i.d. SE and
    HAC SE)."""
    t = _usable(trades, ret_col)
    cyc = cycle_table(trades, cycles, cycle_col=cycle_col)
    groups = {k: g for k, g in t.groupby(cycle_col)}
    rows, W = [], 1.0
    for _, c in cyc.iterrows():
        g = groups.get(c["cycle"])
        rf = float(c["rf"])
        if g is None or g.empty:
            w, R = np.zeros(0), np.zeros(0)
            lots = np.zeros(0)
        else:
            R = pd.to_numeric(g[ret_col], errors="coerce").to_numpy(float)
            w = cap_weights(g[name_col].tolist(), f, name_cap, total_cap)
            lots = np.full(len(w), np.nan)
            if book is not None:
                B = float(book) * W
                lot = pd.to_numeric(g[capital_col], errors="coerce").to_numpy(float)
                div = _divisible(g, divisible_col)
                with np.errstate(divide="ignore", invalid="ignore"):
                    raw = np.where(lot > 0, w * B / lot, 0.0)
                lots = np.where(div, raw, np.floor(raw + 1e-12))
                w = np.where(lot > 0, lots * lot / B, 0.0)
        gross = float(w.sum())
        Rp = float(w @ R + (1.0 - gross) * rf) if len(w) else rf
        W *= 1.0 + Rp
        rows.append({"cycle": c["cycle"], "start": c["start"], "end": c["end"], "rf": rf,
                     "n_positions": int(np.sum(w > 0)), "n_candidates": int(len(R)), "gross": gross,
                     "lots": float(np.nansum(lots)) if book is not None else np.nan, "R": Rp,
                     "g": math.log1p(Rp) if Rp > -1 else -math.inf, "wealth": W})
    tab = pd.DataFrame(rows)
    return {"cycles": tab, "summary": summarize_cycles(tab, f=f, name_cap=name_cap, total_cap=total_cap, book=book,
                                                       cycles_per_year=cycles_per_year, nw_lags=nw_lags)}


def summarize_cycles(tab: pd.DataFrame, *, f=None, name_cap=None, total_cap=None, book=None,
                     cycles_per_year: float | None = None, nw_lags: int | None = None) -> dict:
    n = len(tab)
    out = {"f": f, "name_cap": name_cap, "total_cap": total_cap, "book": book, "n_cycles": n}
    if n == 0:
        return out
    g = tab["g"].to_numpy(float)
    rf = tab["rf"].to_numpy(float)
    x = g - np.log1p(rf)
    years = max((tab["end"].max() - tab["start"].min()).days / 365.25, 1e-9)
    cpy = float(cycles_per_year) if cycles_per_year else n / years
    lags = nw_lags if nw_lags is not None else nw_lags_auto(n)
    fin = np.isfinite(g)
    out.update({
        "years": years, "cycles_per_year": cpy, "nw_lags": lags,
        "n_cycles_with_positions": int((tab["n_positions"] > 0).sum()),
        "mean_gross": float(tab["gross"].mean()),
        "mean_log_per_cycle": float(np.mean(g)),
        "log_growth_per_year": float(np.sum(g) / years),
        "terminal_per_10k": float(PER_STAKE * math.exp(np.sum(g))) if fin.all() else 0.0,
        "by_year": {int(k): float(v) for k, v in tab.groupby(tab["end"].dt.year)["g"].sum().items()},
        "max_drawdown": max_drawdown_log(g) if fin.all() else -1.0,
        "t_log": t_stat(g), "nw_t_log": newey_west_t(g, lags),
        "mean_excess_log_per_cycle": float(np.mean(x)), "excess_log_per_year": float(np.sum(x) / years),
        "t_excess": t_stat(x), "nw_t_excess": newey_west_t(x, lags),
        "sharpe_lo": sharpe_lo(tab["R"].to_numpy(float) - rf, cpy),
        "sharpe_hac": sharpe_se_hac(tab["R"].to_numpy(float) - rf, cpy, lags),
    })
    return out


def sharpe_se_hac(x, periods_per_year: float, lags: int | None = None) -> dict:
    """Annualized Sharpe ratio with the Lo (2002) GMM standard error under serial correlation: the delta method on
    (mean, variance) with a Bartlett-kernel HAC covariance of the moment conditions. lags=0 is Lo's i.i.d. case
    (for normal returns sqrt((1 + SR^2/2)/n))."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3 or np.var(x) == 0:
        return {"sr": float("nan"), "se": float("nan"), "n": n}
    L = nw_lags_auto(n) if lags is None else int(lags)
    mu, s2 = float(x.mean()), float(np.var(x))
    u = np.column_stack([x - mu, (x - mu) ** 2 - s2])
    S = u.T @ u / n
    for k in range(1, min(L, n - 1) + 1):
        G = u[k:].T @ u[:-k] / n
        S += (1.0 - k / (L + 1.0)) * (G + G.T)
    grad = np.array([1.0 / math.sqrt(s2), -mu / (2.0 * s2 ** 1.5)])
    var = float(grad @ S @ grad) / n
    q = math.sqrt(periods_per_year)
    sr = mu / math.sqrt(s2)
    return {"sr": sr * q, "se": math.sqrt(max(var, 0.0)) * q, "n": n, "lags": L, "sr_period": sr}

# ---------------------------------------------------------------------------------------------------------------------
# Kelly
# ---------------------------------------------------------------------------------------------------------------------


def _mean_log(r: np.ndarray, rf: np.ndarray, f: float) -> float:
    v = 1.0 + rf + f * (r - rf)
    return float(np.mean(np.log(v))) if np.all(v > 0) else -math.inf


def kelly_fraction(r, rf=0.0, f_max: float = 1.0, f_min: float = 0.0) -> float:
    """argmax over f in [f_min, f_max] of mean log(1 + rf + f (r - rf)) (r: per-cycle simple returns of the bet, rf:
    the cash return of the same cycles; f_max = 1 means no leverage). The bound is also cut so that 1 + rf + f (r -
    rf) stays positive for every observation."""
    r = np.asarray(r, float)
    rf = np.broadcast_to(np.asarray(rf, float), r.shape)
    ok = np.isfinite(r) & np.isfinite(rf)
    r, rf = r[ok], rf[ok]
    if len(r) == 0:
        return 0.0
    x = r - rf
    hi, lo = float(f_max), float(f_min)
    neg, pos = x < 0, x > 0
    if neg.any():
        hi = min(hi, float(np.min((1.0 + rf[neg]) / -x[neg])) * (1.0 - 1e-9))
    if pos.any() and lo < 0:
        lo = max(lo, float(np.max(-(1.0 + rf[pos]) / x[pos])) * (1.0 - 1e-9))
    if hi <= lo:
        return lo
    d = lambda f: float(np.mean(x / (1.0 + rf + f * x)))          # noqa: E731  derivative (decreasing in f)
    if d(lo) <= 0:
        return lo
    if d(hi) >= 0:
        return hi
    return float(optimize.brentq(d, lo, hi, xtol=1e-12, maxiter=500))


def kelly(r, rf=0.0, *, f_max: float = 1.0, half: float = 0.5, prior_mean: float | None = None,
          prior_sd: float | None = None) -> dict:
    """Kelly fraction, its half (or any `half` multiple), the mean-variance approximation mean(x)/var(x), and the
    growth at each, from per-cycle returns r (cash rf). Bayesian shrinkage (prior_sd given): the mean excess return
    m ~ N(prior_mean (default 0), prior_sd^2), the sample mean ~ N(m, s^2/n) (s^2 the sample variance, treated as
    known); the excess returns are re-centred on the posterior mean and their spread widened by sqrt(1 + v_post /
    s^2) (predictive distribution), and the Kelly fraction of that distribution is f_bayes."""
    r = np.asarray(r, float)
    rfa = np.broadcast_to(np.asarray(rf, float), r.shape)
    ok = np.isfinite(r) & np.isfinite(rfa)
    r, rfa = r[ok], rfa[ok]
    n = len(r)
    x = r - rfa
    fk = kelly_fraction(r, rfa, f_max)
    out = {"n": n, "mean_excess": float(x.mean()) if n else float("nan"),
           "sd_excess": float(x.std(ddof=1)) if n > 1 else float("nan"), "f_kelly": fk,
           "g_kelly": _mean_log(r, rfa, fk) if n else float("nan"), "f_half": half * fk,
           "g_half": _mean_log(r, rfa, half * fk) if n else float("nan")}
    v = float(x.var(ddof=1)) if n > 1 else float("nan")
    out["f_approx"] = float(min(max(x.mean() / v, 0.0), f_max)) if n > 1 and v > 0 else float("nan")
    if prior_sd is not None and n > 1 and v > 0:
        m0 = 0.0 if prior_mean is None else float(prior_mean)
        se2 = v / n
        v_post = 1.0 / (1.0 / prior_sd ** 2 + 1.0 / se2)
        m_post = v_post * (m0 / prior_sd ** 2 + x.mean() / se2)
        xt = m_post + (x - x.mean()) * math.sqrt(1.0 + v_post / v)
        fb = kelly_fraction(rfa + xt, rfa, f_max)
        out.update(prior_mean=m0, prior_sd=float(prior_sd), posterior_mean=float(m_post),
                   posterior_sd=math.sqrt(v_post), f_bayes=fb, f_bayes_half=half * fb,
                   g_bayes_in_sample=_mean_log(r, rfa, fb))
    return out


def kelly_policy(trades: pd.DataFrame, *, cycles: pd.DataFrame | None = None, f_max: float = NAME_CAP,
                 half: float = 0.5, grid: int = 201, **kw) -> dict:
    """Growth-optimal per-position fraction f of the fixed-fraction book (continuous weights, caps applied): the f in
    [0, f_max] maximizing the mean cycle log growth of evaluate_cycles(trades, f), by a grid and a bounded refinement.
    Returns f_star, its mean log growth per cycle, and the same at half of it."""
    kw = dict(kw)
    kw.pop("book", None)

    def g(f):
        tab = evaluate_cycles(trades, f, cycles=cycles, **kw)["cycles"]
        v = tab["g"].to_numpy(float)
        return float(np.mean(v)) if np.all(np.isfinite(v)) else -math.inf

    fs = np.linspace(0.0, f_max, grid)
    vals = np.array([g(f) for f in fs])
    i = int(np.argmax(vals))
    a, b = fs[max(i - 1, 0)], fs[min(i + 1, grid - 1)]
    f_star, g_star = fs[i], vals[i]
    if b > a:
        res = optimize.minimize_scalar(lambda f: -g(f), bounds=(a, b), method="bounded", options={"xatol": 1e-7})
        if -res.fun >= g_star:
            f_star, g_star = float(res.x), float(-res.fun)
    return {"f_star": float(f_star), "g_star": float(g_star), "f_half": half * float(f_star),
            "g_half": g(half * float(f_star)), "g_zero": float(vals[0])}
