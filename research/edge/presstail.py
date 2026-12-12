"""The 2-year path-bootstrap challenger (R2) and the VIX selloff state flags of ask 2 (Amendment A11, D-T4).

Evidence (track T4, rule written before any score; selection on outcomes through 2025-12-31 only):
  * 2-year par yield, 2016-2025, 830 origins: rw63 with a standardized-path bootstrap (R2) beat rw63's iid bootstrap
    by +0.0052 nats per up-side event (t 2.02 by month, Newey-West; the verifier's decisive t 1.86-1.92), coverage
    0.897 vs 0.883, but was worse in 4 of 10 years, so it is a challenger in `other`. A walk-forward logistic
    recalibration (R1) was rejected (-0.0005, t -0.8).
  * The selloff state (an origin on or up to 5 sessions after a selloff day, PREREG_P section 10's proxy) is flagged on
    the spy and c9 rows; the caller passes the VIX closes on NYSE sessions only, as section 10's series is
    (pressure.selloff_inputs; A11 fixes after verification, V-CODE-3). T4's selloff-state SPY path bootstrap (S2) is not logged (A11, D-T4): it passed only as a
    challenger, the ladder's scored challenger slot (`other`) already holds A10's K1_lows, which scored the same on
    the ladder history (S2 minus K1_lows -0.002, t -0.19 by episode, exploratory), and an unscored flag would never
    build a record.

R2 is a probability of the same events as the rows it sits on; nothing here sizes anything.

R2 (2-year): the pool is every session s from 1990-04 with its standardized path Z_s(j) = (y_{s+j} - y_s) / rms63(s)
(bp; rms63 = RMS of the 63 daily changes ending at s), 21-session window ending on or before FIT_END. P(max over the
window >= X) = (n_hit + 0.5) / (n + 1) with the window's sessions after the anchor counted as the production row does.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SELLOFF_RATIO = 1.25        # PREREG_P section 10
SELLOFF_LOOKBACK = 50
STATE_WINDOW = 5            # state S: a selloff day on t0 or within the 5 sessions before it
POOL_START_RATES = pd.Timestamp("1990-04-01")
HMAX = 21


# ------------------------------------------------------------------------------------------- selloff state

def selloff_days(vix: pd.Series, extra: dict | None = None) -> pd.Series:
    """Boolean series on the VIX's own sessions: close >= 1.25 x the mean of the prior 50 closes. `extra` adds
    {date: value} for a session the official file does not hold yet (a pm run's live value)."""
    v = vix.astype(float).copy()
    for d, x in (extra or {}).items():
        v.loc[pd.Timestamp(d)] = float(x)
    v = v.sort_index()
    m = v.rolling(SELLOFF_LOOKBACK).mean().shift(1)
    return (v >= SELLOFF_RATIO * m).fillna(False)


def state_flags(sessions: pd.DatetimeIndex, sell: pd.Series) -> np.ndarray:
    """State S on each of `sessions`: a selloff day at the session or within the STATE_WINDOW sessions before it."""
    s = sell.reindex(sessions).fillna(False).to_numpy(bool)
    out = np.zeros(len(s), bool)
    last = -10 ** 9
    for i, x in enumerate(s):
        if x:
            last = i
        out[i] = (i - last) <= STATE_WINDOW
    return out


def selloff_state(vix: pd.Series, sessions: pd.DatetimeIndex, t0: pd.Timestamp, vix_t0: float | None = None) -> dict:
    """{'on': bool, 'last_selloff_day': date or None, 'ratio_t0': float} for origin t0 (in `sessions`)."""
    extra = {t0: vix_t0} if vix_t0 is not None and np.isfinite(vix_t0) else None
    sell = selloff_days(vix, extra)
    ses = sessions[sessions <= t0]
    st = state_flags(ses, sell)
    days = [d for d in ses[-(STATE_WINDOW + 1):] if bool(sell.get(d, False))]
    v = vix.astype(float).copy()
    if extra:
        v.loc[pd.Timestamp(t0)] = float(vix_t0)
        v = v.sort_index()
    m = v.rolling(SELLOFF_LOOKBACK).mean().shift(1)
    r = float(v.loc[t0] / m.loc[t0]) if t0 in v.index and np.isfinite(m.get(t0, np.nan)) else math.nan
    return {"on": bool(st[-1]) if len(st) else False, "last_selloff_day": (f"{days[-1]:%Y-%m-%d}" if days else None),
            "ratio_t0": r}


# ------------------------------------------------------------------------------------------- R2 (2-year)

def rate_path_pool(d_bp: pd.Series, end: pd.Timestamp, start: pd.Timestamp = POOL_START_RATES, n: int = 63,
                   length: int = HMAX + 1) -> np.ndarray:
    """[N, length] standardized cumulative changes Z_s(j) = (y_{s+j} - y_s) / rms_n(s), every session s from `start`
    with rms_n defined and its whole stored path observed by `end` (D[s + length] <= end; d_bp: daily changes in bp,
    indexed by the session each change ends on)."""
    e = d_bp.dropna().to_numpy(float)
    D = d_bp.dropna().index
    rr = np.sqrt(pd.Series(e * e).rolling(n).mean().to_numpy())
    idx = [s for s in range(len(e)) if D[s] >= start and np.isfinite(rr[s]) and s + length <= len(e) - 1
           and D[s + length] <= end]
    return np.array([np.cumsum(e[s + 1:s + 1 + length]) / rr[s] for s in idx]).reshape(-1, length)


def r2_touch_up(pool: np.ndarray, y0: float, level: float, sigma_bp: float, lag: int, h: int,
                count_lag_sessions: bool = False) -> float:
    """P(max of the yield over the window >= level): the window is sessions lag+1 .. lag+h after the anchor value y0
    (count_lag_sessions=True also counts the lag sessions, as production's by-date rows do)."""
    if lag + h > pool.shape[1]:          # the stored paths are too short for this window (A11 fixes, V-CODE-2)
        raise ValueError(f"window lag + h = {lag + h} exceeds the stored path length {pool.shape[1]}")
    thr = (level - y0) * 100.0 / sigma_bp
    a = 0 if count_lag_sessions else lag
    seg = pool[:, a:lag + h]
    n_hit = int((seg.max(1) >= thr - 1e-12).sum())
    return (n_hit + 0.5) / (len(pool) + 1)


def _num(x) -> float:
    """A row field as a float (nan for None, blank or text), so CSV-read rows and _row-built rows behave alike."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _flags(x) -> str:
    return x if isinstance(x, str) and x.lower() != "nan" else ""


# ------------------------------------------------------------------------------------------- row post-processing

def apply_challengers(rows: list, rates: dict | None = None, spy: dict | None = None) -> dict:
    """Add the challenger and the flags to ask-2 rows in place (row dicts as pressure._row builds them); returns counts.

    rates: {"pool": rate_path_pool(...), "y0": anchor value, "sigma_bp": rms63 in bp, "lag": anchor lag} -> every
      `ust2y_par touch_ge_X[_by_D]` row whose `other` is blank gets other = R2, other_name = rw63_pathboot_challenger
      (by-date rows count the lag sessions, as production's by-date rows do; h rows do not). A row whose window
      ends after the stored paths (anchor lag + h > the pool's path length, e.g. lag 2 with h 21 after a bond-market
      holiday) keeps `other` blank and gets the flag r2_window_short:<lag + h>/<path length> (A11 fixes after
      verification, V-CODE-2: never a silently shortened window).
    spy: {"state": selloff_state(...)} -> every spy and c9 row gets the flag selloff_state:on(<last selloff day>) or
      selloff_state:off. No other value changes (S2 is not logged: A11, D-T4)."""
    n = {"r2": 0}
    for r in rows:
        key, ev = r.get("key"), str(r.get("event", ""))
        if rates is not None and key == "ust2y_par" and ev.startswith("touch_ge_"):
            if math.isfinite(_num(r.get("other"))):
                continue
            try:
                X = float(ev.split("_")[2])
            except ValueError:
                continue
            by = "_by_" in ev
            need, have = int(rates["lag"]) + int(r["horizon_sessions"]), int(rates["pool"].shape[1])
            if need > have:
                r["flags"] = ";".join(x for x in [_flags(r.get("flags")), f"r2_window_short:{need}/{have}"] if x)
                n["r2_window_short"] = n.get("r2_window_short", 0) + 1
                continue
            p = r2_touch_up(rates["pool"], rates["y0"], X, rates["sigma_bp"], int(rates["lag"]), int(r["horizon_sessions"]),
                            count_lag_sessions=by)
            r["other"], r["other_name"] = float(p), "rw63_pathboot_challenger"
            n["r2"] += 1
        if spy is not None and key in ("spy", "c9"):
            st = spy["state"]
            tag = f"selloff_state:on({st['last_selloff_day']})" if st["on"] else "selloff_state:off"
            r["flags"] = ";".join(x for x in [_flags(r.get("flags")), tag] if x)
    return n
