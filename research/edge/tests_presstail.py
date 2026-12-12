"""Checks for presstail (A11 challengers; run: python -m research.edge.tests_presstail). Synthetic inputs only.

1. Selloff days and state S: a VIX spike >= 1.25 x its prior-50 mean is a selloff day; state S holds on it and the 5
   sessions after it, not on the 6th; a pm run's live value enters through `extra`.
2. R2 on iid Gaussian changes: P(1-session max >= k rms) is about 1 - Phi(k); P(max over 21 >= k sqrt(21) rms) is
   about the random walk's value; the lag sessions are excluded unless asked; probabilities are monotone in the level.
3. apply_challengers on synthetic rows: blank `other` on 2y touch rows gets R2 (by-date rows count the lag sessions),
   a filled `other` is kept; every spy and c9 row gets the selloff_state flag and nothing else: S2 is not logged (A11,
   D-T4), so no row ever carries s2_selloff_boot, in state S or out of it; blank, None or NaN flags and None fields
   do not break it. presstail has no S2 code (spy_selloff_pool, s2_touch).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import presstail as pt


def _vix(n=400, spike_at=300, base=16.0, spike=24.0, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n)
    v = base + 0.3 * rng.standard_normal(n)
    v[spike_at] = spike
    return pd.Series(v, index=d)


def test_state():
    v = _vix()
    D = v.index
    sell = pt.selloff_days(v)
    assert bool(sell.iloc[300]) and int(sell.iloc[60:].sum()) == 1, int(sell.iloc[60:].sum())
    st = pt.state_flags(D, sell)
    assert st[300:306].all() and not st[306] and not st[299]
    s = pt.selloff_state(v, D, D[303])
    assert s["on"] and s["last_selloff_day"] == f"{D[300]:%Y-%m-%d}"
    # a pm run's live value: the origin itself becomes a selloff day
    v2 = v.iloc[:351]
    s2 = pt.selloff_state(v2.iloc[:-1], D[:351], D[350], vix_t0=30.0)
    assert s2["on"] and s2["last_selloff_day"] == f"{D[350]:%Y-%m-%d}" and s2["ratio_t0"] > 1.25
    s3 = pt.selloff_state(v2.iloc[:-1], D[:351], D[350], vix_t0=16.0)
    assert not s3["on"]
    return {"state_days": int(st.sum()), "ratio_live": round(s2["ratio_t0"], 3)}


def test_r2():
    rng = np.random.default_rng(11)
    n = 12000
    d = pd.Series(5.0 * rng.standard_normal(n), index=pd.bdate_range("1990-01-01", periods=n))
    pool = pt.rate_path_pool(d, d.index[-1], start=d.index[0])
    assert pool.shape[1] == 22 and len(pool) > 11000
    p1 = pt.r2_touch_up(pool, 4.0, 4.0 + 0.05, 5.0, lag=0, h=1)        # 1 rms in one session
    assert abs(p1 - (1 - norm.cdf(1.0))) < 0.02, p1
    p21 = pt.r2_touch_up(pool, 4.0, 4.0 + 0.05 * math.sqrt(21), 5.0, lag=0, h=21)
    # reflection value for a driftless random walk (continuous: 2(1 - Phi(1)) = 0.317; discrete monitoring lower)
    assert 0.24 < p21 < 0.33, p21
    pl0 = pt.r2_touch_up(pool, 4.0, 4.1, 5.0, lag=1, h=5)
    pl1 = pt.r2_touch_up(pool, 4.0, 4.1, 5.0, lag=1, h=5, count_lag_sessions=True)
    assert pl1 >= pl0
    ps = [pt.r2_touch_up(pool, 4.0, x, 5.0, lag=1, h=13) for x in (4.05, 4.10, 4.20, 4.30)]
    assert all(a >= b for a, b in zip(ps, ps[1:])), ps
    return {"p1": round(p1, 4), "p21": round(p21, 4), "lag_excluded": round(pl0, 4), "lag_counted": round(pl1, 4)}


def test_apply():
    rng = np.random.default_rng(13)
    n = 6000
    d = pd.Series(5.0 * rng.standard_normal(n), index=pd.bdate_range("1995-01-01", periods=n))
    rpool = pt.rate_path_pool(d, d.index[-1], start=d.index[0])
    rates = {"pool": rpool, "y0": 4.0, "sigma_bp": 5.0, "lag": 1}
    on = {"on": True, "last_selloff_day": "2026-12-10", "ratio_t0": 1.13}
    nan = float("nan")

    def rows():
        return [dict(key="ust2y_par", event="touch_ge_4.10", horizon_sessions=5, model=0.2, other=nan, flags=""),
                dict(key="ust2y_par", event="touch_ge_4.10_by_2026-12-31", horizon_sessions=5, model=0.2, other=None,
                     flags=None),
                dict(key="ust2y_par", event="touch_ge_4.20", horizon_sessions=5, model=0.1, other=0.123, flags=""),
                dict(key="ust2y_par", event="c4_on", horizon_sessions=5, model=0.1, other=nan, flags=""),
                dict(key="spy", event="touch_le_95_by_2026-12-31", horizon_sessions=13, model=0.30, other=0.35,
                     flags=nan),
                dict(key="spy", event="touch_le_90_by_2026-12-31", horizon_sessions=13, model=None, other=nan, flags=""),
                dict(key="spy", event="close_le_98.00", horizon_sessions=5, model=0.4, other=nan, flags="x"),
                dict(key="c9", event="fires", horizon_sessions=5, model=0.3, other=nan, flags="")]
    spy = {"state": on}
    r = rows()
    cnt = pt.apply_challengers(r, rates, spy)
    assert cnt == {"r2": 2}, cnt
    assert abs(r[0]["other"] - pt.r2_touch_up(rpool, 4.0, 4.10, 5.0, 1, 5)) < 1e-12
    assert abs(r[1]["other"] - pt.r2_touch_up(rpool, 4.0, 4.10, 5.0, 1, 5, count_lag_sessions=True)) < 1e-12
    assert r[1]["other"] >= r[0]["other"] and r[0]["other_name"] == "rw63_pathboot_challenger"
    assert r[2]["other"] == 0.123 and "other_name" not in r[2] and math.isnan(r[3]["other"])
    # in state S the SPY ladder row with a model value gets the state flag only (no S2: A11, D-T4)
    assert r[4]["flags"] == "selloff_state:on(2026-12-10)", r[4]["flags"]
    assert r[4]["other"] == 0.35 and r[4]["model"] == 0.30          # A10's K1-lows challenger and B1 left alone
    assert r[5]["flags"] == "selloff_state:on(2026-12-10)"
    assert r[6]["flags"] == "x;selloff_state:on(2026-12-10)" and r[7]["flags"] == "selloff_state:on(2026-12-10)"
    assert not any("s2_selloff_boot" in str(x.get("flags")) for x in r)
    assert not hasattr(pt, "s2_touch") and not hasattr(pt, "spy_selloff_pool")
    r = rows()
    cnt = pt.apply_challengers(r, None, dict(spy, state={"on": False, "last_selloff_day": None, "ratio_t0": 1.0}))
    assert cnt == {"r2": 0} and r[4]["flags"] == "selloff_state:off" and math.isnan(r[0]["other"])
    return {"r2_h5": round(pt.r2_touch_up(rpool, 4.0, 4.10, 5.0, 1, 5), 4)}


def test_r2_window_short():
    """A11 fixes after verification (V-CODE-2): the stored paths hold HMAX + 1 = 22 sessions; a 2y row whose window
    ends after them (anchor lag 2 with h 21, after a bond-market-only holiday) keeps `other` blank and is flagged
    r2_window_short:23/22 instead of getting a value from a silently shortened 20-session window; rows that fit are
    unchanged (lag 1 with h 21; a by-date row with lag + h = 22). r2_touch_up refuses a window that does not fit. On
    the integration (16f1806) the lag-2 row got a value."""
    rng = np.random.default_rng(5)
    d = pd.Series(5.0 * rng.standard_normal(3000), index=pd.bdate_range("2000-01-03", periods=3000))
    pool = pt.rate_path_pool(d, d.index[-1], start=d.index[0])
    assert pool.shape[1] == pt.HMAX + 1 == 22

    def rows():
        return [dict(key="ust2y_par", event="touch_ge_5.06", horizon_sessions=21, other=np.nan, flags=""),
                dict(key="ust2y_par", event="touch_ge_5.06_by_2026-12-31", horizon_sessions=20, other=None,
                     flags="x")]
    r = rows()
    assert pt.apply_challengers(r, dict(pool=pool, y0=4.78, sigma_bp=6.39, lag=1), None) == {"r2": 2}
    assert r[0]["other"] == pt.r2_touch_up(pool, 4.78, 5.06, 6.39, 1, 21) and r[0]["flags"] == ""
    r = rows()
    n = pt.apply_challengers(r, dict(pool=pool, y0=4.78, sigma_bp=6.39, lag=2), None)
    assert n == {"r2": 1, "r2_window_short": 1}, n
    assert math.isnan(r[0]["other"]) and "other_name" not in r[0] and r[0]["flags"] == "r2_window_short:23/22"
    assert r[1]["other_name"] == "rw63_pathboot_challenger" and r[1]["flags"] == "x"
    assert r[1]["other"] == pt.r2_touch_up(pool, 4.78, 5.06, 6.39, 2, 20, count_lag_sessions=True)
    try:
        pt.r2_touch_up(pool, 4.78, 5.06, 6.39, 2, 21)
    except ValueError:
        pass
    else:
        raise AssertionError("a window longer than the stored paths must be refused")
    return {"lag1_h21": round(r[1]["other"], 4)}


if __name__ == "__main__":
    for t in (test_state, test_r2, test_apply, test_r2_window_short):
        print(f"{t.__name__}: {t()}")
