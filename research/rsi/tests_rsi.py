"""Tests for research/rsi/rsi_test.py, written and run before the full study.

    PYTHONPATH=src:. python -m research.rsi.tests_rsi --data <parquet>

Each test_* function raises AssertionError on failure; __main__ runs them all and prints pass/fail counts.
The truncation-invariance test (d) needs the real data file (--data, or the RSI_DATA environment variable).

Coverage (task items):
  (a) Wilder RSI vs independent naive computations; edge cases (all up moves -> 100, flat seeds)
  (b) EMA vs pandas ewm(adjust=False)
  (c) pivots: not visible before t + k; strict / non-strict comparisons on equal highs and lows
  (d) truncation invariance on the real data (indicators, checks, regime, signal flags, breadth, entry decisions)
  (e) outcomes index forward by the name's own sessions
  (f) the reversal trade on hand-made paths
  (g) the month bootstrap (null coverage; baseline recomputed in each resample)
  (h) Holm on known examples
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from research.rsi import rsi_test as rt

DATA_PATH = os.environ.get("RSI_DATA")


# --------------------------------------------------------------------------------------------------------------
# (a) RSI
# --------------------------------------------------------------------------------------------------------------
def naive_rsi_loop(c, n):
    """Independent loop: list arithmetic, recursion written from the rule's text."""
    out = [math.nan] * len(c)
    if len(c) < n + 1:
        return out
    gains, losses = [], []
    for i in range(1, len(c)):
        ch = c[i] - c[i - 1]
        gains.append(ch if ch > 0 else 0.0)
        losses.append(-ch if ch < 0 else 0.0)
    ag = sum(gains[:n]) / n
    al = sum(losses[:n]) / n

    def val(g, l_):
        return 100.0 if l_ == 0 else 100.0 - 100.0 / (1.0 + g / l_)

    out[n] = val(ag, al)
    for t in range(n + 1, len(c)):
        ag = (ag * (n - 1) + gains[t - 1]) / n
        al = (al * (n - 1) + losses[t - 1]) / n
        out[t] = val(ag, al)
    return out


def naive_rsi_closed_form(c, n):
    """Non-recursive: avg_t = w^(t-n) seed + sum_{j=n+1..t} w^(t-j) x_j / n with w = (n-1)/n."""
    c = np.asarray(c, float)
    d = np.diff(c)
    g = np.where(d > 0, d, 0.0)
    lo = np.where(d < 0, -d, 0.0)
    out = np.full(len(c), np.nan)
    w = (n - 1) / n
    sg, sl = g[:n].mean(), lo[:n].mean()
    for t in range(n, len(c)):
        j = np.arange(n + 1, t + 1)                      # change j moves close j-1 -> j, stored at d[j-1]
        wt = w ** (t - j)
        ag = w ** (t - n) * sg + (wt * g[j - 1]).sum() / n
        al = w ** (t - n) * sl + (wt * lo[j - 1]).sum() / n
        out[t] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def test_rsi_matches_naive_on_random_walks():
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = int(rng.choice([7, 14, 21]))
        length = int(rng.integers(n + 1, 400))
        c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, length)))
        if trial % 5 == 0:
            c = np.round(c, 1)                           # ties and zero changes
        got = rt.wilder_rsi(c, n)
        loop = np.array(naive_rsi_loop(c.tolist(), n))
        closed = naive_rsi_closed_form(c, n)
        assert np.isnan(got[:n]).all()
        assert np.allclose(got[n:], loop[n:], rtol=0, atol=1e-9), "loop mismatch"
        assert np.allclose(got[n:], closed[n:], rtol=0, atol=1e-8), "closed-form mismatch"


def test_rsi_edge_cases():
    n = 14
    up = np.arange(1.0, 60.0)
    assert np.all(rt.wilder_rsi(up, n)[n:] == 100.0), "all up moves -> 100"
    down = np.arange(60.0, 1.0, -1.0)
    assert np.all(rt.wilder_rsi(down, n)[n:] == 0.0), "all down moves -> 0"
    flat = np.full(40, 50.0)
    assert np.all(rt.wilder_rsi(flat, n)[n:] == 100.0), "flat (avg_loss = 0) -> 100 as the rule states"
    # flat seed, then moves: the seed averages are 0 and the recursion starts from them
    c = np.concatenate([np.full(n + 1, 50.0), [49.0, 49.5, 51.0, 50.0]])
    got = rt.wilder_rsi(c, n)
    assert got[n] == 100.0
    al = (0 * 13 + 1.0) / 14                             # first down move
    assert got[n + 1] == 0.0
    ag = (0 * 13 + 0.5) / 14
    al = (al * 13 + 0) / 14
    assert abs(got[n + 2] - (100 - 100 / (1 + ag / al))) < 1e-12
    assert np.allclose(got[n:], np.array(naive_rsi_loop(c.tolist(), n))[n:], atol=1e-12)
    # flat seed then only up moves stays at 100
    c2 = np.concatenate([np.full(n + 1, 50.0), 50.0 + np.arange(1, 6)])
    assert np.all(rt.wilder_rsi(c2, n)[n:] == 100.0)
    # too short
    assert np.isnan(rt.wilder_rsi(np.arange(14.0), 14)).all()
    assert rt.wilder_rsi(np.arange(15.0), 14)[14] == 100.0


def test_rsi_published_example_loose():
    """A 14-period textbook table (rounds intermediate averages to 2 decimals, so a loose tolerance)."""
    c = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28,
         46.00, 46.03, 46.41, 46.22, 45.64, 46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57,
         43.42, 42.66, 43.13]
    ref = [70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38, 54.71, 50.42, 39.99, 41.46,
           41.87, 45.46, 37.30, 33.08, 37.77]
    got = rt.wilder_rsi(np.array(c), 14)[14:]
    assert np.max(np.abs(got - np.array(ref))) < 0.1


# --------------------------------------------------------------------------------------------------------------
# (b) EMA
# --------------------------------------------------------------------------------------------------------------
def test_ema_matches_pandas_ewm():
    rng = np.random.default_rng(2)
    for span in (50, 200, 5, 1):
        for length in (1, 2, 30, 700):
            x = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, length)))
            ref = pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()
            got = rt.ema(x, span)
            assert got[0] == x[0], "seeded at the first close"
            assert np.allclose(got, ref, rtol=1e-12, atol=0), (span, length)


# --------------------------------------------------------------------------------------------------------------
# (c) pivots
# --------------------------------------------------------------------------------------------------------------
def test_pivot_not_visible_before_confirmation():
    k = 5
    rng = np.random.default_rng(3)
    for _ in range(20):
        h = 100 + np.cumsum(rng.normal(0, 1, 120))
        lo = h - rng.uniform(0.1, 2.0, 120)
        full_h = rt.swing_highs(h, k)
        full_l = rt.swing_lows(lo, k)
        for p in np.flatnonzero(full_h):
            assert p not in rt.confirmed_pivots(full_h, k, p + k - 1)
            assert p in rt.confirmed_pivots(full_h, k, p + k)
            # recomputed on data through p + k - 1 the pivot does not exist; through p + k it does
            assert not rt.swing_highs(h[:p + k], k)[p]
            assert rt.swing_highs(h[:p + k + 1], k)[p]
        for p in np.flatnonzero(full_l):
            assert not rt.swing_lows(lo[:p + k], k)[p]
            assert rt.swing_lows(lo[:p + k + 1], k)[p]
        # the structure check at every t equals the one computed on data through t
        s = rt.structure_check(h, lo, k)
        for t in range(0, 120, 7):
            st = rt.structure_check(h[:t + 1], lo[:t + 1], k)
            assert np.array_equal(st, s[:t + 1], equal_nan=True)


def test_pivot_equal_highs_and_lows():
    k = 2
    # equal highs: strict before, non-strict after -> the FIRST of two equal highs is the pivot
    h = np.array([1, 2, 5, 5, 3, 2, 1, 1], float)
    assert list(np.flatnonzero(rt.swing_highs(h, k))) == [2]
    # equal value after only (t + 2): still a pivot at t (>=), not at the later one (>)
    h = np.array([1, 2, 5, 4, 5, 3, 2, 1], float)
    assert list(np.flatnonzero(rt.swing_highs(h, k))) == [2]
    # equal value before: not a pivot
    h = np.array([5, 1, 5, 1, 1, 0, 0], float)
    assert not rt.swing_highs(h, k)[2]
    lo = np.array([5, 4, 1, 1, 3, 4, 5, 5], float)
    assert list(np.flatnonzero(rt.swing_lows(lo, k))) == [2]
    lo = np.array([5, 4, 1, 2, 1, 3, 4, 5], float)
    assert list(np.flatnonzero(rt.swing_lows(lo, k))) == [2]
    lo = np.array([1, 5, 1, 5, 5, 6, 6], float)
    assert not rt.swing_lows(lo, k)[2]
    # no pivot in the first or last k sessions
    assert not rt.swing_highs(np.array([9, 1, 1, 1, 1], float), k)[0]
    assert not rt.swing_highs(np.array([1, 1, 1, 1, 9], float), k)[4]


def test_structure_ema_range_regime_checks():
    # structure: two rising highs and lows -> up; mixed -> neutral
    k = 1
    h = np.array([1, 3, 1, 4, 1, 1, 1], float)            # highs at 1 (3) and 3 (4), confirmed at 2 and 4
    lo = np.array([2, 2, 0.5, 2, 0.8, 2, 2], float)       # lows at 2 (0.5) and 4 (0.8), confirmed at 3 and 5
    s = rt.structure_check(h, lo, k)
    assert np.isnan(s[:5]).all() and s[5] == 1.0 and s[6] == 1.0
    lo2 = np.array([2, 2, 0.8, 2, 0.5, 2, 2], float)
    assert rt.structure_check(h, lo2, k)[5] == 0.0
    # E check
    c = np.array([10, 10, 10, 11, 9], float)
    e = np.array([9, 9, 9.5, 10, 10.5], float)
    chk = rt.ema_check(c, e, lag_n=2)
    assert np.isnan(chk[:2]).all() and chk[2] == 1.0 and chk[3] == 1.0 and chk[4] == 0.0
    e2 = np.array([12, 12, 11, 10.5, 10.0], float)
    chk2 = rt.ema_check(np.array([10, 10, 10, 11, 9], float), e2, lag_n=2)
    # t=2: 10 < 11 and 11 < 12 -> down; t=3: 11 > 10.5 but 10.5 < 12 -> neutral; t=4: 9 < 10 and 10 < 11 -> down
    assert chk2[2] == -1.0 and chk2[3] == 0.0 and chk2[4] == -1.0
    # R check: window of 3 for the test
    r = np.array([50, 45, 41, 40, 55, 61, 59, 30, 20, 25], float)
    rc = rt.rsi_range_check(r, win=3)
    # windows: [50,45,41] min 41>=40 up, max 50<=60 down -> both -> neutral; [45,41,40] both -> neutral;
    # [41,40,55] both; [40,55,61] up only; [55,61,59] up; [61,59,30] neither; [59,30,20] down; [30,20,25] down
    assert np.isnan(rc[:2]).all()
    assert rc[2:].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, -1.0, -1.0]
    # regime: majority of three
    S = np.array([1, 1, -1, 0, -1, np.nan])
    E = np.array([1, 0, -1, 0, 1, 1])
    R = np.array([0, 1, 0, 0, -1, 1])
    assert np.array_equal(rt.regime(S, E, R), np.array([1, 1, -1, 0, -1, np.nan]), equal_nan=True)


def test_signals_cross_and_refractory():
    x = np.array([35, 29, 31, 28, 32, 33, 29, 40, 40, 40, 40, 40, 40, 29, 40, 29, 50], float)
    cr = rt.cross_below(x, 30)
    assert list(np.flatnonzero(cr)) == [1, 3, 6, 13, 15]
    kept = rt.refractory(cr, 10)
    # 1 kept; 3 and 6 blocked (within 10 sessions of 1); 13 kept (12 after 1); 15 blocked by 13
    assert list(np.flatnonzero(kept)) == [1, 13]
    # suppressed crossings do not extend the block: crossings at 0, 9, 11 -> keep 0 and 11
    cand = np.zeros(20, bool)
    cand[[0, 9, 11]] = True
    assert list(np.flatnonzero(rt.refractory(cand, 10))) == [0, 11]
    # exactly 10 sessions later is blocked, 11 is allowed
    cand = np.zeros(30, bool)
    cand[[0, 10, 21]] = True
    assert list(np.flatnonzero(rt.refractory(cand, 10))) == [0, 21]
    assert not rt.cross_below(np.array([np.nan, 20.0]), 30)[1]


# --------------------------------------------------------------------------------------------------------------
# (e) outcomes by sessions
# --------------------------------------------------------------------------------------------------------------
def _irregular_dates(n, rng):
    """Business days with random extra holes, so calendar offsets and session offsets differ."""
    d = pd.bdate_range("2023-01-02", periods=int(n * 1.6))
    keep = np.sort(rng.choice(len(d), n, replace=False))
    return pd.DatetimeIndex(d[keep])


def test_outcomes_index_by_own_sessions():
    rng = np.random.default_rng(5)
    n = 320
    dates = _irregular_dates(n, rng)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    lo = c * (1 - rng.uniform(0, 0.05, n))
    h = c * (1 + rng.uniform(0, 0.05, n))
    o = (lo + h) / 2
    bars = pd.DataFrame({"date": dates, "o": o, "h": h, "l": lo, "c": c})
    # SMH trades on every business day (a superset of the name's dates)
    smh_dates = pd.bdate_range(dates[0], dates[-1])
    smh = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(smh_dates)))), index=smh_dates)
    f = rt.name_frame(bars, smh)
    for t in range(n - 10):
        assert f["R10"][t] == c[t + 10] / c[t] - 1.0
        assert f["W10"][t] == float(c[t + 10] > c[t])
        assert f["MAE10"][t] == lo[t + 1:t + 11].min() / c[t] - 1.0
        smh_r = smh[dates[t + 10]] / smh[dates[t]] - 1.0
        assert f["R10_SMH"][t] == smh_r
        assert f["X10_SMH"][t] == f["R10"][t] - smh_r
    assert np.isnan(f["R10"][n - 10:]).all() and np.isnan(f["W10"][n - 10:]).all()
    # the 10th session is not 10 business days or 14 calendar days later here
    diffs = [(dates[t + 10] - dates[t]).days for t in range(n - 10)]
    assert len(set(diffs)) > 3
    # exit link by sessions: sessions t+1..t+60, rows need 60 future sessions
    xl = f["exit_link"].to_numpy()
    for t in range(n - 60):
        T = next((j for j in range(1, 61) if h[t + j] >= 1.2 * c[t]), None)
        S = next((j for j in range(1, 61) if c[t + j] <= 0.85 * c[t]), None)
        exp = 1.0 if (T is not None and (S is None or T < S)) else (-1.0 if S is not None else 0.0)
        assert xl[t] == exp, t
    assert np.isnan(xl[n - 60:]).all()
    # beta over the 252 returns of sessions t-251..t (SMH returns between the name's own session dates)
    s_al = smh.reindex(dates).to_numpy()
    for t in (252, 260, n - 1):
        ry = c[t - 251:t + 1] / c[t - 252:t] - 1
        rx = s_al[t - 251:t + 1] / s_al[t - 252:t] - 1
        b = np.cov(rx, ry, ddof=1)[0, 1] / np.var(rx, ddof=1)
        assert abs(f["beta"][t] - b) < 1e-10
        if t + 10 < n:
            assert abs(f["X10_beta"][t] - (f["R10"][t] - b * f["R10_SMH"][t])) < 1e-12
    assert np.isnan(f["beta"][:252]).all()


def test_exit_link_tie_is_stop():
    c = np.array([10.0] + [10.0] * 59 + [10.0])
    h = c.copy()
    c[5] = 8.0          # close <= 8.5 at session 5
    h[5] = 12.5         # and high >= 12 in the same session -> stop
    xl = rt.exit_link(h, c)
    assert xl[0] == -1.0
    h2 = c.copy()
    h2[4] = 12.5        # target one session before the stop -> target
    h2[5] = 12.5
    assert rt.exit_link(h2, c)[0] == 1.0
    c3 = np.full(61, 10.0)
    assert rt.exit_link(c3, c3)[0] == 0.0 and np.isnan(rt.exit_link(c3, c3)[1])


def test_cross_section_breadth_and_x10():
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02"] * 4 + ["2024-01-03"] * 2),
        "rsi14": [25, 35, 29, 50, 10, 60],
        "elig": [True, True, True, False, True, True],
        "known": [True, True, True, False, True, True],
        "R10": [0.1, -0.1, 0.3, 9.0, 0.2, 0.0],
    })
    out = rt.cross_section(panel.copy(), "elig")
    assert np.allclose(out["breadth"][:4], 2 / 3) and np.allclose(out["breadth"][4:], 0.5)
    assert out["market_wide"].all()
    assert np.allclose(out["X10"][:3], np.array([0.1, -0.1, 0.3]) - 0.1)
    assert np.isnan(out["X10"][3])
    assert np.allclose(out["X10"][4:], [0.1, -0.1])


# --------------------------------------------------------------------------------------------------------------
# (f) the reversal trade
# --------------------------------------------------------------------------------------------------------------
BASE = {   # session: (open, high, low, close); signal s = 0; bottom m = 9.0 at 1; higher low 9.4 at 5 (confirmed 8)
    0: (10.0, 10.2, 9.5, 9.6), 1: (9.5, 9.7, 9.0, 9.2), 2: (9.7, 10.0, 9.6, 9.8), 3: (9.9, 10.6, 9.8, 10.2),
    4: (10.3, 10.4, 9.7, 10.0), 5: (10.0, 10.0, 9.4, 9.6), 6: (9.7, 10.1, 9.6, 10.0), 7: (10.0, 10.4, 9.9, 10.3),
    8: (10.3, 10.6, 10.1, 10.5), 9: (10.5, 11.0, 10.3, 10.8),
}


def _path(rows: dict):
    n = max(rows) + 1
    o, h, lo, c = (np.array([rows[i][j] for i in range(n)], float) for j in range(4))
    for i in range(n):
        assert lo[i] <= min(o[i], c[i]) and h[i] >= max(o[i], c[i]), f"bad bar {i}"
    return o, h, lo, c


def _entry(rows, ema50=None, **kw):
    o, h, lo, c = _path(rows)
    e50 = np.zeros(len(c)) if ema50 is None else ema50
    return rt.find_entry(h, lo, c, e50, rt.swing_lows(lo, 3), 0, **kw), (o, h, lo, c)


def test_trade_entry_basic():
    ent, _ = _entry(BASE)
    assert ent["entered"] and ent["e"] == 9
    assert ent["m"] == 9.0 and ent["a1"] == 1 and ent["t2"] == 5 and ent["L2"] == 9.4 and ent["H1"] == 10.6
    # the close must also be above EMA50 that day
    e50 = np.zeros(10)
    e50[9] = 11.0
    ent2, _ = _entry(BASE, ema50=e50)
    assert not ent2["entered"] and ent2["status"] == "censored"
    # truncated before t2 + 3 the higher low is not known
    ent3, _ = _entry(BASE, until=7)
    assert not ent3["entered"] and ent3["t2"] == -1


def _trade(rows, e, stop0, target, **kw):
    o, h, lo, c = _path(rows)
    return rt.simulate_trade(o, h, lo, c, rt.swing_lows(lo, 3), e, stop0, target, **kw)


def test_trade_stop_gap():
    rows = dict(BASE)
    rows[10] = (9.0, 9.2, 8.8, 9.1)          # opens below the stop 9.4
    ent, _ = _entry(rows)
    assert ent["e"] == 9
    tr = _trade(rows, 9, ent["L2"], 10.8 + 2 * 1.4)
    f = tr["fills"]
    assert len(f) == 1 and f[0]["kind"] == "stop" and f[0]["px"] == 9.0 and f[0]["i"] == 10 and f[0]["w"] == 1.0
    assert tr["gapped_stop"]
    exp_r = (9.0 * 0.999 - 10.8 * 1.001) / (10.8 - 9.4)
    assert abs(tr["r_mult"] - exp_r) < 1e-12
    assert abs(tr["pct"] - (9.0 * 0.999 / (10.8 * 1.001) - 1)) < 1e-12
    rows[10] = (10.0, 10.2, 9.3, 9.5)        # trades through the stop intraday: fill at the stop
    tr = _trade(rows, 9, 9.4, 13.6)
    assert tr["fills"][0]["px"] == 9.4 and not tr["gapped_stop"]


def test_trade_target_gap_and_time_exit():
    rows = dict(BASE)
    rows[10] = (14.0, 14.5, 13.9, 14.2)      # opens above the target 13.6
    rows[11] = (14.1, 14.3, 13.95, 14.0)
    tr = _trade(rows, 9, 9.4, 13.6, max_hold=2)
    f = tr["fills"]
    assert f[0]["kind"] == "target" and f[0]["px"] == 14.0 and f[0]["w"] == 0.5
    assert f[1]["kind"] == "time" and f[1]["px"] == 14.0 and f[1]["i"] == 11 and f[1]["w"] == 0.5
    proceeds = 0.5 * 14.0 * 0.999 + 0.5 * 14.0 * 0.999
    assert abs(tr["r_mult"] - (proceeds - 10.8 * 1.001) / 1.4) < 1e-12
    assert abs(tr["pct"] - (proceeds / (10.8 * 1.001) - 1)) < 1e-12
    assert tr["hold"] == 2 and not tr["open_at_end"]
    rows[10] = (12.0, 13.7, 11.9, 13.0)      # reaches the target intraday: fill at the target
    tr = _trade(rows, 9, 9.4, 13.6, max_hold=2)
    assert tr["fills"][0]["px"] == 13.6


def test_trade_stop_and_target_same_session():
    rows = dict(BASE)
    rows[10] = (10.9, 13.8, 9.3, 10.0)       # high >= 13.6 and low < 9.4 in one session: stop first
    tr = _trade(rows, 9, 9.4, 13.6)
    f = tr["fills"]
    assert len(f) == 1 and f[0]["kind"] == "stop" and f[0]["px"] == 9.4 and f[0]["w"] == 1.0
    assert not tr["target_hit"]


def _trail_rows(target_session: int):
    lows = [10.0, 9.8, 9.9, 10.1, 9.8, 9.9, 9.7, 9.5, 9.8, 10.2, 10.6, 11.0, 9.3, 11.3, 11.5, 11.8, 11.2, 11.6,
            11.9, 12.1, 12.0, 10.8]
    rows = {i: (lo + 0.3, lo + 0.6, lo, lo + 0.4) for i, lo in enumerate(lows)}
    lo_t = lows[target_session]
    rows[target_session] = (lo_t + 0.2, 13.0, lo_t, lo_t + 0.5)   # high 13.0 >= target 12.9
    rows[21] = (11.5, 11.6, 10.8, 11.0)
    return rows


def test_trade_trailing_onto_newly_confirmed_swing_lows_only():
    rows = _trail_rows(11)
    o, h, lo, c = _path(rows)
    sl3 = rt.swing_lows(lo, 3)
    assert list(np.flatnonzero(sl3)) == [7, 12, 16]     # 7 confirmed at 10 (before the target at 11)
    e = 5
    entry = c[e]                                        # 10.3
    stop0 = 9.0
    target = entry + 2 * (entry - stop0)                # 12.9
    tr = rt.simulate_trade(o, h, lo, c, sl3, e, stop0, target)
    f = tr["fills"]
    assert f[0]["kind"] == "target" and f[0]["i"] == 11 and abs(f[0]["px"] - target) < 1e-12
    # session 12's low 9.3 is below the pre-target swing low 9.5 (ignored) but above 9.0: no exit there
    assert [(j, p) for j, p, _ in tr["trail"]] == [(15, 12), (19, 16)]
    assert [s for *_, s in tr["trail"]] == [9.3, 11.2]
    assert f[1]["kind"] == "trail_stop" and f[1]["i"] == 21 and f[1]["px"] == 11.2 and not f[1]["gapped"]
    exp = (0.5 * target * 0.999 + 0.5 * 11.2 * 0.999 - entry * 1.001) / (entry - stop0)
    assert abs(tr["r_mult"] - exp) < 1e-12
    # before the target the stop stays at L2 even though 7 (9.5) is confirmed at 10
    rows_nt = _trail_rows(11)
    rows_nt[11] = (11.3, 11.6, 11.0, 11.4)              # no target at 11 (or later: highs stay below 12.9)
    o2, h2, lo2, c2 = _path(rows_nt)
    tr2 = rt.simulate_trade(o2, h2, lo2, c2, rt.swing_lows(lo2, 3), e, stop0, target)
    assert tr2["trail"] == [] and tr2["fills"][0]["kind"] == "data_end" and tr2["final_stop"] == 9.0


def test_trade_trailing_includes_confirmation_at_target_close():
    rows = _trail_rows(10)                              # the target session is 10, when pivot 7 is confirmed
    o, h, lo, c = _path(rows)
    tr = rt.simulate_trade(o, h, lo, c, rt.swing_lows(lo, 3), 5, 9.0, c[5] + 2 * (c[5] - 9.0))
    assert tr["fills"][0]["kind"] == "target" and tr["fills"][0]["i"] == 10
    assert tr["trail"][0][:2] == (10, 7)               # stop raised to 9.5 at the close of 10
    f = tr["fills"][1]
    assert f["kind"] == "trail_stop" and f["i"] == 12 and f["px"] == min(o[12], 9.5)


def test_trade_trailing_never_lowers_the_stop():
    # a pivot confirmed after the target whose low is below the current stop is ignored
    lows = [10.0, 9.9, 9.8, 9.7, 9.3, 9.6, 9.9, 10.0, 10.2, 10.4, 10.6]
    rows = {i: (lo + 0.3, lo + 0.6, lo, lo + 0.4) for i, lo in enumerate(lows)}
    rows[5] = (9.7, 10.4, 9.6, 10.3)                    # entry close 10.3 at 5, stop 9.5 (above pivot 4's 9.3)
    rows[6] = (10.4, 12.0, 9.9, 11.0)                   # target 10.3 + 1.6 = 11.9 hit at 6
    o, h, lo, c = _path(rows)
    sl3 = rt.swing_lows(lo, 3)
    assert sl3[4]                                       # confirmed at 7, after the target, low 9.3 < stop 9.5
    tr = rt.simulate_trade(o, h, lo, c, sl3, 5, 9.5, 11.9)
    assert tr["trail"] == [] and tr["final_stop"] == 9.5


def test_trade_reset_on_new_low_before_entry():
    rows = {i: BASE[i] for i in range(9)}
    rows.update({9: (10.4, 10.6, 10.2, 10.5), 10: (9.4, 9.5, 8.7, 8.9), 11: (9.6, 9.9, 9.5, 9.8),
                 12: (9.9, 10.7, 9.8, 10.65), 13: (10.1, 10.2, 9.6, 9.9), 14: (9.7, 9.8, 9.1, 9.3),
                 15: (9.5, 10.0, 9.4, 9.8), 16: (9.8, 10.3, 9.7, 10.1), 17: (10.2, 10.6, 10.0, 10.5),
                 18: (10.4, 11.0, 10.3, 10.8)})
    ent, _ = _entry(rows)
    # without the reset, session 12 (close 10.65 > old H1 10.6) would have been the entry
    assert ent["entered"] and ent["e"] == 18
    assert ent["m"] == 8.7 and ent["a1"] == 10 and ent["t2"] == 14 and ent["L2"] == 9.1 and ent["H1"] == 10.7
    assert ent["resets"] == 2


def test_trade_no_entry_within_60_sessions():
    rows = dict(BASE)
    for i in range(9, 75):
        rows[i] = (10.5, 11.0, 10.3, 10.8)              # closes above H1 = 10.6 every day, no new low, no pivots
    n = 75
    for allow_from, expect in ((60, 60), (61, None)):
        e50 = np.where(np.arange(n) >= allow_from, 0.0, 100.0)
        ent, _ = _entry(rows, ema50=e50)
        if expect is None:
            assert not ent["entered"] and ent["status"] == "no_entry_60" and ent["last"] == 60
        else:
            assert ent["entered"] and ent["e"] == expect
    # a window cut by the data end without an entry is censored, not 'no entry within 60'
    short = {i: rows[i] for i in range(30)}
    ent, _ = _entry(short, ema50=np.full(30, 100.0))
    assert not ent["entered"] and ent["status"] == "censored"


def test_trade_costs_and_data_end_mark():
    rows = dict(BASE)
    rows[10] = (10.9, 11.2, 10.7, 11.0)
    rows[11] = (11.0, 11.3, 10.8, 11.1)
    tr = _trade(rows, 9, 9.4, 13.6, max_hold=2)
    assert tr["fills"][0]["kind"] == "time" and tr["fills"][0]["px"] == 11.1
    assert abs(tr["r_mult"] - (11.1 * 0.999 - 10.8 * 1.001) / 1.4) < 1e-12
    assert abs(tr["pct"] - (11.1 * 0.999 / (10.8 * 1.001) - 1)) < 1e-12
    tr = _trade(rows, 9, 9.4, 13.6)                     # 250-session hold runs past the data: mark, no exit cost
    assert tr["open_at_end"] and tr["fills"][0]["kind"] == "data_end" and tr["fills"][0]["px"] == 11.1
    assert abs(tr["r_mult"] - (11.1 - 10.8 * 1.001) / 1.4) < 1e-12
    # a costless round trip at the same price loses exactly the two fees
    flat = {i: (10.0, 10.0, 10.0, 10.0) for i in range(5)}
    tr = _trade(flat, 0, 9.0, 12.0, max_hold=4)
    assert abs(tr["pct"] - (0.999 / 1.001 - 1)) < 1e-13
    assert abs(tr["r_mult"] - (10 * 0.999 - 10 * 1.001) / 1.0) < 1e-12


def test_matched_entries_use_same_stop_distance_and_quarter():
    # one signal name (BASE path, padded) and two pool names in one quarter
    dates = pd.bdate_range("2024-01-02", periods=40)
    rows = dict(BASE)
    for i in range(10, 40):
        rows[i] = (10.9, 11.2, 10.7, 11.0)
    o, h, lo, c = _path(rows)
    f_sig = pd.DataFrame({"date": dates, "o": o, "h": h, "l": lo, "c": c, "ema50": np.zeros(40),
                          "sl3": rt.swing_lows(lo, 3)})
    rng = np.random.default_rng(9)
    pools = {}
    for tk in ("P1", "P2"):
        cc = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, 40)))
        pools[tk] = pd.DataFrame({"date": dates, "o": cc, "h": cc * 1.01, "l": cc * 0.99, "c": cc,
                                  "ema50": np.zeros(40), "sl3": rt.swing_lows(cc * 0.99, 3)})
    frames = {"SIG": f_sig, **pools}
    signals = pd.DataFrame({"ticker": ["SIG"], "date": [dates[0]], "i": [0], "month": [202401], "regime": [-1.0]})
    pool = pd.DataFrame([{"ticker": tk, "date": dates[i], "i": i, "quarter": 20241} for tk in pools for i in range(5, 30)])
    out = rt.run_trades(frames, signals, pool, seed=rt.SEED, n_match=20)
    row = out.iloc[0]
    assert row["entered"] and row["entry_i"] == 9 and abs(row["stop_pct"] - 1.4 / 10.8) < 1e-15
    assert row["entry_quarter"] == 20241
    # replay the draw: the pool is ordered by (date, ticker), one generator seeded 20261211
    pool = pool.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    rng2 = np.random.default_rng(rt.SEED)
    pick = rng2.choice(len(pool), size=20, replace=False)
    rs = []
    for j in pick:
        tk, t = pool.loc[j, "ticker"], int(pool.loc[j, "i"])
        F = frames[tk]
        entry = F["c"][t]
        stop0 = entry * (1 - row["stop_pct"])
        res = rt.simulate_trade(F["o"].tolist(), F["h"].tolist(), F["l"].tolist(), F["c"].tolist(),
                                F["sl3"].tolist(), t, stop0, entry + 2 * (entry - stop0))
        rs.append(res["r_mult"])
    assert abs(row["matched_mean_r"] - np.mean(rs)) < 1e-12


# --------------------------------------------------------------------------------------------------------------
# (g) bootstrap
# --------------------------------------------------------------------------------------------------------------
def _null_panel(rng, months=60, base_per_month=150, month_sd=1.0, poisson=True):
    ya, ga, yb, gb = [], [], [], []
    for m in range(months):
        mu = rng.normal(0, month_sd)                 # strong common month effect
        nb = base_per_month
        na = rng.poisson(4) if poisson else 4
        yb.append(mu + rng.normal(0, 1, nb)); gb.append(np.full(nb, m))
        ya.append(mu + rng.normal(0, 1, na)); ga.append(np.full(na, m))
    return np.concatenate(ya), np.concatenate(ga), np.concatenate(yb), np.concatenate(gb)


def test_bootstrap_null_interval_covers_zero():
    rng = np.random.default_rng(11)
    ya, ga, yb, gb = _null_panel(rng)
    res = rt.cluster_bootstrap(ya, ga, yb, gb, 5000, rt.SEED)
    assert res["ci95"][0] <= 0 <= res["ci95"][1], res
    assert res["p"] > 0.05
    covered = 0
    reps = 100
    for r in range(reps):
        ya, ga, yb, gb = _null_panel(np.random.default_rng(100 + r))
        res = rt.cluster_bootstrap(ya, ga, yb, gb, 1000, rt.SEED)
        covered += res["ci95"][0] <= 0 <= res["ci95"][1]
    assert covered >= 88, covered                    # nominal 95%


def test_bootstrap_recomputes_baseline_in_each_resample():
    rng = np.random.default_rng(12)
    ya, ga, yb, gb = _null_panel(rng, months=12, base_per_month=20)
    res = rt.cluster_bootstrap(ya, ga, yb, gb, 300, rt.SEED, return_draws=True)
    labels = res["labels"]
    for b in range(300):                             # brute force: concatenate the drawn months' raw rows
        ms = labels[res["draws"][b]]
        a = np.concatenate([ya[ga == m] for m in ms])
        bb = np.concatenate([yb[gb == m] for m in ms])
        if len(a) == 0:                              # no signal month drawn: the draw is undefined
            assert not np.isfinite(res["dstar"][b])
            continue
        assert abs(res["dstar"][b] - (a.mean() - bb.mean())) < 1e-10
    # with strong common month effects a fixed baseline would be far noisier than the recomputed one
    ya, ga, yb, gb = _null_panel(np.random.default_rng(13), month_sd=2.0, poisson=False)
    rec = rt.cluster_bootstrap(ya, ga, yb, gb, 2000, rt.SEED, return_draws=True)
    labels = rec["labels"]
    SA = np.array([ya[ga == m].sum() for m in labels])
    NA = np.array([(ga == m).sum() for m in labels], float)
    fixed = SA[rec["draws"]].sum(1) / NA[rec["draws"]].sum(1) - yb.mean()
    assert np.nanstd(fixed) > 2 * rec["se_boot"]
    # the point estimate is the plain difference of means
    assert abs(rec["d"] - (ya.mean() - yb.mean())) < 1e-15


def test_bootstrap_p_and_t_definitions():
    rng = np.random.default_rng(14)
    ya = rng.normal(0.5, 1, 400); ga = rng.integers(0, 40, 400)
    yb = rng.normal(0, 1, 4000); gb = rng.integers(0, 40, 4000)
    res = rt.cluster_bootstrap(ya, ga, yb, gb, 2000, rt.SEED, return_draws=True)
    ds = res["dstar"]
    assert res["p"] == 2 * min(np.mean(ds <= 0), np.mean(ds >= 0))
    assert abs(res["t"] - res["d"] / np.std(ds, ddof=1)) < 1e-12
    assert res["ci95"] == [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
    # same seed -> same draws
    res2 = rt.cluster_bootstrap(ya, ga, yb, gb, 2000, rt.SEED)
    assert res2["ci95"] == res["ci95"] and res2["p"] == res["p"]


def test_top_month_share_contributions_sum_to_d():
    rng = np.random.default_rng(15)
    ya = rng.normal(0.2, 1, 300); ga = rng.integers(0, 30, 300)
    yb = rng.normal(0, 1, 3000); gb = rng.integers(0, 30, 3000)
    labels, contrib, d = rt.month_contributions(ya, ga, yb, gb)
    assert abs(contrib.sum() - d) < 1e-12
    res = rt.top_month_share(ya, ga, yb, gb)
    top = np.sort(np.sign(d) * contrib)[::-1][:5]
    assert abs(res["share"] - np.sign(d) * top.sum() / d) < 1e-12


# --------------------------------------------------------------------------------------------------------------
# (h) Holm
# --------------------------------------------------------------------------------------------------------------
def test_holm_known_examples():
    adj = rt.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert (adj <= 0.05).tolist() == [True, False, False, True]
    assert np.allclose(rt.holm([0.001, 0.2, 0.5, 0.02]), [0.004, 0.4, 0.5, 0.06])
    assert np.allclose(rt.holm([0.4, 0.5]), [0.8, 0.8])
    assert np.allclose(rt.holm([0.3, 0.6, 0.9]), [0.9, 1.0, 1.0])


# --------------------------------------------------------------------------------------------------------------
# (d) truncation invariance on the real data
# --------------------------------------------------------------------------------------------------------------
PREFIX_COLS = ["rsi14", "rsi14_prev", "rsi7", "rsi21", "ema50", "ema200", "ema200_lag20", "chk_s", "chk_e",
               "chk_r", "regime", "known", "o30", "lt30", "o30_rsi7", "o30_rsi21", "o20", "p40", "beta"]


def _same(a, b) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.dtype == bool or b.dtype == bool:
        return np.array_equal(a, b)
    return np.array_equal(a.astype(float), b.astype(float), equal_nan=True)


def test_truncation_invariance_real_data():
    if not DATA_PATH or not os.path.exists(DATA_PATH):
        raise AssertionError("set --data (or RSI_DATA) to the parquet copy; this test needs the real data")
    from fearsignal.universe import tickers
    U = tickers()
    bars, _ = rt.load_bars(DATA_PATH, U + list(rt.REFS))
    frames, _, panel = rt.build(bars, U)
    arr = {tk: rt._arrays(f) for tk, f in frames.items()}
    rng = np.random.default_rng(rt.SEED)
    E = panel[panel["elig"]]
    pairs = []
    pick = lambda df, k: [(r.ticker, int(r.i)) for r in df.iloc[rng.choice(len(df), k, replace=False)].itertuples()]
    pairs += pick(E, 40)                                            # random eligible name-days
    pairs += pick(E[E["o30"]], 12)                                  # O30 signal days
    pairs += pick(E[E["p40"]], 6)                                   # P40 days
    pairs += pick(E[E["i"] == E.groupby("ticker")["i"].transform("min")], 4)   # first eligible day of a name
    # entry days and the day before them
    sig = E[E["o30"]]
    entries = []
    for r in sig.iloc[rng.choice(len(sig), 60, replace=False)].itertuples():
        A = arr[r.ticker]
        ent = rt.find_entry(A["h"], A["l"], A["c"], A["ema50"], A["sl3"], int(r.i))
        if ent["entered"]:
            entries.append((r.ticker, ent["e"]))
    for tk, e in entries[:8]:
        pairs += [(tk, e), (tk, e - 1)]
    # days right at a k=5 pivot confirmation and one before
    conf = []
    for tk in rng.choice(sorted(frames), 4, replace=False):
        f = frames[tk]
        p = np.flatnonzero(f["sh5"].to_numpy())
        p = p[(p + 5 >= 260) & (p + 5 < len(f) - 1)]
        q = int(rng.choice(p))
        conf += [(tk, q + 5), (tk, q + 4)]
    pairs += conf
    pairs += [(tk, e + 3) for tk, e in entries[:4]]                 # inside a live trade (exits through t)
    assert len(pairs) >= 30
    n_checked = 0
    n_entry_checks = 0
    n_trade_checks = 0
    for tk, t in pairs:
        F = frames[tk]
        date_t = F["date"].iloc[t]
        tb = {k: b[b["date"] <= date_t] for k, b in bars.items()}
        fr_t, _, panel_t = rt.build(tb, U, breadth_mask="known")
        G = fr_t[tk]
        assert len(G) == t + 1
        for col in PREFIX_COLS:
            assert _same(F[col].to_numpy()[:t + 1], G[col].to_numpy()), (tk, t, col)
        for col, k in (("sh5", 5), ("sl5", 5), ("sh3", 3), ("sl3", 3)):
            assert np.array_equal(rt.confirmed_pivots(F[col].to_numpy(), k, t),
                                  rt.confirmed_pivots(G[col].to_numpy(), k, t)), (tk, t, col)
        # breadth and the market-wide flag at t (full: eligible names; truncated: names known-eligible at t)
        rf = panel[(panel["ticker"] == tk) & (panel["i"] == t)].iloc[0]
        rtr = panel_t[(panel_t["ticker"] == tk) & (panel_t["i"] == t)].iloc[0]
        if np.isfinite(rf["breadth"]):
            assert rf["breadth"] == rtr["breadth"] and rf["market_wide"] == rtr["market_wide"], (tk, t)
            assert rf["n_breadth"] == rtr["n_breadth"]
        # reversal-entry decisions for every O30 of this name up to t
        At = rt._arrays(G)
        A = arr[tk]
        for s in np.flatnonzero(F["o30"].to_numpy()[:t + 1]):
            full = rt.find_entry(A["h"], A["l"], A["c"], A["ema50"], A["sl3"], int(s))
            tru = rt.find_entry(At["h"], At["l"], At["c"], At["ema50"], At["sl3"], int(s))
            if full["entered"] and full["e"] <= t:
                assert tru["entered"] and tru["e"] == full["e"], (tk, t, s)
                for key in ("m", "a1", "t2", "H1", "L2", "resets"):
                    assert tru[key] == full[key], (tk, t, s, key)
                # the trade's fills and stop moves through t are the same
                e = full["e"]
                ftr = rt.simulate_trade(A["o"], A["h"], A["l"], A["c"], A["sl3"], e, full["L2"],
                                        A["c"][e] + 2 * (A["c"][e] - full["L2"]))
                ttr = rt.simulate_trade(At["o"], At["h"], At["l"], At["c"], At["sl3"], e, tru["L2"],
                                        At["c"][e] + 2 * (At["c"][e] - tru["L2"]))
                fa = [(f["i"], f["px"], f["kind"]) for f in ftr["fills"] if f["i"] <= t and f["kind"] != "data_end"]
                fb = [(f["i"], f["px"], f["kind"]) for f in ttr["fills"] if f["kind"] != "data_end"]
                assert fa == fb, (tk, t, s)
                assert [x for x in ftr["trail"] if x[0] <= t] == ttr["trail"], (tk, t, s)
                n_trade_checks += 1
            else:
                assert not tru["entered"], (tk, t, s)
                st = rt.find_entry(A["h"], A["l"], A["c"], A["ema50"], A["sl3"], int(s), until=t)
                for key in ("m", "a1", "t2", "resets"):
                    assert tru[key] == st[key], (tk, t, s, key)
            n_entry_checks += 1
        n_checked += 1
    assert n_checked >= 30
    print(f"    truncation: {n_checked} (name, t) pairs, {n_entry_checks} entry decisions, "
          f"{n_trade_checks} live-trade paths", flush=True)


def test_eligibility_and_data_facts_real_data():
    if not DATA_PATH or not os.path.exists(DATA_PATH):
        raise AssertionError("set --data (or RSI_DATA)")
    from fearsignal.universe import tickers
    U = tickers()
    bars, info = rt.load_bars(DATA_PATH, U + list(rt.REFS))
    assert len(U) == 134 and all(tk in bars for tk in U + list(rt.REFS))
    frames, _, panel = rt.build(bars, U)
    E = panel[panel["elig"]]
    assert E["i"].min() == 252                                      # 250 prior sessions and the beta window
    assert str(pd.Timestamp(E["date"].min()).date()) == "2022-01-03"
    # every eligible t has t + 10 sessions; outcomes complete
    assert np.isfinite(E[["W10", "R10", "X10", "X10_SMH", "X10_beta", "MAE10", "D10"]].to_numpy()).all()
    # outcomes on the real data index forward by rows of the same name
    rng = np.random.default_rng(7)
    for r in E.iloc[rng.choice(len(E), 200, replace=False)].itertuples():
        f = frames[r.ticker]
        assert r.R10 == f["c"].iloc[r.i + 10] / f["c"].iloc[r.i] - 1.0
    # the forward-completeness part of eligibility is the same for every name on a date
    kn = panel[panel["known"]]
    assert (kn.groupby("date")["elig"].nunique() == 1).all()


# --------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    global DATA_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("-k", default=None, help="run only tests whose name contains this")
    args = ap.parse_args(argv)
    DATA_PATH = args.data
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    if args.k:
        tests = [(n, f) for n, f in tests if args.k in n]
    passed, failed = 0, []
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            passed += 1
            print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failed.append(name)
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"\n{passed} passed, {len(failed)} failed, {len(tests)} total")
    if failed:
        print("failed: " + ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
