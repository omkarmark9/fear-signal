"""letf_engine.py on synthetic data only: the fund path, fills, the position life cycle, portfolio accounting,
policies and the future-perturbation test, controls, Wald's identity with positive and negative controls, the
statistics against known values, the trial registry and speed."""
import json
import math
import os
import time

import numpy as np
import pandas as pd
import pytest

import growth as G
import letf_engine as E
from fy_helpers import bars_market, bdays, make_bars


# =====================================================================================================================
# Helpers
# =====================================================================================================================

def _ohlc(n, seed=1, sd=0.02):
    rng = np.random.default_rng(seed)
    C = 100 * np.exp(np.cumsum(rng.normal(0, sd, n)))
    prev = np.r_[C[0], C[:-1]]
    O = prev * np.exp(rng.normal(0, 0.3 * sd, n))
    H = np.maximum(O, C) * np.exp(np.abs(rng.normal(0, 0.5 * sd, n)))
    Lo = np.minimum(O, C) * np.exp(-np.abs(rng.normal(0, 0.5 * sd, n)))
    return O, H, Lo, C


def gbm_market(n=2000, seed=3, mu=0.08, sigma=0.2, rate=0.03, funds=None, start="1990-01-02", vix=True,
               gap_share=0.2):
    rng = np.random.default_rng(seed)
    lc = E.gbm_log_close(n, mu, sigma, rng)
    bars = E.bars_from_log_close(lc, rng, sigma_d=sigma / math.sqrt(252), start=start, gap_share=gap_share)
    series = {"VIX": pd.DataFrame({"date": bars["date"], "vix": 12 + 25 * rng.random(n)})} if vix else None
    funds = funds or {"F3": ("U", 3.0, 0.0095, 10.0), "F2": ("U", 2.0, 0.0095, 10.0), "F1": ("U", 1.0, 0.0009, 2.0)}
    return E.synthetic_market({"U": bars}, funds, rate=rate, series=series)


def one_trade(target_days, n):
    t = np.zeros(n)
    t[list(target_days)] = 1.0
    return t


def run_one(closes, sp, *, opens=None, highs=None, lows=None, target=None, book=E.Book(), cost_bps=0.0, rate=0.0):
    n = len(closes)
    m = bars_market(E, {"F": closes}, rate=rate, opens={"F": opens} if opens is not None else None,
                    highs={"F": highs} if highs is not None else None, lows={"F": lows} if lows is not None else None,
                    cost_bps={"F": cost_bps})
    tgt = one_trade([0], n) if target is None else np.asarray(target, float)
    return m, E.run(m, E.Sleeve("s", "F", tgt, sp), book)


# =====================================================================================================================
# 1. Fund path
# =====================================================================================================================

@pytest.mark.parametrize("L", [1.0, 2.0, 3.0, -1.0, -2.0, -3.0])
def test_fund_path_matches_the_closed_form(L):
    n = 400
    O, H, Lo, C = _ohlc(n)
    dates = bdays("2003-01-02", n)
    d = G.accrual_fraction(dates)
    rf = 0.01 + 0.04 * np.abs(np.sin(np.arange(n) / 50))
    c = 0.0095
    p = E.fund_path(O, H, Lo, C, rf, d, L, c)
    r_u = C[1:] / C[:-1] - 1
    k = ((L - 1) * rf[:-1] + c) * d[1:]                       # the rate of the previous session over (t-1, t]
    close = 100 * np.r_[1.0, np.cumprod(1 + L * r_u - k)]
    np.testing.assert_allclose(p["close"], close, rtol=1e-12)
    np.testing.assert_allclose(p["ret"][1:], L * r_u - k, rtol=1e-9, atol=1e-15)
    hi_u, lo_u = (H, Lo) if L > 0 else (Lo, H)                # an inverse fund's high comes from the low
    pf = close[:-1]
    o = pf * (1 + L * (O[1:] / C[:-1] - 1) - k)
    h = pf * (1 + L * (hi_u[1:] / C[:-1] - 1) - k)
    lw = pf * (1 + L * (lo_u[1:] / C[:-1] - 1) - k)
    np.testing.assert_allclose(p["open"][1:], o, rtol=1e-12)
    np.testing.assert_allclose(p["high"][1:], np.maximum(h, np.maximum(o, close[1:])), rtol=1e-12)
    np.testing.assert_allclose(p["low"][1:], np.minimum(lw, np.minimum(o, close[1:])), rtol=1e-12)
    assert np.all(p["high"] >= p["low"]) and p["dead_from"] == -1
    # the literal mapping (no carry in the intraday prices); the close is the same
    q = E.fund_path(O, H, Lo, C, rf, d, L, c, intraday_carry=False)
    np.testing.assert_allclose(q["open"][1:], pf * (1 + L * (O[1:] / C[:-1] - 1)), rtol=1e-12)
    np.testing.assert_allclose(q["close"], close, rtol=1e-12)


def test_fund_path_zero_floor():
    d = np.r_[0.0, np.full(4, 1 / 360)]
    C = np.array([100.0, 100.0, 100 * (1 - 1 / 3), 80.0, 90.0])        # a -1/3 day kills a 3x fund
    O = np.r_[C[0], C[:-1]]
    p = E.fund_path(O, np.maximum(O, C), np.minimum(O, C), C, 0.0, d, 3.0)
    assert p["dead_from"] == 2
    assert np.all(p["close"][2:] == 0) and np.all(p["open"][3:] == 0) and np.all(p["high"][3:] == 0)
    assert p["close"][1] == pytest.approx(100.0)
    # an inverse fund dies on a +1/|L| day; with financing the floor is reached a little before -1/L
    C2 = np.array([100.0, 100.0, 150.0, 140.0, 130.0])
    O2 = np.r_[C2[0], C2[:-1]]
    assert E.fund_path(O2, np.maximum(O2, C2), np.minimum(O2, C2), C2, 0.0, d, -2.0)["dead_from"] == 2
    C3 = np.array([100.0, 100.0, 100 * (1 - 1 / 3) + 1e-9, 80.0, 90.0])
    O3 = np.r_[C3[0], C3[:-1]]
    assert E.fund_path(O3, np.maximum(O3, C3), np.minimum(O3, C3), C3, 0.0, d, 3.0)["dead_from"] == -1
    assert E.fund_path(O3, np.maximum(O3, C3), np.minimum(O3, C3), C3, 0.0, d, 3.0, 0.01)["dead_from"] == 2
    # intraday ruin: the low crosses -1/L but the close recovers
    C4 = np.array([100.0, 100.0, 97.0, 98.0, 99.0])
    O4 = np.array([100.0, 100.0, 99.0, 97.0, 98.0])
    L4 = np.array([100.0, 100.0, 60.0, 96.0, 97.0])
    H4 = np.maximum(O4, C4)
    a = E.fund_path(O4, H4, L4, C4, 0.0, d, 3.0)
    assert a["dead_from"] == 2 and a["close"][2] == 0 and np.all(a["close"][2:] == 0)
    b = E.fund_path(O4, H4, L4, C4, 0.0, d, 3.0, intraday_ruin=False)
    assert b["dead_from"] == -1 and b["close"][2] == pytest.approx(100 * (1 + 3 * -0.03))
    assert b["low"][2] == 0.0                                          # floored, not negative


def test_market_accrual_cash_and_rate_lag():
    dates = pd.to_datetime(["2001-01-04", "2001-01-05", "2001-01-08", "2001-01-09"])
    rates = pd.DataFrame({"date": pd.to_datetime(["2001-01-04", "2001-01-08"]), "rf": [0.036, 0.072]})
    m = E.Market(dates, rates, synthetic=True)
    assert np.allclose(m.d, [0, 1 / 360, 3 / 360, 1 / 360])
    assert np.allclose(m.rf, [0.036, 0.036, 0.072, 0.072])
    assert np.allclose(m.cash_r, [0, 0.036 / 360, 0.036 * 3 / 360, 0.072 / 360])   # rf(t-1) d(t)
    assert np.allclose(m.G, np.cumprod(1 + m.cash_r))
    # forward timing (the data set's convention): the days to the next session at the session's own rate
    f = E.Market(dates, rates, synthetic=True, accrual_timing="fwd")
    assert f.rate_lag == 0 and np.allclose(f.d, [1 / 360, 3 / 360, 1 / 360, 1 / 360])     # Tuesday -> Wednesday
    assert np.allclose(f.cash_r, [0, 0.036 * 3 / 360, 0.072 / 360, 0.072 / 360])          # rf(t) d(t), booked at t
    with pytest.raises(ValueError):
        E.Market(dates, rates, synthetic=True, accrual_timing="mid")
    with pytest.raises(ValueError):
        E.Market(dates, pd.DataFrame({"date": dates, "rf": 3.6}), synthetic=True)      # percent refused
    with pytest.raises(ValueError):
        E.Market(dates[::-1], 0.0, synthetic=True)


def test_synthetic_fund_in_a_market_equals_fund_path():
    m = gbm_market(n=300)
    u = m.under["U"]
    for f in ("F3", "F2", "F1"):
        sp = m.specs[f]
        p = E.fund_path(u["open"], u["high"], u["low"], u["close"], m.rf, m.d, sp.lev, sp.expense)
        j = m.fund_index(f)
        np.testing.assert_allclose(m.C[:, j], p["close"], rtol=1e-12)
        np.testing.assert_allclose(m.H[:, j], p["high"], rtol=1e-12)
    assert m.cost_table() == {"F3": 10.0, "F2": 10.0, "F1": 2.0}
    # forward accrual: the carry of session t is ((L - 1) rf(t) + c) x the days to the next session
    rng = np.random.default_rng(5)
    b = E.bars_from_log_close(E.gbm_log_close(300, 0.08, 0.2, rng), rng, sigma_d=0.2 / math.sqrt(252))
    rates = pd.DataFrame({"date": b["date"], "rf": 0.01 + 0.04 * rng.random(300)})
    mf = E.synthetic_market({"U": b}, {"F3": ("U", 3.0, 0.0095, 10.0)}, rate=rates, accrual_timing="fwd")
    days = np.diff(mf.dates.values.astype("datetime64[D]").astype(np.int64)).astype(float)
    k = (2.0 * mf.rf[1:] + 0.0095) * np.r_[days[1:], 1.0 if mf.dates[-1].day_of_week < 4 else 3.0] / 360
    r_u = b["close"].to_numpy()[1:] / b["close"].to_numpy()[:-1] - 1
    np.testing.assert_allclose(mf.C[1:, 0] / mf.C[:-1, 0] - 1, 3 * r_u - k, rtol=1e-9, atol=1e-14)


def test_actual_bars_total_return_adjustment_and_repair():
    dates = bdays("2005-03-01", 4)
    raw = make_bars(dates, [50.0, 51.0, 49.0, 50.0], open_=[50.0, np.nan, 49.5, 50.5],
                    high=[50.5, 51.5, 50.0, np.nan], low=[49.5, 50.0, 48.5, 49.0], adj_close=[48.0, 49.0, 48.0, 50.0])
    m = E.Market(dates, 0.0, funds={"F": E.FundSpec(lev=2.0, bars=raw)}, synthetic=True)
    f = np.array([48 / 50, 49 / 51, 48 / 49, 1.0])
    assert np.allclose(m.C[:, 0], [48.0, 49.0, 48.0, 50.0])
    assert m.O[0, 0] == pytest.approx(48.0)
    assert m.O[1, 0] == pytest.approx(48.0)                 # a missing open is the previous (adjusted) close
    assert m.H[1, 0] == pytest.approx(51.5 * f[1])
    assert m.H[3, 0] == pytest.approx(50.5)                  # missing high: max(open, close)
    assert np.all(m.L[:, 0] <= np.minimum(m.O[:, 0], m.C[:, 0]) + 1e-12)
    assert any("filled" in s for s in m.notes)
    # a data-set synthetic file: a wiped day and an intraday breach kill the fund
    syn = pd.DataFrame({"date": dates, "open": [100, 101, 90, 0.0], "high": [100, 102, 95, 0.0],
                        "low": [100, 99, 0.0, 0.0], "close": [100, 101, 92, 0.0], "wiped": [False, False, False, True],
                        "breach_intraday": [False, False, True, False]})
    m2 = E.Market(dates, 0.0, funds={"S": E.FundSpec(lev=3.0, bars=syn, total_return=False)}, synthetic=True)
    assert np.all(m2.C[2:, 0] == 0) and m2.valid[1, 0] and not m2.valid[2, 0]
    m3 = E.Market(dates, 0.0, funds={"S": E.FundSpec(lev=3.0, bars=syn, total_return=False)}, synthetic=True,
                  intraday_ruin=False)
    assert m3.C[2, 0] == 92 and m3.C[3, 0] == 0


# =====================================================================================================================
# 2. Fills and the position life cycle
# =====================================================================================================================

def test_take_profit_gap_fills_at_the_open():
    m, r = run_one([100, 101, 103, 104, 104], E.ExitSpec(tp=0.05, signal_exit=False),
                   opens=[100, 100.5, 106, 104, 104], highs=[100, 102, 107, 105, 104])
    t = r.trades.iloc[0]
    assert (t["exit_i"], t["exit_px"], t["reason"], t["when"]) == (2, 106.0, "tp_gap", "open")
    assert r.book[2] == pytest.approx(1.06) and r.book[-1] == pytest.approx(1.06)


def test_take_profit_at_the_limit_and_on_a_touch():
    m, r = run_one([100, 101, 103, 104], E.ExitSpec(tp=0.05, signal_exit=False),
                   opens=[100, 100.5, 103, 104], highs=[100, 102, 105.0, 104])
    t = r.trades.iloc[0]
    assert (t["exit_i"], t["reason"], t["when"]) == (2, "tp", "intraday")
    assert t["exit_px"] == pytest.approx(105.0) and t["net"] == pytest.approx(0.05)
    assert r.book[2] == pytest.approx(1.05)                  # proceeds in cash from the fill (not the 103 close)


def test_stop_on_the_close_and_gap_through_the_stop():
    sp = E.ExitSpec(stop=0.10, signal_exit=False)
    m, r = run_one([100, 98, 89, 95], sp, opens=[100, 99, 92, 85])
    t = r.trades.iloc[0]
    assert (t["exit_i"], t["exit_px"], t["reason"], t["when"]) == (2, 89.0, "stop", "close")
    assert t["slippage"] == pytest.approx(1 / 90)
    sp2 = E.ExitSpec(stop=0.10, stop_fill="next_open", signal_exit=False)
    m, r = run_one([100, 98, 85, 95], sp2, opens=[100, 99, 86, 84])
    t = r.trades.iloc[0]
    assert (t["exit_i"], t["exit_px"], t["reason"], t["when"]) == (3, 84.0, "stop_open", "open")
    assert t["slippage"] == pytest.approx(6 / 90)


def test_both_levels_on_one_day_take_the_conservative_stop():
    m, r = run_one([100, 89, 95], E.ExitSpec(tp=0.05, stop=0.10, signal_exit=False),
                   opens=[100, 101, 90], highs=[100, 106, 96])
    t = r.trades.iloc[0]
    assert (t["exit_i"], t["exit_px"], t["reason"]) == (1, 89.0, "stop")
    assert bool(t["ambiguous"]) and t["best_px"] == pytest.approx(105.0) and t["tp_hit"] and t["stop_hit"]
    st = E.trade_stats(r.trades)
    assert st["ambiguous"] == 1 and st["ambiguous_upside_mean"] == pytest.approx(105 / 89 - 1)
    # an open above the limit comes first: a gap fill, not ambiguous
    m, r = run_one([100, 85, 95], E.ExitSpec(tp=0.05, stop=0.10, signal_exit=False),
                   opens=[100, 107, 90], highs=[100, 108, 96])
    t = r.trades.iloc[0]
    assert (t["reason"], t["exit_px"], bool(t["ambiguous"])) == ("tp_gap", 107.0, False)


def test_minus_one_over_L_day_hits_the_zero_floor_in_the_book():
    dates = bdays("2002-01-02", 6)
    u = make_bars(dates, [100.0, 100.0, 100.0, 100 * (1 - 1 / 3), 70.0, 75.0])
    m = E.synthetic_market({"U": u}, {"F3": ("U", 3.0, 0.0, 0.0)})
    assert m.dead[3, 0] and np.all(m.C[3:, 0] == 0)
    sl = E.Sleeve("s", "F3", 0.5 * one_trade([1], 6), E.ExitSpec(max_hold=10, signal_exit=False))
    r = E.run(m, sl)
    t = r.trades.iloc[0]
    assert (t["entry_i"], t["exit_i"], t["exit_px"], t["reason"]) == (1, 3, 0.0, "ruin")
    assert t["net"] == pytest.approx(-1.0)
    assert r.book[3] == pytest.approx(0.5) and r.book[-1] == pytest.approx(0.5)
    # all in: the book is ruined and stays at zero
    r2 = E.run(m, E.Sleeve("s", "F3", one_trade([1], 6), E.ExitSpec(max_hold=10, signal_exit=False)))
    assert r2.ruined_at == 3 and r2.book[-1] == 0 and np.isneginf(r2.lr[2]) and np.all(r2.lr[3:] == 0)
    s = E.summary(r2)
    assert s["ruined"] and s["terminal_per_10k"] == 0.0


def test_the_day_a_fund_dies_its_open_comes_first_then_ruin():
    dates = bdays("2002-01-02", 6)
    # session 3: the underlying opens +3% (high +4%) and closes -36%: a 3x fund opens at 109, touches 112, dies
    u = make_bars(dates, [100.0, 100.0, 100.0, 64.0, 70.0, 75.0], open_=[100, 100, 100, 103, 64, 70],
                  high=[100, 100, 100, 104, 70, 75], low=[100, 100, 100, 60, 64, 70])
    m = E.synthetic_market({"U": u}, {"F3": ("U", 3.0, 0.0, 0.0)})
    assert m.dead[3, 0] and not m.valid[3, 0] and m.C[3, 0] == 0 and m.L[3, 0] == 0
    assert m.O[3, 0] == pytest.approx(109.0) and m.H[3, 0] == pytest.approx(112.0)
    assert np.all(m.O[4:, 0] == 0) and np.all(m.H[4:, 0] == 0)

    def first_trade(tp):
        r = E.run(m, E.Sleeve("s", "F3", 0.5 * one_trade([1], 6), E.ExitSpec(tp=tp, max_hold=10, signal_exit=False)))
        return r, r.trades.iloc[0]

    r, t = first_trade(0.05)               # the open is above the limit: filled there, before the wipe-out
    assert (t["exit_i"], t["reason"], t["when"]) == (3, "tp_gap", "open") and t["exit_px"] == pytest.approx(109.0)
    assert r.book[-1] == pytest.approx(0.5 + 0.5 * 1.09)
    r, t = first_trade(0.10)               # the high touched the limit but the fund died: lost (conservative), flagged
    assert (t["reason"], t["exit_px"], bool(t["ambiguous"])) == ("ruin", 0.0, True)
    assert t["best_px"] == pytest.approx(110.0) and r.book[-1] == pytest.approx(0.5)
    st = E.trade_stats(r.trades)
    assert st["ambiguous_ruin"] == 1 and st["ambiguous_upside_mean"] == 0.0 and math.isfinite(st["mean_net"])
    r, t = first_trade(0.15)               # never touched
    assert (t["reason"], bool(t["ambiguous"])) == ("ruin", False)


def test_a_stop_at_the_next_open_when_the_fund_dies_overnight():
    dates = bdays("2002-01-02", 6)
    # session 2: -5% (the 3x fund closes at 85, under a 10% stop); session 3 opens -36.8%: the fund opens at zero
    u = make_bars(dates, [100.0, 100.0, 95.0, 62.0, 64.0, 66.0], open_=[100, 100, 99, 60, 62, 64],
                  high=[100, 100, 99, 63, 65, 67], low=[100, 100, 95, 58, 61, 63])
    m = E.synthetic_market({"U": u}, {"F3": ("U", 3.0, 0.0, 0.0)})
    sp = E.ExitSpec(stop=0.10, stop_fill="next_open", signal_exit=False)
    r = E.run(m, E.Sleeve("s", "F3", 0.5 * one_trade([1], 6), sp))
    t = r.trades.iloc[0]
    assert (t["exit_i"], t["exit_px"], t["when"], t["reason"]) == (3, 0.0, "open", "ruin")
    assert t["slippage"] == pytest.approx(1.0) and r.book[-1] == pytest.approx(0.5)
    r2 = E.run(m, E.Sleeve("s", "F3", 0.5 * one_trade([1], 6), E.ExitSpec(stop=0.10, signal_exit=False)))
    t2 = r2.trades.iloc[0]                 # a stop on the close sells at 85 the day before
    assert (t2["exit_i"], t2["reason"]) == (2, "stop") and t2["exit_px"] == pytest.approx(85.0)


def test_a_wiped_row_of_a_data_set_series_keeps_its_open():
    dates = bdays("2005-03-01", 4)
    syn = pd.DataFrame({"date": dates, "open": [100.0, 101.0, 108.0, 90.0], "high": [100.0, 102.0, 111.0, 95.0],
                        "low": [100.0, 99.0, 0.0, 0.0], "close": [100.0, 101.0, 0.0, 0.0],
                        "wiped": [False, False, True, True], "breach_intraday": [False] * 4})
    m = E.Market(dates, 0.0, funds={"S": E.FundSpec(lev=3.0, bars=syn, total_return=False, cost_bps=0.0)},
                 synthetic=True)
    assert (m.O[2, 0], m.H[2, 0], m.L[2, 0], m.C[2, 0]) == (108.0, 111.0, 0.0, 0.0)
    assert np.all(m.O[3:, 0] == 0) and m.dead[2, 0] and not m.valid[2, 0]
    t = E.run(m, E.Sleeve("s", "S", one_trade([1], 4), E.ExitSpec(tp=0.05, signal_exit=False))).trades.iloc[0]
    assert (t["exit_i"], t["reason"], t["exit_px"]) == (2, "tp_gap", 108.0)


def test_time_exit_signal_exit_and_end_of_window():
    c = [100, 101, 102, 103, 104, 105, 106, 107]
    m, r = run_one(c, E.ExitSpec(max_hold=3, signal_exit=False))
    t = r.trades.iloc[0]
    assert (t["entry_i"], t["exit_i"], t["reason"], t["exit_px"]) == (0, 3, "time", 103.0)
    tgt = [1, 1, 1, 0, 0, 1, 1, 1]
    m, r = run_one(c, E.ExitSpec(), target=tgt)
    assert list(zip(r.trades["entry_i"], r.trades["exit_i"], r.trades["reason"])) == [(0, 3, "signal"),
                                                                                          (5, 7, "end")]
    m, r = run_one(c, E.ExitSpec(), target=tgt, book=E.Book(exec_lag=1))   # decided at close t, traded at t+1
    assert list(zip(r.trades["entry_i"], r.trades["exit_i"], r.trades["reason"])) == [(1, 4, "signal"),
                                                                                          (6, 7, "end")]
    assert r.book[0] == 1.0 and r.w[0].sum() == 0.0


def test_reentry_rules_after_a_take_profit():
    c = [100, 101, 103, 104, 104, 104]
    hi = [100, 102, 106, 104, 104, 104]
    ones = np.ones(6)
    cases = {(0, "level"): [(0, 2), (2, 5)], (1, "level"): [(0, 2), (3, 5)], (0, "edge"): [(0, 2)]}
    for (cool, mode), want in cases.items():
        sp = E.ExitSpec(tp=0.05, cooldown=cool, reentry=mode)
        m, r = run_one(c, sp, highs=hi, target=ones)
        assert list(zip(r.trades["entry_i"], r.trades["exit_i"])) == want, (cool, mode)
    # an exit at a close is never followed by a buy at the same close
    m, r = run_one([100, 99, 98, 97], E.ExitSpec(max_hold=1, cooldown=0, signal_exit=False), target=np.ones(4))
    e, x = r.trades["entry_i"].to_numpy(), r.trades["exit_i"].to_numpy()
    assert np.all(e[1:] > x[:-1])


def test_missing_fund_bars_are_skipped_and_valued_at_the_last_close():
    dates = bdays("2004-06-01", 6)
    b = make_bars(dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    b = b.drop(index=2)                                               # no bar on session 2
    m = E.Market(dates, 0.0, funds={"F": E.FundSpec(lev=2.0, bars=b, cost_bps=0.0)}, synthetic=True)
    assert not m.valid[2, 0] and m.Cv[2, 0] == 11.0
    r = E.run(m, E.Sleeve("s", "F", one_trade([1], 6), E.ExitSpec(max_hold=1, signal_exit=False)))
    t = r.trades.iloc[0]
    assert (t["entry_i"], t["exit_i"], t["exit_px"]) == (1, 3, 13.0)  # the time exit falls on the next bar
    assert r.book[2] == pytest.approx(1.0)


# =====================================================================================================================
# 3. Portfolio accounting
# =====================================================================================================================

def test_portfolio_accounting_matches_a_hand_calculation():
    c1 = [100.0, 102.0, 101.0, 104.0, 103.0, 105.0]
    c2 = [50.0, 49.0, 51.0, 52.0, 50.0, 53.0]
    m = bars_market(E, {"F1": c1, "F2": c2}, rate=0.036, cost_bps={"F1": 10.0, "F2": 20.0}, start="2001-01-02")
    # Tue 2, Wed 3, Thu 4, Fri 5, Mon 8, Tue 9 January 2001
    assert np.allclose(m.d * 360, [0, 1, 1, 1, 3, 1])
    a = E.scheduled_sleeve("A", "F1", [0], [3], 0.5, m.n)
    b = E.scheduled_sleeve("B", "F2", [1], [4], 0.3, m.n)
    r = E.run(m, [a, b])
    k1, k2 = 0.001, 0.002
    g = [1.0, 1 + 0.036 / 360, 1 + 0.036 / 360, 1 + 0.036 / 360, 1 + 0.036 * 3 / 360, 1 + 0.036 / 360]
    # t0: buy F1 with half the book
    uA = 0.5 / 100.0
    cash = 1.0 - 0.5 - 0.5 * k1
    book = [uA * 100 + cash]
    # t1: buy F2 with 30% of the book
    cash *= g[1]
    B1 = uA * 102 + cash
    vB = 0.3 * B1
    uB = vB / 49.0
    cash -= vB * (1 + k2)
    book.append(uA * 102 + uB * 49 + cash)
    # t2: hold
    cash *= g[2]
    book.append(uA * 101 + uB * 51 + cash)
    # t3: sell F1 at the close
    cash *= g[3]
    cash += uA * 104 * (1 - k1)
    book.append(uB * 52 + cash)
    # t4 (Monday, three days of interest): sell F2
    cash *= g[4]
    cash += uB * 50 * (1 - k2)
    book.append(cash)
    cash *= g[5]
    book.append(cash)
    np.testing.assert_allclose(r.book, book, rtol=1e-13)
    np.testing.assert_allclose(np.exp(np.cumsum(r.lr)), np.array(book[1:]), rtol=1e-12)
    assert r.lr[0] == pytest.approx(math.log(book[1]))              # the opening cost is folded into day 1
    tr = r.trades.set_index("sleeve")
    assert tr.loc["A", "net"] == pytest.approx(104 * (1 - k1) / (100 * (1 + k1)) - 1)
    assert tr.loc["B", "alloc"] == pytest.approx(0.3)
    assert r.cost[0] == pytest.approx(0.5 * k1) and r.cost[1] == pytest.approx(vB * k2 / B1)
    assert r.turnover[3] == pytest.approx(uA * 104 / (uA * 104 + uB * 52 + cash_before_t3(uA, uB, g, k1, k2)))
    assert np.allclose(r.w[2], [uA * 101 / book[2], uB * 51 / book[2]])
    assert r.held_w[0] == pytest.approx(r.w[0].sum()) and r.held[1] == pytest.approx(r.w[1].sum())


def cash_before_t3(uA, uB, g, k1, k2):
    cash = (1.0 - 0.5 - 0.5 * k1) * g[1]
    B1 = uA * 102 + cash
    cash -= 0.3 * B1 * (1 + k2)
    return cash * g[2] * g[3]


def test_caps_cut_purchases_pro_rata():
    n = 5
    flat = [100.0] * n
    m = bars_market(E, {"A": flat, "B": flat, "C": flat}, lev={"A": 3.0, "B": 1.0, "C": 2.0})
    on = np.ones(n)
    sp = E.ExitSpec()
    # two sleeves on one fund, 40% each, under a 50% fund cap -> 25% each
    r = E.run(m, [E.Sleeve("a1", "A", 0.4 * on, sp), E.Sleeve("a2", "A", 0.4 * on, sp)], E.Book(fund_cap=0.5))
    assert r.w[0][0] == pytest.approx(0.5) and np.allclose(r.trades["alloc"], 0.25)
    # three sleeves at 50% under the 100% weight cap -> a third each
    r = E.run(m, [E.Sleeve(f, f, 0.5 * on, sp) for f in "ABC"])
    assert np.allclose(r.w[0], 1 / 3) and r.w[0].sum() == pytest.approx(1.0)
    # exposure cap 1.5 on a 3x and a 1x fund at 50% each (exposure 2.0) -> 37.5% each
    r = E.run(m, [E.Sleeve("a", "A", 0.5 * on, sp), E.Sleeve("b", "B", 0.5 * on, sp)], E.Book(exposure_cap=1.5))
    assert np.allclose(r.w[0][:2], [0.375, 0.375])
    assert (r.w[0] * np.abs(r.lev)).sum() == pytest.approx(1.5) and r.held[0] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        E.Book(weight_cap=1.5)                                          # no margin


def test_cash_never_goes_negative_with_costs():
    m, r = run_one([100.0, 100.0, 100.0], E.ExitSpec(), target=np.ones(3), cost_bps=50.0)
    assert r.trades["alloc"].iloc[0] == pytest.approx(1 / 1.005)
    assert r.book[0] == pytest.approx(1 / 1.005)                       # all-in: 1/(1+k) in the fund, cash 0


def test_rebalancing_schedule_and_no_trade_band():
    dates = bdays("2001-01-01", 11)                                      # Monday 1 January 2001
    c = [100.0, 110.0, 110.0, 110.0, 110.0, 110.0, 121.0, 121.0, 121.0, 121.0, 121.0]
    m = bars_market(E, {"F": c}, start="2001-01-01")
    assert m.dates[5] == pd.Timestamp("2001-01-08")
    sl = E.Sleeve("s", "F", np.full(11, 0.5), E.ExitSpec(signal_exit=False), hold="rebalance")
    w_drift = 0.55 / 1.05
    r = E.run(m, sl, E.Book(schedule="weekly", band=0.02))
    assert r.w[1, 0] == pytest.approx(w_drift) and r.w[4, 0] == pytest.approx(w_drift)
    assert r.w[5, 0] == pytest.approx(0.5)                               # first session of the week, outside band
    assert np.count_nonzero(r.turnover[1:-1]) == 1 and r.turnover[5] > 0
    r = E.run(m, sl, E.Book(schedule="weekly", band=0.03))               # inside the band: no trade
    assert r.w[5, 0] == pytest.approx(w_drift) and np.count_nonzero(r.turnover[1:-1]) == 0
    r = E.run(m, sl, E.Book(schedule="daily"))
    assert np.allclose(r.w[:-1, 0], 0.5)
    with pytest.raises(ValueError):
        E.run(m, sl, E.Book(schedule="none"))                            # a rebalance sleeve needs a schedule
    sd = E.Sleeve("s", "F", np.full(11, 0.5), E.ExitSpec(signal_exit=False))   # drift: buy and hold
    r = E.run(m, sd, E.Book(schedule="none"))
    assert r.w[9, 0] == pytest.approx(0.5 * 1.21 / (0.5 * 1.21 + 0.5))
    assert E.schedule_mask(m.dates, "monthly").sum() == 1


def test_spray_basket_and_staged_entries():
    m = gbm_market(n=800)
    bas = E.Basket([E.Policy("trend", {"fund": f, "under": "U", "n": 50}, name=f"t{f}") for f in ("F3", "F2", "F1")])
    r = E.run(m, bas, E.Book(fund_cap=0.25, schedule="monthly"))
    assert set(r.trades["fund"]) == {"F3", "F2", "F1"}
    assert np.all(r.trades["alloc"] <= 0.25 + 1e-12)
    assert np.all(r.w.sum(axis=1) <= 1.0 + 1e-12)
    st = E.Policy("dip", {"fund": "F3", "under": "U", "threshold": 0.03, "lookback": 10},
                  E.ExitSpec(tp=0.05, max_hold=10, signal_exit=False), stage=(3, 2))
    sl = st.sleeves(m)
    assert [s.name for s in sl] == ["dip:F3#0", "dip:F3#1", "dip:F3#2"]
    base = st.target(m)
    assert np.allclose(sl[1].target[2:], base[:-2] / 3) and np.all(sl[2].target[:4] == 0)
    rs = E.run(m, st)
    first = rs.trades.groupby("sleeve")["entry_i"].min()
    assert first["dip:F3#1"] >= first["dip:F3#0"] + 2


# =====================================================================================================================
# 4. Policies never see the future
# =====================================================================================================================

def _family_policies():
    ep = E.ExitSpec(tp=0.05, stop=0.10, max_hold=10, signal_exit=False)
    return [
        E.Policy("constant", {"fund": "F3"}),
        E.Policy("trend", {"fund": "F3", "under": "U", "n": 50, "band": 0.01}),
        E.Policy("volman", {"fund": "F3", "under": "U", "target_vol": 0.3}, hold="rebalance"),
        E.Policy("volman", {"fund": "F2", "under": "U", "n": 20, "power": 2.0}, hold="rebalance"),
        E.Policy("kelly", {"fund": "F2", "under": "U", "lookback": 250, "prior_days": 250}, hold="rebalance"),
        E.Policy("dip", {"fund": "F3", "under": "U", "threshold": 0.04, "lookback": 10}, ep),
        E.Policy("dip", {"fund": "F3", "under": "U", "kind": "ret", "threshold": 0.03, "lookback": 5}, ep,
                 stage=(2, 3)),
        E.Policy("fear", {"fund": "F3", "series": "VIX", "threshold": 30.0}, ep),
        E.Policy("fear", {"fund": "F3", "series": "VIX", "kind": "zscore", "threshold": 1.0, "lookback": 20}, ep),
        E.Policy("fear", {"fund": "F3", "series": "VIX", "kind": "spike", "threshold": 0.2, "lookback": 5}, ep),
        E.Policy("fear", {"fund": "F3", "kind": "rv", "under": "U", "threshold": 0.22, "lookback": 20}, ep),
        E.Policy("calendar", {"fund": "F3"}),
        E.Policy("calendar", {"fund": "F3", "kind": "weekdays", "weekdays": [0, 4]}),
    ]


def test_future_perturbation_all_families():
    m = gbm_market(n=900)
    for p in _family_policies():
        out = E.future_perturbation_check(p, m, book=E.Book(exec_lag=1))
        assert out["ok"], (p.family, p.params, out["violations"][:3])
        assert len(out["cuts"]) >= 5


def test_future_perturbation_catches_leaks():
    m = gbm_market(n=600)
    tomorrow = E.Policy("signal", {"fund": "F3", "fn": lambda mm: np.r_[mm.close_of("U")[1:], np.nan]
                                   > mm.close_of("U")})
    assert not E.future_perturbation_check(tomorrow, m)["ok"]
    centred = E.Policy("signal", {"fund": "F3", "fn": lambda mm: mm.close_of("U") > pd.Series(mm.close_of("U"))
                                  .rolling(21, center=True, min_periods=1).mean().to_numpy()})
    out = E.future_perturbation_check(centred, m)
    assert not out["ok"] and out["violations"][0][0] in out["cuts"]
    vix_next = E.Policy("signal", {"fund": "F3", "fn": lambda mm: np.r_[mm.series["VIX"][1:], 0.0] > 30})
    assert not E.future_perturbation_check(vix_next, m)["ok"]


def test_turn_of_month_calendar_target():
    dates = pd.bdate_range("2001-01-02", "2001-03-30")
    m = E.Market(dates, 0.0, funds={"F": E.FundSpec(lev=1.0, bars=make_bars(dates, np.full(len(dates), 10.0)))},
                 synthetic=True)
    t = E.tgt_calendar(m, "F", before=1, after=2)
    held = pd.Series(np.r_[0.0, t[:-1]], index=dates)        # the position over session t+1 is decided at close t
    on = held[held > 0].index
    assert {d.strftime("%m-%d") for d in on} == {"01-03", "01-31", "02-01", "02-02", "02-28", "03-01", "03-02",
                                                  "03-30"}


# =====================================================================================================================
# 5. Controls
# =====================================================================================================================

def _dip_result(m, cost_mult=1.0):
    pol = E.Policy("dip", {"fund": "F3", "under": "U", "threshold": 0.03, "lookback": 10},
                   E.ExitSpec(tp=0.06, stop=0.15, max_hold=15, signal_exit=False, reentry="edge"))
    return E.run(m, pol, E.Book(exec_lag=1, cost_mult=cost_mult))


def test_random_entries_match_run_and_keep_time_in_market():
    m = gbm_market(n=1500, rate=0.04)
    res = _dip_result(m)
    tr = res.trades
    assert len(tr) > 10
    rnd = E.control_random_entries(m, res, n_draws=12, seed=5)
    # rebuild the same schedules and check the vectorized books against the event-driven engine
    rng = np.random.default_rng(5)
    f = m.fund_index("F3")
    lo, hi = max(res.i0, int(m.first_valid[f])), min(res.i1, int(m.last_valid[f]))
    holds = (tr["exit_i"] - tr["entry_i"]).to_numpy(int)
    Ed, Xd, Wd = E.random_entry_schedules(rng, holds, tr["weight"].to_numpy(float), lo, hi, 12)
    for d in range(12):
        assert sorted(Xd[d] - Ed[d]) == sorted(holds)                 # the same holding times
        assert np.all(Ed[d][1:] >= Xd[d][:-1]) and Ed[d][0] >= lo and Xd[d][-1] <= hi
    for d in (0, 5, 11):
        r = E.run(m, [E.scheduled_sleeve("x", "F3", Ed[d], Xd[d], Wd[d], m.n)], E.Book())
        np.testing.assert_allclose(r.lr, rnd["lr"][d], rtol=0, atol=1e-12)
    looped = E.control_random_entries(m, res, n_draws=12, seed=5, vectorized=False)
    np.testing.assert_allclose(looped["lr"], rnd["lr"], rtol=0, atol=1e-12)
    assert rnd["time_in_market"] == pytest.approx(holds.sum() / (res.i1 - res.i0))
    again = E.control_random_entries(m, res, n_draws=12, seed=5)
    assert np.array_equal(again["lr"], rnd["lr"])                      # seeded
    assert 0 < rnd["p_value"] <= 1


def test_time_exit_constant_mix_and_hold_controls():
    m = gbm_market(n=1500)
    res = _dip_result(m)
    tr = res.trades
    T = int(round(float(tr["hold"].mean())))
    c = E.control_time_exit(m, res, T=None)                            # T = the rounded mean hold (the default
    ct = c.trades                                                       # is T matched: test_letf_engine_review F2)
    assert set(ct["entry_i"]) <= set(tr["entry_i"]) and c.params["time_exit"]["T"] == {"dip:F3": T}
    assert np.all((ct["exit_i"] - ct["entry_i"] == T) | (ct["exit_i"] == min(res.i1, int(m.last_valid[0]))))
    stacked = E.control_time_exit(m, res, T=None, overlap="stack")
    assert len(stacked.trades) == len(tr)
    per = E.trade_time_exit(m, tr)                                      # C1: each trade's own hold, by time
    i = 0
    f = m.fund_index("F3")
    k = m.cost[f]
    assert per[i] == pytest.approx(m.Cv[tr["exit_i"].iat[i], f] * (1 - k) / (m.Cv[tr["entry_i"].iat[i], f] * (1 + k))
                                   - 1)
    cm = E.control_constant_mix(m, res)
    avg = E.constant_mix_weights(res)
    assert set(avg) == {"F3"}
    # a target weight buys w x the book before the trade; the cost comes out of cash (weights within ~k w)
    assert np.allclose(cm.held_w, avg["F3"], rtol=1e-3) and avg["F3"] == pytest.approx(res.held_w.mean())
    hf = E.control_hold_fund(m, res)
    assert np.allclose(hf.w[0], [1.0, 0.0, 0.0])                       # all in: 1/(1+k) bought, the cost paid
    assert hf.book[0] == pytest.approx(1 / (1 + k))
    assert hf.trades["fund"].tolist() == ["F3"] and hf.trades["entry_i"].iat[0] == res.i0
    assert hf.trades["exit_i"].iat[0] == res.i1
    one = E.control_hold(m, {"F1": 1.0}, res.dates[0], res.dates[-1])
    assert one.trades["fund"].tolist() == ["F1"]


# =====================================================================================================================
# 6. Wald's identity, and the positive and negative controls
# =====================================================================================================================

def _tp_vs_time(kind, L, x, n, seed, S=16, H=14):
    rng = np.random.default_rng(seed)
    sd = 0.20 / math.sqrt(252)
    if kind == "gbm":
        lc = E.gbm_log_close(n, 0.08, 0.20, rng)
    elif kind == "mean_reverting":
        lc = E.ou_log_close(n, 0.9, 0.20, 0.0, rng)
    else:
        lc = E.ar_log_close(n, 0.4, 0.20, 0.0, rng)
    dates = pd.bdate_range("1700-01-01", periods=n)
    bars = E.bars_from_log_close(lc, rng, sigma_d=sd, gap_share=0.2, dates=dates)
    m = E.synthetic_market({"U": bars}, {"F": ("U", float(L), 0.0, 0.0)}, rate=0.0)
    tgt = np.zeros(n)
    tgt[::S] = 1.0
    r = E.run(m, E.Sleeve("tp", "F", tgt, E.ExitSpec(tp=x, max_hold=H, signal_exit=False)))
    tr = r.trades
    T = int(round(float(tr["hold"].mean())))
    d = tr["log_net"].to_numpy() - np.log1p(E.trade_time_exit(m, tr, T))
    z = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return m, tr, T, z, sd


@pytest.mark.parametrize("L,x", [(1, 0.03), (2, 0.05), (3, 0.08)])
def test_wald_identity_take_profit_vs_time_matched_exit_under_gbm(L, x):
    m, tr, T, z, sd = _tp_vs_time("gbm", L, x, 100_000, seed=7)
    assert len(tr) > 6000 and (tr["reason"].isin(["tp", "tp_gap"])).mean() > 0.4
    assert abs(z) < 4, z                                                # equal growth per unit time
    # Wald per trade: E[log R - nu h] = 0, nu = E[log(1 + L (e^X - 1))] per session
    gx, gw = np.polynomial.hermite_e.hermegauss(80)
    nu = float(np.sum(gw * np.log1p(L * np.expm1((0.08 - 0.02) / 252 + sd * gx))) / math.sqrt(2 * math.pi))
    D = tr["log_net"].to_numpy() - nu * tr["hold"].to_numpy()
    assert abs(D.mean() / (D.std(ddof=1) / math.sqrt(len(D)))) < 4
    # power: a fill-at-the-high bug would be caught
    f = m.fund_index("F")
    hi = m.H[tr["exit_i"].to_numpy(int), f]
    bug = np.where(tr["reason"] == "tp", np.log(hi / tr["entry_px"].to_numpy()), tr["log_net"].to_numpy())
    db = bug - np.log1p(E.trade_time_exit(m, tr, T))
    assert db.mean() / (db.std(ddof=1) / math.sqrt(len(db))) > 5


def test_take_profit_beats_time_exit_in_a_mean_reverting_market():
    _, tr, _, z, _ = _tp_vs_time("mean_reverting", 2, 0.05, 40_000, seed=11)
    assert z > 3, z


def test_take_profit_loses_to_time_exit_in_a_momentum_market():
    _, tr, _, z, _ = _tp_vs_time("momentum", 2, 0.05, 40_000, seed=12)
    assert z < -3, z


# =====================================================================================================================
# 7. Statistics against known values
# =====================================================================================================================

def test_holm_and_benjamini_hochberg_known_values():
    p = [0.01, 0.02, 0.03, 0.04, 0.05]
    np.testing.assert_allclose(E.holm(p), [0.05, 0.08, 0.09, 0.09, 0.09])
    np.testing.assert_allclose(E.benjamini_hochberg(p), [0.05] * 5)


def test_deflated_sharpe_paper_example():
    """Bailey and Lopez de Prado (2014): SR 2.5 a year over 1250 days, skew -3, kurtosis 10, 100 trials with a
    variance of 0.5 in annual Sharpe ratios: SR0 ~ 0.1132 a day and DSR ~ 0.90."""
    sr0 = E.expected_max_sharpe(math.sqrt(0.5 / 250), 100)
    assert sr0 == pytest.approx(0.1132, abs=5e-4)
    assert E.dsr_from_moments(2.5 / math.sqrt(250), 1250, -3.0, 10.0, sr0) == pytest.approx(0.90, abs=3e-3)
    x = np.random.default_rng(1).normal(0.001, 0.01, 1000)
    out = E.deflated_sharpe(x, np.array([0.01, 0.03, -0.02, 0.0]), 4)
    assert out["dsr"] == pytest.approx(E.dsr_from_moments(out["sr_daily"], 1000, out["skew"], out["kurtosis"],
                                                          out["sr0_daily"]), abs=1e-12)


def test_newey_west_lo_sharpe_and_drawdown_known_values():
    from fearsignal import stats
    rng = np.random.default_rng(2)
    x = rng.normal(0.0005, 0.01, 2520)
    assert E.newey_west_t(x, 21) == pytest.approx(x.mean() / stats.newey_west_se_mean(x, 21), rel=1e-12)
    s = E.sharpe_lo(x, 252)
    sr = x.mean() / x.std(ddof=1)
    assert s["sr"] == pytest.approx(sr * math.sqrt(252))
    assert s["se"] == pytest.approx(math.sqrt((1 + sr * sr / 2) / len(x)) * math.sqrt(252))
    assert E.sharpe_se_hac(x, 252, lags=0)["se"] == pytest.approx(s["se"], rel=0.05)
    lr = np.log([1.1, 0.9, 1.0, 0.8, 1.25])                     # values 1.1, .99, .99, .792, .99
    assert E.max_drawdown_log(lr) == pytest.approx(-0.28)
    assert E.ulcer_index(lr) == pytest.approx(math.sqrt((0 + 0.01 + 0.01 + 0.0784 + 0.01) / 5))
    assert E.drawdown_duration(lr) == 4
    days = pd.bdate_range("2001-12-27", periods=5)                 # 3 sessions in 2001, 2 in 2002
    cy = E.calendar_years(lr, days)
    assert list(cy.index) == [2001, 2002] and cy.loc[2001, "log"] == pytest.approx(math.log(1.1 * 0.9 * 1.0))
    assert cy.loc[2002, "log"] == pytest.approx(math.log(0.8 * 1.25)) and cy["partial"].all()
    assert E.ann_log_growth(lr) == pytest.approx(lr.mean() * 252)


def test_stationary_bootstrap_interval():
    rng = np.random.default_rng(3)
    d = rng.normal(0.0004, 0.01, 5000)
    st = E.excess_stats(d, np.zeros_like(d), B=2000, block=10)
    se_iid = 0.01 / math.sqrt(5000) * 252
    assert 0.85 < st["boot_se"] / se_iid < 1.15
    assert st["ci"][0] < st["excess_ann"] < st["ci"][1]
    assert st["nw_t"] == pytest.approx(E.newey_west_t(d, 21))
    e = rng.normal(0, 0.01, 5000)
    ar = np.empty(5000)
    ar[0] = e[0]
    for i in range(1, 5000):
        ar[i] = 0.5 * ar[i - 1] + e[i]
    st2 = E.excess_stats(ar, np.zeros_like(ar), B=2000, block=50)
    assert st2["boot_se"] / (ar.std() / math.sqrt(5000) * 252) > 1.3            # dependence widens the interval
    assert E.excess_stats(d, d - 0.001, B=500)["p_boot"] < 0.01
    assert E.excess_stats(d, np.zeros_like(d), B=500, block="auto")["block"] >= 1


def test_pbo_spa_and_stepm():
    rng = np.random.default_rng(4)
    M = rng.normal(0, 0.01, (2000, 16))
    assert 0.2 < E.pbo(M, S=8)["pbo"] < 0.8
    M[:, 0] += 0.004
    assert E.pbo(M, S=8)["pbo"] < 0.1
    D = rng.normal(0, 0.01, (2000, 8))
    rc0 = E.reality_check(D, B=1000, seed=1)
    assert rc0["p_spa"] > 0.05
    assert rc0["p_spa_lower"] <= rc0["p_spa"] + 1e-12 <= rc0["p_white"] + 2e-12
    D[:, 3] += 0.002
    rc = E.reality_check(D, B=1000, seed=1)
    assert rc["p_spa"] < 0.01 and rc["p_white"] < 0.01
    sm = E.stepm(D, B=1000, seed=1)
    assert bool(sm["rejected"][3]) and int(np.sum(sm["rejected"])) == 1


def test_episode_table_known_values():
    tr = pd.DataFrame({"entry_i": [0, 2, 10, 11, 30], "net": [0.1, -0.05, 0.02, 0.04, -0.1]})
    tr["log_net"] = np.log1p(tr["net"])
    ep = E.episode_table(tr, window=5)
    x = np.array([0.025, 0.03, -0.1])
    assert ep["n_episodes"] == 3
    assert ep["mean"] == pytest.approx(x.mean()) and ep["median"] == pytest.approx(0.025)
    assert ep["share_lost"] == pytest.approx(1 / 3) and ep["worst"] == pytest.approx(-0.1)
    assert ep["t"] == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(3))
    assert ep["mean_without_most_influential"] == pytest.approx(0.0275)
    assert list(ep["episodes"]["n_trades"]) == [2, 2, 1]


def test_regime_labels_use_the_previous_close_and_splits_add_up():
    m = gbm_market(n=700)
    res = E.run(m, E.Policy("trend", {"fund": "F3", "under": "U", "n": 50}))
    lab = E.regime_labels_vol(m, res, series="VIX", cuts=(18.0, 28.0))
    v = m.series["VIX"][res.i0:res.i1]
    assert len(lab) == len(res.lr)
    assert np.all((lab == "calm") == (v < 18.0)) and np.all((lab == "volatile") == (v >= 28.0))
    rv = E.regime_labels_vol(m, res, under="U", cuts=(15.0, 25.0), n=21)
    assert "unknown" in set(rv)                                          # before 21 returns exist
    tl = E.regime_labels_trend(m, res, "U", n=50)
    rr = E.regime_labels_rate(m, res, cuts=(0.02, 0.04))
    assert set(rr) == {"mid"}
    hold = E.control_hold(m, {"F3": 1.0})
    sp = E.regime_split(res.lr, hold.lr, lab)
    assert sp["sessions"].sum() == len(res.lr)
    for k, row in sp.iterrows():
        sel = lab == k
        assert row["excess_ann"] == pytest.approx((res.lr[sel] - hold.lr[sel]).mean() * 252)
    assert set(E.regime_split(res.lr, hold.lr, tl).index) <= {"up", "down", "unknown"}


# =====================================================================================================================
# 8. Evaluation, the trial registry, speed
# =====================================================================================================================

def test_evaluate_and_registry(tmp_path):
    assert E.REGISTRY_PATH.startswith(str(tmp_path))                     # conftest: never the real registry
    m = gbm_market(n=1200)
    pol = E.Policy("dip", {"fund": "F3", "under": "U", "threshold": 0.03, "lookback": 10},
                   E.ExitSpec(tp=0.05, max_hold=10, signal_exit=False))
    ts = "2026-12-18T05:00:00Z"
    regimes = {"vix": lambda mm, rr: E.regime_labels_vol(mm, rr, series="VIX",
                                                         cuts=E.tercile_cuts(mm.series["VIX"], dates=mm.dates)),
               "trend": lambda mm, rr: E.regime_labels_trend(mm, rr, "U", n=100)}
    met = E.evaluate_trial(m, pol, E.Book(exec_lag=1), family="dip", variant="tp5", window="SYNTH", timestamp=ts,
                           one_x="F1", n_draws=30, B=300, regimes=regimes)
    assert set(met["regimes"]["vix"].index) == {"calm", "mid", "volatile"}
    assert met["regimes"]["vix"]["sessions"].sum() == len(met["result"].lr)
    assert set(met["controls"]) == {"hold_fund", "constant_mix", "random", "time_exit", "hold_1x"}
    for name, c in met["controls"].items():
        assert math.isfinite(c["excess_ann"]) and len(c["ci"]) == 2, name
    assert met["cost_2x"]["delta"] < 0
    assert met["episodes"]["n_episodes"] > 5
    recs = E.read_registry()
    assert len(recs) == 1
    rec = recs[0]
    assert rec["timestamp"] == ts and rec["family"] == "dip" and rec["variant"] == "tp5" and rec["window"] == "SYNTH"
    assert rec["spec_hash"] == E.spec_hash(rec["spec"]) and len(rec["spec_hash"]) == 16
    assert math.isfinite(rec["metrics"]["ann_log_growth"]) and "excess_vs_random" in rec["metrics"]
    with open(E.REGISTRY_PATH) as fh:
        assert len(fh.readlines()) == 1 and json.loads(open(E.REGISTRY_PATH).readline())["engine"] == E.ENGINE_VERSION
    # K counts distinct specifications
    E.evaluate_trial(m, pol, E.Book(exec_lag=1), family="dip", variant="tp5", window="SYNTH", timestamp=ts,
                     controls=("hold_fund",), B=100)
    pol2 = E.Policy("dip", pol.params, E.ExitSpec(tp=0.08, max_hold=10, signal_exit=False))
    E.evaluate_trial(m, pol2, E.Book(exec_lag=1), family="dip", variant="tp8", window="SYNTH", timestamp=ts,
                     controls=("hold_fund",), B=100)
    assert E.count_trials(window="SYNTH", family="dip") == 2                # other controls: not a new trial
    assert E.count_trials(window="SYNTH", distinct=False) == 3 and E.count_trials(window="DEV") == 0
    recs = E.read_registry()
    assert recs[0]["spec_hash"] == recs[1]["spec_hash"] != recs[2]["spec_hash"]
    assert recs[0]["eval"]["controls"] == list(E.DEFAULT_CONTROLS) and recs[1]["eval"]["controls"] == ["hold_fund"]
    assert E.spec_hash(pol.spec()) == E.spec_hash(pol.spec()) != E.spec_hash(pol2.spec())
    with pytest.raises(ValueError):
        E.register_trial({"family": "x"})


def test_speed_one_rule_on_one_fund_over_33_years():
    m = gbm_market(n=8300, seed=9)
    pol = E.Policy("trend", {"fund": "F3", "under": "U", "n": 200}, E.ExitSpec(tp=0.10, stop=0.15, max_hold=60))
    E.run(m, pol)                                                        # warm-up
    t0 = time.perf_counter()
    r = E.run(m, pol)
    el = time.perf_counter() - t0
    assert el < 1.0, el
    pol2 = E.Policy("dip", {"fund": "F3", "under": "U", "threshold": 0.05, "lookback": 10},
                    E.ExitSpec(tp=0.05, max_hold=20, signal_exit=False))
    t0 = time.perf_counter()
    r2 = E.run(m, pol2, E.Book(exec_lag=1))
    E.control_random_entries(m, r2, n_draws=200)
    assert time.perf_counter() - t0 < 3.0
    assert len(r.trades) > 50


def test_from_letf_adapter_with_a_fake_loader():
    """The adapter calls the data set's loaders (each checks the lock itself) and builds a non-synthetic market."""
    calls = []
    dates = bdays("2010-01-04", 30)

    class Fake:
        @staticmethod
        def load_bars(sym, start=None, end=None):
            calls.append(("bars", sym, end))
            return make_bars(dates, np.linspace(100, 110, 30))

        @staticmethod
        def load_synth(underlying, L, start=None, end=None, cost=None):
            calls.append(("synth", underlying, L, end))
            b = make_bars(dates, np.linspace(50, 60, 30))
            return b.drop(columns=["adj_close"]).assign(ret=0.0, rf=0.02)

        @staticmethod
        def load_rates(start=None, end=None):
            calls.append(("rates", end))
            return pd.DataFrame({"date": dates, "rf": 0.02})

        @staticmethod
        def load_vix(start=None, end=None):
            calls.append(("vix", end))
            return pd.DataFrame({"date": dates, "VIX": 20.0, "VIX3M": 21.0})

    m = E.Market.from_letf({"SPX": "^GSPC"}, {"SSO": {"kind": "bars", "symbol": "SSO", "lev": 2.0},
                                               "S3": {"kind": "synth", "underlying": "SPX", "L": 3.0}},
                           end="2010-02-12", loader=Fake, vix=("VIX", "VIX3M", "VXN"))
    assert not m.synthetic and m.fund_names == ["SSO", "S3"] and list(m.lev) == [2.0, 3.0]
    assert set(m.series) == {"VIX", "VIX3M"} and m.rf[5] == 0.02
    assert ("synth", "SPX", 3.0, "2010-02-12") in calls and ("rates", "2010-02-12") in calls
    assert m.accrual_timing == "bwd"                                     # a loader without ACCRUAL_TIMING
    Fake.ACCRUAL_TIMING = "fwd"                                          # cash accrues like the data set's funds
    m2 = E.Market.from_letf({"SPX": "^GSPC"}, {"SSO": {"kind": "bars", "symbol": "SSO", "lev": 2.0}},
                            end="2010-02-12", loader=Fake, vix=())
    assert m2.accrual_timing == "fwd" and m2.rate_lag == 0 and m2.d[0] == pytest.approx(1 / 360)
