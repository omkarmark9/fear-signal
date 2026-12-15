"""Unit tests of engine.py (unittest; pytest is not installed).

Run:  nice -n 19 /home/user/.venv-edge/bin/python -I test_engine.py DATA_DIR PAIRS_CSV [CONFIG_JSON]
DATA_DIR holds the price panels (panel_ndx_letf, panel_spx, panel_ipo, core); PAIRS_CSV is letf_pairs.csv. The data
tests read DEV sessions only (and, for the calendar test, SPY session dates through 2026-11-27, no prices). Tests on
synthetic bars need no data. Nothing here computes a strategy variant's return.
"""
import math
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402

import engine as E                     # noqa: E402

ARGS = {"data_dir": None, "pairs": None, "config": os.path.join(HERE, "config.json")}
_DATA = {}


def data():
    """Load the DEV panel and the pairs table once."""
    if not _DATA:
        _DATA["panel"] = E.load_panel(ARGS["data_dir"], end=E.DEV_END)
        _DATA["pairs"] = E.load_pairs(ARGS["pairs"])
    return _DATA["panel"], _DATA["pairs"]


def need_data(test):
    """Skip at run time (not at import) when the data paths were not given on the command line."""
    import functools

    @functools.wraps(test)
    def wrapper(self, *a, **k):
        if not (ARGS["data_dir"] and ARGS["pairs"]):
            self.skipTest("data paths not given")
        return test(self, *a, **k)
    return wrapper


def bars_from(O, H, L, C):
    return {"O": np.asarray(O, float), "H": np.asarray(H, float), "L": np.asarray(L, float),
            "C": np.asarray(C, float), "i0": 0}


def random_bars(n=80, seed=1, vol=0.03, start=100.0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, vol, n)
    C = start * np.exp(np.cumsum(r))
    C[0] = start
    prevC = np.r_[start, C[:-1]]
    O = prevC * np.exp(rng.normal(0, vol / 2, n))
    hi = np.maximum(O, C) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(O, C) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
    return bars_from(O, hi, lo, C)


def ctx(cost=0.0, atr_pct=0.03, s_daily=0.03, pre_close=np.nan, drop_low=np.nan, earn_exit=None,
        window_end=10 ** 9, edge=None):
    return E.TradeCtx(cost=cost, atr_pct=atr_pct, s_daily=s_daily, pre_close=pre_close, drop_low=drop_low,
                      earn_exit=earn_exit, window_end=window_end, edge=edge)


# ---------------------------------------------------------------------------------------------------------------
# Exit fills on synthetic bars
# ---------------------------------------------------------------------------------------------------------------

class ExitFills(unittest.TestCase):
    def flat(self, n=12, px=100.0):
        return bars_from([px] * n, [px] * n, [px] * n, [px] * n)

    def test_open_above_target_fills_at_open(self):
        b = self.flat()
        b["O"][1], b["H"][1], b["L"][1], b["C"][1] = 125.0, 130.0, 118.0, 122.0
        for cad in ("K1", "K3", "KM"):
            r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), cad, ctx())
            self.assertEqual(r["parts"][0][:2], (1, 125.0), cad)
            self.assertEqual(r["reason"], "target_open")
            self.assertAlmostEqual(r["ret"], 0.25, places=12)
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K2", ctx())
        self.assertEqual(r["parts"][0][:2], (1, 122.0))          # close only: the close is beyond the target
        self.assertEqual(r["reason"], "target_close")

    def test_limit_fills_at_limit_when_high_reaches_it(self):
        b = self.flat()
        b["O"][2], b["H"][2], b["L"][2], b["C"][2] = 101.0, 121.0, 100.0, 110.0
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx())
        self.assertEqual(r["parts"][0][:2], (2, 120.0))
        self.assertFalse(r["gap"])

    def test_open_below_resting_stop_fills_at_open_with_slippage(self):
        b = self.flat()
        b["O"][1], b["H"][1], b["L"][1], b["C"][1] = 80.0, 90.0, 78.0, 88.0
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx())
        self.assertEqual(r["parts"][0][:2], (1, 80.0))
        self.assertTrue(r["gap"])
        self.assertAlmostEqual(r["slippage"], (85.0 - 80.0) / 85.0, places=12)
        self.assertEqual(r["reason"], "stop_open")
        r3 = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K3", ctx())
        self.assertEqual(r3["parts"][0][:2], (1, 80.0))
        self.assertTrue(r3["gap"])

    def test_resting_stop_fills_at_stop_when_low_reaches_it(self):
        b = self.flat()
        b["O"][3], b["H"][3], b["L"][3], b["C"][3] = 95.0, 96.0, 84.0, 90.0
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx())
        self.assertEqual(r["parts"][0][:2], (3, 85.0))
        self.assertFalse(r["gap"])
        rk2 = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K2", ctx())
        self.assertNotEqual(rk2["reason"], "stop")                # close 90 is above the stop: no exit at close only

    def test_same_bar_high_and_low_resolves_to_stop(self):
        b = self.flat()
        b["O"][2], b["H"][2], b["L"][2], b["C"][2] = 100.0, 121.0, 84.0, 101.0
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx())
        self.assertTrue(r["ambiguous"])
        self.assertEqual(r["parts"][0][:2], (2, 85.0))
        self.assertAlmostEqual(r["ret"], -0.15, places=12)
        self.assertAlmostEqual(r["ret_best"], 0.20, places=12)   # best case recorded
        rm = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "KM", ctx())
        self.assertFalse(rm["ambiguous"])                         # KM: the stop is a close check, the limit wins
        self.assertEqual(rm["parts"][0][:2], (2, 120.0))

    def test_km_stop_is_close_only(self):
        b = self.flat()
        b["O"][1], b["H"][1], b["L"][1], b["C"][1] = 99.0, 100.0, 80.0, 90.0
        self.assertEqual(E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "KM", ctx())["reason"], "time")
        self.assertEqual(E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx())["reason"], "stop")
        b["C"][1] = 84.0
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "KM", ctx())
        self.assertEqual(r["parts"][0][:2], (1, 84.0))
        self.assertTrue(r["close_through"])

    def test_close_only_never_reads_open_high_low(self):
        for seed in range(6):
            b = random_bars(70, seed)
            junk = dict(b)
            junk["O"] = np.full(70, np.nan)
            junk["H"] = np.full(70, 1e9)
            junk["L"] = np.full(70, 1e-9)
            for kind, st in [("X0", ""), ("X1", "fixed"), ("X2", "a15b10"), ("X2", "a10b10"), ("X3", ""),
                             ("X4", ""), ("X5", "full"), ("X5", "mid")]:
                c = ctx(pre_close=b["C"][9] * 1.1, drop_low=b["L"][10])
                r1 = E.simulate_exit(b, 10, E.exit_spec(kind, st), "K2", c)
                r2 = E.simulate_exit(junk, 10, E.exit_spec(kind, st), "K2", c)
                self.assertEqual(r1["parts"], r2["parts"], (seed, kind, st))

    def test_k3_never_reads_high_low(self):
        for seed in range(4):
            b = random_bars(70, seed + 10)
            junk = dict(b)
            junk["H"] = np.full(70, 1e9)
            junk["L"] = np.full(70, 1e-9)
            for kind, st in [("X1", "fixed"), ("X2", "a15b10"), ("X3", ""), ("X4", "")]:
                r1 = E.simulate_exit(b, 10, E.exit_spec(kind, st), "K3", ctx())
                r2 = E.simulate_exit(junk, 10, E.exit_spec(kind, st), "K3", ctx())
                self.assertEqual(r1["parts"], r2["parts"], (seed, kind))

    def test_levels_fixed_before_the_bar_and_no_future_bars(self):
        """The level in force on bar t does not change when bar t and every later bar are altered (so it uses
        nothing from bar t or later), for every exit kind and cadence."""
        rng = np.random.default_rng(7)
        for seed in range(5):
            b = random_bars(70, seed + 20)
            for kind, st in [("X1", "fixed"), ("X2", "a15b10"), ("X3", ""), ("X4", ""), ("X5", "full")]:
                for cad in ("K1", "K2", "K3"):
                    c = ctx(pre_close=b["C"][9] * 1.08, drop_low=b["L"][10])
                    base = E.simulate_exit(b, 10, E.exit_spec(kind, st), cad, c, trace=True)
                    for (t, T_lv, S_lv) in base["levels"]:
                        alt = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.items()}
                        m = 70 - t
                        f = np.exp(rng.normal(0, 0.2, m))
                        for k in ("O", "H", "L", "C"):
                            alt[k][t:] = alt[k][t:] * f
                        r = E.simulate_exit(alt, 10, E.exit_spec(kind, st), cad, c, trace=True)
                        lv = {x[0]: x[1:] for x in r["levels"]}
                        self.assertIn(t, lv)
                        self.assertEqual(lv[t], (T_lv, S_lv), (seed, kind, cad, t))

    def test_trailing_stop_uses_closes_through_previous_bar(self):
        C = [100, 104, 110, 108, 120, 100, 100, 100]
        b = bars_from(C, C, C, C)
        r = E.simulate_exit(b, 0, E.exit_spec("X3"), "K2", ctx(atr_pct=0.02), trace=True)
        atr = 0.02 * 100
        exp = {1: 100 - 3 * atr, 2: 104 - 3 * atr, 3: 110 - 3 * atr, 4: 110 - 3 * atr, 5: 120 - 3 * atr}
        lv = {t: s for t, _, s in r["levels"]}
        for t, s in exp.items():
            self.assertAlmostEqual(lv[t], s, places=12)
        self.assertEqual(r["parts"][0][:2], (5, 100.0))
        # bars after the exit are irrelevant
        b2 = bars_from(C[:6] + [1, 1], C[:6] + [1, 1], C[:6] + [1, 1], C[:6] + [1, 1])
        self.assertEqual(E.simulate_exit(b2, 0, E.exit_spec("X3"), "K2", ctx(atr_pct=0.02))["parts"], r["parts"])

    def test_x4_scale_out_then_breakeven(self):
        C = [100, 101, 101, 101, 99, 99]
        b = bars_from([100, 101, 101, 101, 100.5, 99], [100, 106, 101, 101, 100.6, 99],
                      [100, 100, 100.5, 100.5, 98, 98], C)
        # ATR 2% -> R = 3, target 106, stop 97
        r = E.simulate_exit(b, 0, E.exit_spec("X4"), "K1", ctx(atr_pct=0.02))
        self.assertEqual(r["parts"][0][:3], (1, 106.0, 0.5))
        self.assertEqual(r["parts"][1][:3], (4, 100.0, 0.5))      # breakeven stop from bar 2 on, hit on bar 4
        self.assertAlmostEqual(r["ret"], 0.5 * 0.06 + 0.5 * 0.0, places=12)
        self.assertAlmostEqual(r["hold"], 0.5 * 1 + 0.5 * 4, places=12)

    def test_x4_moved_stop_not_used_on_the_scale_out_bar(self):
        C = [100, 99, 101, 101]
        b = bars_from([100, 100, 101, 101], [100, 107, 101, 101], [100, 98.5, 100.5, 100.5], C)
        r = E.simulate_exit(b, 0, E.exit_spec("X4"), "K1", ctx(atr_pct=0.02))
        self.assertEqual(r["parts"][0][:3], (1, 106.0, 0.5))
        self.assertNotEqual(r["parts"][1][0], 1)                   # the low of bar 1 is under breakeven: ignored

    def test_x4_km_target_rests_stops_at_close(self):
        # ATR 2% -> R = 3, target 106, stop 97. Bar 1 dips to 96 intraday but closes at 99.
        b = bars_from([100, 100, 100, 103, 101], [100, 101, 106.5, 104, 101], [100, 96, 99, 99.5, 98],
                      [100, 99, 104, 101, 99.5])
        k1 = E.simulate_exit(b, 0, E.exit_spec("X4"), "K1", ctx(atr_pct=0.02))
        self.assertEqual(k1["parts"][0][:3], (1, 97.0, 1.0))      # K1: the resting stop fills intraday
        r = E.simulate_exit(b, 0, E.exit_spec("X4"), "KM", ctx(atr_pct=0.02))
        self.assertEqual(r["parts"][0][:3], (2, 106.0, 0.5))      # KM: stop ignored intraday, limit fills
        self.assertEqual(r["parts"][1][:3], (4, 99.5, 0.5))       # breakeven 100 checked at closes: bar 3 low ignored
        self.assertTrue(r["close_through"])
        self.assertAlmostEqual(r["slippage"], 0.005, places=12)
        self.assertAlmostEqual(r["ret"], 0.5 * 0.06 + 0.5 * (-0.005), places=12)
        self.assertAlmostEqual(r["hold"], 3.0, places=12)

    def test_x5_targets_and_stop(self):
        b = self.flat(12, 90.0)
        c = ctx(atr_pct=0.02, pre_close=100.0, drop_low=88.0)
        sp_full, sp_mid = E.exit_spec("X5", "full"), E.exit_spec("X5", "mid")
        self.assertEqual(E.exit_levels(sp_full, 90.0, c), (100.0, 88.0 - 0.02 * 90.0))
        self.assertEqual(E.exit_levels(sp_mid, 90.0, c)[0], 95.0)
        b["H"][3] = 96.0
        r = E.simulate_exit(b, 0, sp_mid, "K1", c)
        self.assertEqual(r["parts"][0][:2], (3, 95.0))
        self.assertEqual(r["reason"], "target")
        self.assertEqual(E.simulate_exit(b, 0, sp_full, "K1", c)["reason"], "time")
        self.assertEqual(sp_full.max_hold, 10)

    def test_x1_earnings_exit_and_skip(self):
        b = self.flat(40)
        r = E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx(earn_exit=3))
        self.assertEqual((r["exit_i"], r["reason"]), (3, "earnings"))
        self.assertIsNone(E.simulate_exit(b, 5, E.exit_spec("X1", "fixed"), "K1", ctx(earn_exit=5)))
        self.assertEqual(E.simulate_exit(b, 0, E.exit_spec("X1", "fixed"), "K1", ctx())["exit_i"], 30)

    def test_x1_leverage_scaled_levels(self):
        sp = E.exit_spec("X1", "lev", L=2.0)
        self.assertAlmostEqual(sp.target, 0.40)
        self.assertAlmostEqual(sp.stop, 0.50)

    def test_x2_levels_and_max_hold(self):
        sp = E.exit_spec("X2", "a15b10", H=5)
        t, s = E.exit_levels(sp, 100.0, ctx(s_daily=0.04))
        self.assertAlmostEqual(t, 100 * math.exp(1.5 * 0.04 * math.sqrt(5)))
        self.assertAlmostEqual(s, 100 * math.exp(-1.0 * 0.04 * math.sqrt(5)))
        self.assertEqual(sp.max_hold, 10)

    def test_x6_edge_decay(self):
        b = self.flat(20)
        edge = np.ones(20)
        edge[4] = -0.01
        r = E.simulate_exit(b, 0, E.exit_spec("X6", H=5), "K2", ctx(edge=edge))
        self.assertEqual((r["exit_i"], r["reason"]), (4, "edge_decay"))
        self.assertEqual(E.simulate_exit(b, 0, E.exit_spec("X6", H=5), "K2", ctx(edge=np.ones(20)))["exit_i"], 10)

    def test_window_end_forces_exit(self):
        b = self.flat(20)
        r = E.simulate_exit(b, 0, E.exit_spec("X3"), "K1", ctx(window_end=7))
        self.assertEqual((r["exit_i"], r["reason"]), (7, "window_end"))

    def test_costs_in_trade_returns(self):
        b = self.flat(10)
        b["C"][5] = 110.0
        r = E.simulate_exit(b, 0, E.exit_spec("X0", H=5), "K1", ctx(cost=0.001))
        self.assertAlmostEqual(r["ret"], 110 * 0.999 / (100 * 1.001) - 1, places=14)
        self.assertAlmostEqual(E.time_exit(b, 0, 5, 0.001)[0], r["ret"], places=14)

    def test_c1_matches_rule_for_time_exit_and_c2_keeps_hold_multiset(self):
        trades, bars = [], []
        for seed in range(30):
            b = random_bars(60, seed + 100)
            r = E.simulate_exit(b, 5, E.exit_spec("X2", "a10b10"), "K1", ctx(cost=0.0005, s_daily=0.03))
            trades.append(r)
            bars.append(b)
        c1 = E.control_c1(trades, lambda n: bars[n])
        for n, r in enumerate(trades):
            if r["reason"] == "time":
                self.assertAlmostEqual(c1[n], r["ret"], places=12)
        R, Hd = E.control_c2(trades, lambda n: bars[n], n_draws=20, seed=3)
        holds = sorted(r["hold"] for r in trades)
        for d in range(20):
            self.assertEqual(sorted(Hd[d]), holds)
        self.assertEqual(E.percentile_of(1.0, [0.0, 0.5, 2.0, 3.0]), 0.5)


# ---------------------------------------------------------------------------------------------------------------
# Portfolio simulator: costs, band, look-ahead, breaker
# ---------------------------------------------------------------------------------------------------------------

class PathSim(unittest.TestCase):
    def test_holdings_and_exposure(self):
        for e, w in [(0.5, (0.5, 0, 0, 0.5)), (1.0, (1.0, 0, 0, 0.0)), (1.5, (0.5, 0.5, 0, 0)), (2.0, (0, 1, 0, 0)),
                     (-0.4, (0, 0, 0.2, 0.8))]:
            h = E.holdings(e)
            self.assertTrue(np.allclose(h, w), (e, h))
            self.assertAlmostEqual(h[0] + 2 * h[1] - 2 * h[2], e)
            self.assertAlmostEqual(sum(h), 1.0)
        self.assertTrue(np.allclose(E.holdings(1.0, "fund_cash"), (0, 0.5, 0, 0.5)))

    def test_kelly_frontier(self):
        v = 0.55 ** 2
        self.assertAlmostEqual(float(E.kelly_frontier(0.10, v)), 0.5 * 0.10 / v)
        self.assertEqual(float(E.kelly_frontier(0.65, v)), 1.0)                  # kink at the budget
        m = v / 0.5 + 0.118 + 0.05
        self.assertAlmostEqual(float(E.kelly_frontier(m, v)), min(0.5 * (m - 0.118) / v, 2.0))
        self.assertEqual(float(E.kelly_frontier(-0.1, v)), 0.0)
        self.assertEqual(float(E.kelly_frontier(5.0, v)), 2.0)
        # the fund enters above m = b v / phi + K2
        thr = v / 0.5 + 0.118
        self.assertEqual(float(E.kelly_frontier(thr - 1e-6, v)), 1.0)
        self.assertGreater(float(E.kelly_frontier(thr + 1e-3, v)), 1.0)

    def test_cost_accounting(self):
        n = 10
        z = np.zeros(n)
        tg = np.full(n, np.nan)
        dc = np.zeros(n, bool)
        tg[0] = 1.5
        sim = E.simulate_path(z, z, tg, dc, 0, n - 1)
        open_cost = 0.5 * 0.0005 + 0.5 * 0.0010
        self.assertAlmostEqual(sim["cost"][0], open_cost, places=15)
        self.assertAlmostEqual(sim["V"][0], 1 - open_cost, places=15)
        self.assertAlmostEqual(sim["V"][-1], (1 - open_cost) ** 2, places=15)   # sold at the end, same weights
        self.assertAlmostEqual(np.exp(sim["lr"].sum()), sim["V"][-1], places=14)
        # rebalance 1.5 -> 0.5: sell the fund leg only
        tg2 = tg.copy(); dc2 = dc.copy()
        tg2[4] = 0.5; dc2[4] = True
        s2 = E.simulate_path(z, z, tg2, dc2, 0, n - 1)
        self.assertAlmostEqual(s2["cost"][4], 0.5 * 0.0010, places=15)
        self.assertAlmostEqual(s2["turnover"][4], 0.5, places=15)               # risky legs only: the fund's 0.5
        self.assertAlmostEqual(s2["cost"][-1], 0.5 * 0.0005, places=15)

    def test_band(self):
        n = 8
        z = np.zeros(n)
        tg = np.full(n, 1.0)
        tg[3] = 1.05
        dc = np.ones(n, bool)
        sim = E.simulate_path(z, z, tg, dc, 0, n - 1, band=0.10)
        self.assertEqual(sim["cost"][3], 0.0)
        tg[3] = 0.85
        sim = E.simulate_path(z, z, tg, dc, 0, n - 1, band=0.10)
        self.assertGreater(sim["cost"][3], 0.0)

    def test_no_lookahead_future_returns(self):
        rng = np.random.default_rng(5)
        n = 60
        rs = rng.normal(0, 0.03, n)
        rf = 2 * rs - 0.118 / 252
        tg = np.clip(1 + np.cumsum(rng.normal(0, 0.2, n)), 0, 2)
        dc = (np.arange(n) % 5) == 0
        base = E.simulate_path(rs, rf, tg, dc, 0, n - 1, band=0.1, liquidate=False)
        for cut in (10, 25, 40):
            rs2, rf2 = rs.copy(), rf.copy()
            rs2[cut + 1:] = rng.normal(0, 0.1, n - cut - 1)
            rf2[cut + 1:] = rng.normal(0, 0.2, n - cut - 1)
            alt = E.simulate_path(rs2, rf2, tg, dc, 0, n - 1, band=0.1, liquidate=False)
            self.assertTrue(np.allclose(base["V"][:cut + 1], alt["V"][:cut + 1]))
            self.assertTrue(np.allclose(base["e_held"][:cut + 1], alt["e_held"][:cut + 1]))

    def test_shifting_signal_changes_results_only_through_timing(self):
        """Time-shift invariance: delaying the signal by k sessions and the returns by k sessions gives the same
        path; and with the returns fixed, sessions held with the same exposure earn the same log return."""
        rng = np.random.default_rng(11)
        n, k = 80, 3
        rs = rng.normal(0, 0.03, n)
        rf = 2 * rs - 0.118 / 252
        tg = np.where(rng.random(n) < 0.5, 0.0, 2.0)
        dc = np.ones(n, bool)
        base = E.simulate_path(rs, rf, tg, dc, 0, n - 1 - k)
        sh = lambda x, fill: np.r_[np.full(k, fill), x[:-k]]
        alt = E.simulate_path(sh(rs, 0.0), sh(rf, 0.0), sh(tg, np.nan), sh(dc, False), k, n - 1)
        self.assertTrue(np.allclose(base["lr"], alt["lr"]))
        one = E.simulate_path(rs, rf, np.r_[np.nan, tg[:-1]], np.r_[False, dc[:-1]], 1, n - 1)
        b2 = E.simulate_path(rs, rf, tg, dc, 1, n - 1)
        same = (one["e_held"][:-1] == b2["e_held"][:-1]) & (one["cost"][1:] == 0) & (b2["cost"][1:] == 0)
        self.assertTrue(same.any())
        self.assertTrue(np.allclose(one["lr"][1:][same], b2["lr"][1:][same]))

    def test_breaker_close_and_reentry(self):
        n = 12
        rs = np.zeros(n)
        rs[2] = -0.10          # stock path 1, 1, 0.9, ...
        rs[3] = -0.10          # 0.81 -> value with e = 1 falls 19% below the peak
        tg = np.full(n, 1.0)
        dc = np.zeros(n, bool)
        re = np.zeros(n, bool)
        re[[5, 10]] = True
        br = E.Breaker(0.15, "K2", re)
        sim = E.simulate_path(rs, np.zeros(n), tg, dc, 0, n - 1, breaker=br, cost_stock=0.0)
        self.assertEqual(sim["events"][0]["t"], 3)
        self.assertEqual(sim["events"][0]["kind"], "close")
        self.assertEqual(list(sim["state"][3:5]), ["out", "out"])
        self.assertEqual(sim["events"][1], {"t": 5, "kind": "reenter"})
        self.assertAlmostEqual(sim["V"][-1], 0.81, places=12)

    def test_breaker_k1_intraday_and_gap(self):
        n = 6
        C = np.full(n, 100.0); O = C.copy(); H = C.copy(); L = C.copy()
        L[2] = 80.0                                      # intraday low only
        rs = np.zeros(n)
        tg = np.full(n, 1.0)
        dc = np.zeros(n, bool)
        sim = E.simulate_path(rs, np.zeros(n), tg, dc, 0, n - 1, breaker=E.Breaker(0.15, "K1", np.zeros(n, bool)),
                              bars=bars_from(O, H, L, C), cost_stock=0.0)
        self.assertEqual(sim["events"][0]["kind"], "intraday")
        self.assertAlmostEqual(sim["V"][2], 0.85, places=12)
        O2 = C.copy(); O2[2] = 70.0; L2 = C.copy(); L2[2] = 70.0
        sim = E.simulate_path(rs, np.zeros(n), tg, dc, 0, n - 1, breaker=E.Breaker(0.15, "K1", np.zeros(n, bool)),
                              bars=bars_from(O2, H, L2, C), cost_stock=0.0)
        self.assertEqual(sim["events"][0]["kind"], "open_gap")
        self.assertAlmostEqual(sim["V"][2], 0.70, places=12)
        self.assertAlmostEqual(sim["events"][0]["slippage"], (0.85 - 0.70) / 0.85, places=12)
        sim = E.simulate_path(rs, np.zeros(n), tg, dc, 0, n - 1, breaker=E.Breaker(0.15, "K2", np.zeros(n, bool)),
                              bars=bars_from(O, H, L, C), cost_stock=0.0)
        self.assertEqual(sim["events"], [])                # close-only never sees the intraday low


# ---------------------------------------------------------------------------------------------------------------
# Features and walk-forward: causality
# ---------------------------------------------------------------------------------------------------------------

class Causality(unittest.TestCase):
    def test_features_use_data_through_t_only(self):
        b = random_bars(120, 3)
        r = np.r_[np.nan, b["C"][1:] / b["C"][:-1] - 1]
        f0 = {"ewma": E.ewma_var(r), "atr": E.atr_wilder(b["H"], b["L"], b["C"]), "sma": E.sma(b["C"], 20),
              "rv": E.rv_daily(b["O"], b["H"], b["L"], b["C"]), "har": E.har_design(E.rv_daily(b["O"], b["H"], b["L"], b["C"]))[0]}
        for cut in (40, 70, 100):
            c = {k: v.copy() for k, v in b.items() if isinstance(v, np.ndarray)}
            for k in c:
                c[k][cut + 1:] *= 1.7
            r2 = np.r_[np.nan, c["C"][1:] / c["C"][:-1] - 1]
            f1 = {"ewma": E.ewma_var(r2), "atr": E.atr_wilder(c["H"], c["L"], c["C"]), "sma": E.sma(c["C"], 20),
                  "rv": E.rv_daily(c["O"], c["H"], c["L"], c["C"]), "har": E.har_design(E.rv_daily(c["O"], c["H"], c["L"], c["C"]))[0]}
            for k in f0:
                self.assertTrue(np.allclose(f0[k][:cut + 1], f1[k][:cut + 1], equal_nan=True), (k, cut))

    def test_train_mask_purge_embargo(self):
        m = E.train_mask(np.arange(100), refit_close=60, horizon=21, embargo=5)
        self.assertEqual(int(np.flatnonzero(m).max()), 34)

    def test_har_walkforward_no_future(self):
        rng = np.random.default_rng(9)
        n = 700
        rv = pd.DataFrame({f"N{j}": np.exp(rng.normal(-7, 0.6, n)) for j in range(5)})
        refits = list(range(299, n, 21))
        base = E.har_walkforward(rv, refits)
        for T in (350, 500):
            alt = rv.copy()
            alt.iloc[T + 1:] = alt.iloc[T + 1:] * 9.0
            f = E.har_walkforward(alt, refits)
            self.assertTrue(np.allclose(base.iloc[:T + 1].to_numpy(), f.iloc[:T + 1].to_numpy(), equal_nan=True))
        self.assertTrue(base.iloc[:299].isna().all().all())


# ---------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------

class Stats(unittest.TestCase):
    def test_holm_bh_bonferroni(self):
        p = [0.01, 0.04, 0.03, 0.2]
        self.assertTrue(np.allclose(E.holm(p), [0.04, 0.09, 0.09, 0.2]))
        self.assertTrue(np.allclose(E.benjamini_hochberg(p), [0.04, 0.16 / 3, 0.16 / 3, 0.2]))
        self.assertTrue(np.allclose(E.bonferroni(p), [0.04, 0.16, 0.12, 0.8]))

    def test_labels(self):
        bar = E.one_sided_p(2.0, 15)
        self.assertEqual(E.label(0.1, bar * 0.99, 15, 16), "tested")
        self.assertEqual(E.label(0.1, bar * 1.01, 15, 16), "promising")
        self.assertEqual(E.label(0.1, 1e-6, 15, 11), "promising")
        self.assertEqual(E.label(0.1, 1e-6, 15, 16, contaminated=True), "promising")
        self.assertEqual(E.label(-0.1, 1e-6, 15, 16), "failed")

    def test_lo_se_and_nw(self):
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, 400)
        s = E.sharpe_lo(x, 12)
        self.assertAlmostEqual(s["se"], math.sqrt((1 + s["sr_period"] ** 2 / 2) / 400) * math.sqrt(12))
        self.assertLess(abs(E.newey_west_t(x, 0) - E.t_stat(x) * math.sqrt(400 / 399)), 1e-9)
        self.assertLess(abs(E.newey_west_t(x, 5) - E.t_stat(x)), 0.5)

    def test_dsr(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0.15, 1, 1000)
        d0 = E.deflated_sharpe(x, 0.0)
        self.assertGreater(d0, 0.99)
        sr0 = E.expected_max_sr(1.0 / 1000, 247)
        self.assertGreater(sr0, 0.08)
        self.assertLess(E.deflated_sharpe(x, sr0), d0)
        self.assertEqual(E.expected_max_sr(0.1, 1), 0.0)

    def test_pbo(self):
        ps = [E.pbo_cscv(np.random.default_rng(s).normal(0, 1, (1600, 10)), S=8)["pbo"] for s in range(20)]
        self.assertTrue(0.35 < float(np.mean(ps)) < 0.65, ps)          # pure noise: about one half on average
        noise = np.random.default_rng(6).normal(0, 1, (1600, 10))
        good = noise.copy()
        good[:, 3] += 0.3
        self.assertLess(E.pbo_cscv(good, S=8)["pbo"], 0.05)
        self.assertEqual(E.pbo_cscv(noise, S=8)["n_splits"], 70)

    def test_kelly_fraction_two_point(self):
        p, a, b = 0.6, 0.50, 0.50
        R = np.r_[np.full(600, a), np.full(400, -b)]
        self.assertAlmostEqual(E.kelly_fraction(R), p / b - (1 - p) / a, places=5)      # 0.4
        R2 = np.r_[np.full(550, 0.02), np.full(450, -0.02)]
        self.assertAlmostEqual(E.kelly_fraction(R2), 1.0, places=4)         # capped at the sleeve
        self.assertEqual(E.kelly_fraction(-R2 - 0.001), 0.0)

    def test_growth_half_kelly_shrink(self):
        R = np.r_[np.full(30, 0.05), np.full(30, -0.04)]
        ep = np.arange(60)
        g = E.growth_half_kelly(R, np.full(60, 5.0), ep)
        t = E.episode_t(R, ep)["t"]
        self.assertAlmostEqual(g["shrink"], 0.0 if t <= 1 else 1 - 1 / t ** 2)
        g2 = E.growth_half_kelly(np.r_[R, np.full(200, 0.03)], np.full(260, 5.0), np.arange(260))
        self.assertGreater(g2["shrink"], 0.9)
        self.assertGreater(g2["G_session"], 0.0)

    def test_episode_ids(self):
        e = [0, 1, 4, 5, 9, 10, 20]
        self.assertEqual(E.episode_ids(e).tolist(), [0, 0, 0, 1, 1, 2, 3])
        self.assertEqual(E.episode_ids([10, 0, 4]).tolist(), [1, 0, 0])

    def test_first_passage_closed_form_vs_monte_carlo(self):
        rng = np.random.default_rng(12)
        sig, nu, a, b, T = 0.03, 0.002, 0.06, 0.045, 8
        sub = 200
        npath = 20000
        dt = 1.0 / sub
        x = np.zeros(npath)
        hit = np.zeros(npath, int)
        tau = np.full(npath, float(T))
        for s in range(T * sub):
            alive = hit == 0
            x[alive] += nu * dt + sig * math.sqrt(dt) * rng.standard_normal(alive.sum())
            up = alive & (x >= a)
            dn = alive & (x <= -b)
            hit[up], hit[dn] = 1, -1
            tau[up | dn] = (s + 1) * dt
        shift = E.BGK_BETA * sig * math.sqrt(dt)                       # monitoring at 1/200 of a session
        fp = E.fp_two_barrier(a + shift, b + shift, nu, sig, T)
        self.assertLess(abs(fp["p_up"] - np.mean(hit == 1)), 0.012)
        self.assertLess(abs(fp["p_dn"] - np.mean(hit == -1)), 0.012)
        self.assertLess(abs(fp["e_tau"] - tau.mean()) / T, 0.02)
        inf = E.fp_two_barrier(a, b, nu, sig)
        self.assertAlmostEqual(inf["p_up"], math.expm1(-2 * nu / sig ** 2 * b) / math.expm1(-2 * nu / sig ** 2 * (a + b)))
        big = E.fp_two_barrier(a, b, nu, sig, 10_000)
        self.assertAlmostEqual(big["p_up"], inf["p_up"], places=6)
        self.assertAlmostEqual(big["e_tau"], inf["e_tau"], places=4)

    def test_first_passage_daily_monitoring_bgk(self):
        rng = np.random.default_rng(13)
        sig, a, b, T = 0.03, 0.06, 0.05, 10
        nu = -sig ** 2 / 2
        steps = rng.normal(nu, sig, (200000, T)).cumsum(axis=1)
        up_t = np.where((steps >= a).any(1), (steps >= a).argmax(1), 99)
        dn_t = np.where((steps <= -b).any(1), (steps <= -b).argmax(1), 99)
        p_up = np.mean(up_t < dn_t)
        pred = E.fp_prediction(100.0, 100 * math.exp(a), 100 * math.exp(-b), sig, nu, T, True, True)
        self.assertLess(abs(pred["p_up"] - p_up), 0.012)


# ---------------------------------------------------------------------------------------------------------------
# Data: splits, fund identity, leverage changes, calendar, guard, formats, config
# ---------------------------------------------------------------------------------------------------------------

class DataLayer(unittest.TestCase):
    def test_reverse_split_adjustment_synthetic(self):
        d = pd.bdate_range("2024-01-02", periods=6)
        raw = pd.DataFrame({"date": d, "ticker": "XX", "open": [10, 10, 10, 100, 101, 102.0],
                            "high": [11, 11, 11, 110, 111, 112.0], "low": [9, 9, 9, 90, 91, 92.0],
                            "close": [10, 10.5, 10.2, 101, 102, 103.0],
                            "adj_close": [10, 10.5, 10.2, 10.1, 10.2, 10.3], "volume": 1e6, "dividends": 0.0,
                            "stock_splits": [0, 0, 0, 0.1, 0, 0], "_prio": 0})
        spy = raw.assign(ticker="SPY", close=400.0, adj_close=400.0)
        p = E.build_panel(pd.concat([raw, spy]), start=d[0], end=d[-1])
        c = p.C["XX"].to_numpy()
        self.assertTrue(np.allclose(c, [10, 10.5, 10.2, 10.1, 10.2, 10.3]))
        self.assertAlmostEqual(p.O["XX"].iat[3], 10.0)
        self.assertAlmostEqual(p.H["XX"].iat[3], 110 * 0.1)
        self.assertLess(np.abs(np.diff(np.log(c))).max(), 0.06)
        self.assertAlmostEqual(p.CR["XX"].iat[3], 101.0)          # raw close kept for dollar volume

    @need_data
    def test_split_days_on_actual_funds(self):
        panel, pairs = data()
        ok, bad = 0, []
        for _, f in pairs[pairs["leverage"].abs() == 2].iterrows():
            fu, u, L = f["ticker"], f["underlying"], float(f["leverage"])
            if not (panel.has(fu) and panel.has(u)):
                continue
            sp = panel.splits[fu].to_numpy()
            valid = E.fund_valid_mask(panel, pairs, fu)
            rf, rs = panel.stock_returns(fu), panel.stock_returns(u)
            for t in np.flatnonzero((sp != 0) & valid):
                dev = abs(rf[t] - L * rs[t])
                if dev < 0.05:
                    ok += 1
                else:
                    bad.append((fu, str(panel.cal[t].date()), dev))
        self.assertGreaterEqual(ok, 8)             # DEV has 11 split days on +-2x funds (forward and reverse)
        self.assertEqual(bad, [])

    @need_data
    def test_drag_formula_on_named_pairs(self):
        panel, pairs = data()
        ic = E.identity_check(panel, pairs, 0, len(panel.cal) - 1)
        named = ic[ic["fund"].isin(["MUU", "NVDL", "TSMX"])]
        self.assertEqual(set(named["fund"]), {"MUU", "NVDL", "TSMX"})
        for _, r in named.iterrows():
            self.assertTrue(1.9 < r["slope"] < 2.1, r.to_dict())
            self.assertTrue(-0.10 < r["implied_carry"] < 0.40, r.to_dict())
            self.assertLess(abs(r["actual"] - (r["pred_no_cost"] - r["implied_carry"])), 1e-12)
        X = np.column_stack([np.ones(len(ic)), ic["pred_syn_cost"]])
        b = np.linalg.lstsq(X, ic["actual"], rcond=None)[0]
        self.assertTrue(0.9 < b[1] < 1.2, b)

    @need_data
    def test_synthetic_fund_matches_identity(self):
        panel, pairs = data()
        b = panel.bars("MU")
        i0, i1 = 300, 500
        sb = E.synth_bars(b["O"], b["H"], b["L"], b["C"], i0, i1, 2.0, 0.118)
        r = b["C"][i0 + 1:i1 + 1] / b["C"][i0:i1] - 1
        self.assertAlmostEqual(sb["C"][-1] / sb["C"][0], float(np.prod(1 + 2 * r - 0.118 / 252)), places=10)
        sbi = E.synth_bars(b["O"], b["H"], b["L"], b["C"], i0, i1, -2.0, 0.149)
        j = 50
        pc = b["C"][i0 + j - 1]
        self.assertAlmostEqual(sbi["H"][j], max(sbi["C"][j - 1] * (1 - 2 * (b["L"][i0 + j] / pc - 1) - 0.149 / 252),
                                                sbi["O"][j], sbi["C"][j]), places=10)
        self.assertTrue((sb["H"] >= sb["L"]).all() and (sbi["H"] >= sbi["L"]).all())

    @need_data
    def test_leverage_change_and_closed_funds(self):
        panel, pairs = data()
        _, act, _ = E.fund_returns(panel, pairs, "NVDA", "NVDL")
        self.assertEqual(str(panel.cal[act][0].date()), "2024-01-23")    # 1.5x before 2024-01-22
        self.assertFalse(E.fund_actual_ok(panel, pairs, "NVDL", panel.idx("2023-06-01")))
        self.assertTrue(E.fund_actual_ok(panel, pairs, "NVDL", panel.idx("2024-06-03")))
        # closed funds: the panels hold no bars of the 6 funds closed inside DEV (Yahoo drops delisted symbols), so
        # the closure rule is checked on a toy panel whose fund trades on past its stated last trade date
        d = pd.bdate_range("2024-01-02", periods=12)
        rows = []
        for tk, px in (("SPY", 400.0), ("UU", 50.0), ("FF", 20.0)):
            for k, day in enumerate(d):
                c = px * (1 + 0.01 * k)
                rows.append({"date": day, "ticker": tk, "open": c, "high": c, "low": c, "close": c, "adj_close": c,
                             "volume": 1e6, "dividends": 0.0, "stock_splits": 0.0, "_prio": 0})
        toy = E.build_panel(pd.DataFrame(rows), start=d[0], end=d[-1])
        tp = pd.DataFrame([{"ticker": "FF", "underlying": "UU", "leverage": 2.0, "direction": "long",
                            "first_trade_date": "2024-01-03", "closure_last_trade_date": "2024-01-10",
                            "prior_leverage": np.nan, "leverage_change_date": np.nan, "aum_usd": 1e8,
                            "status": "closed"}])
        with tempfile.TemporaryDirectory() as td:
            pp = os.path.join(td, "p.csv")
            tp.to_csv(pp, index=False)
            tpairs = E.load_pairs(pp)
        m = E.fund_valid_mask(toy, tpairs, "FF")
        self.assertEqual([str(x.date()) for x in toy.cal[m]], [str(x.date()) for x in d[2:7]])
        self.assertEqual(E.fund_last_session(toy, tpairs, "FF"), 6)
        self.assertTrue(E.fund_actual_ok(toy, tpairs, "FF", 6))
        self.assertFalse(E.fund_actual_ok(toy, tpairs, "FF", 7))
        self.assertFalse(E.fund_actual_ok(toy, tpairs, "FF", 0))      # before the first trade date
        _, act, _ = E.fund_returns(toy, tpairs, "UU", "FF")
        self.assertEqual(int(act.sum()), 5)

    @need_data
    def test_primary_funds_named_pairs(self):
        panel, pairs = data()
        fm = E.primary_funds(pairs, panel)
        self.assertEqual((fm["MU"], fm["NVDA"], fm["TSM"]), ("MUU", "NVDL", "TSMX"))
        self.assertIn("LABX", set(pairs.loc[pairs["underlying"] == "ALAB", "ticker"]))
        self.assertIn("CRDU", set(pairs.loc[pairs["underlying"] == "CRDO", "ticker"]))

    @need_data
    def test_fund_actual_bars_chain(self):
        panel, pairs = data()
        e = panel.idx("2025-03-03")
        vb = E.vehicle_bars(panel, pairs, "MU", "fund_actual", e, e + 10, fund="MUU")
        A = panel.C["MUU"].to_numpy()[e - 20:e + 11]
        self.assertTrue(np.allclose(vb["C"] / vb["C"][20], A / A[20]))
        self.assertEqual(vb["n_synth_held"], 0)

    @need_data
    def test_calendar_and_blocks(self):
        panel, pairs = data()
        self.assertEqual(len(panel.cal), 875)
        bl = E.blocks(panel.cal, "DEV")
        self.assertEqual(int(bl["full"].sum()), 41)
        raw = E.read_price_files(ARGS["data_dir"], ("core.parquet",))
        cal_all = E.session_calendar(raw, E.DATA_START, E.HO_END)   # dates only
        ho = E.blocks(cal_all, "HOLDOUT")
        self.assertEqual(int(((cal_all >= E.HO_START) & (cal_all <= E.HO_END)).sum()), 356)
        self.assertEqual(int(ho["full"].sum()), 16)

    def test_holdout_guard(self):
        with self.assertRaises(E.HoldoutLocked):
            E.check_window(E.HO_END + pd.Timedelta(days=1))
        with self.assertRaises(E.HoldoutLocked):
            E.check_window(E.DEV_END + pd.Timedelta(days=1))
        with tempfile.TemporaryDirectory() as d:
            fp, lp = os.path.join(d, "F.json"), os.path.join(d, "log.jsonl")
            with open(fp, "w") as fh:
                fh.write('{"finalists": []}')
            with self.assertRaises(E.HoldoutLocked):
                E.check_window(E.HO_END, fp)
            with open(fp, "w") as fh:
                fh.write('{"finalists": ["T05"]}')
            rec = E.check_window(E.HO_END, fp, lp, "test")
            self.assertEqual(rec["window"], "HOLDOUT")
            self.assertTrue(os.path.exists(lp))
        self.assertEqual(E.check_window(E.DEV_END)["window"], "DEV")

    @need_data
    def test_formats_and_validators(self):
        panel, _ = data()
        cal = panel.cal
        tg = pd.DataFrame({"variant_id": "T05", "date": cal[300:305], "ticker": "MU", "target": [0, 2, 2, 0, 2.0],
                           "decision": True, "mode": "frontier", "window": "DEV"})
        self.assertEqual(E.validate_targets(tg, cal), [])
        bad = tg.copy()
        bad.loc[0, "target"] = 3.0
        self.assertTrue(E.validate_targets(bad, cal))
        en = pd.DataFrame({"variant_id": "R1", "source": "R1", "signal_date": cal[[310, 400]], "ticker": "MU",
                           "vehicle": ["stock", "fund_actual"], "fund_ticker": ["", "MUU"], "leverage": [1.0, 2.0],
                           "entry_price": [90.0, 20.0], "horizon": 5, "edge": np.nan, "edge_kind": "",
                           "size": np.nan, "window": "DEV"})
        self.assertEqual(E.validate_entries(en, cal), [])
        en2 = en.copy()
        en2.loc[1, "fund_ticker"] = ""
        self.assertTrue(E.validate_entries(en2, cal))
        en3 = en.copy()
        en3.loc[0, "vehicle"] = "options"
        self.assertTrue(E.validate_entries(en3, cal))
        ho = tg.copy()
        ho["date"] = pd.Timestamp("2025-07-01")
        self.assertTrue(E.validate_targets(ho, cal.append(pd.DatetimeIndex([pd.Timestamp("2025-07-01")]))))
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "c.json")
            with open(cfg, "w") as fh:
                fh.write("{}")
            rec = E.write_variant(d, "T05", {"targets": tg}, {"builder": "test"}, cal, cfg)
            self.assertEqual(rec["targets_rows"], 5)
            with self.assertRaises(ValueError):
                E.write_variant(d, "T06", {"targets": tg}, {}, cal, cfg)

    def test_config_matches_engine(self):
        if not os.path.exists(ARGS["config"]):
            self.skipTest("config.json not written yet")
        import json
        with open(ARGS["config"]) as fh:
            cfg = json.load(fh)
        w = cfg["windows"]
        self.assertEqual((w["DEV"]["start"], w["DEV"]["end"]), ("2022-01-03", "2025-06-30"))
        self.assertEqual((w["HOLDOUT"]["start"], w["HOLDOUT"]["end"]), ("2025-07-01", "2026-11-27"))
        self.assertEqual(cfg["costs"]["per_side"], E.COST)
        self.assertEqual(cfg["costs"]["synthetic_annual"]["plus2x"], E.SYN_COST[2.0])
        self.assertEqual(cfg["costs"]["synthetic_annual"]["minus2x"], E.SYN_COST[-2.0])
        self.assertEqual(cfg["decision_constants"]["K2"], E.K2_DECISION)
        self.assertEqual(cfg["universe"]["min_median_dollar_volume"], E.MIN_MEDIAN_DV)
        self.assertEqual(cfg["universe"]["min_history_sessions"], E.MIN_HISTORY)
        self.assertEqual(cfg["exit_layer"]["defaults"], E.EXIT_DEFAULTS)
        ids = [c["id"] for c in cfg["combinations"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), cfg["multiple_testing"]["K"])
        self.assertLessEqual(len(cfg["variants"]), 24)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if len(argv) >= 2:
        ARGS["data_dir"], ARGS["pairs"] = argv[0], argv[1]
    if len(argv) >= 3:
        ARGS["config"] = argv[2]
    unittest.main(argv=[sys.argv[0], "-v"], verbosity=2)
