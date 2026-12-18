"""theory_letf.py: the identities of research/fy/docs/THEORY_LETF.md pinned numerically (synthetic data only; the
one test that touches a file writes its own temporary parquet). No option code, no real data, no network.

Run:  cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests/test_theory_letf.py
"""
import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import theory_letf as T

DT = 1.0 / 252
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def _levered_engine():
    """research/levered/code/engine.py, imported read-only by path under the private name other fy modules use
    (no bytecode is written next to it)."""
    name = "fy_levered_engine"
    if name in sys.modules:
        return sys.modules[name]
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "research", "levered", "code", "engine.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = old
    return mod


# ---------------------------------------------------------------------------------------------------------------------
# hygiene
# ---------------------------------------------------------------------------------------------------------------------

def test_module_has_no_option_code():
    bad = [n for n in dir(T) if any(k in n.lower() for k in ("option", "implied", "black", "call_price", "put_price"))]
    assert bad == []


def test_dev_only_truncates_and_load_dev_refuses_later_rows(tmp_path, monkeypatch):
    df = pd.DataFrame({"date": pd.to_datetime(["2018-12-28", "2018-12-31", "2019-01-02", "2026-11-27"]),
                       "adj_close": [1.0, 2.0, 3.0, 4.0], "close": [1.0, 2.0, 3.0, 4.0]})
    out = T.dev_only(df)
    assert list(out["adj_close"]) == [1.0, 2.0]
    assert pd.to_datetime(out["date"]).max() == pd.Timestamp("2018-12-31")
    monkeypatch.setattr(T, "DEV_DIR", str(tmp_path))
    df.to_parquet(tmp_path / T._fname("^TEST"), index=False)
    with pytest.raises(T.DevOnlyError):
        T.load_dev("^TEST")
    df.iloc[:2].to_parquet(tmp_path / T._fname("^TEST"), index=False)
    assert T.load_dev("^TEST", "close").index.max() == pd.Timestamp("2018-12-31")


def test_yahoo_window_guard():
    ny = "America/New_York"
    assert T._in_yahoo_window(pd.Timestamp("2026-12-17 06:30", tz=ny))
    assert T._in_yahoo_window(pd.Timestamp("2026-12-17 15:00", tz=ny))
    assert T._in_yahoo_window(pd.Timestamp("2026-12-17 17:00", tz=ny))
    assert T._in_yahoo_window(pd.Timestamp("2026-12-17 18:30", tz=ny))
    assert not T._in_yahoo_window(pd.Timestamp("2026-12-17 23:30", tz=ny))
    assert not T._in_yahoo_window(pd.Timestamp("2026-12-17 12:00", tz=ny))


# ---------------------------------------------------------------------------------------------------------------------
# section 1: the daily-reset identity
# ---------------------------------------------------------------------------------------------------------------------

def test_fund_returns_formula_borrow_units_and_floor():
    R, rf, s, er = 0.01, 0.0001, 0.005, 0.009
    assert T.fund_returns(R, 3, rf, s, er) == pytest.approx(rf + 3 * (R - rf) - (2 * s + er) * DT, abs=1e-15)
    assert T.fund_returns(R, -2, rf, s, er) == pytest.approx(rf - 2 * (R - rf) - (2 * s + er) * DT, abs=1e-15)
    assert T.fund_returns(R, 1, rf, s, 0.0) == pytest.approx(R, abs=1e-15)      # 1x: no borrowing, no carry
    assert [T.borrow_units(L) for L in (3, 2, 1, 0.5, 0, -1, -3)] == [2, 1, 0, 0, 0, 1, 3]
    assert T.fund_returns(-0.40, 3) == -1.0                                      # the zero floor
    assert T.fund_returns(0.40, -3) == -1.0
    assert T.fund_returns(-0.40, 3, floor=False) == pytest.approx(-1.2)
    assert T.log_growth_exact(np.array([0.01, -0.40, 0.05]), 3) == -np.inf    # once at zero, always at zero


def test_identity_exact_for_1x_and_orders_converge():
    rng = np.random.default_rng(1)
    R = np.expm1(0.0003 + 0.01 * rng.standard_normal((2000, 252)))           # about 16%/yr
    assert np.allclose(T.log_growth_exact(R, 1), np.log1p(R).sum(-1), atol=1e-12)
    for o in (2, 3, 4):                                                        # L = 1: every order is exact
        assert np.allclose(T.log_growth_approx(R, 1, order=o), np.log1p(R).sum(-1), atol=1e-12)
    rf = 0.03 / 252
    for L in (2, 3, -1, -2, -3):
        ex = T.log_growth_exact(R, L, rf, 0.005, 0.009)
        errs = [np.mean(np.abs(T.log_growth_approx(R, L, rf, 0.005, 0.009, order=o) - ex)) for o in (2, 3, 4)]
        assert errs[2] < errs[1] < errs[0]
        assert errs[2] < 1e-5                                                  # order 4 at 16% vol: < 0.1 bp a year
        assert errs[0] < 6e-3


def test_continuous_formula_is_the_mean_of_the_exact_product():
    rng = np.random.default_rng(2)
    mu, sig, r = 0.08, 0.20, 0.03
    X = (mu - 0.5 * sig ** 2) * DT + sig * math.sqrt(DT) * rng.standard_normal((20_000, 252))
    R = np.expm1(X)
    for L in (2, 3, -2):
        ex = T.log_growth_exact(R, L, math.expm1(r * DT), 0.005, 0.009)
        cf = T.log_growth_continuous(X.sum(-1), L, sig, 1.0, r, 0.005, 0.009)
        d = ex - cf
        assert abs(d.mean()) < 4 * d.std(ddof=1) / math.sqrt(len(d)) + 0.004      # higher-order terms, few bp


def test_path_demo_chop_trend_and_one_day_crash():
    pdm = T.path_demo().set_index(["path", "L"])
    assert pdm.loc[("chop_flat_5x(+10%,-9.09%)", 3), "index_return"] == pytest.approx(0.0, abs=1e-12)
    assert pdm.loc[("chop_flat_5x(+10%,-9.09%)", 3), "fund_return"] == pytest.approx(-0.2446, abs=5e-4)
    up = pdm.loc[("trend_up_10x1pct", 3)]
    assert up.fund_return > up.L_x_index                                       # trend: the fund beats L x the index
    one = pdm.loc[("one_day_-20.47pct", 3)]
    assert one.fund_return == pytest.approx(3 * -0.2047)                       # one day: exactly L x
    assert pdm.loc[("one_day_-20.47pct", -3), "fund_return"] == pytest.approx(3 * 0.2047)


def test_rv_boundary_ties_the_second_order_identity():
    for L in (2, 3):
        for X in (-0.2, 0.0, 0.1, 0.5):
            rv = float(T.rv_boundary(X, L))
            lhs = L * math.log1p(X) - 0.5 * (L * L - L) * rv
            assert lhs == pytest.approx(math.log1p(L * X), abs=1e-12)
    assert np.isinf(T.rv_boundary(-0.4, 3))                                     # 1 + 3X < 0: the floored fund wins


def test_p_daily_wipeout_ordering():
    assert T.p_daily_wipeout(3, 0.18) < 1e-30                                  # a normal day never moves 33%
    assert T.p_daily_wipeout(3, 0.25, dist="t3") > T.p_daily_wipeout(3, 0.25)
    assert T.p_daily_wipeout(3, 0.40, dist="t3") > T.p_daily_wipeout(2, 0.40, dist="t3")
    assert T.p_daily_wipeout(1, 0.40, dist="t3") == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# section 2: growth and Kelly
# ---------------------------------------------------------------------------------------------------------------------

def test_growth_rate_matches_exact_discrete_growth():
    for L in (1, 2, 3, -1, -2):
        for mu, sig, r in ((0.08, 0.18, 0.03), (0.10, 0.25, 0.045)):
            assert T.growth_rate(L, mu, sig, r) == pytest.approx(T.discrete_growth(L, mu, sig, r), abs=2e-3)


def test_kelly_leverage_is_the_argmax_with_the_borrowing_kink():
    Ls = np.linspace(0, 8, 80_001)
    for mu, sig, r, s in ((0.08, 0.18, 0.03, 0.005), (0.06, 0.30, 0.04, 0.005), (0.10, 0.15, 0.02, 0.01),
                          (0.0505, 0.20, 0.01, 0.003), (0.03, 0.18, 0.03, 0.005)):
        g = r + Ls * (mu - r) - 0.5 * Ls ** 2 * sig ** 2 - np.maximum(Ls - 1, 0) * s
        assert T.kelly_leverage(mu, sig, r, s) == pytest.approx(Ls[np.argmax(g)], abs=2e-4)
    assert T.kelly_leverage(0.08, 0.18, 0.03, 0.0) == pytest.approx(0.05 / 0.18 ** 2)


def test_break_even_premiums():
    for L in (2, 3):
        for sig, r in ((0.15, 0.03), (0.25, 0.045), (0.40, 0.0)):
            p1 = T.breakeven_vs_1x(L, sig)
            assert T.growth_rate(L, r + p1, sig, r) == pytest.approx(T.growth_rate(1, r + p1, sig, r), abs=1e-12)
            pc = T.breakeven_vs_cash(L, sig)
            assert T.growth_rate(L, r + pc, sig, r) == pytest.approx(r, abs=1e-12)
            prem = 0.06
            v0 = T.zero_growth_vol(L, prem)
            assert T.growth_rate(L, r + prem, v0, r) == pytest.approx(r, abs=1e-12)


def test_cheapest_fund_mix_is_the_lower_convex_hull():
    c = {L: T.fund_cost(L) for L in (0, 1, 2, 3)}
    assert c[0] == 0.0 and c[1] == pytest.approx(T.COST["er_1x"]) and c[2] == pytest.approx(0.005 + 0.009)
    assert c[3] == pytest.approx(2 * 0.005 + 0.009)
    # exposure 1: the 1x fund alone; exposure 0.5: half cash, half 1x fund
    m = T.cheapest_mix(1.0)
    assert m["cost"] == pytest.approx(c[1]) and (m["lo"], m["hi"]) in ((1, 1), (0, 1), (1, 2), (1, 3))
    assert T.cheapest_mix(0.5)["cost"] == pytest.approx(0.5 * c[1])
    # exposure 2 under the default costs: 50% 1x + 50% 3x is cheaper than the 2x fund alone (hull below (2, c2))
    m2 = T.cheapest_mix(2.0)
    assert m2["cost"] == pytest.approx(0.5 * c[1] + 0.5 * c[3]) and m2["cost"] < c[2]
    assert (m2["lo"], m2["hi"]) == (1, 3)
    # the frontier is convex and never above any single fund
    es = np.linspace(0, 3, 61)
    cost = np.array([T.cheapest_mix(e)["cost"] for e in es])
    assert np.all(np.diff(cost, 2) >= -1e-12)
    for L in (0, 1, 2, 3):
        assert T.cheapest_mix(float(L))["cost"] <= c[L] + 1e-15
    fm = T.fund_mix_table(sigmas=(0.18,), premiums=(0.05,))
    assert float(fm.gain_vs_best_single_fund.iloc[0]) >= -1e-12


def test_daily_mix_of_1x_and_3x_is_the_2x_fund_plus_the_expense_gap():
    rng = np.random.default_rng(5)
    R = rng.normal(0.0004, 0.012, 2000)
    rf, s = 0.00012, T.COST["spread"]
    F1 = T.fund_returns(R, 1, rf, s, T.default_er(1))
    F2 = T.fund_returns(R, 2, rf, s, T.default_er(2))
    F3 = T.fund_returns(R, 3, rf, s, T.default_er(3))
    gap = 0.5 * (T.COST["er_lev"] - T.COST["er_1x"]) * T.DT
    assert np.allclose(0.5 * F1 + 0.5 * F3, F2 + gap, atol=1e-15)


def test_gauss_hermite_moments():
    assert T.gh_expect(lambda x: x ** 2, 0.3, 0.2) == pytest.approx(0.3 ** 2 + 0.2 ** 2, rel=1e-12)
    assert T.gh_expect(np.exp, 0.0, 0.5) == pytest.approx(math.exp(0.125), rel=1e-10)


# ---------------------------------------------------------------------------------------------------------------------
# section 3: baskets, Kelly fractions, drawdowns
# ---------------------------------------------------------------------------------------------------------------------

def test_basket_of_daily_reset_funds_is_the_fund_of_the_basket():
    rng = np.random.default_rng(3)
    corr = np.full((4, 4), 0.6) + 0.4 * np.eye(4)
    R = T.correlated_returns(rng, 50, 252, (0.08, 0.1, 0.12, 0.09), (0.16, 0.22, 0.35, 0.25), corr)
    w = np.array([0.4, 0.3, 0.2, 0.1])
    rf = 0.03 / 252
    for L in (2, 3, -2):
        assert np.max(np.abs(T.fund_returns(R, L, rf, 0.005, 0.009) @ w
                             - T.fund_returns(R @ w, L, rf, 0.005, 0.009))) < 1e-14


def test_basket_log_growth_never_rebalanced_is_buy_and_hold():
    rng = np.random.default_rng(4)
    Rf = np.expm1(0.02 * rng.standard_normal((5, 30, 3)))
    w = np.array([0.5, 0.3, 0.2])
    bh = np.log(np.prod(1 + Rf, axis=1) @ w)
    assert np.allclose(T.basket_log_growth(Rf, w, None), bh, atol=1e-12)
    daily = np.log1p(Rf @ w).sum(1)
    assert np.allclose(T.basket_log_growth(Rf, w, 1), daily, atol=1e-12)


def test_excess_growth_rate():
    rng = np.random.default_rng(5)
    for _ in range(200):
        A = rng.standard_normal((5, 5))
        cov = A @ A.T * 0.02
        w = rng.dirichlet(np.ones(5))
        assert T.excess_growth(w, cov) >= -1e-15                              # long-only: gamma* >= 0
    s1, s2, rho, w1 = 0.2, 0.3, 0.5, 0.4
    cov = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])
    assert T.excess_growth([w1, 1 - w1], cov) == pytest.approx(0.5 * w1 * (1 - w1) * (s1 * s1 + s2 * s2 - 2 * rho * s1 * s2))
    assert T.excess_growth([0.5, 0.5], np.full((2, 2), 0.04)) == pytest.approx(0.0, abs=1e-15)   # identical assets


def test_daily_basket_gain_is_L_squared_gamma_small_mc():
    bk, meta = T.s3_basket_mc(n_paths=300, years=5, seed=11)
    assert meta["identity_max_abs_gap"] < 1e-12
    d1 = bk[bk.rebalance_every.astype(str) == "1"].iloc[0]
    assert d1.basket_minus_singles_mc == pytest.approx(d1.L2_gamma_star, rel=0.03)


def test_fractional_kelly_under_estimation_error():
    fk = T.frac_kelly_check(n_years=(5, 33), n_draws=40_000, seed=12)
    assert (fk.z.abs() < 4).all()
    mu, sig = 0.06, 0.18
    for n in (5, 33):
        se = sig / math.sqrt(n)
        t = mu / se
        cs = np.linspace(0.0, 1.5, 15_001)
        eg = (cs * mu ** 2 - 0.5 * cs ** 2 * (mu ** 2 + se ** 2)) / sig ** 2
        assert cs[np.argmax(eg)] == pytest.approx(t * t / (1 + t * t), abs=2e-4)


def test_drawdown_law_and_growth_by_fraction_of_kelly():
    mu, sig = 0.06, 0.18
    for f in (0.25, 0.5, 1.0, 1.5):
        k = f * mu / sig ** 2
        nu, s = k * mu - 0.5 * k * k * sig ** 2, k * sig
        assert 2 * nu / s ** 2 == pytest.approx(2 / f - 1, rel=1e-12)
        assert nu == pytest.approx(f * (2 - f) * mu ** 2 / (2 * sig ** 2), rel=1e-12)
        for alpha in (0.5, 0.7):
            assert T.fp_min_cdf(-math.log(alpha), nu, s, 1e7) == pytest.approx(alpha ** (2 / f - 1), rel=1e-6)
    k = 2.5 * mu / sig ** 2                                                    # above 2x Kelly: negative growth
    assert k * mu - 0.5 * k * k * sig ** 2 < 0


def test_first_passage_reflection_principle():
    d, s, Tt = 0.1, 0.2, 2.0
    assert T.fp_min_cdf(d, 0.0, s, Tt) == pytest.approx(2 * stats.norm.cdf(-d / (s * math.sqrt(Tt))), rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# section 4: exits under optional stopping
# ---------------------------------------------------------------------------------------------------------------------

def test_cycle_exit_tau():
    V = np.array([[1.01, 1.06, 1.20], [0.99, 0.85, 1.50], [1.0, 1.0, 1.0]])
    assert list(T.cycle_exit_tau(V, 0.05)) == [2, 3, 3]
    assert list(T.cycle_exit_tau(V, None, 0.10)) == [3, 2, 3]
    assert list(T.cycle_exit_tau(V, 0.05, 0.10)) == [2, 2, 3]


def test_wald_identity_small_mc():
    w = T.s4_wald(n_paths=20_000, n_days=63, seed=13)
    assert (w.z.abs() < 4).all()
    assert np.allclose(w.E_logV, w.pred_wald, atol=4 * 0.25 * 3 * math.sqrt(63 / 252) / math.sqrt(20_000) + 1e-3)


def test_take_profit_equals_time_matched_under_gbm():
    ex = T.s4_exit_compare(n_paths=300, years=5, Ls=(1, 3), models=("gbm",), seed=14)
    rules = ex[ex.rule != "hold"]
    assert len(rules) == 12
    assert (rules.z_diff.abs() < 4).all()


def test_underlying_move_round_trip():
    for L in (2, 3, -2, -3):
        for x in (0.05, 0.10, 0.5):
            for sig, tau in ((0.18, 0.25), (0.40, 1.0)):
                u = T.underlying_move_for_fund_target(x, L, sig, tau, r=0.04)
                back = T.log_growth_continuous(math.log1p(u), L, sig, tau, 0.04, T.COST["spread"], T.default_er(L))
                assert back == pytest.approx(math.log1p(x), abs=1e-12)
    assert T.underlying_move_for_fund_target(0.10, 3, 0.25, 0.25) > 0.10 / 3   # the drag raises the move needed


def test_two_barrier_matches_the_levered_engine_and_limits():
    E = _levered_engine()
    for a, b, nu, s, Tt in ((0.1, 0.1, 0.0004, 0.012, 63), (0.2, 0.1, -0.0002, 0.03, 252), (0.05, 0.15, 0.001, 0.02, 21)):
        mine, ref = T.two_barrier(a, b, nu, s, Tt), E.fp_two_barrier(a, b, nu, s, Tt)
        for k in ("p_up", "p_dn", "p_none", "e_tau"):
            assert mine[k] == pytest.approx(ref[k], rel=1e-10, abs=1e-12)
        assert mine["p_up"] + mine["p_dn"] + mine["p_none"] == pytest.approx(1.0, abs=1e-9)
        inf = T.two_barrier(a, b, nu, s)
        assert mine["p_up"] <= inf["p_up"] + 1e-12
        assert inf["p_up"] == pytest.approx(T.p_up_inf(a, b, nu, s), rel=1e-9)
    assert T.two_barrier(0.1, 0.3, 0.0, 0.02)["p_up"] == pytest.approx(0.3 / 0.4)   # driftless: b / (a + b)
    assert T.two_barrier(0.1, 0.3, 0.0, 0.02)["e_tau"] == pytest.approx(0.1 * 0.3 / 0.02 ** 2)


def test_ou_cycle_time_is_the_sum_of_the_two_passages():
    for a, m, th, sg in ((-0.02, 0.0, 0.05, 0.01), (-0.015, 0.015, 0.05, 0.01), (-0.03, 0.01, 0.1, 0.02)):
        cyc = T.ou_cycle_time(a, m, th, sg)
        assert cyc == pytest.approx(T.ou_passage_time(a, m, th, sg) + T.ou_passage_time(-m, -a, th, sg), rel=1e-8)


def test_ou_exit_properties_and_brownian_limit():
    th, sg = 0.05, 0.01
    assert T.ou_exit(-0.04, -0.04, 0.0, th, sg)["p_hi"] == pytest.approx(0.0, abs=1e-12)
    assert T.ou_exit(0.0, -0.04, 0.0, th, sg)["p_hi"] == pytest.approx(1.0, abs=1e-12)
    assert T.ou_exit(0.0, -0.02, 0.02, th, sg)["p_hi"] == pytest.approx(0.5, abs=1e-9)
    e = T.ou_exit(-0.02, -0.04, 0.0, th, sg)
    assert e["e_tau"] > 0
    assert T.ou_exit(-0.02, -0.04, 0.0, th, sg, mean=0.0)["p_hi"] > 0.5         # the pull toward the mean
    bm = T.ou_exit(-0.01, -0.04, 0.02, 1e-9, sg)                                # theta -> 0: Brownian motion
    assert bm["p_hi"] == pytest.approx(0.03 / 0.06, abs=1e-6)
    assert bm["e_tau"] == pytest.approx(0.03 * 0.03 / sg ** 2, rel=1e-4)


def test_ou_exit_formula_against_a_bridge_corrected_simulation():
    th, sg = 0.05, 0.01
    f = T.ou_exit(-0.02, -0.04, 0.0, th, sg)
    mc = T.ou_mc(-0.02, -0.04, 0.0, th, sg, dt=0.02, n_paths=6000, seed=15)
    assert mc["unresolved"] == 0.0
    assert abs(mc["p_hi_mc"] - f["p_hi"]) < 4 * mc["se_p"]
    assert abs(mc["e_tau_mc"] - f["e_tau"]) < 4 * mc["se_tau"] + 0.02 * f["e_tau"]


def test_bertram_optimum_is_interior():
    o = T.bertram_optimal(0.05, 0.01, 0.001)
    assert 0 < o["m_star"] < 4 * o["stationary_sd"]
    rate = lambda m: (2 * m - 0.001) / T.ou_cycle_time(-m, m, 0.05, 0.01)       # noqa: E731
    assert rate(o["m_star"]) >= max(rate(o["m_star"] * 0.8), rate(o["m_star"] * 1.2))


# ---------------------------------------------------------------------------------------------------------------------
# section 5: timing (no look-ahead) and power
# ---------------------------------------------------------------------------------------------------------------------

def test_timing_weights_use_only_past_closes():
    rng = np.random.default_rng(16)
    R, info = T.simulate_index("garch", rng, 20, 600, burn=50)
    t0 = 400
    for rule in ("sma200", "growth_filter", "voltarget", "half_kelly", "sma200_and_growth"):
        P = np.cumprod(1 + R, axis=1)
        w = T.timing_weights(rule, P, T.ewma_var(R, 0.94, 0.18 ** 2 * DT), 3, info, "garch")
        R2 = R.copy()
        R2[:, t0] = -0.15                                                       # a shock at close t0
        P2 = np.cumprod(1 + R2, axis=1)
        w2 = T.timing_weights(rule, P2, T.ewma_var(R2, 0.94, 0.18 ** 2 * DT), 3, info, "garch")
        assert np.array_equal(w[:, :t0 + 1], w2[:, :t0 + 1]), rule             # weights held over sessions <= t0
        assert w.min() >= 0 and w.max() <= 1


def test_policy_log_returns():
    F = np.array([[0.03, -0.02, 0.01]])
    w = np.array([[1.0, 0.0, 0.5]])
    out = T.policy_log_returns(F, w, 0.0001, 0.0005)
    exp = np.log1p(np.array([0.03, 0.0001, 0.5 * 0.01 + 0.5 * 0.0001])) + np.log1p(-0.0005 * np.array([0, 1, 0.5]))
    assert np.allclose(out, exp, atol=1e-15)


def test_years_needed():
    assert T.years_needed(0.10, 0.02) == pytest.approx(100.0)
    assert T.years_needed(0.20, 0.05, 2.0) == pytest.approx(64.0)
    assert T.years_needed(0.10, 0.0) == math.inf


def test_state_breakeven_identity_and_switching_gain():
    # synthetic two-state trend partition and three-state VIX partition (made-up volatilities, no real data)
    vs = pd.DataFrame({"series": ["X"] * 5,
                       "state": ["above_200d", "below_200d", "vix_low", "vix_mid", "vix_high"],
                       "share_of_days": [0.75, 0.25, 1 / 3, 1 / 3, 1 / 3],
                       "realized_vol": [0.13, 0.28, 0.09, 0.14, 0.26]})
    sb = T.state_breakeven(vs, premiums=(0.05,), r=0.03)
    st = sb[~sb.state.str.startswith("switching_gain")].set_index("state")
    for state, sg in (("above_200d", 0.13), ("below_200d", 0.28)):
        for L in (1, 2, 3):
            m = st.loc[state, f"breakeven_prem_{L}x"]
            assert m == pytest.approx(0.5 * L * sg ** 2 + (T.borrow_units(L) * T.COST["spread"] + T.default_er(L)) / L)
            assert T.growth_rate(L, 0.03 + m, sg, 0.03) == pytest.approx(0.03, abs=1e-14)   # ties cash exactly
    assert st.loc["above_200d", "best_L_prem0.05"] == 3 and st.loc["below_200d", "best_L_prem0.05"] == 1
    gain = sb[(sb.partition == "trend") & sb.state.str.startswith("switching_gain")].iloc[0]
    g = lambda L, s: T.growth_rate(L, 0.08, s, 0.03)                                           # noqa: E731
    exp3 = 0.25 * (g(1, 0.28) - g(3, 0.28))                                  # 3x is already optimal above the average
    assert gain["gain_vs_fixed_3x"] == pytest.approx(exp3, rel=1e-12)
    assert (sb.filter(like="gain_vs_fixed").fillna(0).values >= -1e-15).all()


def test_simulated_models_have_the_stated_mean_and_variance():
    rng = np.random.default_rng(17)
    for model in ("gbm", "ar_neg", "ar_pos", "ou_level", "garch", "merton"):
        R, _ = T.simulate_index(model, rng, 200, 2520, mu=0.08, sigma=0.18)
        n = R.size
        assert abs(R.mean() - 0.08 * DT) < 6 * 0.18 * math.sqrt(DT) / math.sqrt(n) * 3, model   # serial corr: x3
        assert np.log1p(R).var() == pytest.approx(0.18 ** 2 * DT, rel=0.08), model


# ---------------------------------------------------------------------------------------------------------------------
# sections 6-8: reversal arithmetic, closing flows, multiple testing
# ---------------------------------------------------------------------------------------------------------------------

def test_ar1_conditional_sum():
    assert T.ar1_conditional_sum(-0.03, 0.0, 5, 0.0003) == pytest.approx(5 * 0.0003)
    assert T.ar1_conditional_sum(-0.03, -0.1, 1, 0.0) == pytest.approx(0.003)
    assert T.ar1_conditional_sum(-0.03, -0.1, 50, 0.0) == pytest.approx(-0.1 / 1.1 * -0.03, rel=1e-6)


def test_rebalance_flow():
    assert T.rebalance_flow_check(n=500) < 1e-9
    assert T.rebalance_flow(3, 0.01, 1e9) == pytest.approx(6e7)                 # 3x: buys 6% of assets per +1%
    assert T.rebalance_flow(-3, 0.01, 1e9) == pytest.approx(1.2e8)              # inverse 3x: buys 12% per +1%
    assert T.rebalance_flow(-1, -0.01, 1e9) == pytest.approx(-2e7)
    assert T.rebalance_flow(1, 0.05, 1e9) == 0.0


def test_holm_and_bh_known_values_and_agreement_with_the_levered_engine():
    E = _levered_engine()
    p = np.array([0.001, 0.008, 0.012, 0.04, 0.2, 0.03])
    assert np.allclose(T.holm(p), [0.006, 0.04, 0.048, 0.09, 0.2, 0.09])
    assert np.allclose(T.benjamini_hochberg(p), [0.006, 0.024, 0.024, 0.048, 0.2, 0.045])
    rng = np.random.default_rng(18)
    for _ in range(50):
        q = rng.uniform(0, 1, 12) ** 3
        assert np.allclose(T.holm(q), E.holm(q))
        assert np.allclose(T.benjamini_hochberg(q), E.benjamini_hochberg(q))


def test_expected_max_sharpe():
    E = _levered_engine()
    vals = [T.expected_max_sr(0.02, K) for K in (2, 10, 100, 1000)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    for K in (2, 10, 100):
        assert T.expected_max_sr(0.02, K) == pytest.approx(E.expected_max_sr(0.02 ** 2, K), rel=1e-12)
    rng = np.random.default_rng(19)
    mx = rng.standard_normal((20_000, 100)).max(1).mean()
    assert T.expected_max_sr(1.0, 100) == pytest.approx(mx, rel=0.03)


def test_lo_and_newey_west_standard_errors():
    assert T.lo_sharpe_se(0.0, 400) == pytest.approx(0.05)
    assert T.lo_sharpe_se(0.2, 400) == pytest.approx(math.sqrt(1.02 / 400))
    x = np.random.default_rng(20).standard_normal(500)
    assert T.nw_se_mean(x, 0) == pytest.approx(x.std() / math.sqrt(500), rel=1e-12)


def test_staged_entry_formula_and_threshold():
    st = T.staging_check(sigma=0.18, premium=0.05, es=(1.0, 2.0, 3.0), n_ramp=21, n_paths=4000, seed=3)
    n = 21
    for _, row in st.iterrows():
        e, p, s = row.exposure, row.premium, row.sigma
        mean_x = e * (n + 1) / (2 * n)                        # average of e j / n, j = 1..n
        mean_x2 = e * e * (n + 1) * (2 * n + 1) / (6 * n * n)  # average of (e j / n)^2
        assert row.ramp_formula_daily == pytest.approx(p * mean_x - 0.5 * s * s * mean_x2, rel=1e-12)
        assert row.ramp_exact == pytest.approx(row.ramp_formula_daily, abs=2e-4)
        assert row.immediate_exact == pytest.approx(e * p - 0.5 * e * e * s * s, abs=2e-4)
        assert abs(row.ramp_mc - row.ramp_exact) < 4 * row.ramp_se
        # the ramp grows faster only above 1.5 x the cost-free Kelly exposure p / sigma^2
        assert np.sign(row.ramp_minus_immediate_exact) == np.sign(e - 1.5 * p / s ** 2)
    assert st.threshold_exposure.iloc[0] == pytest.approx(1.5 * 0.05 / 0.18 ** 2)


def test_literature_power_arithmetic():
    lp = T.literature_power().set_index("effect")
    h = lp.loc["volatility scaling, US equities (Harvey et al. 2018)"]
    assert h.annual_effect == pytest.approx(0.64e-4 * 252)
    assert h.n_for_t2 == pytest.approx(91 * (2 / 3.05) ** 2)
    assert h.t_DEV == pytest.approx(3.05 * math.sqrt(33 / 91))
    tom = lp.loc["turn of the month at 1x, full size"]
    assert tom.per_episode_sharpe == pytest.approx(0.006 / (0.1808 / math.sqrt(252) * 2))
    assert tom.n_for_t2 == pytest.approx((2 / tom.per_episode_sharpe) ** 2)
    fomc = lp.loc["pre-FOMC drift at 1x, as published (1994-2011)"]
    assert fomc.per_episode_sharpe == pytest.approx(1.14 / math.sqrt(8))
    ep = lp[lp.unit == "episodes"]
    assert np.allclose(ep.min_detectable_per_episode_sharpe, 2 / np.sqrt(ep.n_episodes))
    cc = lp.loc["pre-FOMC drift at 1x, close-to-close as published (1994-2011)"]
    assert cc.per_episode_sharpe == pytest.approx(0.84 / math.sqrt(8))
    reb = lp.loc["month-end rebalancing pressure at 1x, full size (half of month-ends assumed to qualify)"]
    assert reb.per_episode_sharpe == pytest.approx(0.0017 / (0.1808 / math.sqrt(252)))
    assert reb["t_DEV (1986-2018)"] == pytest.approx(reb.per_episode_sharpe * math.sqrt(198))


def _two_state_vs(sig_hi=0.12, sig_lo=0.30):
    return pd.DataFrame({"series": ["X", "X"], "state": ["above_200d", "below_200d"], "share_of_days": [0.75, 0.25],
                         "n_days": [189, 63], "realized_vol": [sig_hi, sig_lo]})


def test_registered_rule_power_two_state_formula():
    vs = _two_state_vs()
    rp = T.registered_rule_power(vs, prem=0.05, maps={"m": {"above_200d": 2.0, "below_200d": 1.0}}, fixed=(1.0,),
                                 r=0.03)
    row = rp[(rp.rule == "m") & (rp.benchmark == "fixed 1")].iloc[0]

    def g(e, s):
        return 0.03 + e * 0.05 - 0.5 * e * e * s * s - T.cheapest_mix(e)["cost"]

    ex = 0.75 * (g(2.0, 0.12) - g(1.0, 0.12))          # the 'below' state holds exposure 1 in both
    assert row.excess == pytest.approx(ex)
    assert row.te == pytest.approx(math.sqrt(0.75 * 0.12 ** 2))
    assert row.years_t2 == pytest.approx((2 * row.te / ex) ** 2)
    assert row.t_DEV == pytest.approx(ex * math.sqrt(1.0) / row.te)      # 252 days of data = 1 year
    avg = rp[(rp.rule == "m") & (rp.benchmark == "time-average exposure")].iloc[0]
    assert avg.vs_fixed_exposure == pytest.approx(0.75 * 2 + 0.25 * 1)
    k = rp[(rp.rule == "kelly") & (rp.benchmark == "above_200d")].iloc[0]
    assert k.kelly_exposure == pytest.approx((0.05 - T.COST["spread"]) / 0.12 ** 2)
    assert k.premium_se_in_state == pytest.approx(0.12 / math.sqrt(189 / 252))
    assert T.state_growth(0.0, 0.05, 0.3, r=0.03) == pytest.approx(0.03)


def test_rule_power_mc_matches_formula():
    vs = _two_state_vs()
    T.REGISTERED_MAPS.setdefault("trend 2 above / 1 below", {"above_200d": 2.0, "below_200d": 1.0})
    m = T.rule_power_mc(vs, "X", "trend 2 above / 1 below", 2.0, n_days=400_000, seed=11)
    assert abs(m["te_mc"] / m["te_formula"] - 1) < 0.03
    assert abs(m["excess_mc"] - m["excess_formula"]) < 4 * m["se_excess_mc"] + 0.003


def test_noninferiority_power_controls_alpha_and_matches_simulation():
    o = T.noninferiority_power(excess=0.02, te=0.12, years=36.0, margin=0.02, alpha=0.05)
    se = 0.12 / 6.0
    assert o["se"] == pytest.approx(se)
    assert o["pass_if_estimate_above"] == pytest.approx(stats.norm.ppf(0.95) * se - 0.02)
    assert o["p_pass_if_true_minus_margin"] == pytest.approx(0.05, abs=1e-12)     # the error the test controls
    assert o["p_pass_if_true_minus_margin"] < o["p_pass_if_true_zero"] < o["p_pass_if_assumed_excess_true"]
    rng = np.random.default_rng(5)
    est = 0.02 + se * rng.standard_normal(200_000)                                 # estimates when the excess is true
    sim = float(np.mean(est - stats.norm.ppf(0.95) * se > -0.02))
    assert abs(sim - o["p_pass_if_assumed_excess_true"]) < 4 * math.sqrt(0.25 / 200_000)
    big = T.noninferiority_power(excess=0.0, te=0.12, years=1e6, margin=0.01)
    assert big["p_pass_if_true_zero"] > 0.999                                      # any true excess > -margin passes


def test_registration_numbers_formulas(tmp_path):
    vd = pd.DataFrame({"period": ["DEV 1986-2018"] * 6,
                       "series": ["^GSPC", "^DJI", "^RUT", "^NDX", "^SOX", "AI names median (3)"],
                       "n_days": [252 * 33, 252 * 27, 252 * 31, 252 * 33, 252 * 25, np.nan],
                       "realized_vol": [0.18, 0.17, 0.20, 0.26, 0.38, 0.48]})
    vd.to_csv(tmp_path / "theory_letf_s2_dev_vol_by_decade.csv", index=False)
    pd.DataFrame({"group": ["ai_all_with_2013_data"], "basket_vol": [0.18]}).to_csv(
        tmp_path / "theory_letf_s3_dev_corr_groups.csv", index=False)
    rp = T.registered_rule_power(_two_state_vs(), prem=0.05, maps={"m": {"above_200d": 2.0, "below_200d": 1.0}},
                                 fixed=(1.0,), r=0.03)
    ni, reg = T.registration_numbers(rp, out=str(tmp_path), prem=0.05, margins=(0.02,))
    assert len(ni) == 2 and set(ni.window) == {"DEV", "DEV+HOLDOUT"}
    row = ni[ni.window == "DEV+HOLDOUT"].iloc[0]
    assert row.years == pytest.approx(1.0 + 7.9)
    assert row.se == pytest.approx(row.te / math.sqrt(8.9))
    k = reg["shrunk_kelly"]["^GSPC"]
    t = 0.05 * math.sqrt(33) / 0.18
    assert k["c_star"] == pytest.approx(t * t / (1 + t * t))
    assert k["kelly"] == pytest.approx((0.05 - T.COST["spread"]) / 0.18 ** 2)
    assert k["shrunk_exposure"] == pytest.approx(k["c_star"] * k["kelly"])
    b = reg["two_x_single_stock_breakeven_mu"]["median AI stock (DEV)"]
    assert b["mu_needed"] == pytest.approx(0.128 + 1.5 * 0.48 ** 2)
    # at that drift a 2x fund with carry C grows exactly as the stock: 2 mu - C - 2 sigma^2 = mu - sigma^2 / 2
    mu, s = b["mu_needed"], 0.48
    assert 2 * mu - 0.128 - 2 * s * s == pytest.approx(mu - 0.5 * s * s)
    tom = reg["turn_of_month_clean_t"]["turn of the month at 1x, full size"]
    assert tom["t"] == pytest.approx(tom["per_episode_sharpe"] * math.sqrt(251))
    v1 = reg["calendar_rule_vs_1x_before_costs"]["published size"]
    sd = 0.18 / math.sqrt(252)
    assert v1["turn_of_month_sharpe_per_window"] == pytest.approx((0.006 - 4 * T.MKT["r"] / 252) / (2 * sd))
    assert v1["month_end_sharpe"] == pytest.approx((0.0017 - 0.05 / 252) / sd)
    assert v1["turn_of_month_sharpe_per_window"] < tom["per_episode_sharpe"]       # financing lowers it


def test_exposure_turnover_counts():
    states = np.array([0, 0, 1, 2, 2, 1, 0, 0])                # 8 sessions; changes at 2, 3, 5, 6
    o = T.exposure_turnover(states, {0: 3.0, 1: 2.0, 2: 1.0}, days_per_year=8)
    assert o["state_changes_per_year"] == pytest.approx(4.0)
    assert o["exposure_changes_per_year"] == pytest.approx(4.0)
    assert o["abs_exposure_change_per_year"] == pytest.approx(4.0)       # four unit steps
    assert o["mean_spell_sessions"] == pytest.approx(8 / 5)
    o2 = T.exposure_turnover(states, {0: 2.0, 1: 2.0, 2: 1.0}, days_per_year=8)
    assert o2["state_changes_per_year"] == pytest.approx(4.0)
    assert o2["exposure_changes_per_year"] == pytest.approx(2.0)          # only entering and leaving state 2
    assert o2["abs_exposure_change_per_year"] == pytest.approx(2.0)
    # a unit change of exposure in a 1x + 3x mix moves half the capital: w3 = (e - 1) / 2
    for e in (1.5, 2.0, 2.5):
        m = T.cheapest_mix(e)
        assert (m["lo"], m["hi"]) == (1, 3) and m["w_hi"] == pytest.approx((e - 1) / 2)
    assert T.cheapest_mix(2.5)["w_hi"] - T.cheapest_mix(1.5)["w_hi"] == pytest.approx(0.5)


def test_calendar_net_arithmetic_by_hand():
    rows = T.calendar_net_arithmetic(sigma=0.18, decay_keep=0.42, costs=(("c", 0.0005, 0.0010),), r=0.03, prem=0.05)
    r = next(x for x in rows if x["size"] == "published size" and "-> 3" in x["rule"])
    assert r["gain_raw"] == pytest.approx(2 * 0.006)                            # McConnell-Xu's raw window return
    assert r["financing"] == pytest.approx(2 * 4 * 0.03 / 252)                  # the added exposure earns R - rf
    assert r["gain"] == pytest.approx(2 * 0.006 - 2 * 4 * 0.03 / 252)
    assert r["drag"] == pytest.approx(4 * 0.18 ** 2 * 4 / 252)                 # (9 - 1)/2 sigma^2 over 4 sessions
    assert r["fund_cost"] == pytest.approx((0.019 - 0.0009) * 4 / 252)
    assert r["switching"] == pytest.approx(2 * 1.0 * 0.0015)                    # in and out, moving all the capital
    assert r["net_per_year"] == pytest.approx(12 * (r["gain"] - r["drag"] - r["fund_cost"] - r["switching"]))
    q = next(x for x in rows if x["size"] == "42% of size" and x["rule"].startswith("month-end"))
    assert q["gain_raw"] == pytest.approx(0.0017 * 0.42) and q["switching"] == pytest.approx(0.001)
    assert q["premium_forgone"] == pytest.approx(0.05 / 252)                    # T-bills give up the normal premium
    assert q["net_per_year"] == pytest.approx(6 * (0.0017 * 0.42 - 0.05 / 252 - 0.001))


def test_calendar_gain_against_fund_simulation():
    """The turn-of-month gain over the 1x fund, simulated from the fund identity with a RAW daily index return of
    0.15% in the window: the mean log gain of exposure e over exposure 1 per 4-session window matches
    gain - drag - fund_cost of calendar_net_arithmetic (no switching), and so includes the T-bill financing."""
    rng = np.random.default_rng(424299)
    n, r, sig = 400_000, 0.03, 0.18
    sd = sig / math.sqrt(252)
    m = math.log1p(0.0015) - sd * sd / 2                         # E[R] = 0.15% a day (raw, as published)
    R = np.expm1(m + sd * rng.standard_normal((n, 4)))
    rf = r / 252
    F1 = rf + (R - rf) - 0.0009 / 252
    F3 = rf + 3 * (R - rf) - 0.019 / 252
    rows = T.calendar_net_arithmetic(sigma=sig, costs=(("none", 0.0, 0.0),), r=r, prem=0.05)
    for e, Fe in ((2.0, 0.5 * F1 + 0.5 * F3), (3.0, F3)):
        d = (np.log1p(Fe) - np.log1p(F1)).sum(axis=1)
        row = next(x for x in rows if x["size"] == "published size" and f"-> {e:g}" in x["rule"])
        pred = row["gain"] - row["drag"] - row["fund_cost"]
        se = d.std(ddof=1) / math.sqrt(n)
        assert abs(d.mean() - pred) < 4 * se + 1e-4                 # higher-order daily terms are below 1e-4
        assert abs(d.mean() - (pred + row["financing"])) > 8 * se    # the first version (no financing) is rejected


def test_halving_probability_conventions():
    """(3.5) at a fraction c of the COST-FREE Kelly exposure equals the direct first-passage formula
    0.5^(2 nu / (L sigma)^2) with the cost-free drift; the section 3.5 table of the verification (S&P 500 DEV
    volatility, 5% premium) follows from the drift of (2.1) under each cost convention."""
    sig, p, r = 0.1807820049, 0.05, 0.03

    def p_half(nu, vol):
        return 1.0 if nu <= 0 else 0.5 ** (2 * nu / vol ** 2)

    k0 = p / sig ** 2                                                    # cost-free Kelly
    for L in (0.5, 1.0, 2.0):
        c = L / k0
        nu = T.growth_rate(L, r + p, sig, r, spread=0.0, er=0.0) - r
        assert p_half(nu, L * sig) == pytest.approx(0.5 ** (2 / c - 1), rel=1e-12)
    two = {"none": T.growth_rate(2, r + p, sig, r, spread=0.0, er=0.0) - r,
           "spread": T.growth_rate(2, r + p, sig, r, er=0.0) - r,
           "spread+er": T.growth_rate(2, r + p, sig, r) - r,
           "nominal": T.growth_rate(2, r + p, sig, r)}
    got = {k: p_half(v, 2 * sig) for k, v in two.items()}
    assert got["none"] == pytest.approx(0.6926, abs=1e-4)
    assert got["spread"] == pytest.approx(0.7303, abs=1e-4)
    assert got["spread+er"] == pytest.approx(0.8035, abs=1e-4)
    assert got["nominal"] == pytest.approx(0.5845, abs=1e-4)
    three = {"none": T.growth_rate(3, r + p, sig, r, spread=0.0, er=0.0) - r,
             "spread+er": T.growth_rate(3, r + p, sig, r) - r,
             "nominal": T.growth_rate(3, r + p, sig, r)}
    assert p_half(three["none"], 3 * sig) == pytest.approx(0.9863, abs=1e-4)
    assert three["spread+er"] < 0 and p_half(three["spread+er"], 3 * sig) == 1.0
    assert p_half(three["nominal"], 3 * sig) == pytest.approx(0.9365, abs=1e-4)
    # the first version's 0.77: c taken against the spread-adjusted Kelly but used in the cost-free formula
    ks = T.kelly_leverage(r + p, sig, r, T.COST["spread"])
    mixed = 0.5 ** (2 / (2 / ks) - 1)
    assert mixed == pytest.approx(0.7701, abs=1e-4)
    assert all(abs(mixed - v) > 0.03 for v in got.values())             # it matches none of the conventions


def test_wald_session_loss_3x_at_25pct():
    """Section 4.1's per-session figure: a 3x fund at 25% volatility (mu 8%, r 3%, cost model) loses about 0.048% a
    session, -12.0% a year by (2.1) and about -12.1% at the exact daily growth (not -12.6%)."""
    g = T.growth_rate(3, 0.08, 0.25, 0.03)
    gd = T.discrete_growth(3, 0.08, 0.25, 0.03)
    assert g == pytest.approx(-0.12025, abs=1e-5)
    assert gd / 252 == pytest.approx(-0.00048, abs=0.00001)
    assert -0.1215 < gd < -0.1200
