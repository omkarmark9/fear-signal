"""theory_checks.py (legacy, option-free): closed forms, the daily-bar fill model, and small fixed-seed Monte Carlo
versions of the checks (Wald, two barriers with the BGK correction, the martingale check of the fill model).
Synthetic data only."""
import math
import sys

import numpy as np
import pytest
from scipy.stats import norm

import growth  # noqa: F401  (loads the levered engine as fy_levered_engine)
import theory_checks as TC


def test_module_has_no_option_code():
    for name in ("merton_call", "check_q_fair", "run_grid", "gbm_cell_analytic", "strategy_values"):
        assert not hasattr(TC, name), name
    assert "overlay" not in sys.modules


def test_two_barrier_closed_form_limits_and_symmetry():
    a, b, s = 0.10, 0.05, 0.6 / math.sqrt(252)
    assert TC.p_up_closed(a, b, 0.0, s) == pytest.approx(b / (a + b))
    assert TC.p_up_closed(a, b, 1e-9, s) == pytest.approx(b / (a + b), abs=1e-6)        # continuous at nu = 0
    for nu in (-0.004, -0.001, 0.0005, 0.003):
        p = TC.p_up_closed(a, b, nu, s)
        c = 2 * nu / s ** 2
        formula = (1 - math.exp(c * b)) / (math.exp(-c * a) - math.exp(c * b))
        assert p == pytest.approx(formula, rel=1e-12)
        assert p == pytest.approx(1.0 - TC.p_up_closed(b, a, -nu, s), abs=1e-12)        # mirror image
        lev = sys.modules["fy_levered_engine"].fp_two_barrier(a, b, nu, s)["p_up_inf"]
        assert p == pytest.approx(lev, abs=1e-12)
    ps = [TC.p_up_closed(a, b, nu, s) for nu in np.linspace(-0.01, 0.01, 21)]
    assert np.all(np.diff(ps) > 0)
    assert TC.p_up_closed(a, b, 50.0, s) == pytest.approx(1.0) and TC.p_up_closed(a, b, -50.0, s) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        TC.p_up_closed(0.0, b, 0.0, s)


def test_first_passage_cdf_reflection_principle():
    b, s, t = 0.1, 0.6, np.array([0.02, 0.1, 0.5])
    assert np.allclose(TC.fp_cdf(b, 0.0, s, t), 2 * norm.sf(b / (s * np.sqrt(t))))
    assert TC.fp_cdf(b, 0.3, s, np.array([0.0]))[0] == 0.0
    up, dn = TC.fp_cdf(b, 0.3, s, t), TC.fp_cdf(b, -0.3, s, t)
    assert np.all(up > dn) and np.all(np.diff(up) > 0)


def test_daily_bridge_crossing_matches_continuous_first_passage():
    """One session: P(intraday max >= b) from the Brownian bridge on (open, close) equals the first-passage cdf."""
    rng = np.random.default_rng(11)
    n, sig, nu, x = 400_000, 0.6, 0.1, 0.02
    lc = nu * TC.DT + sig * math.sqrt(TC.DT) * rng.standard_normal((n, 1))
    lo = np.zeros((n, 1))
    k, px = TC.gtc_fill(lo, lc, rng.random((n, 1)), sig, x)
    p = float((k > 0).mean())
    exact = float(TC.fp_cdf(math.log1p(x), nu, sig, np.array([TC.DT]))[0])
    assert abs(p - exact) < 4 * math.sqrt(exact * (1 - exact) / n)
    assert np.all(px[k > 0] == pytest.approx(1 + x))                   # no gaps from a flat open: fills at the limit
    lo2 = np.full((3, 1), math.log(1.03))                              # gap open above the limit fills at the open
    k2, px2 = TC.gtc_fill(lo2, lo2, np.ones((3, 1)), sig, x)
    assert np.all(k2 == 1) and np.allclose(px2, 1.03)


def test_gbm_gtc_analytic_identities():
    T = 20 * TC.DT
    an = TC.gbm_gtc_analytic(TC.R, 0.6, 20, 0.10)                     # mu = r
    assert an["an_simple_hold"] == pytest.approx(math.expm1(TC.R * T))
    assert an["an_log_hold"] == pytest.approx((TC.R - 0.18) * T)
    # the daily-bar convention (cash from the close of the fill day) costs at most r x one session x P(fill)
    assert 0 <= math.expm1(TC.R * T) - an["an_simple_gtc"] <= TC.R * TC.DT * an["an_p_fill"] + 1e-12
    an0 = TC.gbm_gtc_analytic(0.15, 0.6, 20, 0.10)
    assert math.isfinite(an0["an_log_gtc"]) and 0 < an0["an_p_fill"] < 1
    assert 0 < an0["an_e_tau_sessions"] < 20
    # Wald for the continuously monitored limit: E[log] = nu E[tau ^ T] + r E[(T - tau)^+] lies between nu T and r T
    nu = 0.15 - 0.18
    assert min(nu, TC.R) * T - 1e-12 <= an0["an_log_gtc"] <= max(nu, TC.R) * T + 1e-12


def test_wald_identity_small_mc():
    w = TC.check_wald(n_paths=40_000, n_days=10, n_sub=5, params=((0.40, 0.6), (0.0, 0.9)), chunk=20_000)
    assert set(w["rule"]) == {"time", "gtc", "stop_close", "gtc+stop_close", "trailing_close"}
    assert (w["z"].abs() < 4).all(), w[["mu", "sigma", "rule", "z"]]
    t = w[w["rule"] == "time"]
    assert np.allclose(t["E_tau_sessions"], 10.0) and np.allclose(t["pred_minus_hold"], 0.0)
    assert (w["E_tau_sessions"] <= 10.0 + 1e-9).all()


def test_two_barrier_daily_monitoring_needs_the_bgk_shift():
    tb = TC.check_two_barrier(n_daily=40_000, n_fine=8_000, steps_fine=32, mus=(0.0,), bands=((0.05, 0.15),))
    r = tb.iloc[0]
    assert abs(r["z_daily_vs_bgk"]) < 4 and abs(r["z_fine_vs_shifted"]) < 4
    assert abs(r["err_daily_vs_closed"]) > 0.03                         # unshifted closed form is off by ~0.05
    assert r["p_closed"] == pytest.approx(TC.p_up_closed(0.05, 0.15, (0.0 - 0.18) / 252, 0.6 / math.sqrt(252)))


def test_martingale_check_of_the_fill_model_small_mc():
    mc = TC.check_martingale(n_paths=60_000, n_days=10, n_sub=5, sigmas=(0.6,), xs=(0.05,), chunk=30_000)
    assert set(mc["strategy"]) == {"hold", "gtc_print", "gtc_limit_daily"}
    fair = mc[mc["strategy"].isin(["hold", "gtc_print"])]
    assert (fair["z"].abs() < 4).all(), fair
    lim = mc[mc["strategy"] == "gtc_limit_daily"].iloc[0]
    # below fair by at most r x one session (the interest from the fill to the close of the fill day)
    assert lim["paired_minus_hold"] <= 4 * lim["se_paired"]
    assert lim["paired_minus_hold"] >= -TC.R * TC.DT - 4 * lim["se_paired"]
