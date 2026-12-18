"""LIVE_LETF 19.1 T2-T4: the production touch, stop and fill rules against closed forms, the Cox-Miller two-barrier
series and an exact quadrature on a grid of the fund's log level. Synthetic GBM only."""
import math

import numpy as np
import pytest

import fy_model as M
import fy_model_helpers as HP
import theory_letf as TL

N_BIG = 200_000


def _z(p_mc, p_th, n=N_BIG):
    se = math.sqrt(max(p_th * (1 - p_th), 1e-12) / n)
    return (p_mc - p_th) / se


@pytest.mark.parametrize("sigma,tp,H", [(0.012, 0.05, 5), (0.02, 0.10, 10), (0.015, 0.20, 30)])
def test_t2_one_barrier_comparator(sigma, tp, H):
    """GBM, L = 1, c = rf = 0, phi_g = 0, kappa = 1, take-profit only: P(max >= b) closed form."""
    P = HP.comparator_paths(sigma, 0.0, 0.0, N_BIG, seed=101 + H)
    o = M.exit_outcomes(M.FundPaths(P, 1, 0.0, 0.0), tp, None, [H], 0.0)[H]
    p_mc = float(np.mean(o["cat"] == 0))
    p_th = HP.one_barrier_p(math.log1p(tp), -0.5 * sigma ** 2, sigma, H)
    assert abs(_z(p_mc, p_th)) <= 4, (p_mc, p_th)
    assert not np.any(o["gap"])                                   # no gap at phi_g = 0
    assert np.all(o["R"][o["cat"] == 0] == pytest.approx(tp))   # filled at the limit, no costs


def test_t2_one_barrier_model_engine_gaussian_pool():
    """The model engine with constant variance, a moment-matched Gaussian pool (phi_g = 0) and kappa = 1."""
    sigma, tp, H = 0.015, 0.10, 10
    pool = HP.gaussian_pool(200_000, 0.0, seed=5)
    um = HP.flat_umodel(pool)
    d = np.full(31, 1 / 360)
    P = M.simulate_model(um, sigma ** 2, sigma ** 2, "am", float("nan"), False, float("nan"), d, np.zeros(31, bool),
                         0.0, N_BIG, np.random.default_rng(7))
    o = M.exit_outcomes(M.FundPaths(P, 1, 0.0, 0.0), tp, None, [H], 0.0)[H]
    p_mc = float(np.mean(o["cat"] == 0))
    p_th = HP.one_barrier_p(math.log1p(tp), -0.5 * sigma ** 2, sigma, H)
    assert abs(_z(p_mc, p_th)) <= 4, (p_mc, p_th)


@pytest.mark.parametrize("a,b,nu,s,H", [(0.05, 0.04, 0.0, 0.015, 5), (0.04, 0.06, 0.002, 0.02, 5),
                                         (0.05, 0.05, -0.001, 0.02, 4)])
def test_t3_two_barriers_substeps(a, b, nu, s, H):
    """Test switch: the stop monitored by the bridge minimum in 78 sub-steps per session (fy_model's bridge
    probabilities on every step) against theory_letf.two_barrier (Cox-Miller; continuous paths, so no overnight
    gap here: gaps are covered by T4's quadrature)."""
    mc = HP.two_barrier_mc(a, b, nu, s, H, N_BIG, seed=31, substeps=78)
    th = TL.two_barrier(a, b, nu, s, T=float(H))
    for k in ("p_up", "p_dn"):
        assert abs(_z(mc[k], th[k])) <= 4, (k, mc[k], th[k])


@pytest.mark.parametrize("L", [2, 3, -2, -3])
def test_t4_production_rules_vs_quadrature(L):
    """Comparator GBM with gap share 0.25, carry and costs, take-profit 10% (gap fill and bridge touch), close stop
    15% (the stop wins a same-session tie): MC at N = 200,000 against the exact quadrature at H = 5 and 30."""
    sigma, phi, rf, c, d = 0.012, 0.25, 0.04, 0.014 if L > 0 else 0.016, 1 / 360
    tp, stop = 0.10, 0.15
    P = HP.comparator_paths(sigma, phi, rf, N_BIG, seed=900 + L, d=d)
    oc = M.exit_outcomes(M.FundPaths(P, L, c, rf), tp, stop, [5, 30], 10.0)
    for H in (5, 30):
        q = HP.quad_comparator(L, c, rf, d, sigma, phi, tp, stop, H)
        o = oc[H]
        mc = {"p_tp": np.mean(o["cat"] == 0), "p_stop": np.mean(o["cat"] == 1), "p_time": np.mean(o["cat"] == 2),
              "p_tp_gap": np.mean(o["gap"])}
        for k, v in mc.items():
            assert abs(_z(v, q.p[k])) <= 4, (L, H, k, v, q.p[k])
        se = float(np.std(o["R"])) / math.sqrt(N_BIG)
        assert abs(float(np.mean(o["R"])) - q.e_ret) <= 4 * se + 1e-4, (L, H, np.mean(o["R"]), q.e_ret)
        for qq in M.QS:
            x_mc = float(np.quantile(o["R"], qq))
            x_q = q.quantile(qq)
            f = max(q.density(x_q), 1e-6)
            tol = 4 * math.sqrt(qq * (1 - qq) / N_BIG) / f + 1e-3
            assert abs(x_mc - x_q) <= tol, (L, H, qq, x_mc, x_q, tol)
