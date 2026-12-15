"""Tests for research.single.levmath. Run as a plain script:

    /home/user/.venv-edge/bin/python -I <this file>

Each test is a function test_*; the runner times each, prints PASS/FAIL with the key numbers, and exits 1 on
any failure. Monte Carlo checks use fixed seeds and tolerances of a few standard errors. The public repo
(/home/user/fear-signal) is imported read-only (no bytecode written) for cross-checks against its engines.
"""
from __future__ import annotations

import math
import os
import sys
import time
import traceback
import types
import warnings

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REPO = CODE
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
from scipy.special import ndtr  # noqa: E402

from research.single import levmath as lm  # noqa: E402

REPORT: dict = {}


def load_repo_edge(name: str):
    """Import research/edge/<name>.py of the public repo read-only, under a private package name (the
    scratchpad's 'research' package would shadow the repo's namespace package); no bytecode is written."""
    import importlib
    sys.dont_write_bytecode = True
    pkg = "_fs_edge_ro"
    if pkg not in sys.modules:
        m = types.ModuleType(pkg)
        m.__path__ = [os.path.join(REPO, "research", "edge")]
        sys.modules[pkg] = m
    return importlib.import_module(f"{pkg}.{name}")


def gbm_bars(n, H, sigma_ann, mu_ann=0.0, seed=0, days=252.0):
    """B1-style bars: lognormal closes (E[S_t/S_t-1] = exp(mu/days)), open = previous close, Brownian-bridge
    high and low. Independent of research.single.paths."""
    rng = np.random.default_rng(seed)
    s = sigma_ann / math.sqrt(days)
    x = rng.normal(mu_ann / days - 0.5 * s * s, s, size=(n, H))
    lp = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    o = np.exp(lp[:, :-1])
    c = np.exp(lp[:, 1:])
    e1, e2 = rng.standard_exponential((n, H)), rng.standard_exponential((n, H))
    h = o * np.exp(0.5 * (x + np.sqrt(x * x + 2 * s * s * e1)))
    lo = o * np.exp(0.5 * (x - np.sqrt(x * x + 2 * s * s * e2)))
    return {"open": o, "high": h, "low": lo, "close": c, "s0": 1.0}


# ------------------------------------------------------------------------------------------- section 1-2

def test_nav_recursion_vs_decomposition_identity():
    rng = np.random.default_rng(11)
    r = np.clip(rng.standard_t(3.5, size=(200, 400)) * 0.035, -0.30, 0.30)
    yf = np.where(np.arange(400) % 5 == 0, 3 / 365, 1 / 365)            # calendar accrual (Mondays 3 days)
    worst = 0.0
    for L in (2.0, -2.0, 3.0, -1.0, 0.5, 1.5, 1.0):
        for basis in ("log", "simple"):
            for kw in ({}, {"year_frac": yf}):
                nav = lm.letf_nav(r, L, 0.0215, 0.043, **kw)
                assert np.all(nav > 0)
                d = lm.log_nav_decomposition(r, L, 0.0215, 0.043, basis=basis, **kw)
                parts = d["power"] + d["drag2"] + d["drag3"] + d["rest"] + d["carry"]
                err = float(np.max(np.abs(np.log(nav[:, -1]) - parts)))
                worst = max(worst, err)
                assert err < 1e-10, (L, basis, err)
                dc = lm.log_nav_decomposition(r, L, 0.0215, 0.043, basis=basis, cumulative=True, **kw)
                pc = dc["power"] + dc["drag2"] + dc["drag3"] + dc["rest"] + dc["carry"]
                assert np.max(np.abs(np.log(nav) - pc)) < 1e-10
                # the remainder is fourth order: |rest| <= C sum q^4
                q = np.log1p(r) if basis == "log" else r
                assert np.all(np.abs(d["rest"]) <= 50 * max(abs(L), 1) ** 4 * np.sum(q ** 4, axis=1) + 1e-15)
    # the recursion itself against a plain loop
    L, c, rc = -2.0, 0.03, 0.04
    ref = np.ones(200)
    out = np.empty((200, 400))
    for t in range(400):
        ref = ref * (1 + L * r[:, t] + (1 - L) * rc / 252 - c / 252)
        out[:, t] = ref
    assert np.max(np.abs(out / lm.letf_nav(r, L, c, rc) - 1)) < 1e-12
    # power-claim form: N_T = (S_T/S_0)^L exp(-L(L-1)/2 RV) exp(drag3 + rest + carry)
    d = lm.log_nav_decomposition(r, 2.0, 0.01, 0.04)
    ST = np.prod(1 + r, axis=1)
    lhs = lm.letf_nav(r, 2.0, 0.01, 0.04)[:, -1]
    rhs = ST ** 2 * np.exp(-d["realized_var"]) * np.exp(d["drag3"] + d["rest"] + d["carry"])
    assert np.max(np.abs(lhs / rhs - 1)) < 1e-10
    # a wiped-out fund stays at zero
    rr = np.array([0.1, -0.6, 0.2])
    assert lm.letf_nav(rr, 2.0, 0.0)[-1] == 0.0
    REPORT["identity_max_abs_err"] = worst
    return f"max |ln N_T - sum of parts| = {worst:.2e}"


def test_continuous_limit():
    rng = np.random.default_rng(5)
    T, sig, mu, L, c, rc = 0.25, 0.9, 0.2, 2.0, 0.015, 0.04
    errs = []
    for sub in (1, 4, 16):
        steps = int(63 * sub)
        dt = T / steps
        x = rng.normal((mu - 0.5 * sig * sig) * dt, sig * math.sqrt(dt), size=(4000, steps))
        r = np.expm1(x)
        lnN = np.log(lm.letf_nav(r, L, c, rc, year_frac=np.full(steps, dt))[:, -1])
        cont = lm.log_nav_continuous(x.sum(1), (x * x).sum(1), L, c, rc, T)
        errs.append(float(np.mean(np.abs(lnN - cont))))
    # the gap is the third- and higher-order terms: shrinks like 1/sqrt(steps) per path
    assert errs[0] < 0.01 and errs[2] < errs[1] < errs[0], errs
    assert errs[0] / errs[2] > 2.5, errs
    REPORT["continuous_limit_mean_abs_gap"] = errs
    return f"mean |ln N_T - continuous formula| at 1/4/16 steps a session: {errs[0]:.2e} {errs[1]:.2e} {errs[2]:.2e}"


def test_drag_table():
    tab = lm.drag_table()
    assert len(tab) == 2 * 5 * 5
    for row in tab.itertuples():
        assert abs(row.drag_log - (-0.5 * row.L * (row.L - 1) * row.sigma ** 2 * row.sessions / 252)) < 1e-15
        assert abs(row.drag_log_exact / row.drag_log - 1) < 0.05, row
    # exact expected drag against Monte Carlo of daily lognormal sessions (zero drift)
    rng = np.random.default_rng(3)
    for L, sg in ((2.0, 1.2), (-2.0, 1.2), (-2.0, 0.6)):
        s = sg / math.sqrt(252)
        x = rng.normal(-0.5 * s * s, s, size=(400000, 5))
        with np.errstate(invalid="ignore", divide="ignore"):
            dd = np.sum(np.log1p(L * np.expm1(x)) - L * x, axis=1)
        dd = dd[np.isfinite(dd)]                                  # wipe-outs (prob ~1e-8 a session) excluded
        ed, _ = lm.expected_daily_drag(L, sg)
        se = dd.std() / math.sqrt(len(dd))
        assert abs(dd.mean() - 5 * ed) < 4 * se, (L, sg, dd.mean(), 5 * ed, se)
    REPORT["drag_table"] = tab
    t21 = tab[tab.sessions == 21].set_index(["L", "sigma"])["drag_pct"]
    return "21-session drag (flat stock): " + ", ".join(f"L{L:+.0f} s{sg:.1f}: {v:+.1%}" for (L, sg), v in t21.items())


# ------------------------------------------------------------------------------------------- section 3

def test_gbm_closed_forms_vs_mc():
    mu, sig, H, rc = 0.30, 0.90, 21, 0.04
    out = []
    for L, c in ((1.0, 0.0), (2.0, 0.015), (-2.0, 0.03)):
        # (a) discrete daily reset: exact mean and per-session log moments
        rng = np.random.default_rng(int(10 + L * 3))
        s = sig / math.sqrt(252)
        x = rng.normal(mu / 252 - 0.5 * s * s, s, size=(400000, H))
        N = lm.letf_nav(np.expm1(x), L, c, rc)[:, -1]
        ds = lm.daily_reset_stats(mu, sig, H, L, c, rc)
        R = N - 1
        se = R.std() / math.sqrt(len(R))
        assert abs(R.mean() - ds["mean"]) < 4 * se, (L, R.mean(), ds["mean"], se)
        lg = np.log(N)
        assert abs(lg.mean() - ds["e_log"]) < 4 * lg.std() / math.sqrt(len(lg)), (L, lg.mean(), ds["e_log"])
        # (b) continuous-time closed forms against near-continuous rebalancing (25 resets a session)
        sub = 25
        n = 100000
        lnN = np.zeros(n)
        lnS = np.zeros(n)
        ss = sig / math.sqrt(252 * sub)
        for _ in range(H):
            xx = rng.normal(mu / (252 * sub) - 0.5 * ss * ss, ss, size=(n, sub))
            g = 1 + L * np.expm1(xx) + ((1 - L) * rc - c) / (252 * sub)
            lnN += np.log(g).sum(1)
            lnS += xx.sum(1)
        cf = lm.gbm_return_stats(mu, sig, H / 252, L, c, rc)
        Rc = np.expm1(lnN)
        se_m = Rc.std() / math.sqrt(n)
        assert abs(Rc.mean() - cf["mean"]) < 4 * se_m + 2e-4, (L, Rc.mean(), cf["mean"])
        assert abs(lnN.mean() - cf["e_log"]) < 4 * lnN.std() / math.sqrt(n) + 2e-4
        assert abs(lnN.std() / cf["sd_log"] - 1) < 0.01
        pl = float(np.mean(Rc < 0))
        assert abs(pl - cf["p_loss"]) < 4 * math.sqrt(pl * (1 - pl) / n) + 1e-3, (L, pl, cf["p_loss"])
        for q in (0.05, 0.5, 0.95):
            z = float(np.quantile(lnN, q))
            ref = math.log1p(cf[f"q{int(round(q * 100)):02d}"])
            se_q = math.sqrt(q * (1 - q) / n) * cf["sd_log"] / (math.exp(-0.5 * (lm.ndtri(q) ** 2)) / math.sqrt(2 * math.pi))
            assert abs(z - ref) < 4 * se_q + 2e-3, (L, q, z, ref, se_q)
        out.append(f"L{L:+.0f}: mean {Rc.mean():+.4f} vs {cf['mean']:+.4f}, median {np.median(Rc):+.4f} vs "
                   f"{cf['median']:+.4f}, P(loss) {pl:.4f} vs {cf['p_loss']:.4f}")
    REPORT["gbm_vs_mc"] = out
    return "; ".join(out)


def test_growth_optimal_leverage():
    mu, sig, r = 0.30, 0.60, 0.04
    Ls = lm.growth_optimal_leverage(mu, sig, r)
    assert abs(Ls - (mu - r) / sig ** 2) < 1e-12
    eps = 1e-6
    assert abs(lm.growth_rate(Ls + eps, mu, sig, r) - lm.growth_rate(Ls - eps, mu, sig, r)) < 1e-10
    # spreads shift the optimum by s / sigma^2; inverse side when the drift is below cash
    assert abs(lm.growth_optimal_leverage(mu, sig, r, spread_long=0.02) - (mu - r - 0.02) / sig ** 2) < 1e-12
    assert abs(lm.growth_optimal_leverage(-0.3, sig, r, spread_short=0.03) - (-0.3 - r + 0.03) / sig ** 2) < 1e-12
    # Monte Carlo with common random numbers: daily-reset funds over 2 years on a grid of L
    rng = np.random.default_rng(7)
    n, H = 60000, 504
    s = sig / math.sqrt(252)
    grid = np.linspace(0.2, 1.4, 13)
    acc = np.zeros((len(grid), n))
    for blk in range(0, H, 63):
        x = rng.normal(mu / 252 - 0.5 * s * s, s, size=(n, 63))
        rr = np.expm1(x)
        for i, L in enumerate(grid):
            acc[i] += np.log(1 + L * rr + (1 - L) * r / 252).sum(1)
    g = acc.mean(1) / 2.0
    coef = np.polyfit(grid, g, 2)
    L_mc = -coef[1] / (2 * coef[0])
    # s.e. of the argmax from the s.e. of the slope term (noise in mean sum x)
    se_L = (sig * math.sqrt(2.0) / math.sqrt(n)) / (sig ** 2 * 2.0)
    assert abs(L_mc - Ls) < 4 * se_L + 0.01, (L_mc, Ls, se_L)
    # estimation error, position held T without rebalancing: exact lognormal quadrature argmax vs the rule
    zz, ww = np.polynomial.hermite_e.hermegauss(161)
    ww = ww / ww.sum()

    def f_exact(m_, sg_, sm_, T_):
        NT = np.exp((m_ - 0.5 * sg_ * sg_) * T_ + math.sqrt(sg_ * sg_ * T_ + sm_ * sm_ * T_ * T_) * zz)
        return __import__("scipy").optimize.minimize_scalar(lambda f: -np.sum(ww * np.log1p(f * (NT - 1))),
                                                            bounds=(0, 0.999), method="bounded",
                                                            options={"xatol": 1e-10}).x
    rows = []
    for m_, sg_, sm_, T_ in ((0.5, 0.8, 1.5, 0.25), (0.5, 0.8, 1.5, 21 / 252), (0.3, 0.6, 1.0, 21 / 252),
                             (0.3, 0.6, 1.0, 5 / 252), (0.5, 0.8, 0.0, 0.25)):
        fe_ = f_exact(m_, sg_, sm_, T_)
        ff_ = lm.growth_optimal_exposure(m_, sg_, sm_, T_)
        naive = m_ / (sg_ * sg_ + sm_ * sm_ * T_)
        assert abs(ff_ / fe_ - 1) < 0.03, (m_, sg_, sm_, T_, ff_, fe_)
        if sm_ > 0:
            assert abs(ff_ - fe_) < abs(naive - fe_), (ff_, naive, fe_)          # the convexity term matters
        rows.append((m_, sg_, sm_, round(T_, 4), round(fe_, 4), round(ff_, 4), round(naive, 4)))
    m, s_m, T = 0.5, 1.5, 0.25
    f_formula = lm.growth_optimal_exposure(m, 0.8, s_m, T)
    f_formula0 = lm.growth_optimal_exposure(m, 0.8, 0.0, T)
    assert abs(f_formula0 - m / 0.64) < 1e-12
    assert abs(f_formula - lm.growth_optimal_exposure_h(m * T + 0.5 * s_m ** 2 * T * T, 0.64 * T, s_m * T)) < 1e-12
    fe, fe0 = f_exact(m, 0.8, s_m, T), f_exact(m, 0.8, 0.0, T)
    assert abs((fe / fe0) / (f_formula / f_formula0) - 1) < 0.03, (fe / fe0, f_formula / f_formula0)
    # Monte Carlo of the same bet with drift draws
    mus = rng.normal(m, s_m, 400000)
    NT = np.exp((mus - 0.32) * T + 0.8 * math.sqrt(T) * rng.standard_normal(400000))
    kr = lm.kelly(NT - 1, f_max=3.0)
    assert abs(kr.f_star - fe) < 4 * kr.f_star_se + 0.01, (kr.f_star, fe, kr.f_star_se)
    REPORT["growth_opt"] = dict(L_star=Ls, L_mc=L_mc, f_formula=f_formula, f_exact=fe, f_mc=kr.f_star,
                                f_formula_no_err=f_formula0, f_exact_no_err=fe0,
                                table_m_sig_sm_T_exact_rule_naive=rows)
    return (f"L* {Ls:.3f} vs MC {L_mc:.3f}; with drift s.e. {s_m} over T={T}: formula {f_formula:.3f}, exact "
            f"{fe:.3f}, MC {kr.f_star:.3f} (no error: {f_formula0:.3f} / {fe0:.3f}); rule within 3% of exact in "
            f"{len(rows)} cases")


# ------------------------------------------------------------------------------------------- section 4

def _mc_double_barrier(a, b, nu, s, T, dt, n, seed, stop_every=None):
    """Brownian-bridge corrected Monte Carlo of the first exit from (-b, a); the lower barrier is monitored
    continuously, or only at multiples of stop_every steps (discrete closes) when given."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    idx = np.arange(n)
    out = np.full(n, 2, np.int8)
    tau = np.full(n, np.inf)
    steps = int(round(T / dt)) if np.isfinite(T) else 10 ** 9
    sd = s * math.sqrt(dt)
    k = 0
    while k < steps and idx.size:
        x1 = x + nu * dt + sd * rng.standard_normal(idx.size)
        pu = np.where(x1 >= a, 1.0, np.exp(-2 * np.maximum(a - x, 0) * np.maximum(a - x1, 0) / (sd * sd)))
        if stop_every is None:
            pd_ = np.where(x1 <= -b, 1.0, np.exp(-2 * np.maximum(x + b, 0) * np.maximum(x1 + b, 0) / (sd * sd)))
        else:
            pd_ = np.zeros(idx.size)
        u1, u2 = rng.random(idx.size), rng.random(idx.size)
        up = u1 < pu
        dn = u2 < pd_
        both = up & dn
        if both.any():
            pick = rng.random(both.sum()) < pu[both] / (pu[both] + pd_[both])
            up[both] = pick
            dn[both] = ~pick
        if stop_every is not None and (k + 1) % stop_every == 0:
            dn = ~up & (x1 <= -b)
        out[idx[up]] = 0
        out[idx[dn]] = 1
        tau[idx[up | dn]] = (k + 0.5) * dt
        keep = ~(up | dn)
        idx, x = idx[keep], x1[keep]
        k += 1
    return out, tau


def test_barrier_closed_form_vs_mc():
    rows = []
    # infinite horizon: P(up first) and E[exit time]
    for a, b, nu, s in ((math.log(1.2), -math.log(0.85), 0.3 - 0.405, 0.9), (0.25, 0.25, 0.8, 0.5),
                        (0.1, 0.3, -0.5, 0.6)):
        out, tau = _mc_double_barrier(a, b, nu, s, np.inf, 1 / 5040, 200000, 1)
        p_mc = float(np.mean(out == 0))
        p_cf = lm.p_up_first(a, b, nu, s)
        se = math.sqrt(p_mc * (1 - p_mc) / len(out))
        assert abs(p_mc - p_cf) < 4 * se + 1e-3, (a, b, nu, s, p_mc, p_cf)
        et = lm.exit_time_mean(a, b, nu, s)
        assert abs(tau.mean() / et - 1) < 0.02, (tau.mean(), et)
        rows.append(f"P_up {p_mc:.4f} vs {p_cf:.4f}, E[tau] {tau.mean():.4f} vs {et:.4f}")
    # finite horizon (21 sessions): image and eigenfunction series agree, and match Monte Carlo
    a, b, nu, s, T = math.log(1.2), -math.log(0.85), 0.0 - 0.5 * 0.81, 0.9, 21 / 252
    pi, pe = lm.p_exit_by(a, b, nu, s, T, method="images"), lm.p_exit_by(a, b, nu, s, T, method="eigen")
    assert max(abs(pi[0] - pe[0]), abs(pi[1] - pe[1])) < 1e-11, (pi, pe)
    for T_ in (1 / 252, 5 / 252, 63 / 252, 2.0):
        pi_, pe_ = lm.p_exit_by(a, b, nu, s, T_, method="images"), lm.p_exit_by(a, b, nu, s, T_, method="eigen")
        assert max(abs(pi_[0] - pe_[0]), abs(pi_[1] - pe_[1])) < 1e-9, (T_, pi_, pe_)
    out, _ = _mc_double_barrier(a, b, nu, s, T, 1 / 5040, 200000, 2)
    pu_mc, pd_mc = float(np.mean(out == 0)), float(np.mean(out == 1))
    se = math.sqrt(0.25 / len(out))
    assert abs(pu_mc - pi[0]) < 4 * se and abs(pd_mc - pi[1]) < 4 * se, (pu_mc, pd_mc, pi)
    rows.append(f"21 sessions: P_up {pu_mc:.4f} vs {pi[0]:.4f}, P_dn {pd_mc:.4f} vs {pi[1]:.4f}")
    # stop on daily closes: BGK-shifted closed form vs Monte Carlo (continuous target, discrete stop)
    out, _ = _mc_double_barrier(a, b, nu, s, T, 1 / (252 * 40), 200000, 3, stop_every=40)
    pu_mc, pd_mc = float(np.mean(out == 0)), float(np.mean(out == 1))
    bg = lm.barrier_probs_gbm(0.0, 0.9, 21, 0.20, -0.15)
    assert abs(pu_mc - bg["p_target"]) < 0.006 and abs(pd_mc - bg["p_stop"]) < 0.006, (pu_mc, pd_mc, bg)
    rows.append(f"daily-close stop: P_target {pu_mc:.4f} vs BGK {bg['p_target']:.4f}, P_stop {pd_mc:.4f} vs "
                f"{bg['p_stop']:.4f}")
    REPORT["barrier"] = rows
    return "; ".join(rows)


def test_exit_rule_mechanics():
    # hand-made bars (s0 = 100): target +20% (120), stop -15% (85)
    def run(o, h, l, c, veh, tg=0.20, sp=-0.15):
        p = {"open": np.array([o], float), "high": np.array([h], float), "low": np.array([l], float),
             "close": np.array([c], float), "s0": 100.0}
        st, res = lm.exit_stats(p, veh, tg, sp, return_result=True)
        return int(res.exit_type[0]), int(res.exit_day[0]), float(res.ret[0])
    def same(got, want):
        return got[:2] == want[:2] and abs(got[2] - want[2]) < 1e-12
    stock = lm.StockVehicle()
    assert same(run([101, 125], [105, 130], [99, 124], [102, 128], stock), (0, 2, 0.25))      # gap above: open fill
    assert same(run([101, 110], [105, 121], [99, 108], [102, 115], stock), (0, 2, 0.20))      # touch: limit fill
    t, d, rr = run([101, 90], [105, 92], [99, 70], [102, 75], stock)                          # close stop, gap through
    assert (t, d) == (1, 2) and abs(rr + 0.25) < 1e-12
    assert same(run([101, 100], [105, 122], [99, 70], [102, 80], stock), (0, 2, 0.20))        # target before stop
    t, d, rr = run([101, 100], [105, 101], [99, 90], [102, 86], stock)                        # 86 > 85: time exit
    assert (t, d) == (2, 2) and abs(rr + 0.14) < 1e-12
    # inverse fund: its high is at the underlying's LOW; target +40% = underlying -20% from the reset
    inv = lm.FundVehicle(L=-2.0)
    t, d, rr = run([99], [101], [80], [95], inv, 0.40, -0.50)
    assert (t, d) == (0, 1) and abs(rr - 0.40) < 1e-12
    t, d, rr = run([75], [80], [74], [78], inv, 0.40, -0.50)                                  # gap down: open fill
    assert (t, d) == (0, 1) and abs(rr - 0.50) < 1e-12
    # fund target mapped to the underlying through the NAV path
    nav_prev, s_prev = 1.13, 104.0
    lvl = lm.letf_underlying_level(nav_prev, s_prev, 1.40, 2.0)
    assert abs(lm.letf_intraday(nav_prev, s_prev, lvl, 2.0) - 1.40) < 1e-12
    # a zero-cost 1x fund is the stock, path by path
    p = gbm_bars(20000, 30, 0.9, 0.1, seed=4)
    a = lm.exit_stats(p, lm.StockVehicle(), 0.2, -0.15, return_result=True)[1]
    b = lm.exit_stats(p, lm.FundVehicle(L=1.0), 0.2, -0.15, return_result=True)[1]
    assert np.array_equal(a.exit_type, b.exit_type) and np.allclose(a.ret, b.ret, atol=1e-12)
    # costs: entry at the ask, exits at the bid except at the limit
    st = lm.exit_stats(p, lm.StockVehicle(cost_in=0.002, cost_out=0.002), 0.2, -0.15)
    assert st["e_ret"] < lm.exit_stats(p, lm.StockVehicle(), 0.2, -0.15)["e_ret"]
    return "gap fills, limit fills, close stops with gap-through, inverse-fund lows, NAV mapping: ok"


def test_exit_engine_vs_repo_b1():
    pb1 = load_repo_edge("pb1")
    H, n = 30, 50000
    res = pb1.simulate(np.array([0.9 / math.sqrt(252)]), np.array([0.10 / 252]), np.array([H]),
                       np.random.default_rng(20261214), n, keep_path=H)
    pth = res["path"]
    p = {"open": pth["open"], "high": pth["high"], "low": np.minimum(pth["open"], pth["close"]),
         "close": pth["close"], "s0": 1.0}
    st, mine = lm.exit_stats(p, lm.StockVehicle(), 0.20, -0.15, return_result=True)
    same = float(np.mean(mine.exit_type == res["etype"]))
    assert same == 1.0, same
    assert np.array_equal(mine.exit_day, res["eday"])
    assert np.max(np.abs(mine.ret - res["ret"])) < 1e-12
    return f"identical exit types, days and returns to the repo's B1 engine on {n} paths ({st['p_target']:.4f} target)"


def test_exit_odds_vs_closed_form():
    p = gbm_bars(200000, 21, 0.9, 0.0, seed=8)
    rows = []
    for name, veh, tg, sp, L, c, rc in (("stock", lm.StockVehicle(), 0.20, -0.15, 1.0, 0.0, 0.0),
                                        ("2x", lm.FundVehicle(L=2.0, annual_cost=0.015, cash_rate=0.04), 0.40, -0.50,
                                         2.0, 0.015, 0.04),
                                        ("2x fixed", lm.FundVehicle(L=2.0, annual_cost=0.015, cash_rate=0.04), 0.20,
                                         -0.15, 2.0, 0.015, 0.04),
                                        ("-2x", lm.FundVehicle(L=-2.0, annual_cost=0.03, cash_rate=0.04), 0.40, -0.50,
                                         -2.0, 0.03, 0.04)):
        st = lm.exit_stats(p, veh, tg, sp)
        cf = lm.barrier_probs_gbm(0.0, 0.9, 21, tg, sp, L=L, annual_cost=c, cash_rate=rc)
        tol = 0.008 if L == 1 else 0.02
        assert abs(st["p_target"] - cf["p_target"]) < tol and abs(st["p_stop"] - cf["p_stop"]) < tol, (name, st, cf)
        rows.append(f"{name}: target {st['p_target']:.3f} vs {cf['p_target']:.3f}, stop {st['p_stop']:.3f} vs "
                    f"{cf['p_stop']:.3f}")
    REPORT["exit_vs_cf"] = rows
    return "; ".join(rows)


def test_compare_exits_table():
    p = gbm_bars(100000, 21, 0.9, 0.0, seed=9)
    veh = {"stock": lm.StockVehicle(), "2x": lm.FundVehicle(L=2.0, annual_cost=0.015, cash_rate=0.04),
           "-2x": lm.FundVehicle(L=-2.0, annual_cost=0.03, cash_rate=0.04)}
    tab = lm.compare_exits(p, veh)
    assert set(tab["rule"]) == {"fixed", "scaled"} and len(tab) == 6
    for r_ in tab.itertuples():
        assert abs(r_.p_target + r_.p_stop + r_.p_time - 1) < 1e-12
        assert 1 <= r_.e_days <= 21
    # the stopped 2x fund has a fatter left tail than the stock under the same fixed rule
    q = tab.set_index(["vehicle", "rule"])
    assert q.loc[("2x", "fixed"), "e_days"] < q.loc[("stock", "fixed"), "e_days"]
    REPORT["compare_exits"] = tab
    return "compare_exits: 3 vehicles x 2 rules"


# ------------------------------------------------------------------------------------------- section 5

def test_black_scholes_parity_greeks_iv():
    rng = np.random.default_rng(1)
    n = 4000
    S = rng.uniform(50, 150, n)
    K = S * np.exp(rng.uniform(-1.2, 1.2, n))
    T = np.exp(rng.uniform(np.log(1 / 365), np.log(2.0), n))
    r = rng.uniform(0, 0.06, n)
    q = rng.uniform(0, 0.03, n)
    sig = np.exp(rng.uniform(np.log(0.05), np.log(3.0), n))
    C = lm.bs_price(S, K, T, r, q, sig, "call")
    P = lm.bs_price(S, K, T, r, q, sig, "put")
    par = C - P - (S * np.exp(-q * T) - K * np.exp(-r * T))
    assert np.max(np.abs(par) / S) < 1e-12, np.max(np.abs(par) / S)
    # greeks vs Richardson-extrapolated central differences, steps scaled to each option's sd of log price
    hs = 2e-3 * sig * np.sqrt(T)

    def rich(fn, h):
        d1, d2 = fn(h), fn(2 * h)
        return (4 * d1 - d2) / 3
    gerr = {}
    for kind in ("call", "put"):
        g = lm.bs_greeks(S, K, T, r, q, sig, kind)
        px = lambda **kw: lm.bs_price(kw.get("S", S), K, kw.get("T", T), kw.get("r", r), q, kw.get("sig", sig), kind)
        p0 = px()
        fd = {
            "delta": rich(lambda h: (px(S=S * (1 + h)) - px(S=S * (1 - h))) / (2 * S * h), hs),
            "gamma": rich(lambda h: (px(S=S * (1 + h)) - 2 * p0 + px(S=S * (1 - h))) / (S * h) ** 2, 4 * hs),
            "vega": rich(lambda h: (px(sig=sig + h) - px(sig=sig - h)) / (2 * h), 1e-3 * sig),
            "theta": rich(lambda h: -(px(T=T + h) - px(T=T - h)) / (2 * h), 1e-3 * T),
            "rho": rich(lambda h: (px(r=r + h) - px(r=r - h)) / (2 * h), 1e-4),
        }
        # errors in price units per unit relative move of each input (delta x S, gamma x S^2, vega x sigma, ...)
        scale = {"delta": S, "gamma": S * S, "vega": sig, "theta": T, "rho": np.full(n, 0.01)}
        for k_ in fd:
            e = float(np.max(np.abs(g[k_] - fd[k_]) * scale[k_] / S))
            gerr[k_] = max(gerr.get(k_, 0.0), e)
    assert max(gerr.values()) < 1e-6, gerr
    # implied vol round trip (calls and puts, deep ITM/OTM), where the price is informative
    worst = 0.0
    for kind, price in (("call", C), ("put", P)):
        iv = lm.implied_vol(price, S, K, T, r, q, kind)
        vega = lm.bs_greeks(S, K, T, r, q, sig, kind)["vega"]
        ok = vega > 1e-6 * S
        err = np.abs(iv - sig)[ok]
        worst = max(worst, float(err.max()))
        assert err.max() < 1e-8, (kind, err.max())
        assert np.all(np.isfinite(iv[ok]))
    # out-of-bounds prices
    assert math.isnan(lm.implied_vol(0.5 * max(100 - 90, 0), 100, 90, 0.5, 0, 0, "call"))   # below intrinsic
    assert math.isnan(lm.implied_vol(101.0, 100, 90, 0.5, 0, 0, "call"))                    # above S
    assert lm.implied_vol(10.0, 100, 90, 0.5, 0, 0, "call") == 0.0                           # at intrinsic
    REPORT["iv_roundtrip_max_err"] = worst
    REPORT["greeks_max_scaled_err"] = gerr
    return (f"parity < 1e-12 S, greeks vs finite differences (max scaled error {max(gerr.values()):.1e}), IV round "
            f"trip max error {worst:.1e} on {2 * n} quotes")


def _true_svi():
    return lm.SVI(a=0.02, b=0.25, rho=-0.45, m=0.05, sig=0.18, T=0.25)


def test_svi_fit_and_risk_neutral_density():
    sv = _true_svi()
    k = np.linspace(-0.9, 0.7, 41)
    fit, info = lm.fit_svi(k, sv.w(k), T=sv.T)
    assert info["rmse_w"] < 1e-7, info
    assert np.max(np.abs(fit.w(np.linspace(-1.2, 1.0, 201)) - sv.w(np.linspace(-1.2, 1.0, 201)))) < 1e-5
    assert info["butterfly_ok"] and info["lee_ok"]
    F = 100.0
    a = lm.rnd_svi(sv, F)
    b = lm.rnd_from_smile(F, sv.T, sv.iv)
    assert abs(a.mass - 1) < 1e-4 and abs(a.mean / F - 1) < 1e-4, (a.mass, a.mean)
    assert abs(b.mass - 1) < 1e-3 and abs(b.mean / F - 1) < 1e-3, (b.mass, b.mean, b.flags)
    assert not a.flags and not b.flags, (a.flags, b.flags)
    # the two densities agree
    pdf_b_on_a = np.interp(a.K, b.K, b.pdf)
    inner = (a.K > b.K[5]) & (a.K < b.K[-5])
    rel = np.max(np.abs(pdf_b_on_a - a.pdf)[inner]) / a.pdf.max()
    assert rel < 2e-3, rel
    # the density reprices the smile's calls; the digital from the smile matches the density
    for Kx in (70.0, 90.0, 100.0, 110.0, 130.0):
        c_den = a.expect(lambda s_: np.maximum(s_ - Kx, 0.0))
        c_bs = float(lm.black_undiscounted(F, Kx, sv.iv(math.log(Kx / F)) * math.sqrt(sv.T), True))
        assert abs(c_den - c_bs) < 2e-3 * F * 0.01 + 1e-3, (Kx, c_den, c_bs)
        assert abs(float(lm.q_prob_above(F, Kx, sv.T, sv.iv)) - float(a.prob_above(Kx))) < 2e-3
    # an arbitrageable smile is flagged
    bad = lm.SVI(a=-0.05, b=1.6, rho=-0.98, m=0.0, sig=0.02, T=0.25)
    assert not bad.checks()["butterfly_ok"]
    rb = lm.rnd_from_smile(F, bad.T, lambda kk: np.sqrt(np.maximum(bad.w(kk), 1e-6) / bad.T))
    assert rb.flags, "bad smile not flagged"
    REPORT["svi"] = dict(rmse=info["rmse_w"], bl_vs_analytic=rel, bad_flags=rb.flags)
    return f"SVI fit rmse {info['rmse_w']:.1e}; BL vs closed-form density max rel diff {rel:.1e}; bad smile flags {rb.flags}"


def test_q_first_passage_local_vol():
    # flat smile: local vol is constant, so the touch probability is the Black-Scholes reflection formula
    sig, T_sess = 0.8, 21
    flat = lm.SVI(a=sig * sig * T_sess / 252, b=0.0, rho=0.0, m=0.0, sig=0.1, T=T_sess / 252)
    q = lm.simulate_q_lv(100.0, flat, T_sess, 100000, substeps=8, seed=3)
    hit = np.mean(q["high"].max(axis=1) >= 120.0)
    ref = lm.q_touch_gbm(100.0, 120.0, T_sess / 252, 0.0, 0.0, sig)
    se = math.sqrt(ref * (1 - ref) / 100000)
    assert abs(hit - ref) < 4 * se + 0.002, (hit, ref)
    # skewed smile: the local-vol paths reprice the expiry's calls and puts and keep the forward
    sv = lm.SVI(a=0.02, b=0.25, rho=-0.45, m=0.05, sig=0.18, T=21 / 252)
    q = lm.simulate_q_lv(100.0, sv, 21, 200000, substeps=10, seed=4)
    ST = q["close"][:, -1]
    assert abs(ST.mean() / 100 - 1) < 3 * ST.std() / math.sqrt(len(ST)) / 100 + 1e-4
    errs = []
    for Kx in (80.0, 90.0, 100.0, 110.0, 125.0):
        pay = np.maximum(ST - Kx, 0) if Kx >= 100 else np.maximum(Kx - ST, 0)
        bs = float(lm.black_undiscounted(100.0, Kx, sv.iv(math.log(Kx / 100.0)) * math.sqrt(sv.T), Kx >= 100))
        se = pay.std() / math.sqrt(len(pay))
        errs.append((Kx, pay.mean(), bs))
        assert abs(pay.mean() - bs) < 4 * se + 0.004 * max(bs, 0.5), (Kx, pay.mean(), bs, se)
    # Q exit odds of the traded rule from the same paths, vs the smile's 2 x digital approximation
    st = lm.exit_stats(q, lm.StockVehicle(), 0.20, -0.15)
    p2d = lm.q_touch_2digital(100.0, 120.0, sv.T, sv.iv)
    REPORT["q_lv"] = dict(flat_touch=(float(hit), ref), skew_repricing=errs, q_exit=st, two_digital_up=p2d)
    return (f"flat smile touch {hit:.4f} vs {ref:.4f}; skewed smile reprices 5 strikes; Q odds target "
            f"{st['p_target']:.3f} stop {st['p_stop']:.3f} (2x digital touch {p2d:.3f})")


def test_positions_level2():
    L2 = lm.check_level2
    assert L2([lm.Leg("stock", 100), lm.Leg("call", -1, strike=110, expiry=21, iv=0.8)]) == []
    assert L2([lm.Leg("cash", 9000), lm.Leg("put", -1, strike=90, expiry=21, iv=0.8)]) == []
    assert L2([lm.Leg("call", 2, strike=110, expiry=21, iv=0.8)]) == []
    assert L2([lm.Leg("stock", -100)])                                       # short stock
    assert L2([lm.Leg("call", -1, strike=110, expiry=21, iv=0.8)])           # naked call
    assert L2([lm.Leg("put", -1, strike=90, expiry=21, iv=0.8)])             # put without cash
    assert L2([lm.Leg("call", 1, strike=100, expiry=21, iv=0.8), lm.Leg("stock", 100),
               lm.Leg("call", -1, strike=110, expiry=21, iv=0.8)])           # call spread
    try:
        lm.position_values([lm.Leg("stock", -10)], 100.0, np.ones((2, 3)) * 100)
        raise AssertionError("short stock accepted")
    except ValueError:
        pass
    p = gbm_bars(50000, 21, 0.9, 0.1, seed=12)
    S0 = 100.0
    close = p["close"] * S0
    ST = close[:, -1]
    # covered call held to expiry (no rates): capital = net debit 100 S0 - premium, value = 100 min(S_T, K)
    legs = [lm.Leg("stock", 100), lm.Leg("call", -1, strike=110.0, expiry=21, iv=0.8)]
    V, cap = lm.position_values(legs, S0, close)
    prem = float(lm.bs_price(S0, 110.0, 21 / 252, 0, 0, 0.8, "call"))
    assert abs(cap - (100 * S0 - 100 * prem)) < 1e-9
    assert np.allclose(V[:, -1], 100 * np.minimum(ST, 110.0), atol=1e-8)
    assert np.allclose(V[:, 0], cap)
    # cash-secured put: value = 100 K + premium - 100 max(K - S_T, 0) (assignment: shares at K)
    legs = [lm.Leg("cash", 9000.0), lm.Leg("put", -1, strike=90.0, expiry=21, iv=0.8)]
    V, cap = lm.position_values(legs, S0, close)
    pp = float(lm.bs_price(S0, 90.0, 21 / 252, 0, 0, 0.8, "put"))
    assert abs(cap - 9000.0) < 1e-9
    assert np.allclose(V[:, -1], 9000 + 100 * pp - 100 * np.maximum(90.0 - ST, 0), atol=1e-8)
    # long call: settles at intrinsic; 2x fund leg equals the NAV recursion
    V, cap = lm.position_values([lm.Leg("call", 1, strike=105.0, expiry=21, iv=0.8)], S0, close)
    assert np.allclose(V[:, -1], 100 * np.maximum(ST - 105.0, 0), atol=1e-8)
    V, cap = lm.position_values([lm.Leg("fund", 50, price=20.0, L=2.0, annual_cost=0.015, cash_rate=0.04)], S0, close)
    nav = lm.letf_from_closes(close, 2.0, 0.015, 0.04, s0=S0)
    assert np.allclose(V[:, 1:], 1000 * nav)
    st = lm.position_stats(V, cap)
    assert 0 <= st["mdd_median"] <= st["mdd_q95"] <= 1
    # max drawdown of a known series
    assert abs(lm.max_drawdown(np.array([[100, 120, 90, 130, 65]]))[0] - 0.5) < 1e-12
    REPORT["position_example"] = st
    return f"level-2 checks; covered call, CSP, long call and fund payoffs exact; 2x fund MDD median {st['mdd_median']:.3f}"


# ------------------------------------------------------------------------------------------- section 6

def _normal_kelly_exact(m, s, f_hi=2.0):
    """argmax_f E[ln(1 + f R)], R ~ N(m, s^2), by quadrature over the region 1 + f R > 0 (the excluded normal
    mass is below 1e-6 for f <= f_hi here and does not move the argmax)."""
    from scipy import integrate, optimize

    def g(f):
        z0 = (-1.0 / f - m) / s if f > 0 else -40.0
        lo = max(z0 + 1e-12, -40.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return integrate.quad(lambda z: math.log1p(f * (m + s * z)) * math.exp(-0.5 * z * z)
                                  / math.sqrt(2 * math.pi), lo, 40.0, limit=400, epsabs=1e-15, epsrel=1e-12)[0]
    return optimize.minimize_scalar(lambda f: -g(f), bounds=(1e-6, f_hi), method="bounded",
                                    options={"xatol": 1e-10}).x


def test_kelly_vs_gaussian():
    m, s = 0.01, 0.10
    n = 2_000_000
    u = (np.arange(n) + 0.5) / n
    R = m + s * lm.ndtri(u)                          # deterministic normal sample (quantile grid)
    kr = lm.kelly(R, f_max=5.0)
    exact = _normal_kelly_exact(m, s)
    assert abs(kr.f_star - exact) < 2e-3, (kr.f_star, exact)
    assert abs(kr.f_gauss - m / s ** 2) < 1e-6 and abs(exact / (m / s ** 2) - 1) < 0.03, (exact, m / s ** 2)
    # parameter uncertainty: draws of the mean add v_m to the variance
    v_m = 0.005
    Rd = lm.uncertainty_draws(R[::50], v_m, 400, seed=2)
    kd = lm.kelly(Rd, f_max=5.0)
    assert abs(kd.v_m / v_m - 1) < 0.2 and abs(kd.f_gauss / (m / (s * s + v_m)) - 1) < 0.15, (kd.v_m, kd.f_gauss)
    exact_u = _normal_kelly_exact(m, math.sqrt(s * s + v_m))
    assert abs(kd.f_star - exact_u) < 4 * kd.f_star_se + 0.02, (kd.f_star, exact_u, kd.f_star_se)
    assert kd.f_draws is not None and kd.f_draws.std() > 0
    # random sample: growth and its s.e.; fractional Kelly and caps
    rng = np.random.default_rng(4)
    Rr = rng.normal(m, s, 200000)
    k1 = lm.kelly(Rr, f_max=5.0)
    assert abs(k1.f_star - exact) < 4 * k1.f_star_se, (k1.f_star, exact, k1.f_star_se)
    lw = np.log1p(k1.f_star * Rr)
    assert abs(k1.growth_se - lw.std() / math.sqrt(len(Rr))) < 1e-12
    kh = lm.kelly(Rr, f_max=5.0, fraction=0.5)
    assert abs(kh.f - 0.5 * k1.f_star) < 1e-12 and kh.growth < k1.growth_star
    kc = lm.kelly(Rr, f_max=1.0, name_cap=0.25)
    assert kc.f == 0.25 and kc.binding == "name_cap"
    opt = np.where(rng.random(100000) < 0.3, rng.exponential(3.0, 100000), -1.0)      # option-like, -100% often
    ko = lm.kelly(opt, premium=True, premium_cap=0.05)
    assert ko.f <= 0.05 and ko.f_star < 1.0
    kn = lm.kelly(rng.normal(-0.01, 0.1, 10000))
    assert kn.f == 0.0 and kn.binding == "no_edge"
    # agrees with the repo's Kelly (research/edge/qmodel.kelly_fraction, golden section on [0, 1])
    qm = load_repo_edge("qmodel")
    Rs = rng.normal(0.004, 0.08, 50000)
    f_repo = qm.kelly_fraction(Rs, None, 0.0, 1.0)
    f_mine = lm.kelly(Rs).f_star
    assert abs(f_repo - f_mine) < 1e-6, (f_repo, f_mine)
    REPORT["kelly"] = dict(f_star=kr.f_star, exact=exact, gauss=m / s ** 2, f_unc=kd.f_star, gauss_unc=kd.f_gauss,
                           exact_unc=exact_u, repo=f_repo, mine=f_mine)
    return (f"f* {kr.f_star:.4f} vs exact {exact:.4f} vs m/s^2 {m / s ** 2:.4f}; with v_m: {kd.f_star:.3f} vs exact "
            f"{exact_u:.3f} vs m/(s2+v_m) {m / (s * s + v_m):.3f}; repo Kelly {f_repo:.5f} = {f_mine:.5f}")


def test_implied_cost_regression():
    rng = np.random.default_rng(21)
    n = 5000
    r = rng.standard_t(4, n) * 0.04 / math.sqrt(2)
    out = []
    for L, cost in ((2.0, 0.025), (-2.0, 0.045)):
        nav_ret = lm.letf_gross(r, L, cost, 0.04) - 1
        # market price = NAV x (1 + premium), premium AR(1) noise; the fund's close is stale 15% of the move
        prem = np.zeros(n)
        for t in range(1, n):
            prem[t] = 0.5 * prem[t - 1] + rng.normal(0, 0.002)
        stale = np.r_[0.0, nav_ret[:-1]]
        mkt = (1 + 0.85 * nav_ret + 0.15 * stale) * (1 + prem) / (1 + np.r_[0.0, prem[:-1]]) - 1
        fit = lm.implied_cost(mkt, r, cash_rate=0.04, lags=1)
        assert abs(fit.L_eff - L) < 4 * fit.L_eff_se + 0.01, (L, fit.L_eff, fit.L_eff_se)
        assert abs(fit.coef["lag1"] - 0.15 * L) < 4 * fit.se["lag1"], fit.coef
        assert abs(fit.annual_cost - cost) < 4 * fit.annual_cost_se, (cost, fit.annual_cost, fit.annual_cost_se)
        fx = lm.implied_cost(nav_ret, r, cash_rate=0.04, fix_L=L)                          # NAV returns, slope known
        assert abs(fx.annual_cost - cost) < 1e-6, fx.annual_cost
        out.append(f"L{L:+.0f}: L_eff {fit.L_eff:.3f}+-{fit.L_eff_se:.3f}, cost {fit.annual_cost:.4f}+-"
                   f"{fit.annual_cost_se:.4f} (true {cost})")
    REPORT["implied_cost"] = out
    return "; ".join(out)


# ------------------------------------------------------------------------------------------- runner

def main() -> int:
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    fails = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            msg = fn()
            status = "PASS"
        except AssertionError as e:
            status, msg = "FAIL", f"assertion: {e!r}"
            fails += 1
        except Exception as e:  # noqa: BLE001
            status, msg = "ERROR", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            fails += 1
        print(f"{status} {name} ({time.time() - t0:.1f}s): {msg}", flush=True)
    print(f"\n{len(tests) - fails}/{len(tests)} passed in {time.time() - t_all:.1f}s")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
