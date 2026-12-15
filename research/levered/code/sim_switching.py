"""Growth-optimal vehicle rule for one stock, its daily-reset +2x and -2x funds and cash, and a Monte Carlo check.

Research only: nothing here places, routes or previews an order, and nothing reads the network.

Run (one process, light CPU; about 2-4 minutes):
    OMP_NUM_THREADS=1 nice -n 19 python -I sim_switching.py OUT_JSON [--paths 4000] [--years 5] [--seed 20261215]
                                                             [--kp 0.122] [--km -0.081]

THEORY (derivation in docs/survey_math.md, section 2)
-----------------------------------------------------
Stock: dS/S = mu dt + sigma dW. Idle cash earns r0 (0 in our backtests: no T-bill series on disk). A daily-reset
fund with leverage L has NAV return  R_F = L r_t - kappa_L dt, where kappa_L is its all-in carry shortfall against
L x the stock's simple return, measured in the same cash frame (cash 0: kappa_L = c_L - (1 - L) r_f, with r_f the
rate the fund finances at and c_L its fees and spreads; DEV medians measured by measure_inputs.py:
kappa_+2 = 12.2%/yr over 40 funds, kappa_-2 = -8.1%/yr over 7 funds). Holding fractions (w_S, w_F, w_I, w_C) of
capital at risk in stock, +2x fund, -2x fund and cash, rebalanced to fixed fractions, gives exposure
e = w_S + 2 w_F - 2 w_I and, by Ito's lemma, the log-growth rate

    G(e) = r0 + e m - e^2 v / 2 - C(e),     m = mu - r0,  v = sigma^2,

where C(e) is the carry of the cheapest mix that delivers e with at most a budget b of capital in the name
(b = 1 for a sleeve; b = 0.25 of the book under the 25% cap, if the cap is read on capital):
    0 <= e <= b      : stock + cash                          C = 0
    b < e <= 2b      : stock + fund (w_S = 2b - e, w_F = e - b) C = (e - b) kappa_+2
    -2b <= e < 0     : -2x fund + cash (w_I = |e|/2)          C = |e| kappa_-2 / 2
Fractional Kelly phi (CRRA risk aversion 1/phi) maximizes e m - e^2 v / (2 phi) - C(e). Its maximizer:
    m <= 0 and m >= -kappa_-2/2 : e* = 0 (cash)
    0 < m <= v b / phi          : e* = phi m / v                    (stock + cash)
    v b/phi < m <= v b/phi + kp : e* = b                            (stock only: the fund's carry is a kink)
    m > v b / phi + kp          : e* = min(phi (m - kp) / v, 2b)     (stock + fund)
    m < -kappa_-2 / 2           : e* = max(phi (m + km/2) / v, -2b) (-2x fund + cash)
(with km < 0 both sides can be local maxima; the code compares them). All-in vehicles (no mixing, b = 1):
    stock beats cash  iff m > v/2;            +2x beats cash  iff m > v + kp/2;
    +2x beats stock   iff m > 3v/2 + kp;      -2x beats cash  iff m < -v - km/2;
    a 50/50 stock/cash mix beats the stock iff m < 3v/4 (Shannon's demon / volatility pumping).
In log-drift terms (gamma = m - v/2): the +2x fund grows at 2 gamma - v - kp (one unit of variance drag), the
-2x fund at -2 gamma - 3 v - km (three units).

WHAT THE MONTE CARLO CHECKS (fat tails, volatility clustering, daily resets, actual compounding)
A. The closed-form thresholds above against the simulated crossing points (common random numbers, root finding).
B. The closed-form optimal exposure against the simulated argmax of growth.
C. Kelly drawdown: P(wealth ever falls to x of its start) = x^(2/phi - 1) (infinite horizon) and the finite-horizon
   reflection-principle formula, against simulated paths.
D. Volatility timing (the central question in the model world): Kelly exposure with forecast variance
   (oracle GARCH, EWMA 0.94, 21-session realized) against constant exposure, buy-and-hold stock and buy-and-hold
   +2x fund, with constant drift and with expected return proportional to variance; weekly rebalancing with a
   no-trade band and trading costs; block-level noise -> minimum detectable effect for the holdout.
E. The long +2x / long -2x pair: 0.5 N+ + 0.5 N- = 1 + 2 (X^2 - RV) - carry (a variance-ratio bet).
F. Wald's identity for exits: E[log N_tau] = g E[tau] (no stop or target changes growth per session held).
G. Estimation error: plug-in Kelly with an unbiased drift estimate of t-stat t earns (t^2 - 1)/t^2 of the maximum
   growth m^2/(2v) (negative for t < 1); the best shrink is t^2/(1 + t^2) and earns that same share. A median-unbiased
   variance forecast with log error s needs a shrink exp(-1.5 s^2) and then earns exp(-s^2) of the maximum.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
from scipy import optimize
from scipy.special import ndtr

D = 252.0
# GJR-GARCH(1,1)-t dynamics: MU's DEV fit (persistence 0.975, the panel median), Student-t nu = 4.5 (panel median)
GJR = {"alpha": 0.0145, "gamma": 0.0487, "beta": 0.9358, "nu": 4.5}
CLIP = 12.0          # standardized shocks clipped at +/-12 sd
R_FLOOR = -0.95      # a stock cannot lose more than 95% in a session in the simulation
G_FLOOR = 1e-4       # a fund session gross below this counts as a wipe-out (gross floored here)


# =====================================================================================================
# Theory
# =====================================================================================================

def frontier_cost(e, kp, km, b=1.0):
    """Annual carry of the cheapest holdings that deliver exposure e (see module docstring)."""
    e = np.asarray(e, float)
    return np.where(e > b, (e - b) * kp, 0.0) + np.where(e < 0, (-e / 2.0) * km, 0.0)


def frontier_weights(e, b=1.0):
    """Holdings (stock, +2x fund, -2x fund, cash) as fractions of capital at risk for exposure e in [-2b, 2b]."""
    e = np.asarray(e, float)
    ws = np.where(e <= 0, 0.0, np.where(e <= b, e, 2.0 * b - e))
    wf = np.where(e > b, e - b, 0.0)
    wi = np.where(e < 0, -e / 2.0, 0.0)
    return ws, wf, wi, 1.0 - ws - wf - wi


def growth2(e, m, v, kp, km, b=1.0, r0=0.0, phi=1.0):
    """Second-order (Ito) growth of exposure e on the cheapest frontier; phi < 1 gives the fractional-Kelly
    objective e m - e^2 v / (2 phi) - C(e) (a certainty-equivalent growth, not the realized growth)."""
    e = np.asarray(e, float)
    return r0 + e * m - 0.5 * e * e * v / phi - frontier_cost(e, kp, km, b)


def optimal_exposure(m, v, kp, km, phi=1.0, b=1.0):
    """Maximizer of e m - e^2 v/(2 phi) - C(e) over [-2b, 2b] (vectorized over m and v)."""
    m = np.asarray(m, float)
    w = np.asarray(v, float) / phi
    m, w = np.broadcast_arrays(m, w)
    cands = [np.zeros_like(m), np.clip(m / w, 0.0, b), np.clip((m - kp) / w, b, 2.0 * b),
             np.clip((m + km / 2.0) / w, -2.0 * b, 0.0)]
    G = np.stack([c * m - 0.5 * c * c * w - frontier_cost(c, kp, km, b) for c in cands])
    return np.choose(np.argmax(G, axis=0), cands)


def thresholds(v, kp, km, phi=1.0, b=1.0):
    """Drift thresholds m (arithmetic, in excess of idle cash) at which the optimal holdings change, and the
    pairwise thresholds of the all-in vehicles; gamma_* = m_* - v/2 are the same in log-drift terms."""
    w = v / phi
    out = {
        "mix: enter stock (e>0)": 0.0,
        "mix: stock reaches budget b": w * b,
        "mix: enter +2x fund": w * b + kp,
        "mix: all +2x fund (e=2b)": 2.0 * w * b + kp,
        "mix: enter -2x fund (below)": -km / 2.0,
        "mix: all -2x fund (e=-2b, below)": -2.0 * w * b - km / 2.0,
    }
    if phi == 1.0 and b == 1.0:
        out.update({
            "all-in: stock beats cash": v / 2.0,
            "all-in: +2x beats cash": v + kp / 2.0,
            "all-in: +2x beats stock": 1.5 * v + kp,
            "all-in: -2x beats cash (below)": -v - km / 2.0,
            "all-in: -2x beats stock (below)": -0.5 * v - km / 3.0,
            "Shannon: 50% stock/cash beats stock (below)": 0.75 * v,
        })
    return {k: float(x) for k, x in out.items()}


def p_hit_reflection(a, s2, b_log, T):
    """P(min_{t<=T} X_t <= -b_log) for X = a t + s W (reflection principle with drift)."""
    s = math.sqrt(s2 * T)
    return float(ndtr((-b_log - a * T) / s) + math.exp(-2.0 * a * b_log / s2) * ndtr((-b_log + a * T) / s))


# =====================================================================================================
# Simulation
# =====================================================================================================

def std_t(rng, nu, size):
    return np.clip(rng.standard_t(nu, size=size) * math.sqrt((nu - 2.0) / nu), -CLIP, CLIP)


def innovations(model, n_paths, n_days, sigma_ann, rng, burn=250, gjr=None):
    """Zero-mean daily return innovations eps [paths, days] and the conditional sd known at the prior close.
    model: 'gauss' (iid normal), 't' (iid standardized t, nu from GJR), 'gjr' (GJR-GARCH(1,1)-t)."""
    p = dict(GJR if gjr is None else gjr)
    s_d = sigma_ann / math.sqrt(D)
    if model == "gauss":
        z = rng.standard_normal((n_paths, n_days))
        return s_d * z, np.full((n_paths, n_days), s_d)
    if model == "t":
        return s_d * std_t(rng, p["nu"], (n_paths, n_days)), np.full((n_paths, n_days), s_d)
    if model != "gjr":
        raise ValueError(model)
    a, g, bt = p["alpha"], p["gamma"], p["beta"]
    omega = s_d * s_d * (1.0 - a - g / 2.0 - bt)
    n = n_days + burn
    z = std_t(rng, p["nu"], (n_paths, n))
    h = np.empty((n_paths, n))
    eps = np.empty((n_paths, n))
    h[:, 0] = s_d * s_d
    eps[:, 0] = s_d * z[:, 0]
    for t in range(1, n):
        ep = eps[:, t - 1]
        h[:, t] = omega + (a + g * (ep < 0)) * ep * ep + bt * h[:, t - 1]
        eps[:, t] = np.sqrt(h[:, t]) * z[:, t]
    return eps[:, burn:], np.sqrt(h[:, burn:])


def returns(eps, m):
    """Stock simple returns with arithmetic drift m (annual): E[1 + r] = 1 + m/252, floored at R_FLOOR."""
    return np.maximum(m / D + eps, R_FLOOR)


def session_gross(r, e, kp, km, b=1.0):
    """Gross return of one session for holdings rebalanced to the cheapest frontier mix for exposure e (array or
    scalar): w_S (1 + r) + w_F max(1 + 2r - kp/252, 0) + w_I max(1 - 2r - km/252, 0) + w_C. Each fund's NAV is
    floored at zero separately (a session of r <= -50% ends a +2x fund, r >= +50% ends a -2x fund)."""
    ws, wf, wi, wc = frontier_weights(e, b)
    g = ws * (1.0 + r) + wc
    g = g + (wf * np.maximum(1.0 + 2.0 * r - kp / D, 0.0) if np.any(wf) else 0.0)
    g = g + (wi * np.maximum(1.0 - 2.0 * r - km / D, 0.0) if np.any(wi) else 0.0)
    return g


def mean_growth_const(eps_flat, m, e, kp, km, b=1.0):
    """Mean annual log growth of a constant exposure e held on the cheapest frontier, rebalanced each session
    (for e = 1, 2, -2 with b = 1 this is exactly buy-and-hold of the stock, the +2x fund, the -2x fund).
    A session gross below G_FLOOR (a wiped-out fund position) is floored there."""
    r = returns(eps_flat, m)
    return float(np.log(np.maximum(session_gross(r, e, kp, km, b), G_FLOOR)).mean() * D)


# =====================================================================================================
# A. thresholds
# =====================================================================================================

PAIRS = {  # name: (exposure A, exposure B, theory function of (v, kp, km)); crossing = G_A(m) = G_B(m)
    "stock beats cash": (1.0, 0.0, lambda v, kp, km: v / 2.0),
    "+2x beats cash": (2.0, 0.0, lambda v, kp, km: v + kp / 2.0),
    "+2x beats stock": (2.0, 1.0, lambda v, kp, km: 1.5 * v + kp),
    "-2x beats cash (below)": (-2.0, 0.0, lambda v, kp, km: -v - km / 2.0),
    "-2x beats stock (below)": (-2.0, 1.0, lambda v, kp, km: -0.5 * v - km / 3.0),
    "50% stock/cash beats stock (below)": (0.5, 1.0, lambda v, kp, km: 0.75 * v),
}


def growth4(e, m, kp, km, mom, b=1.0):
    """Fourth-order expansion of the annual growth E[log(1 + y)], y = e (m/252 + eps) - C(e)/252, using the sample
    moments mom = (m2, m3, m4) of the demeaned innovations: sum_{k<=4} (-1)^(k+1) E[y^k] / k."""
    a = e * m / D - float(frontier_cost(e, kp, km, b)) / D
    mm = (1.0, 0.0) + tuple(mom)                  # E[eps^0..4]
    Ey = [sum(math.comb(k, j) * a ** (k - j) * e ** j * mm[j] for j in range(k + 1)) for k in range(5)]
    return D * sum((-1) ** (k + 1) * Ey[k] / k for k in range(1, 5))


def crossing4(eA, eB, kp, km, mom, lo=-4.0, hi=6.0):
    f = lambda m: growth4(eA, m, kp, km, mom) - growth4(eB, m, kp, km, mom)
    if np.sign(f(lo)) == np.sign(f(hi)):
        return float("nan")
    return float(optimize.brentq(f, lo, hi, xtol=1e-6))


def crossing(eps_flat, eA, eB, kp, km, lo=-4.0, hi=6.0):
    f = lambda m: mean_growth_const(eps_flat, m, eA, kp, km) - mean_growth_const(eps_flat, m, eB, kp, km)
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        return float("nan")
    return float(optimize.brentq(f, lo, hi, xtol=2e-4))


def section_a(rng, n_flat, kp, km, sigmas=(0.35, 0.55, 0.80)):
    out = []
    for model in ("gauss", "t", "gjr"):
        for sg in sigmas:
            if model == "gjr":   # keep the path structure for clustering, then flatten (stationary)
                eps, _ = innovations("gjr", n_flat // 1260 + 1, 1260, sg, rng)
            else:
                eps, _ = innovations(model, 1, n_flat, sg, rng)
            ef = eps.ravel()
            ef = ef - ef.mean()                        # zero sample drift: crossings then test the theory, not noise
            v_s = float(np.mean(ef ** 2) * D)          # sample variance of this draw (annual)
            wipe_p, wipe_m = int((ef <= -0.5).sum()), int((ef >= 0.5).sum())   # sessions that end a +2x / -2x fund
            kurt = float(np.mean(ef ** 4) / np.mean(ef ** 2) ** 2)
            skew = float(np.mean(ef ** 3) / np.mean(ef ** 2) ** 1.5)
            mom = (float(np.mean(ef ** 2)), float(np.mean(ef ** 3)), float(np.mean(ef ** 4)))
            for name, (eA, eB, th) in PAIRS.items():
                mc = crossing(ef, eA, eB, kp, km)
                th4 = crossing4(eA, eB, kp, km, mom)
                out.append({"model": model, "sigma": sg, "pair": name, "theory_m": th(sg * sg, kp, km),
                            "theory_m_sample_var": th(v_s, kp, km), "mc_m": mc,
                            "mc_minus_theory": mc - th(v_s, kp, km), "theory_m_4th_order": th4,
                            "mc_minus_theory4": mc - th4, "kurtosis": kurt, "skew": skew,
                            "wipe_sessions_plus2x": wipe_p, "wipe_sessions_minus2x": wipe_m, "draws": int(ef.size)})
    return out


# =====================================================================================================
# B. optimal exposure
# =====================================================================================================

def mc_argmax_e(ef, m, kp, km, b=1.0):
    best = (-np.inf, 0.0)
    for lo, hi in ((-2.0 * b, 0.0), (0.0, b), (b, 2.0 * b)):
        res = optimize.minimize_scalar(lambda e: -mean_growth_const(ef, m, e, kp, km, b), bounds=(lo, hi),
                                       method="bounded", options={"xatol": 2e-3})
        if -res.fun > best[0]:
            best = (-res.fun, float(res.x))
    return best[1], best[0]


def section_b(rng, n_flat, kp, km, sigma=0.55, ms=(-0.60, -0.10, 0.05, 0.20, 0.45, 0.75, 1.10)):
    out = []
    for model in ("gauss", "t", "gjr"):
        if model == "gjr":
            eps, _ = innovations("gjr", n_flat // 1260 + 1, 1260, sigma, rng)
        else:
            eps, _ = innovations(model, 1, n_flat, sigma, rng)
        ef = eps.ravel()
        ef = ef - ef.mean()
        v_s = float(np.mean(ef ** 2) * D)
        for m in ms:
            e_th = float(optimal_exposure(m, v_s, kp, km))
            e_mc, g_mc = mc_argmax_e(ef, m, kp, km)
            g_at_th = mean_growth_const(ef, m, e_th, kp, km)
            out.append({"model": model, "sigma": sigma, "m": m, "e_theory": e_th, "e_mc": e_mc,
                        "growth_mc_at_mc_e": g_mc, "growth_mc_at_theory_e": g_at_th,
                        "growth_loss_using_theory": g_mc - g_at_th,
                        "growth_theory_2nd_order": float(growth2(e_th, m, v_s, kp, km))})
    return out


# =====================================================================================================
# C. Kelly drawdown (first passage)
# =====================================================================================================

def section_c(rng, n_paths, years, sigma=0.55, m=0.30, phis=(0.5, 1.0, 2.0), x=0.5):
    n = int(years * D)
    v = sigma * sigma
    out = []
    for model in ("gauss", "gjr"):
        eps, _ = innovations(model, n_paths, n, sigma, rng)
        r = returns(eps, m)
        for phi in phis:
            e = phi * m / v                          # synthetic constant leverage, no carry (tests the formula)
            lw = np.cumsum(np.log(np.maximum(1.0 + e * r, G_FLOOR)), axis=1)
            p_mc = float((lw.min(axis=1) <= math.log(x)).mean())
            a = e * m - 0.5 * e * e * v
            s2 = e * e * v
            p_cont = p_hit_reflection(a, s2, -math.log(x), years) if a != 0 else float("nan")
            # Broadie-Glasserman-Kou: discrete daily monitoring ~ continuous with the barrier moved 0.5826 s sqrt(dt) away
            b_shift = -math.log(x) + 0.5825971579390106 * math.sqrt(s2 / D)
            p_bgk = p_hit_reflection(a, s2, b_shift, years)
            out.append({"model": model, "phi": phi, "exposure": e, "horizon_years": years, "x": x,
                        "p_mc": p_mc, "p_reflection_continuous": p_cont, "p_reflection_daily_bgk": p_bgk,
                        "p_infinite_horizon_theory": x ** (2.0 / phi - 1.0) if phi < 2 else 1.0,
                        "growth_theory": a, "growth_mc": float(lw[:, -1].mean() / years)})
    return out


# =====================================================================================================
# D. volatility timing
# =====================================================================================================

def forecasts(r, h, sigma):
    """Annualized variance forecasts for session t from information through t-1: oracle (GARCH h_t), EWMA 0.94
    (RiskMetrics), 21-session realized variance (simple mean of squared returns)."""
    n_paths, n = r.shape
    v0 = sigma * sigma / D
    ew = np.empty_like(r)
    ew[:, 0] = v0
    lam = 0.94
    for t in range(1, n):
        ew[:, t] = lam * ew[:, t - 1] + (1.0 - lam) * r[:, t - 1] ** 2
    c = np.cumsum(np.concatenate([np.zeros((n_paths, 1)), r ** 2], axis=1), axis=1)
    rv = np.empty_like(r)
    for t in range(n):
        rv[:, t] = (c[:, t] - c[:, t - 21]) / 21.0 if t >= 21 else v0
    return {"oracle": h * h * D, "ewma": ew * D, "rv21": rv * D}


def run_daily(r, e_t, kp, km, b=1.0):
    """Idealized: exposure e_t (decided at the prior close) held through session t on the cheapest frontier,
    rebalanced every session without trading costs. Returns per-session log growth [paths, days]."""
    return np.log(np.maximum(session_gross(r, e_t, kp, km, b), G_FLOOR))


def run_weekly(r, target_fn, kp, km, b=1.0, every=5, band=0.10, tc_stock=0.0005, tc_fund=0.0010):
    """Holdings simulation: every `every` sessions, at the prior close, trade to the frontier mix for the target
    exposure if the current exposure is more than `band` away; each traded dollar pays tc (5 bp stock, 10 bp
    funds, per side), taken from wealth. Between trades the weights drift with prices; the funds reset daily
    (NAV x max(1 + L r - kappa/252, 0)); idle cash earns 0. A session gross below G_FLOOR is floored there and
    what is left goes to cash. target_fn(t) -> target exposure per path for session t.
    Returns per-session log growth, exposure held, and the trading cost paid per path (fraction of wealth)."""
    n_paths, n = r.shape
    ws = np.zeros(n_paths); wf = np.zeros(n_paths); wi = np.zeros(n_paths); wc = np.ones(n_paths)
    logw = np.zeros((n_paths, n))
    expo = np.zeros((n_paths, n))
    cost_paid = np.zeros(n_paths)
    for t in range(n):
        lc = 0.0
        if t % every == 0:
            e_tar = target_fn(t)
            e_cur = ws + 2.0 * wf - 2.0 * wi
            trade = (np.abs(e_tar - e_cur) > band) | (t == 0)
            ns, nf, ni, nc = frontier_weights(e_tar, b)
            cost = tc_stock * np.abs(ns - ws) + tc_fund * (np.abs(nf - wf) + np.abs(ni - wi))
            cost = np.where(trade, cost, 0.0)
            ws = np.where(trade, ns, ws); wf = np.where(trade, nf, wf)
            wi = np.where(trade, ni, wi); wc = np.where(trade, nc, wc)
            cost_paid += cost
            lc = np.log1p(-cost)
        expo[:, t] = ws + 2.0 * wf - 2.0 * wi
        rt = r[:, t]
        gs = ws * (1.0 + rt)
        gf = wf * np.maximum(1.0 + 2.0 * rt - kp / D, 0.0)
        gi = wi * np.maximum(1.0 - 2.0 * rt - km / D, 0.0)
        gp = gs + gf + gi + wc
        ok = gp > G_FLOOR
        logw[:, t] = np.log(np.maximum(gp, G_FLOOR)) + lc
        den = np.where(ok, gp, 1.0)
        ws = np.where(ok, gs / den, 0.0); wf = np.where(ok, gf / den, 0.0)
        wi = np.where(ok, gi / den, 0.0); wc = np.where(ok, wc / den, 1.0)
    return logw, expo, cost_paid


def summarize(logg, years, ref=None, expo=None):
    """Annual log growth (mean, s.e. across paths), median wealth multiple, P(wealth ever <= 0.5), and against
    reference strategies: P(beat over the whole horizon), mean difference and the 21-session block s.d. of the
    difference (for the minimum detectable effect)."""
    tot = logg.sum(axis=1)
    lw = np.cumsum(logg, axis=1)
    out = {"growth_mean": float(tot.mean() / years), "growth_se": float(tot.std(ddof=1) / math.sqrt(len(tot)) / years),
           "median_multiple": float(np.exp(np.median(tot))), "p_ever_half": float((lw.min(axis=1) <= math.log(0.5)).mean()),
           "p_end_below_start": float((tot < 0).mean()),
           "q05_multiple": float(np.exp(np.quantile(tot, 0.05))),
           "paths_with_floored_session": int((logg <= math.log(G_FLOOR) + 1e-9).any(axis=1).sum())}
    if expo is not None:
        out["mean_exposure"] = float(expo.mean())
    if ref:
        n_days = logg.shape[1]
        nb = n_days // 21
        blk = logg[:, :nb * 21].reshape(len(tot), nb, 21).sum(axis=2)
        for k, rg in ref.items():
            rb = rg[:, :nb * 21].reshape(len(tot), nb, 21).sum(axis=2)
            d = blk - rb
            sd = float(d.std(ddof=1))
            out[f"vs_{k}"] = {"p_beat_horizon": float((tot > rg.sum(axis=1)).mean()),
                              "mean_diff_annual": float((tot - rg.sum(axis=1)).mean() / years),
                              "block_sd": sd,
                              "mde_annual_17_blocks": float(2.0 * sd / math.sqrt(17) * D / 21),
                              "mde_annual_42_blocks": float(2.0 * sd / math.sqrt(42) * D / 21)}
    return out


def section_d(rng, n_paths, years, kp, km, sigma=0.55, ms=(0.10, 0.30, 0.60), phis=(0.5, 1.0)):
    n = int(years * D)
    eps, hs = innovations("gjr", n_paths, n, sigma, rng)
    v_bar = sigma * sigma
    out = {"sigma": sigma, "paths": n_paths, "years": years, "kp": kp, "km": km, "runs": []}
    for scen in ("constant_m", "m_prop_variance"):
        for m in ms:
            if scen == "m_prop_variance" and m != 0.30:
                continue
            if scen == "constant_m":
                r = returns(eps, m)
            else:   # expected return proportional to conditional variance, same average m
                r = np.maximum(m * (hs * hs * D) / v_bar / D + eps, R_FLOOR)
            fc = forecasts(r, hs, sigma)
            ref = {"stock_bh": run_daily(r, np.ones_like(r), kp, km),
                   "fund2x_bh": run_daily(r, np.full_like(r, 2.0), kp, km)}
            base = {"cash": 0.0, "stock_bh": summarize(ref["stock_bh"], years),
                    "fund2x_bh": summarize(ref["fund2x_bh"], years)}
            for phi in phis:
                e_c = float(optimal_exposure(m, v_bar, kp, km, phi))
                const = run_daily(r, np.full_like(r, e_c), kp, km)
                rec = {"scenario": scen, "m": m, "phi": phi, "e_const_kelly": e_c, **{k: v for k, v in base.items()},
                       "const_kelly_daily": summarize(const, years, ref)}
                for fname, vh in fc.items():
                    e_t = optimal_exposure(m, vh, kp, km, phi)
                    lg = run_daily(r, e_t, kp, km)
                    rec[f"kelly_{fname}_daily"] = summarize(lg, years, {**ref, "const_kelly": const}, expo=e_t)
                    if fname == "oracle":   # matched-exposure constant benchmark (Moreira-Muir style)
                        e_match = float(e_t.mean())
                        rec["matched_const_exposure"] = e_match
                        rec["matched_const_daily"] = summarize(run_daily(r, np.full_like(r, e_match), kp, km), years, ref)
                    if fname in ("ewma", "rv21"):
                        lgw, ex, cp = run_weekly(r, lambda t, vh=vh, phi=phi: optimal_exposure(m, vh[:, t], kp, km, phi), kp, km)
                        s = summarize(lgw, years, {**ref, "const_kelly": const}, expo=ex)
                        s["trading_cost_annual"] = float(cp.mean() / years)
                        rec[f"kelly_{fname}_weekly_band_costs"] = s
                out["runs"].append(rec)
    return out


# =====================================================================================================
# E. the long +2x / long -2x pair
# =====================================================================================================

def section_e(rng, n_paths, kp, km, sigma=0.55, n=21, rhos=(-0.10, 0.0, 0.10), ms=(0.0, 0.60)):
    out = []
    s_d = sigma / math.sqrt(D)
    for rho in rhos:
        for m in ms:
            z = rng.standard_normal((n_paths, n + 50))
            u = np.empty_like(z)
            u[:, 0] = s_d * z[:, 0]
            k = math.sqrt(1.0 - rho * rho)
            for t in range(1, n + 50):
                u[:, t] = rho * u[:, t - 1] + k * s_d * z[:, t]
            r = returns(u[:, 50:], m)
            Np = np.prod(np.maximum(1.0 + 2.0 * r - kp / D, 0.0), axis=1)
            Nm = np.prod(np.maximum(1.0 - 2.0 * r - km / D, 0.0), axis=1)
            pnl = 0.5 * Np + 0.5 * Nm - 1.0
            x = np.log1p(r)
            X, RV = x.sum(axis=1), (x * x).sum(axis=1)
            carry = 0.5 * (kp + km) * n / D
            ident = 2.0 * (X * X - RV) - carry
            vr_th = 1.0 + 2.0 * sum((1.0 - j / n) * rho ** j for j in range(1, n))
            out.append({"rho": rho, "m": m, "n": n, "mean_pnl": float(pnl.mean()), "se": float(pnl.std(ddof=1) / math.sqrt(n_paths)),
                        "mean_identity": float(ident.mean()), "corr_pnl_identity": float(np.corrcoef(pnl, ident)[0, 1]),
                        "variance_ratio_theory": vr_th, "variance_ratio_mc": float((X * X).mean() / RV.mean()),
                        "theory_mean": float(2.0 * ((vr_th - 1.0) * n * x.var() + (n * n - n) * x.mean() ** 2) - carry),
                        "carry": carry})
    return out


# =====================================================================================================
# F. Wald's identity for exits on the -2x fund (iid Gaussian, zero drift)
# =====================================================================================================

def section_f(rng, n_paths, km, sigma=0.55, m=0.0, target=0.20, stop=-0.20, horizon=21):
    eps, _ = innovations("gauss", n_paths, horizon, sigma, rng)
    r = returns(eps, m)
    lg = np.log(np.maximum(1.0 - 2.0 * r - km / D, G_FLOOR))
    cum = np.cumsum(lg, axis=1)
    hit = (cum >= math.log1p(target)) | (cum <= math.log1p(stop))
    tau = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, horizon)
    e_log = cum[np.arange(n_paths), tau - 1]
    g_day = float(lg.mean())
    return {"m": m, "target": target, "stop": stop, "horizon": horizon, "mean_tau": float(tau.mean()),
            "E_log_at_exit": float(e_log.mean()), "se": float(e_log.std(ddof=1) / math.sqrt(n_paths)),
            "wald_g_times_Etau": g_day * float(tau.mean()), "g_per_session": g_day,
            "time_exit_21_E_log": float(cum[:, -1].mean()), "wald_21": g_day * horizon,
            "p_target_first": float((e_log >= math.log1p(target)).mean()),
            "p_stop_first": float((e_log <= math.log1p(stop)).mean())}


# =====================================================================================================
# G. estimation error
# =====================================================================================================

def section_g(rng, n=400000, m=0.10, v=0.30):
    out = {"drift": [], "variance": []}
    for t_stat in (0.5, 1.0, 2.0, 3.0):
        s = m / t_stat
        mhat = m + s * rng.standard_normal(n)
        lam_star = t_stat ** 2 / (1.0 + t_stat ** 2)
        g = lambda lam: float(np.mean(lam * mhat / v * m - 0.5 * (lam * mhat / v) ** 2 * v))
        lam_mc = float(optimize.minimize_scalar(lambda l: -g(l), bounds=(0, 2), method="bounded").x)
        out["drift"].append({"t": t_stat, "lam_theory": lam_star, "lam_mc": lam_mc,
                             "plug_in_share_of_max_theory": (t_stat ** 2 - 1) / t_stat ** 2,
                             "plug_in_share_of_max_mc": g(1.0) / (m * m / (2 * v)),
                             "shrunk_share_of_max_theory": t_stat ** 2 / (1.0 + t_stat ** 2)})
    for s_log in (0.2, 0.35, 0.5):
        eps = np.exp(s_log * rng.standard_normal(n))      # vhat = v x eps (median-unbiased forecast)
        g = lambda lam: float(np.mean(lam * m / (v * eps) * m - 0.5 * (lam * m / (v * eps)) ** 2 * v))
        lam_mc = float(optimize.minimize_scalar(lambda l: -g(l), bounds=(0, 2), method="bounded").x)
        out["variance"].append({"s_log": s_log, "lam_theory": math.exp(-1.5 * s_log ** 2), "lam_mc": lam_mc,
                                "share_of_max_shrunk_theory": math.exp(-s_log ** 2),
                                "share_of_max_no_shrink_theory": 2 * math.exp(s_log ** 2 / 2) - math.exp(2 * s_log ** 2),
                                "share_of_max_no_shrink_mc": g(1.0) / (m * m / (2 * v))})
    return out


# =====================================================================================================

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_json")
    ap.add_argument("--paths", type=int, default=4000)
    ap.add_argument("--years", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--kp", type=float, default=0.122, help="+2x carry, cash-0 frame (DEV median, measure_inputs.py)")
    ap.add_argument("--km", type=float, default=-0.081, help="-2x carry, cash-0 frame (DEV median, measure_inputs.py)")
    ap.add_argument("--flat", type=int, default=3_000_000, help="draws for the threshold and argmax checks")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    res = {"args": vars(a), "gjr": GJR, "clip_sd": CLIP}
    # theory tables for three cost frames
    frames = {"dev_cash0": (a.kp, a.km), "prior_round_cash0": (0.118 + 0.04, 0.149 - 0.12),
              "tbill_frame_rf4_illustration": (a.kp - 0.04, a.km + 0.12)}
    res["theory"] = {f: {f"sigma={sg}": {f"phi={phi}": thresholds(sg * sg, kp, km, phi) for phi in (1.0, 0.5)}
                         for sg in (0.35, 0.55, 0.80)} for f, (kp, km) in frames.items()}
    res["theory_frames"] = {f: {"kp": kp, "km": km} for f, (kp, km) in frames.items()}
    print(f"[{time.time() - t0:6.1f}s] A thresholds", flush=True)
    res["A_thresholds"] = section_a(rng, a.flat, a.kp, a.km)
    print(f"[{time.time() - t0:6.1f}s] B optimal exposure", flush=True)
    res["B_optimal_exposure"] = section_b(rng, a.flat, a.kp, a.km)
    print(f"[{time.time() - t0:6.1f}s] C drawdown", flush=True)
    res["C_kelly_drawdown"] = section_c(rng, a.paths, a.years)
    print(f"[{time.time() - t0:6.1f}s] D vol timing", flush=True)
    res["D_vol_timing"] = section_d(rng, a.paths, a.years, a.kp, a.km)
    print(f"[{time.time() - t0:6.1f}s] E pair", flush=True)
    res["E_letf_pair"] = section_e(rng, 200000, a.kp, a.km)
    print(f"[{time.time() - t0:6.1f}s] F Wald", flush=True)
    res["F_wald"] = section_f(rng, 400000, a.km)
    print(f"[{time.time() - t0:6.1f}s] G estimation error", flush=True)
    res["G_estimation_error"] = section_g(rng)
    res["seconds"] = time.time() - t0
    with open(a.out_json, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"[{time.time() - t0:6.1f}s] wrote {a.out_json}")


if __name__ == "__main__":
    sys.exit(main())
