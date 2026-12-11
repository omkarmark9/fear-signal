"""Risk-neutral filtered historical simulation (Q) for the live runs (research/edge/PREREG_P.md Amendment A2).

Q dynamics = K1's recursion and bar pools (the production FHS-GJR fit) with the session volatility
multiplied by
  (i)  kappa_k on the sessions of pre-event expiry interval k (the term structure), and
  (ii) a leverage function L = exp(a x + b x^2) of the path's log price relative to its forward
       (x = ln S_t - ln F_t; a < 0 raises volatility as the price falls: the skew; b the smile's convexity),
       as in local-stochastic volatility models,
with each session's log shift computed at the full volatility so that E_Q[S_t+1 / S_t] = exp(implied carry per
session) exactly. Every simulated price is then a martingale after carry, so any stopped position has
E_Q[R] = carry x E_Q[days held] (optional stopping). A terminal reweighting (weighted Monte Carlo) does not
have this property between expiries: on 2026-12-10 data it put AAPL's stopped E_Q[R] at +1.84% against a
carry-implied +0.88% (research/edge/PREREG_P.md A2), so it is not used for path odds.

Calibration per name: (log kappa_1..m, a, b) jointly by Levenberg-Marquardt on every cleaned OTM quote of the
pre-event expiries within 2.5 ATM standard deviations; residual = (model price - mid) / Black-76 vega, in
implied-vol units, divided by the quote's half spread in vol units (floor 0.5 points); forward differences on
common random numbers; start from the straddle-matched kappas with a = b = 0 (also reported, as the
kappa-only diagnostic). Each expiry's simulated distribution is rescaled to its parity forward when priced.

References: Barone-Adesi, Engle and Mancini (2008), "A GARCH option pricing model with filtered historical
simulation", Review of Financial Studies 21(3); Dupire (1994); Lipton (2002) and Guyon and Henry-Labordere
(2012) on local-stochastic volatility and the leverage function.
"""
from __future__ import annotations

import math

import numpy as np

from . import chains, simlive

BAND_SD = 2.5
IV_FLOOR = 0.005


def quote_set(expiries: list, S_ref: float):
    """Calibration quotes per name: list over expiries of (column, K/S_ref, is_call, mid/(D S_ref), weight,
    vega_norm) arrays, OTM quotes within BAND_SD ATM standard deviations."""
    out = []
    for col, (n, e) in enumerate(expiries):
        s_atm = math.sqrt(e.atm_w)
        q = e.quotes[np.abs(e.quotes["k"]) <= BAND_SD * max(s_atm, 0.02)]
        if len(q) == 0:
            continue
        Kn = q["K"].to_numpy() / S_ref
        vega = chains.b76_vega_total(e.F, q["K"].to_numpy(), e.D, q["s"].to_numpy()) * math.sqrt(e.T)   # $ per unit of annual vol
        mid = q["mid"].to_numpy()
        err_iv = np.maximum(q["half"].to_numpy() / np.maximum(vega, 1e-12), IV_FLOOR)
        out.append({"col": col, "Kn": Kn, "call": q["is_call"].to_numpy(bool), "mid": mid, "D": e.D,
                    "vega": vega, "w": 1.0 / err_iv ** 2, "S_ref": S_ref, "Fn": e.F / S_ref})
    return out


def _x(cp: np.ndarray, g: dict) -> np.ndarray:
    """Simulated expiry values, rescaled to the expiry's parity forward (the smile's shape is fitted, not the
    forward, which the carry already matches up to Monte Carlo error)."""
    x = cp[:, g["col"]]
    return (x * (g["Fn"] / x.mean()))[:, None]


def residuals(cp: np.ndarray, qs: list) -> np.ndarray:
    """Vol-point pricing errors x sqrt(weight) for one name, from simulated expiry values cp [n, K]."""
    res = []
    for g in qs:
        x = _x(cp, g)
        pay = np.where(g["call"], np.maximum(x - g["Kn"], 0.0), np.maximum(g["Kn"] - x, 0.0)).mean(axis=0)
        model = pay * g["D"] * g["S_ref"]
        res.append((model - g["mid"]) / g["vega"] * np.sqrt(g["w"]))
    return np.concatenate(res) if res else np.zeros(0)


def fit_table(cp: np.ndarray, qs: list, expiries: list) -> "pd.DataFrame":
    """Per quote: market and model implied vols (annual) and the half spread in vol points."""
    import pandas as pd
    out = []
    for g in qs:
        n, e = expiries[g["col"]]
        x = _x(cp, g)
        pay = np.where(g["call"], np.maximum(x - g["Kn"], 0.0), np.maximum(g["Kn"] - x, 0.0)).mean(axis=0)
        model = pay * g["D"] * g["S_ref"]
        K = g["Kn"] * g["S_ref"]
        s_mod = chains.implied_total_vol(model, e.F, K, e.D, g["call"])
        s_mkt = chains.implied_total_vol(g["mid"], e.F, K, e.D, g["call"])
        out.append(pd.DataFrame({"expiry": e.expiry, "n": n, "K": K, "k": np.log(K / e.F), "call": g["call"],
                                 "iv_mkt": s_mkt / math.sqrt(e.T), "iv_model": s_mod / math.sqrt(e.T),
                                 "half_iv": 1.0 / np.sqrt(g["w"]), "mid": g["mid"], "model": model}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def iv_rmse(cp: np.ndarray, qs: list) -> float:
    e = []
    for g in qs:
        x = _x(cp, g)
        pay = np.where(g["call"], np.maximum(x - g["Kn"], 0.0), np.maximum(g["Kn"] - x, 0.0)).mean(axis=0)
        e.append((pay * g["D"] * g["S_ref"] - g["mid"]) / g["vega"])
    e = np.concatenate(e) if e else np.zeros(0)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


# ---------------------------------------------------------------- joint calibration with a leverage function

LV_BOUNDS = (np.array([-8.0, -5.0]), np.array([3.0, 40.0]))     # a (skew), b (convexity)
LK_BOUNDS = (math.log(0.2), math.log(5.0))
FD = {"lk": 0.02, "a": 0.25, "b": 1.0}
# Amendment A4: weak Gaussian priors on the leverage function (in residual units: one half spread per prior sd).
# They only matter where the quotes leave (a, b) flat (e.g. AAPL's b moved from -5.0 to -0.7 between runs that
# differed only in Monte Carlo draws); with ~60 quotes the data dominate wherever they are informative.
LV_PRIOR_SD = {"a": 3.0, "b": 10.0}


def _sim_cp_lv(bp, kind, prm, st, kint, lv, qn, n_paths, seed):
    from .live import kappa_matrix
    J = len(qn)
    K = max(len(x) for x in qn)
    Hk = max(x[-1][0] for x in qn)
    kap = np.array([kappa_matrix(kint[i], [n for n, _ in qn[i]], Hk) for i in range(J)])
    cps = np.array([[n for n, _ in x] + [x[-1][0]] * (K - len(x)) for x in qn])
    jj = np.repeat(np.arange(J), n_paths)
    sim = simlive.simulate(simlive.add_segment_cgf(bp), jj, kind, prm, st["w"], st["s2"], st["q"], st["ratio"],
                           st["mu_q"], np.ones(J, int), np.random.default_rng(seed), kappa=kap, checkpoints=cps,
                           s2_cap=st["cap"], lv=(lv[:, 0], lv[:, 1]), split=True)
    return sim["cp"].reshape(J, n_paths, K)


def calibrate_joint(bp, kind, prm, st: dict, qn: list, S_ref: np.ndarray, n_paths: int, seed: list, iters: int = 8):
    """Per name, jointly: the interval kappas and the leverage function (a, b), by Levenberg-Marquardt on every
    quote's implied-vol error in half spreads (forward differences on common random numbers), starting from
    the straddle-matched kappas with a = b = 0. Returns (kappas, lv [J, 2], stats, kappas at a = b = 0)."""
    from .live import calibrate_kappas
    J = len(qn)
    qs = [quote_set(qn[i], S_ref[i]) for i in range(J)]
    kint0, kflags, kerr = calibrate_kappas(bp, kind, prm, st, qn, n_paths, [*seed, 1], iters=4)
    m = [len(x) for x in qn]
    M = max(m)
    # parameter vector per name: [log kappa_1..log kappa_M (unused beyond m_i), a, b]
    P = np.zeros((J, M + 2))
    for i in range(J):
        P[i, :m[i]] = np.log(np.maximum(kint0[i], 0.2))
    sseed = [*seed, 2]

    def unpack(P):
        return [np.exp(P[i, :m[i]]) for i in range(J)], P[:, M:M + 2]

    def resid(P):
        k_, lv_ = unpack(P)
        cp = _sim_cp_lv(bp, kind, prm, st, k_, lv_, qn, n_paths, sseed)
        return cp, [np.r_[residuals(cp[i], qs[i]), P[i, M] / LV_PRIOR_SD["a"], P[i, M + 1] / LV_PRIOR_SD["b"]]
                    for i in range(J)]

    cp, r0 = resid(P)
    rm0 = [iv_rmse(cp[i], qs[i]) for i in range(J)]
    f0 = np.array([float(np.sum(r ** 2)) for r in r0])
    lam = np.full(J, 1e-2)
    steps = np.r_[np.full(M, FD["lk"]), FD["a"], FD["b"]]
    for it in range(iters):
        jac = []
        for p in range(M + 2):
            Pp = P.copy()
            Pp[:, p] += steps[p]
            _, rp = resid(Pp)
            jac.append([(rp[i] - r0[i]) / steps[p] for i in range(J)])
        new = P.copy()
        for i in range(J):
            if len(r0[i]) < 3 + 2:
                continue
            idx = list(range(m[i])) + [M, M + 1]
            Jm = np.stack([jac[p][i] for p in idx], axis=1)
            A = Jm.T @ Jm
            g = Jm.T @ r0[i]
            try:
                d = -np.linalg.solve(A + lam[i] * np.diag(np.diag(A) + 1e-9), g)
            except np.linalg.LinAlgError:
                continue
            d = np.clip(d, -np.r_[np.full(m[i], 0.3), 2.0, 8.0], np.r_[np.full(m[i], 0.3), 2.0, 8.0])
            new[i, idx] = P[i, idx] + d
            new[i, :m[i]] = np.clip(new[i, :m[i]], *LK_BOUNDS)
            new[i, M:M + 2] = np.clip(new[i, M:M + 2], *LV_BOUNDS)
        cpn, rn = resid(new)
        f1 = np.array([float(np.sum(r ** 2)) for r in rn])
        acc = f1 < f0
        P = np.where(acc[:, None], new, P)
        cp = np.where(acc[:, None, None], cpn, cp)
        r0 = [rn[i] if acc[i] else r0[i] for i in range(J)]
        f0 = np.where(acc, f1, f0)
        lam = np.where(acc, lam / 3, lam * 4)
    kint, lv = unpack(P)
    stats = []
    for i in range(J):
        r = r0[i][:-2]                      # quote residuals only (the last two are the priors)
        stats.append({"iv_rmse_kappa_only": rm0[i], "iv_rmse": iv_rmse(cp[i], qs[i]),
                      "n_quotes": int(sum(len(g["mid"]) for g in qs[i])),
                      "z_rms": float(np.sqrt(np.mean(r ** 2))) if len(r) else np.nan,
                      "within_half_spread": float(np.mean(np.abs(r) <= 1.0)) if len(r) else np.nan,
                      "kappa_err": kerr[i], "flags": kflags[i], "fit_table": fit_table(cp[i], qs[i], qn[i])})
    return kint, lv, stats, kint0
