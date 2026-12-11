"""Option-implied (Q) odds for the owner's exit rule, from the same path engine as the P model.

Per name:
1. Expiries: pre-event expiries only (an expiry whose close comes before the next earnings reaction).
2. Variance scale kappa (piecewise constant between expiries): the P engine is re-run with sigma multiplied
   by kappa_k on the sessions of interval k so that the simulated ATM straddle at each expiry matches the
   market's (fixed-point iterations on an equivalent-variance decomposition; the variance state keeps
   evolving on the P scale, so intervals separate exactly). Beyond the last expiry kappa is held flat.
3. Weighted Monte Carlo (research/edge/wmc.py): path weights of minimum relative entropy that reprice every
   cleaned OTM option (within half its bid-ask spread) and the parity forward (within 5 bp) at each expiry.
4. Q odds = weighted frequencies of the exit outcomes on the same paths.
Benchmark B0 (the owner's current convention): driftless lognormal at the horizon-matched ATM implied vol,
daily closes with a Brownian-bridge intraday high, same exit rule.

Under Q the discounted price is a martingale, so E_Q[R] ~ carry x E[tau] for ANY stopping rule: the
Q column is "fair odds", not an edge in itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import simbatch, wmc
from .chains import Expiry


@dataclass
class NameP:
    """P-engine state of one name at the origin."""
    name: str
    own: np.ndarray          # standardized bar pool [M, 4]
    w: float                 # variance intercept
    s2_0: float
    q_0: float
    ratio: float
    beta: float
    mu_p: float              # P drift per session (log of expected gross return)


@dataclass
class QInput:
    name: str
    H: int                   # sessions to the time exit
    expiries: list           # list of (n_sessions, Expiry), pre-event, sorted by n
    mu_q: float              # Q carry per session (log), from the forward nearest the horizon
    event_stripped: bool = False
    flags: list = field(default_factory=list)


def straddle_norm_from_w(w: float) -> float:
    """Black ATM-forward straddle / (D F) for total variance w."""
    s = math.sqrt(max(w, 0.0))
    return 2.0 * (2.0 * ndtr(0.5 * s) - 1.0)


def _kappa_matrix(kap_int: np.ndarray, ns: list, Hsim: int) -> np.ndarray:
    """Expand interval kappas (one per expiry interval) to a per-session vector of length Hsim."""
    out = np.empty(Hsim)
    prev = 0
    for k, n in enumerate(ns):
        out[prev:n] = kap_int[k]
        prev = n
    out[prev:] = kap_int[len(ns) - 1]
    return out


def simulate_names(bp: simbatch.BatchPools, states: list, kind: str, prm, horizons: list, mus: list,
                   kappas: list, checkpoints: list, n_paths: int, rng, up=1.20, dn=0.85, return_low1=False):
    """Batch over names: states[i] (NameP), horizons[i], mus[i] (per-session log drift), kappas[i] (per-session
    vector or None), checkpoints[i] (list of session indices). Returns per-name arrays."""
    J = len(states)
    jj = np.repeat(np.arange(J), n_paths)
    Hmax = max(max(horizons), max(max(c) for c in checkpoints))
    kap = np.ones((J * n_paths, Hmax))
    for i, kv in enumerate(kappas):
        if kv is not None:
            kap[i * n_paths:(i + 1) * n_paths, :len(kv)] = kv[:Hmax]
            if len(kv) < Hmax:
                kap[i * n_paths:(i + 1) * n_paths, len(kv):] = kv[-1]
    K = max(len(c) for c in checkpoints)
    cps = np.zeros((J * n_paths, K), dtype=np.int64)
    for i, c in enumerate(checkpoints):
        cc = list(c) + [c[-1]] * (K - len(c))
        cps[i * n_paths:(i + 1) * n_paths] = cc
    rep = lambda v: np.repeat(np.asarray(v, float), n_paths)
    res = simbatch.simulate_batch(
        bp, jj, kind, prm.a, prm.g, prm.b, rep([s.w for s in states]), rep([s.s2_0 for s in states]),
        rep(mus), np.repeat(np.asarray(horizons, int), n_paths), rng, up, dn, kappa=kap, checkpoints=cps,
        rho=prm.rho, phi=prm.phi, q_0=rep([s.q_0 for s in states]), ratio=rep([s.ratio for s in states]),
        return_low1=return_low1)
    et, ed, rr, cp = res[:4]
    out = {"etype": et.reshape(J, n_paths), "eday": ed.reshape(J, n_paths), "ret": rr.reshape(J, n_paths),
           "cp": cp.reshape(J, n_paths, K)}
    if return_low1:
        out["low1"] = res[4].reshape(J, n_paths)
    return out


def calibrate_kappas(bp, states, kind, prm, qins: list, n_iter_paths: int, rng_seed, iters: int = 3):
    """Fixed-point kappa per expiry interval so the simulated ATM straddles match the market's.
    Equivalent-variance step: straddle_k ~ c_k sqrt(v_k), v_k = sum_{j<=k} kappa_j^2 V_j."""
    J = len(states)
    kint = [np.ones(len(q.expiries)) for q in qins]
    Vint = None
    for it in range(iters + 1):
        kv = [_kappa_matrix(kint[i], [n for n, _ in qins[i].expiries], max(n for n, _ in qins[i].expiries))
              for i in range(J)]
        sim = simulate_names(bp, states, kind, prm, [1] * J, [q.mu_q for q in qins], kv,
                             [[n for n, _ in q.expiries] for q in qins], n_iter_paths,
                             np.random.default_rng([rng_seed, 7, it]))
        if it == 0:
            # P-scale interval variances V_j from the kappa = 1 run (increments are uncorrelated)
            Vint = []
            for i, q in enumerate(qins):
                lv = np.log(sim["cp"][i, :, :len(q.expiries)]).var(axis=0)
                Vint.append(np.maximum(np.diff(np.r_[0.0, lv]), 1e-8))
        done = True
        for i, q in enumerate(qins):
            m = len(q.expiries)
            x = sim["cp"][i, :, :m]
            fwd = x.mean(axis=0)
            eng = np.abs(x / fwd - 1.0).mean(axis=0)                     # simulated straddle / (D F)
            tgt = np.array([straddle_norm_from_w(e.atm_w) for _, e in q.expiries])
            v = np.cumsum(kint[i] ** 2 * Vint[i])
            c = eng / np.sqrt(v)
            vstar = (tgt / c) ** 2
            inc = np.diff(np.r_[0.0, vstar])
            if np.any(inc <= 0):
                q.flags.append("calendar_inversion")
                inc = np.maximum(inc, 0.05 * Vint[i])
            new = np.sqrt(inc / Vint[i])
            if np.max(np.abs(new / kint[i] - 1)) > 0.002:
                done = False
            kint[i] = new
        if done:
            break
    return kint


def wmc_instruments(q: QInput, cp: np.ndarray, spot: float, max_k_sd: float = 4.0):
    """Payoff matrix G [n_paths, K], targets c, tolerances eps (all per unit of spot, undiscounted)."""
    G, c, eps, meta = [], [], [], []
    for col, (n, e) in enumerate(q.expiries):
        x = cp[:, col]
        G.append(x)
        c.append(e.F / spot)
        eps.append(5e-4 * e.F / spot)
        meta.append(("fwd", e.expiry, np.nan))
        s_atm = math.sqrt(e.atm_w)
        qq = e.quotes[np.abs(e.quotes["k"]) <= max_k_sd * max(s_atm, 0.02)]
        for r in qq.itertuples():
            Kn = r.K / spot
            G.append(np.maximum(x - Kn, 0.0) if r.is_call else np.maximum(Kn - x, 0.0))
            c.append(r.mid / (e.D * spot))
            eps.append(max(r.half / (e.D * spot), 1e-5))
            meta.append(("C" if r.is_call else "P", e.expiry, r.K))
    return np.array(G).T, np.array(c), np.array(eps), meta


def gbm_exit(sig_d: np.ndarray, mu_d: np.ndarray, horizon: np.ndarray, rng, up=1.20, dn=0.85, n_paths=20000):
    """B0/B1: lognormal daily closes (no overnight gap), Brownian-bridge intraday high. Per-name inputs.
    Returns [J, 3] outcome probabilities and E[R] per name."""
    J = len(sig_d)
    out_p = np.zeros((J, 3))
    out_r = np.zeros(J)
    for i in range(J):
        s, m, H = float(sig_d[i]), float(mu_d[i]), int(horizon[i])
        lp = np.zeros(n_paths)
        alive = np.ones(n_paths, bool)
        et = np.full(n_paths, 2, np.int8)
        ex = np.zeros(n_paths)
        lu, ld = math.log(up), math.log(dn)
        for k in range(H):
            x = (m - 0.5 * s * s) + s * rng.standard_normal(n_paths)
            u = rng.random(n_paths)
            hmax = 0.5 * (x + np.sqrt(x * x - 2.0 * s * s * np.log(u)))     # bridge maximum from 0 to x
            hit = alive & (lp + hmax >= lu)
            et[hit] = 0
            ex[hit] = up - 1.0
            alive &= ~hit
            lp = lp + x
            st = alive & (lp < ld)
            et[st] = 1
            ex[st] = np.exp(lp[st]) - 1.0
            alive &= ~st
        ex[alive] = np.exp(lp[alive]) - 1.0
        out_p[i] = [(et == 0).mean(), (et == 1).mean(), (et == 2).mean()]
        out_r[i] = ex.mean()
    return out_p, out_r


def interp_total_var(expiries: list, n_target: int) -> float:
    """ATM total variance at session n_target: linear in sessions between expiries, flat forward variance
    beyond the last one, proportional before the first."""
    ns = np.array([n for n, _ in expiries], float)
    ws = np.array([e.atm_w for _, e in expiries], float)
    if n_target <= ns[0]:
        return ws[0] * n_target / ns[0]
    if n_target >= ns[-1]:
        if len(ns) >= 2 and ws[-1] > ws[-2]:
            fv = (ws[-1] - ws[-2]) / (ns[-1] - ns[-2])
        else:
            fv = ws[-1] / ns[-1]
        return ws[-1] + fv * (n_target - ns[-1])
    return float(np.interp(n_target, ns, ws))


def kelly_fraction(ret: np.ndarray, weights: np.ndarray | None, cash: float, fmax: float = 1.0) -> float:
    """argmax_f E[log(1 + f (R - cash))] on [0, fmax] (long only, no leverage); golden-section search."""
    x = ret - cash
    wv = np.full(len(x), 1.0 / len(x)) if weights is None else weights

    def g(f):
        return float(np.sum(wv * np.log1p(f * x)))

    if g(1e-6) <= g(0.0):
        return 0.0
    a, b = 0.0, fmax
    phi = (math.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    for _ in range(60):
        if g(c) > g(d):
            b = d
        else:
            a = c
        c, d = b - phi * (b - a), a + phi * (b - a)
    return 0.5 * (a + b)


def b0_owner(sig_ann: float, H: int, r: float = 0.045, n_paths: int = 40000, seed: int = 11, sub: int = 13,
             up: float = 1.20, dn: float = 0.85):
    """The owner's current "market" odds (his bio.py / mc.py, Dec 10, replicated): GBM with log drift
    (r - sigma^2/2) per year, sigma = ATM implied vol, 13 sub-steps a session (variance time = sessions/252);
    the target counts on any sub-step at or above +20% and is booked at exactly +20%; the stop is a daily
    close at or below -15%, booked at that close; a same-day touch and stop counts as the target; otherwise
    the last close. Returns (p_target, p_stop, p_time, e_ret, e_ret_stop, ret array)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / (252 * sub)
    drift = (r - 0.5 * sig_ann ** 2) * dt
    vol = sig_ann * math.sqrt(dt)
    lu, ld = math.log(up), math.log(dn)
    lp = np.zeros(n_paths)
    alive = np.ones(n_paths, bool)
    et = np.full(n_paths, 2, np.int8)
    R = np.zeros(n_paths)
    for k in range(H):
        steps = lp[:, None] + np.cumsum(drift + vol * rng.standard_normal((n_paths, sub)), axis=1)
        hit = alive & (steps.max(axis=1) >= lu)
        et[hit] = 0
        R[hit] = up - 1.0
        alive &= ~hit
        lp = steps[:, -1]
        st = alive & (lp <= ld)
        et[st] = 1
        R[st] = np.exp(lp[st]) - 1.0
        alive &= ~st
    R[alive] = np.exp(lp[alive]) - 1.0
    stop = et == 1
    return ((et == 0).mean(), stop.mean(), (et == 2).mean(), float(R.mean()),
            float(R[stop].mean()) if stop.any() else float("nan"), R)
