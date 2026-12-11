"""Production P for the exit event (research/edge/PREREG_P.md Amendment A2): B1.

Lognormal daily closes at the trailing 63-session close-to-close volatility (own-earnings days excluded,
evalp.trailing_vol), the CAPM drift of section 3, intraday high from the Brownian-bridge maximum, no
overnight gap (each session opens at the previous close). Same law as evalp.qmodel_gbm (qmodel.gbm_exit),
vectorised over names, with the outputs the live file needs (conditional returns, checkpoints, paths).
"""
from __future__ import annotations

import math

import numpy as np


def simulate(sd: np.ndarray, mu_log: np.ndarray, horizon: np.ndarray, rng: np.random.Generator, n_paths: int,
             up=1.20, dn=0.85, checkpoints: np.ndarray | None = None, keep_path: int = 0) -> dict:
    """sd, mu_log, horizon: [J] per name (daily vol, log of the expected gross return per session, sessions).
    up, dn: scalars or [J]. checkpoints: [J, K] session indices (>= 1). keep_path: also return open, high,
    close for sessions 1..keep_path. Paths are laid out in contiguous name blocks of n_paths.
    Returns etype (0 target, 1 stop, 2 time), eday, ret (simple, relative to the start of 1), cp, path."""
    J = len(sd)
    j = np.repeat(np.arange(J), n_paths)
    n = len(j)
    s = np.asarray(sd, float)[j]
    m = np.asarray(mu_log, float)[j] - 0.5 * s * s
    Hn = np.asarray(horizon, int)[j]
    H = int(np.max(horizon))
    if checkpoints is not None:
        H = max(H, int(np.max(checkpoints)))
    H = max(H, keep_path)
    lu = np.log(up[j] if np.ndim(up) else np.full(n, up))
    ld = np.log(dn[j] if np.ndim(dn) else np.full(n, dn))
    lp = np.zeros(n)
    alive = np.ones(n, bool)
    etype = np.full(n, 2, np.int8)
    eday = Hn.astype(np.int16).copy()
    ex = np.zeros(n)
    cp = None
    if checkpoints is not None:
        cpj = np.asarray(checkpoints)[j]
        cp = np.full(cpj.shape, np.nan)
    path = {"open": np.empty((n, keep_path)), "high": np.empty((n, keep_path)),
            "close": np.empty((n, keep_path))} if keep_path else None
    for k in range(H):
        x = m + s * rng.standard_normal(n)
        u = rng.random(n)
        hmax = 0.5 * (x + np.sqrt(x * x - 2.0 * s * s * np.log(u)))
        if keep_path and k < keep_path:
            path["open"][:, k] = np.exp(lp)
            path["high"][:, k] = np.exp(lp + hmax)
            path["close"][:, k] = np.exp(lp + x)
        hit = alive & (lp + hmax >= lu)
        etype[hit] = 0
        eday[hit] = k + 1
        ex[hit] = np.exp(lu[hit]) - 1.0
        alive &= ~hit
        lp = lp + x
        st = alive & (lp <= ld)
        etype[st] = 1
        eday[st] = k + 1
        ex[st] = np.exp(lp[st]) - 1.0
        alive &= ~st
        ends = alive & (Hn == k + 1)
        ex[ends] = np.exp(lp[ends]) - 1.0
        alive &= ~ends
        if cp is not None:
            at = cpj == k + 1
            if at.any():
                r_, c_ = np.nonzero(at)
                cp[r_, c_] = np.exp(lp[r_])
    return {"etype": etype, "eday": eday, "ret": ex, "cp": cp, "path": path}


def p_x3(sd: float, mu_log: float, a: float) -> float:
    """B1's closed-form P(next session's low <= prev close x exp(-a)) (bridge minimum, no gap)."""
    from scipy.stats import norm
    if not (np.isfinite(sd) and np.isfinite(a)) or sd <= 0:
        return np.nan
    nu = mu_log - 0.5 * sd * sd
    return float(norm.cdf((-a - nu) / sd) + math.exp(-2.0 * nu * a / (sd * sd)) * norm.cdf((-a + nu) / sd))
