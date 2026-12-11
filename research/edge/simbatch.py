"""Batched path engine: many names (each with its own pool, variance state, drift and horizon) in one pass.

Identical model to research/edge/sim.py (FHS bars, GARCH-type variance, exact per-sigma drift correction,
the owner's target / closing-stop / pre-earnings time exit), vectorised across names for evaluation runs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sim import SIG_GRID, _log_mean_exp


@dataclass
class BatchPools:
    z: np.ndarray            # [M_total, 4] concatenated own pools, then the cross-name pool at the end
    start: np.ndarray        # [J] offset of name j's own pool
    size: np.ndarray         # [J] size of name j's own pool
    xs_start: int
    xs_size: int
    w_xs: float
    cgf: np.ndarray          # [J, G] log E[exp(sig (g + c))] under name j's mixture

    @classmethod
    def build(cls, own: list, xs: np.ndarray, w_xs: float) -> "BatchPools":
        sizes = np.array([len(o) for o in own])
        start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        z = np.concatenate(own + [xs])
        xs_start = int(sizes.sum())
        a_xs = _log_mean_exp(SIG_GRID[:, None] * (xs[:, 0] + xs[:, 3])[None, :])
        cg = []
        for o in own:
            a = _log_mean_exp(SIG_GRID[:, None] * (o[:, 0] + o[:, 3])[None, :])
            if w_xs <= 0:
                cg.append(a)
            elif w_xs >= 1:
                cg.append(a_xs)
            else:
                cg.append(np.logaddexp(np.log1p(-w_xs) + a, np.log(w_xs) + a_xs))
        return cls(z, start, sizes, xs_start, len(xs), w_xs, np.array(cg))

    def K(self, j: np.ndarray, sig: np.ndarray) -> np.ndarray:
        x = np.log(np.clip(sig, SIG_GRID[0], SIG_GRID[-1]))
        lg = np.log(SIG_GRID)
        pos = np.clip(np.searchsorted(lg, x) - 1, 0, len(lg) - 2)
        t = (x - lg[pos]) / (lg[pos + 1] - lg[pos])
        return self.cgf[j, pos] * (1 - t) + self.cgf[j, pos + 1] * t

    def draw(self, rng: np.random.Generator, j: np.ndarray) -> np.ndarray:
        idx = self.start[j] + (rng.random(len(j)) * self.size[j]).astype(np.int64)
        if self.w_xs > 0:
            use = rng.random(len(j)) < self.w_xs
            idx[use] = self.xs_start + rng.integers(0, self.xs_size, int(use.sum()))
        return self.z[idx]


def simulate_batch(bp: BatchPools, j: np.ndarray, kind: str, a: float, g: float, b: float,
                   w: np.ndarray, s2_0: np.ndarray, mu_d: np.ndarray, horizon: np.ndarray,
                   rng: np.random.Generator, up: float = 1.20, dn: float = 0.85,
                   kappa: np.ndarray | None = None, checkpoints: np.ndarray | None = None,
                   rho: float = 0.0, phi: float = 0.0, q_0: np.ndarray | None = None,
                   ratio: np.ndarray | None = None, return_low1: bool = False,
                   s2_cap: np.ndarray | None = None):
    """One row per path. j: name index into the pools; w, s2_0, mu_d, horizon: per-path arrays.
    kappa: optional [n, Hmax] sigma multipliers (Q runs). checkpoints: optional [n] session index whose
    close is returned (e.g. an option expiry). Returns exit_type (0 target, 1 stop, 2 time), exit_day,
    simple return at exit, and the checkpoint closes (price relative to s0 = 1); with return_low1 also the
    first session's low (relative to s0), for one-session drawdown events. s2_cap: optional per-path cap on
    the simulated variance (and the long-run component), a guard against numerical explosion after
    repeated extreme pool draws (Amendment A1)."""
    n = len(j)
    H = int(horizon.max())
    s2 = s2_0.astype(float).copy()
    q = (s2_0 if q_0 is None else q_0).astype(float).copy()
    ratio = np.ones(n) if ratio is None else ratio
    prev = np.ones(n)
    alive = np.ones(n, dtype=bool)
    etype = np.full(n, 2, dtype=np.int8)
    eday = horizon.astype(np.int16).copy()
    eprice = np.zeros(n)
    low1 = None
    if checkpoints is not None:
        checkpoints = np.asarray(checkpoints)
        if checkpoints.ndim == 1:
            checkpoints = checkpoints[:, None]
        H = max(H, int(checkpoints.max()))
        cp = np.full(checkpoints.shape, np.nan)
    else:
        cp = None
    for k in range(H):
        sig_p = np.sqrt(np.maximum(s2, 1e-10))
        kk = 1.0 if kappa is None else kappa[:, min(k, kappa.shape[1] - 1)]
        sig = sig_p * kk
        z = bp.draw(rng, j)
        gap = sig * z[:, 0] + (mu_d - bp.K(j, sig))
        o = prev * np.exp(gap)
        h = o * np.exp(sig * z[:, 1])
        c = o * np.exp(sig * z[:, 3])
        if k == 0:
            low1 = o * np.exp(sig * z[:, 2])
        hit_o = alive & (o >= up)
        hit_h = alive & ~hit_o & (h >= up)
        eprice[hit_o] = o[hit_o]
        eprice[hit_h] = up
        hit = hit_o | hit_h
        etype[hit] = 0
        eday[hit] = k + 1
        alive &= ~hit
        st = alive & (c <= dn)
        eprice[st] = c[st]
        etype[st] = 1
        eday[st] = k + 1
        alive &= ~st
        ends = alive & (horizon == k + 1)
        eprice[ends] = c[ends]
        alive &= ~ends
        if checkpoints is not None:
            at = checkpoints == k + 1
            if at.any():
                rows, cols = np.nonzero(at)
                cp[rows, cols] = c[rows]
        r = np.log(c / prev) / kk
        gp = gap / kk
        up_, dn_, cl_ = sig_p * z[:, 1], sig_p * z[:, 2], sig_p * z[:, 3]
        rv = gp ** 2 + up_ * (up_ - cl_) + dn_ * (dn_ - cl_)
        neg = (r < 0)
        if kind == "gjr":
            s2 = w + (a + g * neg) * r ** 2 + b * s2
        elif kind == "garchx":
            s2 = w + a * rv + g * neg * r ** 2 + b * s2
        else:
            x = rv / ratio
            qn = np.maximum(w + rho * q + phi * (x - s2), 1e-10)
            s2 = np.maximum(qn + a * (x - q) + g * (neg * r ** 2 - q / 2.0) + b * (s2 - q), 1e-10)
            q = qn
        if s2_cap is not None:
            s2 = np.minimum(s2, s2_cap)
            q = np.minimum(q, s2_cap)
        prev = c
    if return_low1:
        return etype, eday, eprice - 1.0, cp, low1
    return etype, eday, eprice - 1.0, cp
