"""Memory-lean path engine for live runs: per-NAME parameters (variance state, drift, horizon, kappa vector,
checkpoints) indexed by each path's name, instead of per-path copies. Same model and update order as
research/edge/simbatch.py (tested equal on identical draws in research/edge/tests_edge.py).

Extra outputs for live use: the first session's low (one-session drawdown events) and, optionally, the
close at every session (for option marks along the path).
"""
from __future__ import annotations

import numpy as np

from .sim import SIG_GRID, _log_mean_exp
from .simbatch import BatchPools

LV_MIN, LV_MAX = 0.2, 5.0
LOG_LV_MIN, LOG_LV_MAX = float(np.log(LV_MIN)), float(np.log(LV_MAX))
_XS_SEG = {}


def add_segment_cgf(bp: BatchPools) -> BatchPools:
    """Attach per-segment cumulants to a pool set (risk-neutral engine, Amendment A4): cgf_g[j] =
    log E[exp(sig g)] (overnight gap) and cgf_c[j] = log E[exp(sig c)] (open to close) under name j's
    own/cross-name mixture, on SIG_GRID. With split=True the simulator shifts the gap by mu - Kg(sig) and the
    whole intraday bar by -Kc(sig), so the open is a martingale given the previous close (with carry) and the
    close is a martingale given the open; a target touched intraday then no longer inherits an intraday drift."""
    if getattr(bp, "cgf_g", None) is not None:
        return bp
    xs = bp.z[bp.xs_start:bp.xs_start + bp.xs_size]
    key = (bp.z.ctypes.data, bp.xs_start, bp.xs_size)
    if key not in _XS_SEG:
        _XS_SEG.clear()
        _XS_SEG[key] = tuple(_log_mean_exp(SIG_GRID[:, None] * xs[:, col][None, :]) for col in (0, 3))
    a_xs = _XS_SEG[key]
    w = bp.w_xs
    out = ([], [])
    for jn in range(len(bp.start)):
        own = bp.z[bp.start[jn]:bp.start[jn] + bp.size[jn]]
        for k, col in enumerate((0, 3)):
            a = _log_mean_exp(SIG_GRID[:, None] * own[:, col][None, :])
            if w <= 0:
                out[k].append(a)
            elif w >= 1:
                out[k].append(a_xs[k])
            else:
                out[k].append(np.logaddexp(np.log1p(-w) + a, np.log(w) + a_xs[k]))
    bp.cgf_g = np.array(out[0])
    bp.cgf_c = np.array(out[1])
    return bp


def pool_subset(bp: BatchPools, idx) -> BatchPools:
    """A view of some names of a pool set (no recomputation), e.g. to calibrate one name with its own random
    numbers so its market odds do not depend on which names share its batch (Amendment A4)."""
    idx = np.atleast_1d(np.asarray(idx, int))
    sub = BatchPools(bp.z, bp.start[idx], bp.size[idx], bp.xs_start, bp.xs_size, bp.w_xs, bp.cgf[idx])
    if getattr(bp, "cgf_g", None) is not None:
        sub.cgf_g = bp.cgf_g[idx]
        sub.cgf_c = bp.cgf_c[idx]
    return sub


def _interp_cgf(cgf: np.ndarray, j: np.ndarray, sig: np.ndarray) -> np.ndarray:
    x = np.log(np.clip(sig, SIG_GRID[0], SIG_GRID[-1]))
    lg = np.log(SIG_GRID)
    pos = np.clip(np.searchsorted(lg, x) - 1, 0, len(lg) - 2)
    t = (x - lg[pos]) / (lg[pos + 1] - lg[pos])
    return cgf[j, pos] * (1 - t) + cgf[j, pos + 1] * t


def simulate(bp: BatchPools, j: np.ndarray, kind: str, prm, w: np.ndarray, s2_0: np.ndarray, q_0: np.ndarray,
             ratio: np.ndarray, mu_d: np.ndarray, horizon: np.ndarray, rng: np.random.Generator,
             up=1.20, dn=0.85, kappa: np.ndarray | None = None,
             checkpoints: np.ndarray | None = None, keep_closes: int = 0, keep_path: int = 0,
             s2_cap: np.ndarray | None = None, lv: tuple | None = None, split: bool = False):
    """j: [n] name index of each path. w, s2_0, q_0, ratio, mu_d, horizon: [J] per name.
    kappa: [J, Hk] sigma multipliers (held flat after Hk). checkpoints: [J, K] session indices (>= 1).
    up, dn: scalars, or [J] per-name barriers (relative to the path's start of 1).
    s2_cap: optional [J] cap on the simulated variance and long-run component (as in simbatch).
    keep_closes: if > 0, also return closes for sessions 1..keep_closes [n, keep_closes].
    keep_path: if > 0, also return opens, highs, lows, closes, and the conditional variance (P scale) and
    long-run component forecast for the next session as of each session's close, for sessions 1..keep_path
    (option marks along the path). The session lows (A10) are computed only for those sessions: no new draws,
    and every other output is unchanged.
    lv: optional (a [J], b [J]) leverage function for the risk-neutral engine (research/edge/qfhs.py): the
    session's volatility is multiplied by L = exp(a x + b x^2), clipped to [LV_MIN, LV_MAX], with x the path's
    log price relative to its forward (log prev close - k mu_d); the GARCH update uses the return divided by
    kappa x L, and the drift correction uses the full volatility, so prices stay martingales.
    split: per-segment drift correction (risk-neutral engine, Amendment A4; needs add_segment_cgf(bp)): the gap
    carries mu - Kg(sig), the intraday bar is shifted by -Kc(sig), and the bar is kept consistent
    (high >= max(open, close), low <= min(open, close)).
    Returns dict: etype [n] (0 target, 1 stop, 2 time), eday [n], ret [n] (simple return at exit),
    cp [n, K] (closes at checkpoints, relative to 1), low1 [n], closes (optional), path (optional)."""
    n = len(j)
    a, g, b, rho, phi = prm.a, prm.g, prm.b, prm.rho, prm.phi
    Hn = horizon[j]
    H = int(horizon.max())
    if checkpoints is not None:
        H = max(H, int(checkpoints.max()))
    if keep_closes:
        H = max(H, keep_closes)
    if keep_path:
        H = max(H, keep_path)
    upj = up[j] if np.ndim(up) else up
    dnj = dn[j] if np.ndim(dn) else dn
    s2 = s2_0[j].astype(float).copy()
    q = q_0[j].astype(float).copy()
    wj, rj, mj = w[j], ratio[j], mu_d[j]
    capj = None if s2_cap is None else s2_cap[j]
    prev = np.ones(n)
    alive = np.ones(n, dtype=bool)
    etype = np.full(n, 2, dtype=np.int8)
    eday = Hn.astype(np.int16).copy()
    eprice = np.zeros(n)
    low1 = None
    cp = None
    if checkpoints is not None:
        cpj = checkpoints[j]
        cp = np.full(cpj.shape, np.nan)
    closes = np.empty((n, keep_closes)) if keep_closes else None
    path = ({"open": np.empty((n, keep_path)), "high": np.empty((n, keep_path)), "low": np.empty((n, keep_path)),
             "close": np.empty((n, keep_path)), "s2": np.empty((n, keep_path)), "q": np.empty((n, keep_path))}
            if keep_path else None)
    if lv is not None:
        la, lb = np.asarray(lv[0], float)[j], np.asarray(lv[1], float)[j]
    for k in range(H):
        sig_p = np.sqrt(np.maximum(s2, 1e-10))
        if kappa is None:
            kk = 1.0
        else:
            kk = kappa[j, min(k, kappa.shape[1] - 1)]
        if lv is not None:
            x = np.log(prev) - mj * k
            kk = kk * np.exp(np.clip(la * x + lb * x * x, LOG_LV_MIN, LOG_LV_MAX))
        sig = sig_p * kk
        z = bp.draw(rng, j)
        if split:
            gap = sig * z[:, 0] + (mj - _interp_cgf(bp.cgf_g, j, sig))
            o = prev * np.exp(gap)
            d = -_interp_cgf(bp.cgf_c, j, sig)
            c = o * np.exp(sig * z[:, 3] + d)
            h = np.maximum(o * np.exp(sig * z[:, 1] + d), np.maximum(o, c))
            if k == 0 or (keep_path and k < keep_path):
                lo = np.minimum(o * np.exp(sig * z[:, 2] + d), np.minimum(o, c))
                if k == 0:
                    low1 = lo
        else:
            gap = sig * z[:, 0] + (mj - bp.K(j, sig))
            o = prev * np.exp(gap)
            h = o * np.exp(sig * z[:, 1])
            c = o * np.exp(sig * z[:, 3])
            if k == 0 or (keep_path and k < keep_path):
                lo = o * np.exp(sig * z[:, 2])
                if k == 0:
                    low1 = lo
        hit_o = alive & (o >= upj)
        hit_h = alive & ~hit_o & (h >= upj)
        eprice[hit_o] = o[hit_o]
        eprice[hit_h] = upj[hit_h] if np.ndim(upj) else upj
        hit = hit_o | hit_h
        etype[hit] = 0
        eday[hit] = k + 1
        alive &= ~hit
        st = alive & (c <= dnj)
        eprice[st] = c[st]
        etype[st] = 1
        eday[st] = k + 1
        alive &= ~st
        ends = alive & (Hn == k + 1)
        eprice[ends] = c[ends]
        alive &= ~ends
        if cp is not None:
            at = cpj == k + 1
            if at.any():
                rows, cols = np.nonzero(at)
                cp[rows, cols] = c[rows]
        if keep_closes and k < keep_closes:
            closes[:, k] = c
        if keep_path and k < keep_path:
            path["open"][:, k] = o
            path["high"][:, k] = h
            path["low"][:, k] = lo         # A10: the session low of the same draw
            path["close"][:, k] = c
        r = np.log(c / prev) / kk
        gp = gap / kk
        up_, dn_, cl_ = sig_p * z[:, 1], sig_p * z[:, 2], sig_p * z[:, 3]
        rv = gp ** 2 + up_ * (up_ - cl_) + dn_ * (dn_ - cl_)
        neg = (r < 0)
        if kind == "gjr":
            s2 = wj + (a + g * neg) * r ** 2 + b * s2
        elif kind == "garchx":
            s2 = wj + a * rv + g * neg * r ** 2 + b * s2
        else:
            x = rv / rj
            qn = np.maximum(wj + rho * q + phi * (x - s2), 1e-10)
            s2 = np.maximum(qn + a * (x - q) + g * (neg * r ** 2 - q / 2.0) + b * (s2 - q), 1e-10)
            q = qn
        if capj is not None:
            s2 = np.minimum(s2, capj)
            q = np.minimum(q, capj)
        if keep_path and k < keep_path:
            path["s2"][:, k] = s2          # forecast for session k+1, made at session k's close
            path["q"][:, k] = q
        prev = c
    return {"etype": etype, "eday": eday, "ret": eprice - 1.0, "cp": cp, "low1": low1, "closes": closes,
            "path": path}
