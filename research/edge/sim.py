"""Path engine: daily bars from filtered historical simulation (FHS) with GARCH-type volatility clustering.

Each simulated session draws one standardized historical bar z = (gap, high, low, close-from-open)
(own-name pool, mixed with a cross-name pool for tails), scales it by the day's conditional sigma,
shifts the gap so the day's expected price relative is exactly exp(mu_d) under the empirical shape
(a per-sigma cumulant correction), and updates the variance state from the simulated bar.

The owner's exit rules (trade style, Dec 3 2026) are applied on the fly:
  target  : GTC limit at up * S0, filled when the session high reaches it (at the open if it gaps above);
  stop    : a close below dn * S0 -> sold at that close (losses can exceed the stop: gap-through);
  horizon : sold at the close of the last session before the next earnings report.
The same engine serves the Q side (research/edge/qmodel.py) with sigma multiplied by kappa per session and
a risk-neutral drift; weights from option prices are applied afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIG_GRID = np.exp(np.linspace(np.log(1e-3), np.log(0.6), 240))


@dataclass
class Pool:
    own: np.ndarray            # [M, 4] standardized bars of the name
    xs: np.ndarray             # [M2, 4] cross-name standardized bars
    w_xs: float                # probability of drawing from the cross-name pool
    cgf: np.ndarray = field(init=False)

    def __post_init__(self):
        x_own = self.own[:, 0] + self.own[:, 3]
        x_xs = self.xs[:, 0] + self.xs[:, 3]
        # log E[exp(sig * (g + c))] under the mixture, on SIG_GRID (log-sum-exp for stability)
        a = _log_mean_exp(SIG_GRID[:, None] * x_own[None, :])
        b = _log_mean_exp(SIG_GRID[:, None] * x_xs[None, :]) if self.w_xs > 0 else a
        w = self.w_xs
        self.cgf = np.logaddexp(np.log1p(-w) + a, np.log(w) + b) if 0 < w < 1 else (b if w >= 1 else a)

    def K(self, sig: np.ndarray) -> np.ndarray:
        return np.interp(sig, SIG_GRID, self.cgf)

    def draw(self, rng: np.random.Generator, n: int) -> np.ndarray:
        z = self.own[rng.integers(0, len(self.own), n)]
        if self.w_xs > 0:
            use = rng.random(n) < self.w_xs
            k = int(use.sum())
            if k:
                z[use] = self.xs[rng.integers(0, len(self.xs), k)]
        return z


def _log_mean_exp(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.mean(np.exp(x - m), axis=1, keepdims=True)))[:, 0]


@dataclass
class VolState:
    kind: str     # 'gjr' or 'garchx'
    a: float
    g: float
    b: float
    w: float      # intercept (variance targeting)
    s2: float     # conditional variance for the first simulated session


@dataclass
class Rules:
    up: float = 1.20
    dn: float = 0.85
    horizon: int = 21          # sessions, the last one is the time-exit session


@dataclass
class Result:
    exit_type: np.ndarray      # 0 = target, 1 = stop, 2 = time
    exit_day: np.ndarray       # 1-based session index of the exit
    ret: np.ndarray            # simple return at exit
    checkpoints: dict          # session index -> closes [N] (path value, even after exit)
    weights: np.ndarray | None = None

    def probs(self, w: np.ndarray | None = None) -> dict:
        w = self.weights if w is None else w
        w = np.full(len(self.ret), 1.0 / len(self.ret)) if w is None else w / w.sum()
        out = {f"p_{k}": float(np.sum(w[self.exit_type == i])) for i, k in enumerate(("target", "stop", "time"))}
        out["e_ret"] = float(np.sum(w * self.ret))
        stop = self.exit_type == 1
        ws = w[stop].sum()
        out["e_ret_given_stop"] = float(np.sum(w[stop] * self.ret[stop]) / ws) if ws > 0 else float("nan")
        out["p_stop_worse_25"] = float(np.sum(w[stop & (self.ret < -0.25)]))
        out["e_days"] = float(np.sum(w * self.exit_day))
        return out


def simulate(pool: Pool, vs: VolState, rules: Rules, mu_d: float, n: int, rng: np.random.Generator,
             kappa: np.ndarray | None = None, checkpoints=(), first_gap_extra_var: float = 0.0,
             s0: float = 1.0) -> Result:
    """Simulate n paths of `rules.horizon` sessions from price s0 (entry at s0, which is the reference
    for target and stop). kappa[k] multiplies sigma on session k (Q runs). mu_d is the per-session
    expected log price relative (exact under the empirical shape). first_gap_extra_var adds Gaussian
    variance (in sigma^2 units of day 1) to the first gap, for an entry before the close (pm run)."""
    H = rules.horizon
    kappa = np.ones(H) if kappa is None else np.asarray(kappa, float)
    tgt, stp = rules.up * s0, rules.dn * s0
    s2 = np.full(n, vs.s2)
    prev = np.full(n, s0)
    alive = np.ones(n, dtype=bool)
    etype = np.full(n, 2, dtype=np.int8)
    eday = np.full(n, H, dtype=np.int16)
    eprice = np.zeros(n)
    cps = {int(k): None for k in checkpoints}
    for k in range(H):
        sig_p = np.sqrt(s2)
        sig = sig_p * kappa[k]
        z = pool.draw(rng, n)
        shift = mu_d - pool.K(sig)
        gap = sig * z[:, 0] + shift
        if k == 0 and first_gap_extra_var > 0:
            gap = gap + rng.standard_normal(n) * sig * np.sqrt(first_gap_extra_var) \
                  - 0.5 * first_gap_extra_var * sig ** 2
        o = prev * np.exp(gap)
        h = o * np.exp(sig * z[:, 1])
        lo = o * np.exp(sig * z[:, 2])
        c = o * np.exp(sig * z[:, 3])
        # target (GTC limit): fills at the open if it gaps through, else at the limit when the high reaches it
        hit_o = alive & (o >= tgt)
        hit_h = alive & ~hit_o & (h >= tgt)
        eprice[hit_o] = o[hit_o]
        eprice[hit_h] = tgt
        hit = hit_o | hit_h
        etype[hit] = 0
        eday[hit] = k + 1
        alive &= ~hit
        # stop on the close
        st = alive & (c < stp)
        eprice[st] = c[st]
        etype[st] = 1
        eday[st] = k + 1
        alive &= ~st
        if (k + 1) in cps:
            cps[k + 1] = c.copy()
        # variance update on the P scale (the state is measure-independent; kappa only scales the bar)
        r = np.log(c / prev) / kappa[k]
        if vs.kind == "gjr":
            shock = (vs.a + vs.g * (r < 0)) * r ** 2
        else:
            gp, up_, dn_, cp = gap / kappa[k], sig_p * z[:, 1], sig_p * z[:, 2], sig_p * z[:, 3]
            rv = gp ** 2 + up_ * (up_ - cp) + dn_ * (dn_ - cp)
            shock = vs.a * rv + vs.g * (r < 0) * r ** 2
        s2 = vs.w + shock + vs.b * s2
        prev = c
    eprice[alive] = prev[alive]
    ret = eprice / s0 - 1.0
    return Result(etype, eday, ret, cps)
