"""Weighted Monte Carlo (minimum relative entropy) calibration of simulated paths to option prices.

Avellaneda, Buff, Friedman, Grandchamp, Kruk & Newman (2001), "Weighted Monte Carlo: a new technique for
calibrating asset-pricing models", IJTAF 4(1). Given N simulated paths with equal prior weights and K
instruments with model payoffs G[i, k] (undiscounted, per unit of S0) and market prices c[k] (also
undiscounted, i.e. price / discount factor, per unit of S0), find weights w minimising KL(w || uniform)
subject to sum_i w_i G[i, k] ~= c[k] within a tolerance. The regularised dual is

    min_lambda  log( mean_i exp(lambda . G_i) ) - lambda . c + 0.5 * sum_k (eps_k lambda_k)^2

whose minimiser gives w_i proportional to exp(lambda . G_i); the quadratic term lets prices miss by about
eps_k (half the bid-ask spread), the least-squares-plus-entropy form of the paper's section 4.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class WMCResult:
    weights: np.ndarray
    lam: np.ndarray
    fitted: np.ndarray       # model prices under the weights
    target: np.ndarray
    eps: np.ndarray
    ess: float               # effective sample size / N
    max_abs_err_in_eps: float
    success: bool
    message: str


def calibrate(G: np.ndarray, c: np.ndarray, eps: np.ndarray, maxiter: int = 500) -> WMCResult:
    G = np.asarray(G, float)
    c = np.asarray(c, float)
    eps = np.maximum(np.asarray(eps, float), 1e-6)
    N, K = G.shape
    # center and scale columns for conditioning (the dual is invariant to this up to a reparametrisation)
    mu = G.mean(axis=0)
    sd = G.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Gs = (G - mu) / sd
    cs = (c - mu) / sd
    es = eps / sd

    def f(lam):
        a = Gs @ lam
        m = a.max()
        e = np.exp(a - m)
        Z = e.mean()
        w = e / e.sum()
        val = m + np.log(Z) - lam @ cs + 0.5 * np.sum((es * lam) ** 2)
        grad = Gs.T @ w - cs + es ** 2 * lam
        return val, grad

    res = minimize(f, np.zeros(K), jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-9})
    a = Gs @ res.x
    w = np.exp(a - a.max())
    w /= w.sum()
    fitted = G.T @ w
    ess = 1.0 / (N * np.sum(w ** 2))
    err = np.max(np.abs(fitted - c) / eps) if K else 0.0
    return WMCResult(w, res.x / sd, fitted, c, eps, float(ess), float(err), bool(res.success), str(res.message))
