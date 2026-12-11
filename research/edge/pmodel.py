"""Real-world (P) volatility models for daily bars: pooled dynamics, per-name variance targeting.

Three candidate recursions (pre-registered in research/edge/PREREG_P.md):
  gjr    : s2[t+1] = w_i + (a + g*1[r_t<0]) * r_t^2 + b * s2[t]
  garchx : s2[t+1] = w_i + a * rv_t + g*1[r_t<0] * r_t^2 + b * s2[t]   (rv = overnight^2 + Rogers-Satchell)
  cgarchx: Engle-Lee component model with the realized measure x_t = rv_t / ratio_i (r^2 units):
           q[t+1]  = w_i + rho * q[t] + phi * (x_t - s2[t])                 (long-run component)
           s2[t+1] = q[t+1] + a * (x_t - q[t]) + g * (1[r_t<0] r_t^2 - q[t]/2) + b * (s2[t] - q[t])
Dynamics (a, g, b) are common to all names (pooled Gaussian QML); each name's intercept w_i comes from
variance targeting on its own fit-window history, shrunk toward the cross-section for short histories.
Own-earnings reaction days are neutral in the recursion (the shock is replaced by its expectation), and
are excluded from the likelihood: the trade horizons this model serves end before the next report.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore", message="Mean of empty slice")

SHRINK_DAYS = 60.0   # prior weight (in days) of the cross-sectional variance in each name's target
MIN_DAYS = 40        # a name needs this many valid fit-window days to enter the likelihood


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    names: list
    r: np.ndarray        # close-to-close log return [T, N] (nan where missing)
    rv: np.ndarray       # overnight^2 + RS [T, N]
    g: np.ndarray
    u: np.ndarray
    dn: np.ndarray
    c: np.ndarray
    close: np.ndarray
    earn: np.ndarray     # bool [T, N]: own-earnings reaction day (or report day with unknown timing)


def build_panel(feat: pd.DataFrame, earn_days: pd.DataFrame | None, names=None) -> Panel:
    """feat: output of data.bar_features; earn_days: DataFrame(ticker, date) of reaction days."""
    if names is None:
        names = sorted(feat["ticker"].unique())
    f = feat[feat["ticker"].isin(names)]
    piv = {k: f.pivot(index="date", columns="ticker", values=k).reindex(columns=names)
           for k in ("r", "rv", "g", "u", "dn", "c", "close")}
    dates = piv["r"].index
    earn = np.zeros(piv["r"].shape, dtype=bool)
    if earn_days is not None and len(earn_days):
        e = earn_days[earn_days["ticker"].isin(names)]
        di = dates.get_indexer(pd.to_datetime(e["date"]))
        ni = pd.Index(names).get_indexer(e["ticker"])
        ok = (di >= 0) & (ni >= 0)
        earn[di[ok], ni[ok]] = True
    return Panel(dates, list(names), *(piv[k].to_numpy(float) for k in ("r", "rv", "g", "u", "dn", "c", "close")), earn)


@dataclass
class VolParams:
    kind: str
    a: float
    g: float
    b: float
    target: dict      # name -> long-run daily variance of r (fit window, non-earnings days, shrunk)
    rv_ratio: dict    # name -> E[rv]/E[r^2] on the fit window (garchx targeting)
    fit_start: str
    fit_end: str
    loglik: float = float("nan")
    n_obs: int = 0
    rho: float = 0.0
    phi: float = 0.0

    def to_json(self) -> dict:
        return asdict(self)


def _targets(p: Panel, m: np.ndarray):
    """Per-name targets on the masked fit window, shrunk toward the cross-sectional median."""
    r2 = np.where(m, p.r ** 2, np.nan)
    rv = np.where(m, p.rv, np.nan)
    n = np.sum(m, axis=0).astype(float)
    s2 = np.nanmean(r2, axis=0)
    xs = np.nanmedian(s2[n >= MIN_DAYS]) if np.any(n >= MIN_DAYS) else np.nanmedian(s2)
    s2 = np.where(np.isfinite(s2), s2, xs)
    tgt = (n * s2 + SHRINK_DAYS * xs) / (n + SHRINK_DAYS)
    ratio = np.nanmean(rv, axis=0) / np.nanmean(r2, axis=0)
    xr = np.nanmedian(ratio[n >= MIN_DAYS]) if np.any(n >= MIN_DAYS) else 1.0
    ratio = np.where(np.isfinite(ratio), ratio, xr)
    ratio = (n * ratio + SHRINK_DAYS * xr) / (n + SHRINK_DAYS)
    return tgt, ratio, n


def intercept(kind: str, a: float, g: float, b: float, tgt, ratio, rho: float = 0.0):
    """Variance-targeting intercept(s) so the long-run mean of s2 equals tgt."""
    if kind == "gjr":
        w = tgt * (1.0 - a - g / 2.0 - b)
    elif kind == "garchx":
        w = tgt * (1.0 - b - g / 2.0) - a * ratio * tgt
    else:  # cgarchx: long-run component mean = tgt
        w = tgt * (1.0 - rho)
    return np.maximum(w, 1e-12)


def filter_variance(p: Panel, kind: str, a: float, g: float, b: float, tgt: np.ndarray, ratio: np.ndarray,
                    t_end: int | None = None, rho: float = 0.0, phi: float = 0.0, return_q: bool = False):
    """Conditional variance s2[t] for day t given information through t-1. Returns [T+1, N]
    (the last row is the one-step-ahead forecast after the final day used); with return_q also the
    long-run component q (cgarchx; equals s2's target otherwise)."""
    T, N = p.r.shape
    t_end = T if t_end is None else t_end
    w = intercept(kind, a, g, b, tgt, ratio, rho)
    s2 = np.full((t_end + 1, N), np.nan)
    qq = np.full((t_end + 1, N), np.nan) if return_q else None
    cur = tgt.copy()
    q = tgt.copy()
    started = np.zeros(N, dtype=bool)
    for t in range(t_end):
        rt = p.r[t]
        valid = np.isfinite(rt)
        newly = valid & ~started
        cur = np.where(newly, tgt, cur)
        q = np.where(newly, tgt, q)
        started |= valid
        s2[t] = np.where(started, cur, np.nan)
        if return_q:
            qq[t] = np.where(started, q, np.nan)
        e = p.earn[t] & valid
        r2 = np.where(valid, rt ** 2, cur)
        r2 = np.where(e, cur, r2)
        neg = np.where(valid & ~e, (rt < 0).astype(float), 0.5)
        rvt = np.where(valid & np.isfinite(p.rv[t]), p.rv[t], ratio * cur)
        rvt = np.where(e, ratio * cur, rvt)
        if kind == "gjr":
            nxt = w + (a + g * neg) * r2 + b * cur
            qn = q
        elif kind == "garchx":
            nxt = w + a * rvt + g * neg * r2 + b * cur
            qn = q
        else:
            x = rvt / ratio
            qn = w + rho * q + phi * (x - cur)
            nxt = qn + a * (x - q) + g * (neg * r2 - q / 2.0) + b * (cur - q)
            qn = np.maximum(qn, 1e-10)
            nxt = np.maximum(nxt, 1e-10)
        cur = np.where(valid, nxt, cur)
        q = np.where(valid, qn, q)
    s2[t_end] = np.where(started, cur, np.nan)
    if return_q:
        qq[t_end] = np.where(started, q, np.nan)
        return s2, qq
    return s2


def fit(p: Panel, kind: str, fit_start: pd.Timestamp, fit_end: pd.Timestamp, x0=None) -> VolParams:
    """Pooled Gaussian QML with per-name variance targeting on [fit_start, fit_end]."""
    tmask = (p.dates >= fit_start) & (p.dates <= fit_end)
    t_end = int(np.searchsorted(p.dates, fit_end, side="right"))
    m = tmask[:, None] & np.isfinite(p.r) & ~p.earn
    tgt, ratio, n = _targets(p, m)
    use = n >= MIN_DAYS
    lm = (m & use[None, :])[:t_end]
    med_ratio = float(np.nanmedian(ratio))

    def unpack(theta):
        if kind == "cgarchx":
            a, g, b, rho, phi = theta
        else:
            (a, g, b), rho, phi = theta, 0.0, 0.0
        return a, g, b, rho, phi

    def nll(theta):
        a, g, b, rho, phi = unpack(theta)
        if min(a, g, b, rho, phi) < 0:
            return 1e12
        if kind == "gjr" and a + g / 2 + b >= 0.999:
            return 1e12
        if kind == "garchx" and a * med_ratio + g / 2 + b >= 0.999:
            return 1e12
        if kind == "cgarchx" and (rho >= 0.9995 or a + g / 2 + b >= rho or phi >= 0.2):
            return 1e12
        s2 = filter_variance(p, kind, a, g, b, tgt, ratio, t_end, rho, phi)[:t_end]
        r2 = p.r[:t_end] ** 2
        ll = np.log(s2) + r2 / s2
        return float(np.sum(ll[lm]))

    if x0 is None:
        x0 = {"gjr": (0.05, 0.08, 0.85), "garchx": (0.10, 0.05, 0.80),
              "cgarchx": (0.10, 0.05, 0.75, 0.99, 0.03)}[kind]
    res = minimize(nll, x0=np.array(x0), method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-4, "maxiter": 4000, "maxfev": 4000})
    a, g, b, rho, phi = (float(v) for v in unpack(res.x))
    return VolParams(kind, a, g, b, dict(zip(p.names, map(float, tgt))), dict(zip(p.names, map(float, ratio))),
                     str(fit_start.date()), str(fit_end.date()), -0.5 * float(res.fun), int(lm.sum()), rho, phi)


def standardized_pool(p: Panel, s2: np.ndarray, fit_start, fit_end) -> dict:
    """Per-name arrays of standardized bar vectors z = (g, u, dn, c)/sigma on non-earnings fit-window days."""
    tmask = (p.dates >= fit_start) & (p.dates <= fit_end)
    sig = np.sqrt(s2[: len(p.dates)])
    out = {}
    for j, nm in enumerate(p.names):
        ok = tmask & np.isfinite(p.r[:, j]) & ~p.earn[:, j] & np.isfinite(sig[:, j]) & np.isfinite(p.g[:, j])
        z = np.stack([p.g[ok, j], p.u[ok, j], p.dn[ok, j], p.c[ok, j]], axis=1) / sig[ok, j][:, None]
        out[nm] = z
    return out
