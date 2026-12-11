"""Walk-forward evaluation of the P model on the owner's exit event (research/edge/PREREG_P.md).

For each origin session t0 (every STEP-th session) and each eligible name: S0 = close of t0, the trade
starts the next session, target 1.20*S0 (session high), stop = a close below 0.85*S0, time exit at the
last session before the next earnings report (capped at HMAX). Forecast probabilities come from the
batched engine with parameters fitted on data through the last session before the origin's year; the
realized outcome comes from the actual bars. Scores: categorical log score and Brier over
{target, stop, time}.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, pmodel, simbatch
from .qmodel import gbm_exit as _gbm_exit


def qmodel_gbm(sd, mu_log, H, rng, n_paths):
    """B1 paths: lognormal closes at daily sd with per-session log drift mu_log (expected gross return)."""
    return _gbm_exit(sd, mu_log, H, rng, UP, DN, n_paths)

HMAX = 63
STEP = 5
MIN_HIST = 250
LAMBDA = 0.05          # equity risk premium per year (fixed prior, not fitted)
BETA_PRIOR_SD = 0.5
UP, DN = 1.20, 0.85
S2_CAP = 50.0          # simulated variance cap, x the name's long-run target (Amendment A1; never binds on 2022-24 data)


@dataclass
class YearFit:
    kind: str
    params: pmodel.VolParams
    s2: np.ndarray          # filtered variance [T+1, N] under these params
    pools: dict
    xs: np.ndarray
    beta: dict
    q: np.ndarray = None    # long-run component [T+1, N] (cgarchx)


def sessions_index(p: pmodel.Panel) -> pd.DatetimeIndex:
    return p.dates


def betas(p: pmodel.Panel, spy_r: pd.Series, fit_start, fit_end) -> dict:
    """Vasicek-shrunk OLS betas vs SPY on non-earnings fit-window days (prior mean 1, sd BETA_PRIOR_SD)."""
    m = spy_r.reindex(p.dates).to_numpy()
    tmask = (p.dates >= fit_start) & (p.dates <= fit_end)
    out = {}
    for j, nm in enumerate(p.names):
        ok = tmask & np.isfinite(p.r[:, j]) & np.isfinite(m) & ~p.earn[:, j]
        if ok.sum() < 60:
            out[nm] = 1.0
            continue
        x, y = m[ok], p.r[ok, j]
        vx = np.var(x)
        bh = np.cov(x, y, bias=True)[0, 1] / vx
        resid = y - y.mean() - bh * (x - x.mean())
        se2 = np.var(resid) / (vx * ok.sum())
        prec = 1 / se2 + 1 / BETA_PRIOR_SD ** 2
        out[nm] = float((bh / se2 + 1.0 / BETA_PRIOR_SD ** 2) / prec)
    return out


def fit_year(p: pmodel.Panel, kind: str, fit_end: pd.Timestamp, spy_r: pd.Series,
             fit_start=data.FIT_START) -> YearFit:
    vp = pmodel.fit(p, kind, fit_start, fit_end)
    tg = np.array([vp.target[n] for n in p.names])
    ra = np.array([vp.rv_ratio[n] for n in p.names])
    s2, q = pmodel.filter_variance(p, kind, vp.a, vp.g, vp.b, tg, ra, None, vp.rho, vp.phi, return_q=True)
    pools = pmodel.standardized_pool(p, s2, fit_start, fit_end)
    xs = np.concatenate([pools[n] for n in p.names if len(pools[n]) >= 100])
    return YearFit(kind, vp, s2, pools, xs, betas(p, spy_r, fit_start, fit_end), q)


def intercept(vp: pmodel.VolParams, name: str) -> float:
    return float(pmodel.intercept(vp.kind, vp.a, vp.g, vp.b, np.array([vp.target[name]]),
                                  np.array([vp.rv_ratio[name]]), vp.rho)[0])


def horizon_for(t0: pd.Timestamp, name: str, cal: pd.DataFrame, sessions: pd.DatetimeIndex) -> int:
    """Sessions from t0+1 through the last session before the next report (BMO: the session before the
    report day; AMC: the report day), capped at HMAX; 0 if that exit session is t0 or earlier."""
    i0 = sessions.get_loc(t0)
    # A report dated on the origin session counts unless it was before the open (its reaction is then
    # already in the origin close): an after-close or untimed report that day gives H = 0 (Amendment A1).
    on_t0 = (cal["report_date"] == t0) & (cal["timing"] != "am")
    c = cal[(cal["ticker"] == name) & ((cal["report_date"] > t0) | on_t0)].sort_values("report_date")
    if c.empty:
        return HMAX
    r = c.iloc[0]
    k = sessions.searchsorted(r["report_date"])          # index of the report day (or next session)
    exit_i = k if (r["timing"] == "pm" and k < len(sessions) and sessions[k] == r["report_date"]) else k - 1
    return int(min(max(exit_i - i0, 0), HMAX))


SEED = 20261211
SIGMA_WINDOW = 126          # model 1's robust scale window (sessions, origin included, next session excluded)
MAD_TO_SIGMA = 1.4826


def sigma_mad(p: pmodel.Panel, i0: int, j: int) -> float:
    r = p.r[max(0, i0 - SIGMA_WINDOW + 1): i0 + 1, j]
    r = r[np.isfinite(r)]
    if len(r) < SIGMA_WINDOW:
        return np.nan
    return float(MAD_TO_SIGMA * np.median(np.abs(r)))


def trailing_vol(p: pmodel.Panel, i0: int, j: int, n: int = 63) -> float:
    """B1's daily volatility: std of the prior n close-to-close log returns, own-earnings days excluded."""
    r = p.r[max(0, i0 - n + 1): i0 + 1, j]
    e = p.earn[max(0, i0 - n + 1): i0 + 1, j]
    r = r[np.isfinite(r) & ~e]
    return float(np.std(r, ddof=1)) if len(r) >= 20 else np.nan


def realized(p: pmodel.Panel, j: int, i0: int, H: int, opens, highs, closes):
    s0 = closes[i0, j]
    for k in range(1, H + 1):
        o, h, c = opens[i0 + k, j], highs[i0 + k, j], closes[i0 + k, j]
        if not np.isfinite(c):
            return None
        if o >= UP * s0:
            return 0, k, o / s0 - 1
        if h >= UP * s0:
            return 0, k, UP - 1
        if c <= DN * s0:
            return 1, k, c / s0 - 1
    return 2, H, closes[i0 + H, j] / s0 - 1


def run(p: pmodel.Panel, opens, highs, closes, fits: dict, origins: list, cal: pd.DataFrame, rf: pd.Series,
        w_xs: float, n_paths: int, seed: int, last_exit: pd.Timestamp) -> pd.DataFrame:
    """fits: {year: YearFit} (fit through the last session before that year). Returns one row per forecast."""
    rows = []
    sessions = p.dates
    for t0 in origins:
        i0 = sessions.get_loc(t0)
        yf = fits[t0.year]
        bp_names, js, Hs, w, s2_0, mu, q0, rat = [], [], [], [], [], [], [], []
        for j, nm in enumerate(p.names):
            hist = np.isfinite(p.r[: i0 + 1, j]).sum()
            if hist < MIN_HIST or len(yf.pools.get(nm, [])) < 100 or not np.isfinite(closes[i0, j]):
                continue
            H = horizon_for(t0, nm, cal, sessions)
            if H < 1 or i0 + H >= len(sessions) or sessions[i0 + H] > last_exit:
                continue
            bp_names.append(nm)
            js.append(j)
            Hs.append(H)
            w.append(intercept(yf.params, nm))
            s2_0.append(yf.s2[i0 + 1, j])
            q0.append(yf.q[i0 + 1, j] if yf.q is not None else yf.s2[i0 + 1, j])
            rat.append(yf.params.rv_ratio[nm])
            r_f = float(rf.asof(t0)) / 100.0 if len(rf) else 0.04
            mu.append(np.log1p(r_f + yf.beta[nm] * LAMBDA) / 252.0)
        if not js:
            continue
        own = [yf.pools[nm] for nm in bp_names]
        bp = simbatch.BatchPools.build(own, yf.xs, w_xs)
        J = len(js)
        jj = np.repeat(np.arange(J), n_paths)
        rng = np.random.default_rng([seed, int(t0.strftime("%Y%m%d"))])
        et, ed, rr, _, low1 = simbatch.simulate_batch(
            bp, jj, yf.kind, yf.params.a, yf.params.g, yf.params.b,
            np.repeat(w, n_paths), np.repeat(s2_0, n_paths), np.repeat(mu, n_paths),
            np.repeat(Hs, n_paths), rng, UP, DN, rho=yf.params.rho, phi=yf.params.phi,
            q_0=np.repeat(q0, n_paths), ratio=np.repeat(rat, n_paths), return_low1=True,
            s2_cap=np.repeat([S2_CAP * yf.params.target[nm] for nm in bp_names], n_paths))
        et = et.reshape(J, n_paths)
        rr = rr.reshape(J, n_paths)
        low1 = low1.reshape(J, n_paths)
        # B1 on the same name-origins (independent stream)
        sd_b1 = np.array([trailing_vol(p, i0, j) for j in js])
        okb = np.isfinite(sd_b1)
        pb1 = np.full((J, 3), np.nan)
        if okb.any():
            pb, _ = qmodel_gbm(sd_b1[okb], np.array(mu)[okb], np.array(Hs)[okb],
                               np.random.default_rng([seed, int(t0.strftime("%Y%m%d")), 1]), n_paths)
            pb1[okb] = pb
        for q, (nm, j, H) in enumerate(zip(bp_names, js, Hs)):
            out = realized(p, j, i0, H, opens, highs, closes)
            if out is None:
                continue
            o_type, o_day, o_ret = out
            pt = [(et[q] == k).mean() for k in range(3)]
            sm = sigma_mad(p, i0, j)
            lo_next = opens[i0 + 1, j] * np.exp(p.dn[i0 + 1, j]) if i0 + 1 < len(sessions) else np.nan
            x3 = (np.log(closes[i0, j] / lo_next) >= 3 * sm) if np.isfinite(sm) and np.isfinite(lo_next) else np.nan
            rows.append({"date": t0, "name": nm, "H": H, "p_target": pt[0], "p_stop": pt[1], "p_time": pt[2],
                         "e_ret": float(rr[q].mean()), "e_ret_stop": float(rr[q][et[q] == 1].mean()) if (et[q] == 1).any() else np.nan,
                         "p_le25": float((rr[q] <= -0.25).mean()), "e_days": float(ed.reshape(J, n_paths)[q].mean()),
                         "sigma_ann": float(np.sqrt(252 * s2_0[q])), "beta": yf.beta[nm],
                         "b1_target": pb1[q, 0], "b1_stop": pb1[q, 1], "b1_time": pb1[q, 2],
                         "sig_mad": sm, "p_x3": float((low1[q] <= np.exp(-3 * sm)).mean()) if np.isfinite(sm) else np.nan,
                         "x3": x3, "outcome": int(o_type), "out_day": int(o_day), "out_ret": float(o_ret)})
    return pd.DataFrame(rows)


def scores(df: pd.DataFrame, floor: float = 1e-4) -> pd.DataFrame:
    P = df[["p_target", "p_stop", "p_time"]].to_numpy()
    P = np.clip(P, floor, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y = np.eye(3)[df["outcome"].to_numpy()]
    df = df.copy()
    df["logscore"] = np.log(np.sum(P * y, axis=1))
    df["brier"] = np.sum((P - y) ** 2, axis=1)
    return df
