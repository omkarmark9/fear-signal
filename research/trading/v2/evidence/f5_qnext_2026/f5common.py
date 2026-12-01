"""Skeptic helpers (independent of the reviewer's tail-prob/common.py).

Everything here is computed from a checkout of this repository (the runs logged beside these
scripts used a clone at 86c7e82) with data/raw holding dev.parquet and holdout.parquet (sessions
through 2026-11-23). OUT holds the daily series a_2026.py and b_devwf.py save for c_rule.py.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit

W = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(W, *[".."] * 5))     # research/trading/v2/evidence/f5_qnext_2026
sys.path.insert(0, os.path.join(REPO, "src"))
os.chdir(REPO)
OUT = os.environ.get("F5_QNEXT_OUT") or os.path.join(tempfile.gettempdir(), "f5_qnext_2026")
os.makedirs(OUT, exist_ok=True)

from fearsignal import model as mdl, stats  # noqa: E402

LAST_ALLOWED = pd.Timestamp("2026-11-23")


def nw_t(d, lags):
    d = np.asarray(d, float)
    se = stats.newey_west_se_mean(d, lags)
    return float(d.mean()), se, (float(d.mean() / se) if se > 0 else np.nan)


def filt(m, z0, obs):
    """Scoring-model filter (the likelihood P-F5 scores) and its one-step tail forecast for day t."""
    sm = mdl.as_scoring_model(m, z0)
    fr = sm.filter(obs)
    tail = sm.emission.tail_prob(mdl.TAIL_THRESHOLD)
    return fr, fr.pred @ tail


def published_q(m, z0, obs):
    """q for day t as published: compute_signal's q_next made at t-1 (raw-model filter)."""
    sig = mdl.compute_signal(m, obs, None, None, z0)
    T, N = sig.q_next.shape
    return np.vstack([np.full((1, N), np.nan), sig.q_next[:-1]])


def decompose(fr_inc, q_inc, fr_ch, q_ch, obs, day_mask):
    """Exact split of P-F5's daily log-score differential (challenger minus incumbent):
    log p(x) = log P(tail status) + log p(x | tail status).  Per-observation gains with NW(10) t,
    exactly as pipeline.challenger_comparison builds its statistic."""
    el = obs.eligible
    y = mdl.tail_event(obs)
    days = day_mask & el.any(axis=1)
    n = el[days].sum(axis=1)

    def binll(q):
        q = np.clip(q, 1e-300, 1 - 1e-16)
        return np.where(el, np.where(y == 1, np.log(q), np.log1p(-q)), 0.0)

    dLS = (fr_ch.logc[days] - fr_inc.logc[days]).sum(axis=1)
    dB = (binll(q_ch)[days] - binll(q_inc)[days]).sum(axis=1)
    dC = dLS - dB
    out = {"n_days": int(days.sum()), "n_obs": int(n.sum())}
    for k, d in (("x_logscore (P-F5 statistic)", dLS), ("  tail-status part", dB), ("  conditional part", dC)):
        g = float(d.sum() / n.sum())
        se = float(stats.newey_west_se_mean(d, 10) * len(d) / n.sum())
        out[k] = {"gain_per_obs": g, "nw10_se": se, "t": g / se if se > 0 else np.nan}
    out["corr_daily(tail part, conditional part)"] = float(np.corrcoef(dB, dC)[0, 1])
    out["corr_daily(tail part, x_logscore)"] = float(np.corrcoef(dB, dLS)[0, 1])
    out["var_share_tail_part"] = float(np.var(dB) / np.var(dLS))
    out["_daily"] = {"dLS": dLS / n, "dB": dB / n, "dC": dC / n, "n": n}
    return out


def logistic(X, y, groups):
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        mu = expit(X @ beta)
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    Hi = np.linalg.inv(H)
    sc = X * (y - expit(X @ beta))[:, None]
    G = pd.DataFrame(sc).groupby(groups).sum().to_numpy()
    return beta, np.sqrt(np.diag(Hi @ (G.T @ G) @ Hi))


def lgt(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def within_day_auc(s, y, day):
    num = den = 0.0
    df = pd.DataFrame({"s": s, "y": y, "d": day})
    for _, g in df.groupby("d"):
        pos = g.y.to_numpy() == 1
        npos, nneg = pos.sum(), (~pos).sum()
        if npos == 0 or nneg == 0:
            continue
        r = g.s.rank().to_numpy()
        a = (r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)
        num += a * npos * nneg
        den += npos * nneg
    return num / den


def q_metrics(qa, qb, y, tt, clim, labels=("S1", "F5")):
    """qa = incumbent, qb = challenger; tt = day index of each row."""
    out = {"n": int(len(y)), "days": int(len(np.unique(tt))), "event_rate": float(y.mean())}
    bc = np.mean((clim - y) ** 2)
    for lab, q in zip(labels, (qa, qb)):
        lq = lgt(q)
        b, se = logistic(np.column_stack([np.ones(len(q)), lq]), y, tt)
        _, gidx = np.unique(tt, return_inverse=True)
        mean = np.bincount(gidx, lq) / np.bincount(gidx)
        bw, sew = logistic(np.column_stack([np.ones(len(q)), mean[gidx], lq - mean[gidx]]), y, gidx)
        out[lab] = {"mean_q": float(q.mean()), "brier": float(np.mean((q - y) ** 2)),
                    "BSS_vs_clim": float(1 - np.mean((q - y) ** 2) / bc),
                    "logloss": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))),
                    "slope": float(b[1]), "slope_se": float(se[1]),
                    "within_slope": float(bw[2]), "between_slope": float(bw[1]),
                    "within_day_auc": float(within_day_auc(q, y, tt))}
    s = pd.Series
    dbr = s((qa - y) ** 2 - (qb - y) ** 2).groupby(tt).mean().to_numpy()       # + = challenger better
    ll = lambda q: -(y * np.log(q) + (1 - y) * np.log1p(-q))
    dll = s(ll(qa) - ll(qb)).groupby(tt).mean().to_numpy()
    for k, d in (("daily_brier_gain", dbr), ("daily_tail_logloss_gain", dll)):
        m, se5, t5 = nw_t(d, 5)
        _, se10, t10 = nw_t(d, 10)
        out[k] = {"mean": m, "t_nw5": t5, "t_nw10": t10}
    out["pooled_brier_gain_rel"] = float(1 - out[labels[1]]["brier"] / out[labels[0]]["brier"])
    return out


def fmt(d, ind=""):
    lines = []
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            lines.append(f"{ind}{k}:")
            lines.append(fmt(v, ind + "  "))
        else:
            lines.append(f"{ind}{k}: {v:.6g}" if isinstance(v, float) else f"{ind}{k}: {v}")
    return "\n".join(lines)
