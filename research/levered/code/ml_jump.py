"""M05 / M06: statistical jump model (Shu, Yu and Mulvey 2024, https://arxiv.org/abs/2402.05272; method as described
in the paper and the jump-models repository README, https://github.com/Yizhan-Oliver-Shu/jump-models; reimplemented,
no downloaded code executed).

Model: minimize sum_t 0.5 ||x_t - theta_{s_t}||^2 + lambda * #switches (K = 2), coordinate descent (Viterbi with
backtracking for the states given the centroids; centroids = state means), n_init 10 (k-means++), max_iter 1000,
tol 1e-8; pooled centroids across names; states ordered by mean daily simple return (state 1 = bull).
Features (config): DD10 = sqrt(EWM_hl10(min(r,0)^2)); SR20 = EWM_hl20(r)/sqrt(EWM_hl20(min(r,0)^2)); SR60 likewise;
standardized with the training mean and sd. Inference: the online forward dynamic program (no backtracking) from each
name's first feature session through t. lambda chosen at each refit from {0,5,15,35,70,150} by the trailing (<= 504
sessions of the training window) pooled Sharpe of the 0/1 rule with a one-day delay and 5 bp per side.
M05: e = kelly_frontier(252 x training mean daily return of the state, HAR v_hat), daily, band 0.10, one-day delay.
M06: e = 1 (bull) / 0 (bear), one-day delay, daily.
Usage: python -I -B code/ml_jump.py DATA_DIR PAIRS_CSV FEAR_ROOT
"""
from __future__ import annotations
import os, sys, time, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import engine as E
import ml_common as U

LAMS = [0, 5, 15, 35, 70, 150]


def jm_features(c):
    rs = np.column_stack([c.panel.stock_returns(t) for t in c.names])
    R = pd.DataFrame(rs)
    neg2 = R.clip(upper=0) ** 2
    dd10 = np.sqrt(neg2.ewm(halflife=10, min_periods=10).mean())
    out = [dd10.to_numpy(float)]
    for hl in (20, 60):
        m = R.ewm(halflife=hl, min_periods=hl).mean()
        d = np.sqrt(neg2.ewm(halflife=hl, min_periods=hl).mean())
        out.append((m / d).to_numpy(float))
    X = np.stack(out, axis=2)               # n x k x 3
    X[~np.isfinite(X)] = np.nan
    return X, rs


def viterbi(X, valid, theta, lam):
    """Batch over names. X n x k x 3 (standardized), valid n x k. Returns states n x k (backtracked) and the objective."""
    n, k, _ = X.shape
    cost = 0.5 * ((X[:, :, None, :] - theta[None, None, :, :]) ** 2).sum(-1)   # n x k x 2
    cost = np.where(valid[:, :, None], cost, 0.0)
    V = np.zeros((k, 2)); ptr = np.zeros((n, k, 2), np.int8)
    V[:] = cost[0]
    for t in range(1, n):
        mn = V.min(1, keepdims=True); am = V.argmin(1)
        sw = mn + lam
        stay = V <= sw
        ptr[t] = np.where(stay, np.array([0, 1])[None, :], am[:, None])
        V = cost[t] + np.where(stay, V, sw)
        V -= V.min(1, keepdims=True) * 0  # keep absolute objective
    s = np.zeros((n, k), np.int8)
    s[-1] = V.argmin(1)
    obj = float(V.min(1).sum())
    for t in range(n - 1, 0, -1):
        s[t - 1] = ptr[t, np.arange(k), s[t]]
    return s, obj


def online_states(X, valid, theta, lam):
    n, k, _ = X.shape
    cost = 0.5 * ((X[:, :, None, :] - theta[None, None, :, :]) ** 2).sum(-1)
    cost = np.where(valid[:, :, None], cost, 0.0)
    V = cost[0].copy()
    s = np.full((n, k), -1, np.int8)
    s[0] = np.where(valid[0], V.argmin(1), -1)
    for t in range(1, n):
        mn = V.min(1, keepdims=True)
        V = cost[t] + np.minimum(V, mn + lam)
        V -= V.min(1, keepdims=True)
        s[t] = np.where(valid[t], V.argmin(1), -1)
    return s


def fit_jm(X, valid, lam, rng, n_init=10, max_iter=1000, tol=1e-8):
    pts = X[valid]
    best = (np.inf, None, None)
    for _ in range(n_init):
        c0 = pts[rng.integers(len(pts))]
        d2 = ((pts - c0) ** 2).sum(1)
        c1 = pts[rng.choice(len(pts), p=d2 / d2.sum())]
        theta = np.vstack([c0, c1])
        prev = np.inf
        for it in range(max_iter):
            s, obj = viterbi(X, valid, theta, lam)
            sv = s[valid]
            for kk in (0, 1):
                if (sv == kk).any():
                    theta[kk] = pts[sv == kk].mean(0)
            if prev - obj <= tol * max(1.0, abs(prev)):
                break
            prev = obj
        s, obj = viterbi(X, valid, theta, lam)
        if obj < best[0]:
            best = (obj, theta.copy(), s.copy())
    return best


def run(c):
    X0, rs = jm_features(c)
    n, k = c.C.shape
    har = U.har_vhat(c)
    st_all = np.full((n, k), -1, np.int8)
    m_state = np.full((n, k), np.nan)
    infos = []
    rng = np.random.default_rng(E.SEED)
    for q, r in enumerate(c.refits):
        nxt = c.refits[q + 1] if q + 1 < len(c.refits) else c.last + 1
        t0 = time.time()
        idx = np.arange(n)
        trm = E.train_mask(idx, r, 1)               # state and next-day return known through r - 5
        tr_last = int(idx[trm].max())
        fin = np.isfinite(X0).all(2)
        trv = fin & trm[:, None]
        mu, sd = X0[trv].mean(0), X0[trv].std(0)
        Xs = (X0 - mu) / sd
        Xs = np.where(np.isfinite(Xs), Xs, 0.0)
        Xtr = Xs[:tr_last + 1]; vtr = trv[:tr_last + 1]
        # lambda choice: trailing <= 504 sessions of the training window, online states, 0/1 rule, one-day delay, 5 bp
        lo = max(0, tr_last - 503)
        scores, fits = {}, {}
        for lam in LAMS:
            obj, theta, s_in = fit_jm(Xtr, vtr, float(lam), rng)
            # order states by mean daily simple return of the in-sample states
            rr = rs[:tr_last + 1]
            mret = [np.nanmean(rr[vtr & (s_in == kk)]) if (vtr & (s_in == kk)).any() else -np.inf for kk in (0, 1)]
            bull = int(np.argmax(mret))
            on = online_states(Xtr, vtr, theta, float(lam))
            pos = (on == bull).astype(float); pos[on < 0] = np.nan
            pos_d = np.full_like(pos, np.nan); pos_d[1:] = pos[:-1]          # one-day delay
            # pos_d[t] = position taken at close t (state of close t-1); it earns r_{t+1}; 5 bp per side on changes
            ret = np.full_like(pos, np.nan); ret[1:] = pos_d[:-1] * rr[1:]
            ch = np.zeros_like(pos); ch[1:] = np.abs(np.diff(np.nan_to_num(pos_d), axis=0))[:-0 or None] * 0.0005
            ch = np.zeros_like(pos); ch[1:] = np.abs(np.nan_to_num(pos_d[:-1]) - np.nan_to_num(np.vstack([np.zeros((1, pos_d.shape[1])), pos_d[:-2]]))) * 0.0005
            net = ret - ch
            seg = net[lo + 2: tr_last + 1]
            daily = np.nanmean(seg, axis=1)
            daily = daily[np.isfinite(daily)]
            sh = float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)) if len(daily) > 2 and daily.std() > 0 else -np.inf
            scores[lam] = sh
            fits[lam] = (theta, bull, mret, obj)
        lam = max(LAMS, key=lambda L: scores[L])
        theta, bull, mret, obj = fits[lam]
        on = online_states(Xs, fin, theta, float(lam))     # causal online states for every session
        seg = slice(r, min(nxt, c.last + 1))
        st_all[seg] = np.where(on[seg] < 0, -1, (on[seg] == bull).astype(np.int8))
        mstate = {1: mret[bull] * 252.0, 0: mret[1 - bull] * 252.0}
        m_state[seg] = np.where(st_all[seg] == 1, mstate[1], np.where(st_all[seg] == 0, mstate[0], np.nan))
        info = {"refit_close": int(r), "refit_date": str(c.cal[r].date()), "lambda": lam,
                "sharpe_by_lambda": {str(k_): round(v, 3) for k_, v in scores.items()},
                "state_mean_annual": {"bull": float(mstate[1]), "bear": float(mstate[0])},
                "share_bull_pred": float(np.mean(st_all[seg][st_all[seg] >= 0] == 1)) if (st_all[seg] >= 0).any() else None,
                "secs": round(time.time() - t0, 1)}
        infos.append(info)
        U.log(f"JM refit {q + 1}/{len(c.refits)} {info}")
    # one-day delay: the state inferred at close t acts at close t+1
    bull_d = np.full((n, k), np.nan)
    sd_ = st_all.astype(float); sd_[st_all < 0] = np.nan
    bull_d[1:] = sd_[:-1]
    m_d = np.full((n, k), np.nan); m_d[1:] = m_state[:-1]
    v_d = np.full((n, k), np.nan); v_d[1:] = har[:-1]
    out = {}
    # M05
    e5 = E.kelly_frontier(m_d, v_d, phi=U.PHI, K2=U.K2)
    e5 = np.where(np.isfinite(m_d) & np.isfinite(v_d), e5, np.nan)
    d5 = U.run_policy(c, e5, c.daily, U.BAND)
    s5 = U.summarize(c, "M05", d5)
    # implied m_hat scored (not a kill criterion): R^2 of m_hat/252 for the next-day log return
    y1 = U.fwd_logret(c, 1)
    ok = np.isfinite(m_d) & np.isfinite(y1); ok[:c.i_open] = False
    r2 = float(1 - np.sum((y1[ok] - m_d[ok] / 252.0) ** 2) / np.sum(y1[ok] ** 2)) if ok.any() else float("nan")
    score = {"implied_m_hat_daily_r2_vs_zero": r2, "n": int(ok.sum()), "note": "reported, not a kill criterion (PREREG 6)"}
    fr5 = {"targets": U.targets_frame(c, "M05", e5, c.daily, m_d, v_d),
           "forecasts": U.forecasts_frame(c, "M05", m_d / 252.0, v_d / 252.0, 1)}
    U.write_outputs(c, "M05", d5, s5, fr5, {"pool": "M", "refits": infos, "m_hat_score": score},
                    {"refits": infos, "m_hat_score": score})
    # M06
    e6 = np.where(np.isfinite(bull_d), bull_d, np.nan)
    d6 = U.run_policy(c, e6, c.daily, 0.0)
    s6 = U.summarize(c, "M06", d6)
    fr6 = {"targets": U.targets_frame(c, "M06", e6, c.daily)}
    U.write_outputs(c, "M06", d6, s6, fr6, {"pool": "M", "refits": infos}, {"refits": infos})


if __name__ == "__main__":
    t0 = time.time()
    c = U.setup(sys.argv[1], sys.argv[2], sys.argv[3])
    run(c)
    U.log(f"M05/M06 done in {time.time() - t0:.0f}s")
