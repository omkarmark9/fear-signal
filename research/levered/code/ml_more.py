"""M03 (random forests into Merton, Pinelis and Ruppert, https://arxiv.org/abs/2003.00656), M02 (MLP stand-in for the
Deep Momentum Network LSTM, Lim, Zohren and Roberts 2019, https://arxiv.org/abs/1904.04912; inputs as in
https://github.com/kieranjwood/trading-momentum-transformer, read, reimplemented) and M04 (two-state Markov switching,
statsmodels MarkovRegression, Hamilton 1989) on DEV. Usage:
  python -I -B code/ml_more.py <M03|M02|M04|M08> DATA_DIR PAIRS_CSV FEAR_ROOT [M03: trees (default 500) | M04: names or ALL]
Declared shrinkage for the time limit (see results/dev/ml_build_record.json): M03's final run used the pre-registered
500 trees (n_jobs 2; an earlier 100-tree run is kept as a sensitivity); M02 chooses the hidden size and alpha with one
seed, then averages 5 seeds of the chosen configuration; M04 ran on all 131 M-pool names; M08 uses 50 trees, not 200.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import engine as E
import ml_common as U
import ml_paths as MP

SEED = E.SEED


def lagret(C, d):
    return MP.lagret(C, d)


# ------------------------------------------------------------------------------------------------ M03

def run_m03(c, n_trees=500):
    from sklearn.ensemble import RandomForestRegressor
    vid = "M03"
    with np.errstate(divide="ignore", invalid="ignore"):
        pk = np.log(c.H / c.L) ** 2 / (4 * math.log(2))
    feats = {f"ret{d}": lagret(c.C, d) for d in (5, 21, 63, 126, 252)}
    for d in (5, 21, 63):
        feats[f"pvol{d}"] = np.sqrt(pd.DataFrame(pk).rolling(d, min_periods=d).mean().to_numpy(float))
    sma200 = pd.DataFrame(c.C).rolling(200, min_periods=200).mean().to_numpy(float)
    hi252 = pd.DataFrame(c.C).rolling(252, min_periods=252).max().to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats["dist_sma200"] = np.log(c.C / sma200)
        feats["dd252"] = c.C / hi252 - 1.0
    for t in ("QQQ", "SMH"):
        cc = c.mkt[t]["C"]
        for d in (21, 63):
            x = np.full(c.n, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                x[d:] = np.log(cc[d:] / cc[:-d])
            feats[f"{t}_ret{d}"] = x
    vl = np.full(c.n, np.nan); vl[1:] = c.vix[:-1]
    vch = np.full(c.n, np.nan); vch[22:] = c.vix[21:-1] - c.vix[:-22]
    feats["vix_lag"], feats["vix_ch21"] = vl, vch
    y_ret = U.fwd_logret(c, 21)
    y_vol = np.sqrt(U.fwd_mean_rv(c, 21))
    out = {}
    for tgt, y in (("ret", y_ret), ("vol", y_vol)):
        df, fcols = U.to_long(c, feats, y)
        U.log(f"M03 {tgt} long frame {df.shape}")

        def fp(Xf, yf, Xv, yv, Xp):
            best = (np.inf, None, None)
            for leaf in (50, 200, 1000):
                m = RandomForestRegressor(n_estimators=n_trees, max_features=1 / 3, min_samples_leaf=leaf,
                                          random_state=SEED, n_jobs=2)
                m.fit(Xf, yf)
                mse = float(np.mean((m.predict(Xv) - yv) ** 2))
                if mse < best[0]:
                    best = (mse, leaf, m)
            return best[2].predict(Xp), {"leaf": best[1], "val_mse": best[0], "val_mse_zero": float(np.mean(yv ** 2))}

        res = U.walk_forward(c, df, fcols, 21, fp, f"{vid}-{tgt}")
        out[tgt] = (U.wide(c, res, "pred"), res.attrs["infos"])
    mu21 = out["ret"][0]
    sig = out["vol"][0]
    vhat = 252.0 * sig ** 2
    mhat = 12.0 * mu21 + vhat / 2.0
    e = E.kelly_frontier(mhat, vhat, phi=U.PHI, K2=U.K2)
    e = np.where(np.isfinite(mhat) & np.isfinite(vhat), e, np.nan)
    daily = U.run_policy(c, e, c.monthly, U.BAND)
    summ = U.summarize(c, vid, daily)
    kill = U.r2_kill(c, mu21, 21)
    frames = {"targets": U.targets_frame(c, vid, e, c.monthly, mhat, vhat),
              "forecasts": U.forecasts_frame(c, vid, mu21, sig ** 2 * 21, 21)}
    meta = {"pool": "M", "refits_ret": out["ret"][1], "refits_vol": out["vol"][1], "kill": kill,
            "deviation": (f"n_estimators {n_trees} instead of 500 (time limit); " if n_trees != 500 else "none on trees; ") +
                         "n_jobs 2 (no effect on results)"}
    U.write_outputs(c, vid, daily, summ, frames, meta, {"kill": kill, "refits_ret": out["ret"][1],
                                                         "refits_vol": out["vol"][1], "deviation": meta["deviation"]})


# ------------------------------------------------------------------------------------------------ M02

def dmn_inputs(c):
    rs = np.column_stack([c.panel.stock_returns(t) for t in c.names])
    R = pd.DataFrame(rs)
    sig = R.ewm(span=60, min_periods=60).std().to_numpy(float)          # daily sigma_t
    P = pd.DataFrame(c.C)
    feats = {}
    for k in (1, 21, 63, 126, 252):
        with np.errstate(divide="ignore", invalid="ignore"):
            feats[f"r{k}"] = (c.C / P.shift(k).to_numpy(float) - 1.0) / (sig * math.sqrt(k))
    for s, l in ((8, 24), (16, 48), (32, 96)):
        macd = P.ewm(halflife=math.log(0.5) / math.log(1 - 1 / s), adjust=False).mean() - \
            P.ewm(halflife=math.log(0.5) / math.log(1 - 1 / l), adjust=False).mean()
        q = macd / P.rolling(63, min_periods=63).std()
        feats[f"macd{s}_{l}"] = (q / q.rolling(252, min_periods=252).std()).to_numpy(float)
    for lag in range(63):
        a = np.full_like(rs, np.nan)
        a[lag:] = rs[:len(rs) - lag] if lag else rs
        with np.errstate(divide="ignore", invalid="ignore"):
            feats[f"lag{lag}"] = a / sig
    return feats, sig


def run_m02(c):
    from sklearn.neural_network import MLPRegressor
    vid = "M02"
    feats, sig = dmn_inputs(c)
    y = U.fwd_logret(c, 5) / (sig * math.sqrt(5))
    df, fcols = U.to_long(c, feats, y)
    U.log(f"M02 long frame {df.shape}")

    def train(Xf, yf, Xv, yv, H, alpha, seed, max_ep=200, patience=10):
        m = MLPRegressor(hidden_layer_sizes=(H,), activation="tanh", solver="adam", alpha=alpha, random_state=seed,
                         batch_size=200, learning_rate_init=1e-3)
        best, best_m, bad = np.inf, None, 0
        for ep in range(max_ep):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.partial_fit(Xf, yf)
            mse = float(np.mean((m.predict(Xv) - yv) ** 2))
            if mse < best - 1e-12:
                best, best_m, bad = mse, copy.deepcopy(m), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        return best, best_m

    def fp(Xf, yf, Xv, yv, Xp):
        best = (np.inf, None, None)
        for H in (5, 10, 20):
            for alpha in (1e-4, 1e-3, 1e-2):
                mse, _ = train(Xf, yf, Xv, yv, H, alpha, SEED)
                if mse < best[0]:
                    best = (mse, H, alpha)
        preds = []
        for s in range(5):
            _, m = train(Xf, yf, Xv, yv, best[1], best[2], SEED + s)
            preds.append(m.predict(Xp))
        return np.mean(preds, axis=0), {"H": best[1], "alpha": best[2], "val_mse": best[0],
                                        "val_mse_zero": float(np.mean(yv ** 2))}

    res = U.walk_forward(c, df, fcols, 5, fp, vid, val_sessions=None, val_frac=0.10)
    z = U.wide(c, res, "pred")
    mu5 = z * sig * math.sqrt(5)
    MP.finish_return_model(c, vid, mu5, 5, c.weekly, res, extra_meta={
        "deviations": ["MLP in place of the LSTM", "hyper-parameters chosen with one seed, then 5 seeds averaged",
                       "forecast-then-Kelly in place of the Sharpe-ratio loss"]})


# ------------------------------------------------------------------------------------------------ M04

def run_m04(c, names):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    vid = "M04"
    n, k = c.C.shape
    mhat = np.full((n, k), np.nan)
    vhat = np.full((n, k), np.nan)
    infos = []
    for t in names:
        j = c.names.index(t)
        x = 100.0 * c.r[:, j]
        for q, r in enumerate(c.refits):
            nxt = c.refits[q + 1] if q + 1 < len(c.refits) else c.last + 1
            idx = np.arange(n)
            tr = np.isfinite(x) & E.train_mask(idx, r, 1)
            if tr.sum() < 250:
                continue
            t0 = time.time()
            first = int(np.flatnonzero(np.isfinite(x))[0])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    xs = x[first:][np.isfinite(x[first:])]
                    ntr = int(tr.sum())
                    mod = MarkovRegression(xs[:ntr], k_regimes=2, trend="c", switching_variance=True)
                    np.random.seed(SEED)
                    fit = mod.fit(search_reps=10, disp=False)
                    end = min(nxt, c.last + 1)
                    valid_idx = np.flatnonzero(np.isfinite(x[:end]))
                    xx = x[valid_idx]
                    mod2 = MarkovRegression(xx, k_regimes=2, trend="c", switching_variance=True)
                    f2 = mod2.filter(fit.params)
                    pf = np.asarray(f2.filtered_marginal_probabilities)
                    Pm = np.asarray(mod2.regime_transition_matrix(fit.params))[:, :, 0]   # P[i, j] = Pr(S_t=i | S_t-1=j)
                    pr = fit.params
                    names_p = list(mod.param_names)
                    mu_k = np.array([pr[names_p.index(f"const[{s}]")] for s in (0, 1)])
                    s2_k = np.array([pr[names_p.index(f"sigma2[{s}]")] for s in (0, 1)])
                    nxt_p = pf @ Pm.T          # one-step state forecast p_{t+1|t} = P p_{t|t}
                    mu = nxt_p @ mu_k
                    var = nxt_p @ (s2_k + mu_k ** 2) - mu ** 2
                    for pos, ii in enumerate(valid_idx):
                        if r <= ii < end:
                            vhat[ii, j] = 252.0 * var[pos] / 1e4
                            mhat[ii, j] = 252.0 * mu[pos] / 100.0 + vhat[ii, j] / 2.0
                infos.append({"ticker": t, "refit_close": int(r), "mu_k": mu_k.tolist(), "sigma2_k": s2_k.tolist(),
                              "secs": round(time.time() - t0, 2)})
            except Exception as ex:
                infos.append({"ticker": t, "refit_close": int(r), "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
        U.log(f"M04 {t} done")
    e = E.kelly_frontier(mhat, vhat, phi=U.PHI, K2=U.K2)
    e = np.where(np.isfinite(mhat) & np.isfinite(vhat), e, np.nan)
    # coverage: only the names that were run (the benchmarks are recomputed on the same runs)
    covered = [t for t in names if np.isfinite(mhat[:, c.names.index(t)]).any()]
    c.runs = {t: c.runs[t] for t in covered}
    if hasattr(c, "_bench"):
        del c._bench
    daily = U.run_policy(c, e, c.weekly, U.BAND)
    summ = U.summarize(c, vid, daily)
    y1 = U.fwd_logret(c, 1)
    ok = np.isfinite(mhat) & np.isfinite(y1)
    ok[:c.i_open] = False
    sc = {"implied_m_hat_daily_r2_vs_zero": float(1 - np.sum((y1[ok] - (mhat[ok] - vhat[ok] / 2) / 252) ** 2) /
                                                   np.sum(y1[ok] ** 2)) if ok.any() else None,
          "n": int(ok.sum()), "note": "reported, not a kill criterion (PREREG 6)"}
    frames = {"targets": U.targets_frame(c, vid, e, c.weekly, mhat, vhat),
              "forecasts": U.forecasts_frame(c, vid, (mhat - vhat / 2) / 252.0, vhat / 252.0, 1)}
    meta = {"pool": "M", "names_run": names, "coverage": f"{len(names)} of {len(c.runs)} M-pool names",
            "refits": infos, "m_hat_score": sc}
    U.write_outputs(c, vid, daily, summ, frames, meta, {"names_run": names, "coverage": meta["coverage"],
                                                         "m_hat_score": sc, "refit_count": len(infos)})


def main(argv):
    vid, data_dir, pairs, fear = argv[1:5]
    t0 = time.time()
    c = U.setup(data_dir, pairs, fear)
    if vid == "M03":
        run_m03(c, n_trees=int(argv[5]) if len(argv) > 5 else 500)
    elif vid == "M02":
        run_m02(c)
    elif vid == "M08":
        run_m08(c)
    elif vid == "M04":
        names = argv[5].split(",") if len(argv) > 5 and argv[5] != "ALL" else \
            ["MU", "NVDA", "TSM", "CRDO", "ALAB"] + [t for t in c.names if t not in ("MU", "NVDA", "TSM", "CRDO", "ALAB")]
        names = [t for t in names if t in c.names and t in c.runs]
        run_m04(c, names)
    U.log(f"{vid} done in {time.time() - t0:.0f}s")



# ------------------------------------------------------------------------------------------------ M08

def run_m08(c, n_trees=50, n_iter=10, gamma=0.9):
    """Fitted Q-iteration (Ernst, Geurts and Wehenkel 2005, https://www.jmlr.org/papers/v6/ernst05a.html) with
    extra-trees; weekly actions e in {0 cash, 1 stock, 2 fund}; reward = the 5-session log growth of the action's holding
    (frontier: e=2 is all fund) plus log(1 - switching cost from the previous action); state = M02's 8 DMN inputs, log
    HAR v_hat (pooled walk-forward, refits from every DEV block with >= 250 training sessions), one-hot previous action;
    all 9 (previous action, action) transitions per (name, weekly session) in the training window (train_mask, h = 5).
    Declared shrink for the time limit: 50 trees instead of 200."""
    from sklearn.ensemble import ExtraTreesRegressor
    vid = "M08"
    feats, sig = dmn_inputs(c)
    keys = ["r1", "r21", "r63", "r126", "r252", "macd8_24", "macd16_48", "macd32_96"]
    rv = pd.DataFrame(c.rv, index=c.cal, columns=c.names)
    har_all = E.har_walkforward(rv, E.refit_schedule(c.bl, 0)).to_numpy(float)
    S = np.stack([feats[k] for k in keys] + [np.log(har_all)], axis=2)       # n x k x 9
    n, k = c.C.shape
    okS = np.isfinite(S).all(2)
    g1 = U.fwd_logret(c, 5)
    g2 = np.full((n, k), np.nan)
    for j, t in enumerate(c.names):
        rf, act, _ = E.fund_returns(c.panel, c.pairs, t, c.fmap.get(t), 2.0, E.SYN_COST[2.0])
        lr = np.log1p(np.maximum(rf, -0.999999))
        lr[~np.isfinite(c.r[:, j])] = np.nan
        s = pd.Series(lr)
        g2[:, j] = s[::-1].rolling(5, min_periods=5).sum()[::-1].shift(-1).to_numpy()
    G = np.stack([np.zeros((n, k)), g1, g2], axis=2)
    W = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (0.0, 1.0)}
    SW = np.zeros((3, 3))
    for p in range(3):
        for a in range(3):
            SW[p, a] = math.log(1 - (abs(W[a][0] - W[p][0]) * E.COST["stock"] + abs(W[a][1] - W[p][1]) * E.COST["fund"]))
    grid = np.zeros(n, bool)
    grid[c.i_open % 5::5] = True                 # the weekly grid extended backwards (training sessions)
    eye = np.eye(3)

    def design(Sx, prev, act):
        return np.hstack([Sx, eye[prev], eye[act]])

    models = {}
    infos = []
    for q, r in enumerate(c.refits):
        t0 = time.time()
        tt = np.flatnonzero(grid & E.train_mask(np.arange(n), r, 5))
        tt = tt[tt + 5 < n]
        rows_s, rows_s2, rows_g = [], [], []
        for t in tt:
            ok = okS[t] & okS[t + 5] & np.isfinite(G[t]).all(1)
            if ok.any():
                rows_s.append(S[t, ok]); rows_s2.append(S[t + 5, ok]); rows_g.append(G[t, ok])
        if not rows_s:
            continue
        Xs = np.vstack(rows_s); Xs2 = np.vstack(rows_s2); Gt = np.vstack(rows_g)
        span = len(tt) * 5
        if span < 250:
            U.log(f"M08 refit {r}: span {span} < 250, skipped")
            continue
        m_ = len(Xs)
        P = np.repeat(np.arange(3), 3)
        A = np.tile(np.arange(3), 3)
        X = np.vstack([design(Xs, np.full(m_, p, int), np.full(m_, a, int)) for p, a in zip(P, A)])
        R = np.concatenate([Gt[:, a] + SW[p, a] for p, a in zip(P, A)])
        Xn = {a: [design(Xs2, np.full(m_, a, int), np.full(m_, a2, int)) for a2 in range(3)] for a in range(3)}
        Qm = None
        for it in range(n_iter):
            if Qm is None:
                y = R
            else:
                vmax = {a: np.max(np.column_stack([Qm.predict(Xn[a][a2]) for a2 in range(3)]), axis=1) for a in range(3)}
                y = R + gamma * np.concatenate([vmax[a] for p, a in zip(P, A)])
            Qm = ExtraTreesRegressor(n_estimators=n_trees, min_samples_leaf=50, max_features=1.0,
                                     random_state=SEED, n_jobs=2).fit(X, y)
        models[r] = Qm
        info = {"refit_close": int(r), "refit_date": str(c.cal[r].date()), "transitions": int(len(X)),
                "weekly_sessions": int(len(tt)), "secs": round(time.time() - t0, 1)}
        infos.append(info)
        U.log(f"M08 refit {q + 1}/{len(c.refits)} {info}")
    refs = sorted(models)
    e = np.full((n, k), np.nan)
    # greedy policy, batched across names per decision session: decisions at each run's opening close and on the
    # weekly grid inside the run; the previous action starts at 0 (cash) at each run opening
    dec = {}
    for j, t in enumerate(c.names):
        for ri, (i0, i1) in enumerate(c.runs.get(t, [])):
            for d in [i0] + [x for x in np.flatnonzero(c.weekly) if i0 < x < i1]:
                dec.setdefault(int(d), []).append((j, ri))
    prev = {}
    for d in sorted(dec):
        rr = [x for x in refs if x <= d]
        if not rr:
            continue
        Qm = models[rr[-1]]
        js = [(j, ri) for (j, ri) in dec[d] if okS[d, j]]
        if not js:
            continue
        jj = np.array([j for j, _ in js])
        pv = np.array([prev.get((j, ri), 0) for j, ri in js], int)
        qv = np.column_stack([Qm.predict(design(S[d, jj], pv, np.full(len(jj), a, int))) for a in range(3)])
        act = np.argmax(qv, axis=1)
        for (j, ri), a in zip(js, act):
            e[d, j] = float(a)
            prev[(j, ri)] = int(a)
    daily = U.run_policy(c, e, c.weekly, 0.0)
    summ = U.summarize(c, vid, daily)
    frames = {"targets": U.targets_frame(c, vid, e, c.weekly)}
    meta = {"pool": "M", "refits": infos, "deviation": f"ExtraTrees n_estimators {n_trees} instead of 200 (time limit)"}
    U.write_outputs(c, vid, daily, summ, frames, meta, {"refits": infos, "deviation": meta["deviation"]})


if __name__ == "__main__":
    main(sys.argv)
