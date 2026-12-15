"""ML family path variants on DEV (PREREG section 5, M family; config.json variants M01-M09).

Usage (data paths as arguments, -I, nice -n 19):
  python -I -B code/ml_paths.py <M07|M01|M03|M05|M02|M04|M08> DATA_DIR PAIRS_CSV FEAR_ROOT

Sources (methods reimplemented from the papers / repository descriptions; no downloaded code executed):
  M01 qlib LightGBM benchmark on Alpha158: https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM
      features exactly as https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py (Alpha158DL)
  M07 gradient-boosted volatility forecaster (Lund thesis 2025, http://lup.lub.lu.se/student-papers/record/9212648/
      file/9212658.pdf) on HAR inputs (Corsi 2009, https://doi.org/10.1093/jjfinec/nbp001)
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.ensemble import HistGradientBoostingRegressor

import engine as E
import ml_common as U

SEED = E.SEED


def roll_mean(a, d):
    return pd.DataFrame(a).rolling(d, min_periods=d).mean().to_numpy(float)


def lagret(C, d):
    out = np.full_like(C, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[d:] = np.log(C[d:] / C[:-d])
    return out


# ------------------------------------------------------------------------------------------------ M07

def run_m07(c):
    vid = "M07"
    r = c.r
    rvm5, rvm22, rvm63 = roll_mean(c.rv, 5), roll_mean(c.rv, 22), roll_mean(c.rv, 63)
    vl, vch = U.lagged_vix(c)
    q = c.mkt["QQQ"]["rv"]
    q22 = pd.Series(q).rolling(22, min_periods=22).mean().to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats = {"lrv_d": np.log(c.rv), "lrv_5": np.log(rvm5), "lrv_22": np.log(rvm22), "lrv_63": np.log(rvm63),
                 "r": r, "abs_r": np.abs(r), "neg_r": r * (r < 0), "ret5": lagret(c.C, 5), "ret21": lagret(c.C, 21),
                 "vix_lag": vl, "vix_dlog5": vch, "qqq_lrv22": np.log(q22)}
        y = np.log(U.fwd_mean_rv(c, 21))
    df, fcols = U.to_long(c, feats, y)
    U.log(f"M07 long frame {df.shape}")

    def fp(Xf, yf, Xv, yv, Xp):
        fac = lambda: HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
                                                    min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)
        m, it, loss = U.hgb_early_stop(fac, Xf, yf, Xv, yv, step=10, max_iter=500, patience=50)
        pv = U.staged_at(m, Xv, it)
        s2 = float(np.var(yv - pv, ddof=1))
        pp = U.staged_at(m, Xp, it)
        return {"pred": pp, "s2": np.full(len(pp), s2)}, {"best_iter": int(it), "val_mse": loss, "s2_val": s2}

    res = U.walk_forward(c, df, fcols, 21, fp, vid)
    fit = U.wide(c, res, "pred")
    s2 = U.wide(c, res, "s2")
    vhat = 252.0 * np.exp(fit + s2 / 2.0)
    mhat = np.where(np.isfinite(vhat), U.MPRIOR, np.nan)
    e = E.kelly_frontier(mhat, vhat, phi=U.PHI, K2=U.K2)
    e = np.where(np.isfinite(vhat), e, np.nan)
    daily = U.run_policy(c, e, c.weekly, U.BAND)
    summ = U.summarize(c, vid, daily)
    # kill rule: pooled QLIKE below EWMA(0.94)'s (realized = mean range RV over the next 21 sessions x 252)
    real = 252.0 * U.fwd_mean_rv(c, 21)
    ew = np.column_stack([E.ewma_var(c.panel.stock_returns(t)) for t in c.names]) * 252.0
    har = U.har_vhat(c)
    ok = np.isfinite(real) & np.isfinite(vhat) & np.isfinite(ew) & np.isfinite(har) & (real > 0)
    ok[:c.i_open] = False

    def qlike(rl, fc):
        x = rl / fc
        return float(np.mean(x - np.log(x) - 1))
    ql = {"gbdt": qlike(real[ok], vhat[ok]), "ewma094": qlike(real[ok], ew[ok]), "har_pooled": qlike(real[ok], har[ok]),
          "n": int(ok.sum())}
    # block-bootstrap of the QLIKE difference (21-session blocks of sessions)
    ii = np.nonzero(ok)[0]
    dq = pd.Series((real[ok] / vhat[ok] - np.log(real[ok] / vhat[ok]) - 1) -
                   (real[ok] / ew[ok] - np.log(real[ok] / ew[ok]) - 1)).groupby(ii).mean()
    ql["diff_gbdt_minus_ewma_block_t"] = E.t_stat(dq.groupby((dq.index - c.i_open) // 21).mean())
    kill = {"qlike": ql, "verdict": "passes (QLIKE below EWMA)" if ql["gbdt"] < ql["ewma094"] else
            "KILLED (QLIKE not below EWMA(0.94))"}
    frames = {"targets": U.targets_frame(c, vid, e, c.weekly, mhat, vhat),
              "forecasts": U.forecasts_frame(c, vid, np.full_like(vhat, np.nan), vhat / 252.0, 21)}
    meta = {"pool": "M", "first_block": U.FIRST_BLOCK_M, "refits": res.attrs["infos"], "kill": kill,
            "notes": ["validation residual variance s2 used in the back-transform (clarification)",
                      "early stopping: warm start in steps of 10, patience 50, best validation iteration via staged prediction"]}
    U.write_outputs(c, vid, daily, summ, frames, meta, {"kill": kill, "refits": res.attrs["infos"]})
    return e


# ------------------------------------------------------------------------------------------------ M01 (Alpha158)

def _lin(Cw, d):
    """Rolling OLS of close on x = 1..d: slope, R^2 and the residual of the last point (qlib Slope/Rsquare/Resi)."""
    n, k = Cw.shape
    sl = np.full((n, k), np.nan); rs = np.full((n, k), np.nan); re = np.full((n, k), np.nan)
    if n < d:
        return sl, rs, re
    W = swv(Cw, d, axis=0)                      # (n-d+1, k, d)
    x = np.arange(1, d + 1, dtype=float)
    xm = x.mean(); xc = x - xm; sxx = (xc ** 2).sum()
    ym = W.mean(axis=2)
    sxy = (W * xc).sum(axis=2)
    b = sxy / sxx
    syy = ((W - ym[..., None]) ** 2).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = (sxy ** 2) / (sxx * syy)
    a = ym - b * xm
    res = W[..., -1] - (a + b * d)
    sl[d - 1:] = b; rs[d - 1:] = r2; re[d - 1:] = res
    return sl, rs, re


def _idx(A, d, fn):
    n, k = A.shape
    out = np.full((n, k), np.nan)
    W = swv(A, d, axis=0)
    bad = ~np.isfinite(W).all(axis=2)
    Wf = np.where(np.isfinite(W), W, -np.inf if fn == "max" else np.inf)
    v = (np.argmax(Wf, axis=2) if fn == "max" else np.argmin(Wf, axis=2)).astype(float) + 1.0
    v[bad] = np.nan
    out[d - 1:] = v
    return out


def alpha158(c):
    eps = 1e-12
    C, O, H, L, V = (pd.DataFrame(a) for a in (c.C, c.O, c.H, c.L, c.Vol))
    VW = (H + L + C) / 3.0                       # VWAP is not on disk: (H + L + C) / 3, flagged
    F = {}
    F["KMID"] = (C - O) / O
    F["KLEN"] = (H - L) / O
    F["KMID2"] = (C - O) / (H - L + eps)
    mxoc, mnoc = np.maximum(O, C), np.minimum(O, C)
    F["KUP"] = (H - mxoc) / O
    F["KUP2"] = (H - mxoc) / (H - L + eps)
    F["KLOW"] = (mnoc - L) / O
    F["KLOW2"] = (mnoc - L) / (H - L + eps)
    F["KSFT"] = (2 * C - H - L) / O
    F["KSFT2"] = (2 * C - H - L) / (H - L + eps)
    F["OPEN0"], F["HIGH0"], F["LOW0"], F["VWAP0"] = O / C, H / C, L / C, VW / C
    C1 = C.shift(1)
    dC = C - C1
    V1 = V.shift(1)
    dV = V - V1
    with np.errstate(divide="ignore", invalid="ignore"):
        lv = np.log(V + 1)
        cret = C / C1
        vret = np.log(V / V1 + 1)
    awv = (C / C1 - 1).abs() * V
    up = (C > C1).astype(float).where(C1.notna() & C.notna())
    dn = (C < C1).astype(float).where(C1.notna() & C.notna())
    Ca = c.C
    for d in (5, 10, 20, 30, 60):
        R = C.rolling(d, min_periods=d)
        F[f"ROC{d}"] = C.shift(d) / C
        F[f"MA{d}"] = R.mean() / C
        F[f"STD{d}"] = R.std() / C
        sl, rs, re = _lin(Ca, d)
        F[f"BETA{d}"] = pd.DataFrame(sl) / C
        F[f"RSQR{d}"] = pd.DataFrame(rs)
        F[f"RESI{d}"] = pd.DataFrame(re) / C
        mx = H.rolling(d, min_periods=d).max()
        mn = L.rolling(d, min_periods=d).min()
        F[f"MAX{d}"] = mx / C
        F[f"MIN{d}"] = mn / C
        F[f"QTLU{d}"] = R.quantile(0.8) / C
        F[f"QTLD{d}"] = R.quantile(0.2) / C
        F[f"RANK{d}"] = R.rank(pct=True)
        F[f"RSV{d}"] = (C - mn) / (mx - mn + eps)
        imx, imn = _idx(c.H, d, "max"), _idx(c.L, d, "min")
        F[f"IMAX{d}"] = pd.DataFrame(imx / d)
        F[f"IMIN{d}"] = pd.DataFrame(imn / d)
        F[f"IMXD{d}"] = pd.DataFrame((imx - imn) / d)
        F[f"CORR{d}"] = C.rolling(d, min_periods=d).corr(lv)
        F[f"CORD{d}"] = cret.rolling(d, min_periods=d).corr(vret)
        cp = up.rolling(d, min_periods=d).mean()
        cn = dn.rolling(d, min_periods=d).mean()
        F[f"CNTP{d}"], F[f"CNTN{d}"], F[f"CNTD{d}"] = cp, cn, cp - cn
        sp = dC.clip(lower=0).rolling(d, min_periods=d).sum()
        sn = (-dC).clip(lower=0).rolling(d, min_periods=d).sum()
        sa = dC.abs().rolling(d, min_periods=d).sum()
        F[f"SUMP{d}"], F[f"SUMN{d}"], F[f"SUMD{d}"] = sp / (sa + eps), sn / (sa + eps), (sp - sn) / (sa + eps)
        F[f"VMA{d}"] = V.rolling(d, min_periods=d).mean() / (V + eps)
        F[f"VSTD{d}"] = V.rolling(d, min_periods=d).std() / (V + eps)
        F[f"WVMA{d}"] = awv.rolling(d, min_periods=d).std() / (awv.rolling(d, min_periods=d).mean() + eps)
        vp = dV.clip(lower=0).rolling(d, min_periods=d).sum()
        vn = (-dV).clip(lower=0).rolling(d, min_periods=d).sum()
        va = dV.abs().rolling(d, min_periods=d).sum()
        F[f"VSUMP{d}"], F[f"VSUMN{d}"], F[f"VSUMD{d}"] = vp / (va + eps), vn / (va + eps), (vp - vn) / (va + eps)
    assert len(F) == 158, len(F)
    out = {}
    for k, v in F.items():
        a = np.array(v, dtype=float, copy=True)
        a[~np.isfinite(a)] = np.nan
        out[k] = a
    return out


def market_feats(c, rets=(5, 21)):
    out = {}
    for t in ("QQQ", "SMH"):
        cc = c.mkt[t]["C"]
        for d in rets:
            x = np.full(c.n, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                x[d:] = np.log(cc[d:] / cc[:-d])
            out[f"{t}_ret{d}"] = x
    vl, vch = U.lagged_vix(c)
    out["VIX_lag"] = vl
    out["VIX_dlog5"] = vch
    return out


def m01_features(c):
    f = alpha158(c)
    f.update(market_feats(c))
    return f


def ic_report(c, mu):
    """qlib's faithful label: CSZScore(Ref($close,-2)/Ref($close,-1) - 1); daily IC and RankIC of the forecast."""
    lab = np.full_like(c.C, np.nan)
    lab[:-2] = c.C[2:] / c.C[1:-1] - 1.0
    ics, rics, idx = [], [], []
    for i in range(c.i_open, c.n):
        a, b = mu[i], lab[i]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 10:
            continue
        ics.append(np.corrcoef(a[ok], b[ok])[0, 1])
        rics.append(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))
        idx.append(i)
    ics, rics, idx = np.array(ics), np.array(rics), np.array(idx)
    blk = (idx - c.i_open) // 21
    return {"days": int(len(ics)), "IC_mean": float(np.nanmean(ics)), "RankIC_mean": float(np.nanmean(rics)),
            "ICIR": float(np.nanmean(ics) / np.nanstd(ics, ddof=1)), "RankICIR": float(np.nanmean(rics) / np.nanstd(rics, ddof=1)),
            "IC_block_t": E.t_stat(pd.Series(ics).groupby(blk).mean()),
            "RankIC_block_t": E.t_stat(pd.Series(rics).groupby(blk).mean())}


def run_m01(c):
    vid = "M01"
    feats = m01_features(c)
    y = U.fwd_logret(c, 5)
    df, fcols = U.to_long(c, feats, y)
    U.log(f"M01 long frame {df.shape}, {len(fcols)} features")

    def fp(Xf, yf, Xv, yv, Xp):
        fac = lambda: HistGradientBoostingRegressor(learning_rate=0.2, max_depth=8, max_leaf_nodes=210,
                                                    l2_regularization=580.9768, max_features=0.8879, max_iter=1000,
                                                    random_state=SEED)
        m, it, loss = U.hgb_early_stop(fac, Xf, yf, Xv, yv, step=10, max_iter=1000, patience=50)
        pp = U.staged_at(m, Xp, it)
        return pp, {"best_iter": int(it), "val_mse": loss, "val_mse_zero": float(np.mean(yv ** 2))}

    res = U.walk_forward(c, df, fcols, 5, fp, vid)
    mu5 = U.wide(c, res, "pred")
    return finish_return_model(c, vid, mu5, 5, c.weekly, res, extra_meta={"ic": ic_report(c, mu5)})


def finish_return_model(c, vid, mu_h, h, decision, res, extra_meta=None, vhat=None, monthly=False):
    """m_hat = (252/h) mu_h + v_hat/2 (v_hat = HAR unless given); Kelly frontier; band 0.10."""
    vh = U.har_vhat(c) if vhat is None else vhat
    mhat = (252.0 / h) * mu_h + vh / 2.0
    e = E.kelly_frontier(mhat, vh, phi=U.PHI, K2=U.K2)
    e = np.where(np.isfinite(mhat) & np.isfinite(vh), e, np.nan)
    daily = U.run_policy(c, e, decision, U.BAND)
    summ = U.summarize(c, vid, daily)
    kill = U.r2_kill(c, mu_h, h)
    frames = {"targets": U.targets_frame(c, vid, e, decision, mhat, vh),
              "forecasts": U.forecasts_frame(c, vid, mu_h, vh / 252.0 * h, h)}
    meta = {"pool": "M", "first_block": U.FIRST_BLOCK_M, "refits": res.attrs["infos"], "kill": kill}
    extra = {"kill": kill, "refits": res.attrs["infos"]}
    if extra_meta:
        meta.update(extra_meta); extra.update(extra_meta)
    U.write_outputs(c, vid, daily, summ, frames, meta, extra)
    return e


def main(argv):
    vid, data_dir, pairs, fear = argv[1], argv[2], argv[3], argv[4]
    t0 = time.time()
    c = U.setup(data_dir, pairs, fear)
    U.log(f"setup done: {len(c.names)} names, {len(c.runs)} M-pool names, refits {len(c.refits)}, i_open {c.i_open}")
    {"M07": run_m07, "M01": run_m01}[vid](c)
    U.log(f"{vid} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv)
