"""Section 8 of research/edge/PREREG_P.md (with Amendment A2): historical evidence of the real-world models'
exit odds against implied-vol odds. Evidence only, not a promotion.

Underlyings with free implied-vol histories (model-free 30-day indices; VIX3M is 3-month):
  SPY  VIX3M (FRED VXVCLS)     QQQ  VXN (FRED VXNCLS)     AAPL VXAPL (FRED VXAPLCLS)
  AMZN VXAZN (FRED VXAZNCLS)   GOOGL VXGOG (FRED VXGOGCLS)  IBM VXIBM (FRED VXIBMCLS)
  SMH  VXSMH (CBOE CSV, from 2025-09-16)
Origins: every session from 2023-01-03 with the exit on or before 2026-11-27; walk-forward annual K1 fits
(the selected candidate; SPY, QQQ and SMH in the panel as names without earnings). Single names: only origins
whose next earnings reaction is more than 30 calendar days away.
Forecasts per origin (4,000 paths each, seeds fixed): B1 (production P for the exit, A2), K1 (selected
candidate), B0_IV (driftless lognormal at sigma = index / 100, the B1 bar construction). Same exit rule.
Statistics: per underlying and pooled, mean paired categorical log-score difference (model minus B0_IV) with
a moving-block bootstrap SE (block 63 sessions); calibration in the large; and section 10's per-episode
statistic over the VIX-proxy selloff episodes inside the window (d_e = mean over underlyings of the
difference on the episode's first day). Reported as found, whatever the sign.

  python -m research.edge.evalb      -> results/evalb_rows.csv, results/evalb_summary.json
"""
from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evalp, evalrun, pmodel, simbatch

OUT = Path(__file__).resolve().parent / "results"
RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "edge"
IV = {"SPY": "VXVCLS", "QQQ": "VXNCLS", "AAPL": "VXAPLCLS", "AMZN": "VXAZNCLS", "GOOGL": "VXGOGCLS",
      "IBM": "VXIBMCLS", "SMH": "VXSMH"}
ETFS = ["SPY", "QQQ", "SMH"]
START, LAST_EXIT = pd.Timestamp("2023-01-03"), pd.Timestamp("2026-11-27")
N_PATHS = 4000
BLOCK = 63
EARN_GAP_DAYS = 30


def iv_series(u: str) -> pd.Series:
    if IV[u] == "VXSMH":
        x = pd.read_csv(RAW / "cboe" / "VXSMH_History.csv")
        x["DATE"] = pd.to_datetime(x["DATE"], format="%m/%d/%Y")
        return x.set_index("DATE")["CLOSE"].astype(float)
    return data.fred(IV[u])


def selloff_episodes(vix: pd.Series, start, end) -> list:
    """Section 10's proxy: VIX close >= 1.25 x its mean over the prior 50 sessions; days > 5 sessions apart."""
    v = vix.dropna()
    base = v.rolling(50).mean().shift(1)
    days = v.index[(v >= 1.25 * base).to_numpy()]
    eps, last = [], None
    pos = {d: i for i, d in enumerate(v.index)}
    for d in days:
        if last is None or pos[d] - pos[last] > 5:
            eps.append(d)
        last = d
    return [d for d in eps if start <= d <= end]


def logscore3(P: np.ndarray, y: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    P = np.clip(P, floor, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return np.log(P[np.arange(len(P)), y])


def main():
    names = evalrun.universe()
    under = [u for u in IV if u in names or u in ETFS]
    panel_names = sorted(set(names) | set(ETFS))
    p, spy, opens, highs, closes, cal = evalrun.load(panel_names, LAST_EXIT)
    rf = data.fred("DTB3")
    fits = {}
    for y in (2023, 2024, 2025, 2026):
        fit_end = p.dates[p.dates <= pd.Timestamp(f"{y - 1}-12-31")][-1]
        fn = OUT / f"fits_gjr_etf_{fit_end:%Y%m%d}_{p.dates[-1]:%Y%m%d}.pkl"      # panel with the ETFs
        if fn.exists():
            fits[y] = pickle.load(open(fn, "rb"))
        else:
            fits[y] = evalp.fit_year(p, "gjr", fit_end, spy)
            pickle.dump(fits[y], open(fn, "wb"))
    ivs = {u: iv_series(u) for u in under}
    sess = p.dates
    col = {n: j for j, n in enumerate(p.names)}
    origins = sess[(sess >= START) & (sess <= LAST_EXIT)]
    rows = []
    for t0 in origins:
        i0 = sess.get_loc(t0)
        yf = fits[t0.year]
        cand = []
        for u in under:
            j = col[u]
            if not np.isfinite(closes[i0, j]) or t0 not in ivs[u].index:
                continue
            if u in ETFS:
                H = evalp.HMAX
            else:
                H = evalp.horizon_for(t0, u, cal, sess)
                nxt = cal[(cal["ticker"] == u) & (cal["report_date"] > t0)]["report_date"]
                if len(nxt) == 0 or (nxt.min() - t0).days <= EARN_GAP_DAYS:
                    continue
            if H < 1 or i0 + H >= len(sess) or sess[i0 + H] > LAST_EXIT:
                continue
            if len(yf.pools.get(u, [])) < 100:
                continue
            cand.append((u, j, H))
        if not cand:
            continue
        seed = int(t0.strftime("%Y%m%d"))
        us = [c[0] for c in cand]
        js = [c[1] for c in cand]
        Hs = np.array([c[2] for c in cand])
        r_f = float(rf.asof(t0)) / 100.0
        mu = np.array([math.log1p(r_f + yf.beta[u] * evalp.LAMBDA) / 252.0 for u in us])
        # K1
        J = len(us)
        bp = simbatch.BatchPools.build([yf.pools[u] for u in us], yf.xs, 0.3)
        jj = np.repeat(np.arange(J), N_PATHS)
        vp = yf.params
        et, ed, rr, _ = simbatch.simulate_batch(
            bp, jj, "gjr", vp.a, vp.g, vp.b, np.repeat([evalp.intercept(vp, u) for u in us], N_PATHS),
            np.repeat([yf.s2[i0 + 1, j] for j in js], N_PATHS), np.repeat(mu, N_PATHS), np.repeat(Hs, N_PATHS),
            np.random.default_rng([evalp.SEED, seed, 8]), evalp.UP, evalp.DN,
            s2_cap=np.repeat([evalp.S2_CAP * vp.target[u] for u in us], N_PATHS))
        et = et.reshape(J, N_PATHS)
        # B1 and B0_IV
        sd_b1 = np.array([evalp.trailing_vol(p, i0, j) for j in js])
        sd_iv = np.array([float(ivs[u].loc[t0]) / 100.0 / math.sqrt(252.0) for u in us])
        pb1 = np.full((J, 3), np.nan)
        ok = np.isfinite(sd_b1)
        if ok.any():
            pb1[ok], _ = evalp.qmodel_gbm(sd_b1[ok], mu[ok], Hs[ok], np.random.default_rng([evalp.SEED, seed, 9]), N_PATHS)
        piv, _ = evalp.qmodel_gbm(sd_iv, np.zeros(J), Hs, np.random.default_rng([evalp.SEED, seed, 10]), N_PATHS)
        for q, (u, j, H) in enumerate(cand):
            out = evalp.realized(p, j, i0, H, opens, highs, closes)
            if out is None:
                continue
            o_type, o_day, o_ret = out
            pk = [(et[q] == k).mean() for k in range(3)]
            rows.append({"date": t0, "name": u, "H": H, "iv": float(ivs[u].loc[t0]),
                         "b1_vol": float(sd_b1[q] * math.sqrt(252)) if np.isfinite(sd_b1[q]) else np.nan,
                         "k1_vol": float(math.sqrt(252 * yf.s2[i0 + 1, j])),
                         "k1_target": pk[0], "k1_stop": pk[1], "k1_time": pk[2],
                         "b1_target": pb1[q, 0], "b1_stop": pb1[q, 1], "b1_time": pb1[q, 2],
                         "iv_target": piv[q, 0], "iv_stop": piv[q, 1], "iv_time": piv[q, 2],
                         "outcome": int(o_type), "out_day": int(o_day), "out_ret": float(o_ret)})
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "evalb_rows.csv", index=False, float_format="%.6g")
    summ = summarize(df, data.fred("VIXCLS"))
    json.dump(summ, open(OUT / "evalb_summary.json", "w"), indent=1, default=float)
    print(json.dumps({k: summ[k] for k in ("pooled", "per_underlying", "episodes")}, indent=1, default=float))


def summarize(df: pd.DataFrame, vix: pd.Series) -> dict:
    d = df.dropna(subset=["b1_target", "iv_target"]).copy()
    y = d["outcome"].to_numpy()
    for m in ("k1", "b1", "iv"):
        d[f"ls_{m}"] = logscore3(d[[f"{m}_target", f"{m}_stop", f"{m}_time"]].to_numpy(float), y)
    out = {"n_rows": int(len(d)), "per_underlying": {}, "pooled": {}, "calibration_in_the_large": {}}
    for u, g in d.groupby("name"):
        g = g.sort_values("date")
        r = {"n": int(len(g)), "first": str(g["date"].min().date()), "last": str(g["date"].max().date()),
             "freq": {k: float((g["outcome"] == i).mean()) for i, k in enumerate(("target", "stop", "time"))},
             "mean_iv_vol": float(g["iv"].mean() / 100), "mean_b1_vol": float(g["b1_vol"].mean()),
             "mean_k1_vol": float(g["k1_vol"].mean())}
        for m in ("b1", "k1"):
            x = (g[f"ls_{m}"] - g["ls_iv"]).to_numpy()
            se = evalrun.block_bootstrap_se(x, block=BLOCK)
            r[f"{m}_minus_iv"] = {"mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se else np.nan}
        out["per_underlying"][u] = r
    pooled = d.groupby("date")[["ls_b1", "ls_k1", "ls_iv"]].mean().sort_index()
    for m in ("b1", "k1"):
        x = (pooled[f"ls_{m}"] - pooled["ls_iv"]).to_numpy()
        se = evalrun.block_bootstrap_se(x, block=BLOCK)
        out["pooled"][f"{m}_minus_iv"] = {"mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se else np.nan,
                                          "n_dates": int(len(x))}
    for m in ("b1", "k1", "iv"):
        out["calibration_in_the_large"][m] = {k: {"forecast": float(d[f"{m}_{k}"].mean()),
                                                  "freq": float((d["outcome"] == i).mean())}
                                              for i, k in enumerate(("target", "stop", "time"))}
    eps = selloff_episodes(vix, d["date"].min(), d["date"].max())
    ep = []
    for e in eps:
        g = d[d["date"] == e]
        if len(g):
            ep.append({"date": str(e.date()), "n_names": int(len(g)),
                       "d_b1": float((g["ls_b1"] - g["ls_iv"]).mean()), "d_k1": float((g["ls_k1"] - g["ls_iv"]).mean())})
    res = {"episodes": ep, "n_episodes": len(ep)}
    for m in ("b1", "k1"):
        x = np.array([e[f"d_{m}"] for e in ep])
        if len(x) >= 2:
            t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
            infl = int(np.argmax(np.abs(x - x.mean())))
            xr = np.delete(x, infl)
            t_r = xr.mean() / (xr.std(ddof=1) / math.sqrt(len(xr))) if len(xr) >= 2 else np.nan
            res[f"{m}_minus_iv"] = {"mean": float(x.mean()), "t": float(t), "t_without_most_influential": float(t_r)}
    out["episodes"] = res
    return out


if __name__ == "__main__":
    main()
