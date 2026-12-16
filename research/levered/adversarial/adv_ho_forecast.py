"""POST-HOC (adversary) item 4 on HOLDOUT: where did the excess come from, given a return forecast with no pooled skill?
Not a test; nothing selected; no rule.

(a) Volatility forecast: at each of the 16 full-block decision closes, for the live names, the forest's v_hat (252
    sigma21^2, from results/holdout/M03/targets.parquet) vs the realized variance over the block's 21 sessions
    ((252/21) x sum of squared daily log returns). Per-date Spearman, its mean and t over dates, pooled Spearman, the
    log-log slope; the same for two naive forecasts known at the close (trailing 21- and 63-session realized variance)
    and QLIKE for all three.
(b) Return forecast: per-date Spearman IC of mu21 vs the realized next-21-session log return (mean and t over dates);
    the cross-name mean forecast vs the cross-name mean realized return over the 16 dates (aggregate timing).
(c) Exposure vs subsequent return: per-date Spearman of the target vs the block's stock log return; the cross-name
    mean target vs the block's cross-name mean hold-stock log growth (B), with an exact-style permutation p (100,000
    random orderings, seed engine.SEED) and the correlation with the previous block's B (momentum vs reversal).
(d) Attribution of the plan's excess (cross-name mean of per-name block sums, mean over full blocks x 12) of the base
    and of the finalist, session by session with e = the exposure carried into the session and r = the stock's simple
    return: level (e_bar - 1) r, aggregate timing (e_bar_t - e_bar) r, cross-section (e - e_bar_t) r, variance
    -(e^2 - 1) r^2 / 2, and the residual (costs, fund carry and tracking, higher-order terms, breaker fills).
Output: adversarial/adv_ho_forecast.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_forecast.py"""
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
import adv_ho_common as A
E = A.E

c, T, D, bench = A.setup("adv_ho_forecast.py")
st = bench["stock"]
jm = {t: j for j, t in enumerate(c.names)}
n, k = T.shape
tg = pd.read_parquet(os.path.join(A.HO, "M03", "targets.parquet"))
Vh = np.full((n, k), np.nan); Mh = np.full((n, k), np.nan)
ii = c.cal.get_indexer(tg["date"]); jj = tg["ticker"].map(jm).to_numpy()
Vh[ii, jj] = tg["v_hat"].to_numpy(float); Mh[ii, jj] = tg["m_hat"].to_numpy(float)
MU = (Mh - Vh / 2.0) / 12.0
dec = np.flatnonzero(D)
LIVE = np.zeros((n, k), bool)
for t, rl in c.runs.items():
    for (i0, i1) in rl:
        for r in dec:
            if i0 <= r < i1:
                LIVE[r, jm[t]] = True
LIVE &= np.isfinite(T)
fb = c.blp[c.blp["full"]].reset_index(drop=True)
lr = c.r                                     # daily log returns of the adjusted close (sessions x names)
res = {"label": A.LABEL, "what": "item 4: forecast quality and an attribution of the excess"}

rows = []
for _, b in fb.iterrows():
    s, e_ = int(b["s"]), int(b["e"])
    r = s - 1
    assert D[r]
    for j in np.flatnonzero(LIVE[r]):
        x = lr[s:e_ + 1, j]
        if not np.all(np.isfinite(x)):
            continue
        h21 = lr[r - 20:r + 1, j]; h63 = lr[r - 62:r + 1, j]
        rows.append({"block": int(b["block"]), "ticker": c.names[j], "v_hat": Vh[r, j], "mu21": MU[r, j],
                     "target": T[r, j], "rv_real": float(np.sum(x ** 2) * 252 / 21), "ret_real": float(np.sum(x)),
                     "rv21_trail": float(np.nanmean(h21 ** 2) * 252) if np.isfinite(h21).sum() > 15 else np.nan,
                     "rv63_trail": float(np.nanmean(h63 ** 2) * 252) if np.isfinite(h63).sum() > 40 else np.nan})
P = pd.DataFrame(rows)


def qlike(f, y):
    f = np.asarray(f, float); y = np.asarray(y, float)
    ok = np.isfinite(f) & np.isfinite(y) & (f > 0) & (y > 0)
    return float(np.mean(y[ok] / f[ok] - np.log(y[ok] / f[ok]) - 1))


vol = {}
for col in ("v_hat", "rv21_trail", "rv63_trail"):
    per = P.groupby("block").apply(lambda g: stats.spearmanr(g[col], g["rv_real"], nan_policy="omit")[0]).to_numpy()
    ok = np.isfinite(P[col]) & (P[col] > 0) & (P["rv_real"] > 0)
    sl = stats.linregress(np.log(P.loc[ok, col]), np.log(P.loc[ok, "rv_real"]))
    vol[col] = {"per_date_spearman_mean": float(np.nanmean(per)), "per_date_spearman_t": A.tstat(per),
                "per_date_spearman_min": float(np.nanmin(per)), "pooled_spearman": float(stats.spearmanr(P[col], P["rv_real"], nan_policy="omit")[0]),
                "loglog_slope": float(sl.slope), "loglog_r2": float(sl.rvalue ** 2), "qlike": qlike(P[col], P["rv_real"]),
                "mean_forecast": float(P[col].mean()), "mean_realized": float(P["rv_real"].mean())}
res["vol_forecast"] = vol
ic = P.groupby("block").apply(lambda g: stats.spearmanr(g["mu21"], g["ret_real"])[0]).to_numpy()
agg = P.groupby("block").agg(mu=("mu21", "mean"), ret=("ret_real", "mean"), tgt=("target", "mean"),
                             vh=("v_hat", "median")).reset_index()
res["return_forecast"] = {"per_date_ic_mean": float(np.mean(ic)), "per_date_ic_t": A.tstat(ic), "per_date_ic": [float(x) for x in ic],
                          "pooled_spearman": float(stats.spearmanr(P["mu21"], P["ret_real"])[0]),
                          "pooled_pearson": float(np.corrcoef(P["mu21"], P["ret_real"])[0, 1]),
                          "mean_forecast_21": float(P["mu21"].mean()), "mean_realized_21": float(P["ret_real"].mean()),
                          "aggregate_corr_mean_forecast_vs_mean_realized": float(np.corrcoef(agg["mu"], agg["ret"])[0, 1]),
                          "n_rows": int(len(P))}
# demeaned per date: is there cross-sectional information once the date's mean is removed?
Pd = P.copy()
for col in ("mu21", "ret_real"):
    Pd[col] = Pd[col] - Pd.groupby("block")[col].transform("mean")
res["return_forecast"]["pooled_pearson_demeaned_by_date"] = float(np.corrcoef(Pd["mu21"], Pd["ret_real"])[0, 1])
rc = P.groupby("block").apply(lambda g: stats.spearmanr(g["target"], g["ret_real"])[0]).to_numpy()
# (c) aggregate timing
m03 = json.load(open(os.path.join(A.HO, "m03_holdout.json")))
Bs = np.array(m03["base_M03"]["block_series"]["B"])
tg_mean = np.array([T[int(b["s"]) - 1, LIVE[int(b["s"]) - 1]].mean() for _, b in fb.iterrows()])
r0 = float(np.corrcoef(tg_mean, Bs)[0, 1])
rng = np.random.default_rng(E.SEED)
perm = np.array([np.corrcoef(rng.permutation(tg_mean), Bs)[0, 1] for _ in range(100000)])
res["exposure_vs_return"] = {"per_date_spearman_target_vs_block_return_mean": float(np.mean(rc)),
                             "per_date_spearman_target_vs_block_return_t": A.tstat(rc),
                             "aggregate_mean_target_by_block": [float(x) for x in tg_mean],
                             "hold_stock_B_by_block": [float(x) for x in Bs],
                             "corr_mean_target_vs_B": r0, "perm_p_one_sided": float((perm >= r0).mean()),
                             "corr_mean_target_vs_previous_B": float(np.corrcoef(tg_mean[1:], Bs[:-1])[0, 1]),
                             "corr_mean_mu21_vs_B": float(np.corrcoef(agg["mu"], Bs)[0, 1]),
                             "corr_median_vhat_vs_B": float(np.corrcoef(agg["vh"], Bs)[0, 1]),
                             "note": "16 aggregate bets; post hoc; one of several diagnostics computed here"}

# (d) attribution
def attribution(daily, label):
    d = daily.sort_values(["ticker", "run", "i"]).reset_index(drop=True).copy()
    # exposure carried INTO session i: previous row's e_held; the first row of a run uses the opening exposure
    prev = d.groupby(["ticker", "run"])["e_held"].shift(1)
    first = prev.isna()
    op = []
    for q in np.flatnonzero(first.to_numpy()):
        t, rr, i = d.at[q, "ticker"], int(d.at[q, "run"]), int(d.at[q, "i"])
        e0 = T[i - 1, jm[t]]
        w = E.holdings(float(e0), "frontier") if np.isfinite(e0) else (0, 0, 0, 1)
        op.append(w[0] + 2 * w[1] - 2 * w[2])
    prev.loc[first] = op
    d["e"] = prev.to_numpy()
    R = np.full(len(d), np.nan)
    for t, g in d.groupby("ticker"):
        rr = c.panel.stock_returns(t)
        R[g.index.to_numpy()] = rr[g["i"].to_numpy()]
    d["r"] = R
    d = d.merge(st[["i", "ticker", "run", "lr"]], on=["i", "ticker", "run"], suffixes=("", "_st"))
    d["block"] = E.block_of(d["i"].to_numpy(), c.blp)
    d = d[d["block"].isin(fb["block"])].copy()
    ebar = float(d["e"].mean())
    d["ebar_t"] = d.groupby("i")["e"].transform("mean")
    d["level"] = (ebar - 1.0) * d["r"]
    d["timing"] = (d["ebar_t"] - ebar) * d["r"]
    d["xsec"] = (d["e"] - d["ebar_t"]) * d["r"]
    d["variance"] = -(d["e"] ** 2 - 1.0) * d["r"] ** 2 / 2.0
    d["x"] = d["lr"] - d["lr_st"]
    d["residual"] = d["x"] - d["level"] - d["timing"] - d["xsec"] - d["variance"]
    out = {"label": label, "e_bar": ebar}
    for col in ("x", "level", "timing", "xsec", "variance", "residual", "cost"):
        g = d.groupby(["block", "ticker"])[col].sum().groupby(level=0).mean()
        out[col] = {"annual": float(g.mean() * A.KB), "t": A.tstat(g.to_numpy()),
                    "by_block": [float(v) for v in g.to_numpy()]}
    return out


base = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))
res["attribution"] = {"base": attribution(base, "M03 base"), "finalist": attribution(fin, "M03-X7dd25-K1")}
res["attribution"]["check"] = {"base_x_equals_excess": res["attribution"]["base"]["x"]["annual"],
                               "finalist_x_equals_excess": res["attribution"]["finalist"]["x"]["annual"]}
res["read_log_sha256_unchanged"] = A.assert_read_log_unchanged()
A.jdump(res, os.path.join(A.ADV, "adv_ho_forecast.json"))
print(json.dumps(res["vol_forecast"], indent=0)[:2000])
print(json.dumps({k: v for k, v in res["return_forecast"].items() if k != "per_date_ic"}))
print(json.dumps({k: v for k, v in res["exposure_vs_return"].items() if not isinstance(v, list)}))
for who in ("base", "finalist"):
    a = res["attribution"][who]
    print(who, "e_bar", round(a["e_bar"], 3), {k: (round(a[k]["annual"], 4), round(a[k]["t"], 2)) for k in
                                               ("x", "level", "timing", "xsec", "variance", "residual", "cost")})
