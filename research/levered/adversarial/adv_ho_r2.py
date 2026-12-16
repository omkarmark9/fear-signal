"""POST-HOC (adversary) item 4 addendum: what the HOLDOUT pooled R^2 of the M03 return forecast is made of. Not a test;
nothing selected; no rule. The de-biased and decomposed numbers below use realized HOLDOUT means and are diagnostics
only (not forecasts anyone could have made).

Replicates ml_common.r2_kill on results/holdout/M03/forecasts.parquet (every session from the pool's opening close,
21-session forward log return as label, member-run names) and splits it into:
  level bias        mean(mu) vs mean(y) over the pooled rows
  de-biased R^2     R^2 vs zero of mu - (mean mu - mean y)  (post hoc)
  scale             pooled OLS slope of y on mu
  aggregate         per session: cross-name mean forecast vs cross-name mean label (corr; R^2 vs zero; overlapping
                    21-session labels, so the 356 sessions are far from independent)
  cross-section     forecast and label demeaned by session (pooled corr; R^2 of the demeaned forecast)
  decision closes   the same at the 17 decision closes only (the sessions where M03 actually trades)
Output: adversarial/adv_ho_r2.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_r2.py"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E, U = A.E, A.U

c, T, D, bench = A.setup("adv_ho_r2.py")
fc = pd.read_parquet(os.path.join(A.HO, "M03", "forecasts.parquet"))
jm = {t: j for j, t in enumerate(c.names)}
mu = np.full(c.C.shape, np.nan)
ii = c.cal.get_indexer(fc["date"]); jj = fc["ticker"].map(jm).to_numpy()
assert (ii >= 0).all() and np.isfinite(jj.astype(float)).all()
mu[ii, jj.astype(int)] = fc["mu_hat"].to_numpy(float)
y = U.fwd_logret(c, 21)
ok = np.isfinite(mu) & np.isfinite(y)
ok[:c.i_open] = False
I, J = np.nonzero(ok)
m, yy = mu[I, J], y[I, J]


def r2z(f, lab):
    return float(1 - ((lab - f) ** 2).sum() / (lab ** 2).sum())


res = {"label": A.LABEL, "what": "item 4 addendum: decomposition of the HOLDOUT pooled R^2 of the return forecast"}
res["replicated"] = {"oos_r2_vs_zero": r2z(m, yy), "n": int(len(I)), "corr": float(np.corrcoef(m, yy)[0, 1])}
meta = A.json.load(open(os.path.join(A.HO, "M03", "meta.json")))["kill"]
res["runner_meta_kill"] = {k: meta[k] for k in ("oos_r2_vs_zero", "n", "corr_forecast_label", "boot90", "verdict")}
bias = float(m.mean() - yy.mean())
res["level"] = {"mean_forecast": float(m.mean()), "mean_label": float(yy.mean()), "bias": bias,
                "share_sessions_mean_forecast_gt_0": float((pd.Series(m).groupby(I).mean() > 0).mean())}
res["debiased_r2_post_hoc"] = r2z(m - bias, yy)
res["scale_ols_slope_y_on_mu"] = float(np.polyfit(m, yy, 1)[0])
df = pd.DataFrame({"i": I, "m": m, "y": yy})
g = df.groupby("i")[["m", "y"]].mean()
res["aggregate"] = {"n_sessions": int(len(g)), "corr": float(np.corrcoef(g["m"], g["y"])[0, 1]),
                    "r2_vs_zero": r2z(g["m"].to_numpy(), g["y"].to_numpy()),
                    "r2_vs_zero_debiased_post_hoc": r2z(g["m"].to_numpy() - (g["m"].mean() - g["y"].mean()), g["y"].to_numpy()),
                    "sd_forecast": float(g["m"].std()), "sd_label": float(g["y"].std())}
df["md"] = df["m"] - df.groupby("i")["m"].transform("mean")
df["yd"] = df["y"] - df.groupby("i")["y"].transform("mean")
res["cross_section"] = {"pooled_corr_demeaned": float(np.corrcoef(df["md"], df["yd"])[0, 1]),
                        "r2_demeaned_forecast_on_demeaned_label": r2z(df["md"].to_numpy(), df["yd"].to_numpy()),
                        "per_session_spearman_mean": float(df.groupby("i").apply(lambda q: q["m"].rank().corr(q["y"].rank()), include_groups=False).mean())}
dec = set(np.flatnonzero(D))
dd = df[df["i"].isin(dec)]
gd = dd.groupby("i")[["m", "y"]].mean()
res["decision_closes"] = {"n_rows": int(len(dd)), "n_dates": int(len(gd)), "r2_vs_zero": r2z(dd["m"].to_numpy(), dd["y"].to_numpy()),
                          "aggregate_corr": float(np.corrcoef(gd["m"], gd["y"])[0, 1]),
                          "aggregate_r2_vs_zero": r2z(gd["m"].to_numpy(), gd["y"].to_numpy()),
                          "cross_section_corr_demeaned": float(np.corrcoef(dd["md"], dd["yd"])[0, 1])}
# share of the pooled SSE that is level bias, aggregate (time) error and cross-sectional error (exact split)
e = df["y"] - df["m"]
eb = e.mean()
et = df.groupby("i")["y"].transform("mean") - df.groupby("i")["m"].transform("mean") - eb
ex = e - eb - et
sse = float((e ** 2).sum())
res["sse_split"] = {"level_bias": float(len(e) * eb ** 2 / sse), "aggregate_over_time": float((et ** 2).sum() / sse),
                    "cross_section": float((ex ** 2).sum() / sse)}
sst = (df["y"] ** 2).sum()
ytbar = df.groupby("i")["y"].transform("mean")
res["sst_split"] = {"aggregate_label_variance_incl_mean": float((ytbar ** 2).sum() / sst),
                    "cross_section_label_variance": float(((df["y"] - ytbar) ** 2).sum() / sst)}
A.assert_read_log_unchanged()
res["read_log_sha256_at_start_and_end"] = A.READ_LOG_SHA0
A.jdump(res, os.path.join(A.ADV, "adv_ho_r2.json"))
for k, v in res.items():
    if k not in ("label", "what"):
        print(k, v)
