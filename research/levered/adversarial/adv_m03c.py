"""Adversarial review: (1) X7-minus-base block concentration for M03-X7dd25-K1 (pool and MU), (2) actual-fund
session residuals vs e*R_stock (split / reverse-split / bad-bar screen), (3) synthetic share definitions for MU,
(4) base exposure around block 30. DEV only. Usage: python -I adv_m03c.py CODE DATA PAIRS FEAR RESDEV OUT"""
import sys, json
code, data, pairs, fear, resdev, outp = sys.argv[1:7]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
c = U.setup(data, pairs, fear)
k = 252 / 21
x7 = pd.read_parquet(f"{resdev}/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet")
base = pd.read_parquet(f"{resdev}/M03/daily_returns.parquet")
out = {}
fullb = c.blp.loc[c.blp["full"], "block"].tolist()
def bdiff(a, b):
    ta = E.block_table(a, c.blp).rename(columns={"lr": "A"}); tb = E.block_table(b, c.blp).rename(columns={"lr": "Bb"})
    m = ta.merge(tb, on=["block", "ticker"]); m = m[m["block"].isin(fullb)]
    g = (m["A"] - m["Bb"]).groupby(m["block"]).mean()
    return g
g = bdiff(x7, base)
reg = g.index.map(c.regime)
out["x7_minus_base_pool"] = {"annual": float(g.mean() * k), "t": float(E.t_stat(g.to_numpy())),
                             "by_block": {int(b): round(float(v), 4) for b, v in g.items()},
                             "annual_excl_37_38": float(g.drop([37, 38]).mean() * k),
                             "t_excl_37_38": float(E.t_stat(g.drop([37, 38]).to_numpy())),
                             "share_of_sum_37_38": float(g.loc[[37, 38]].sum() / g.sum()),
                             "blocks_positive": int((g > 0).sum()), "blocks": int(len(g))}
gm = bdiff(x7[x7["ticker"] == "MU"], base[base["ticker"] == "MU"])
out["x7_minus_base_MU"] = {"annual": float(gm.mean() * k), "by_block": {int(b): round(float(v), 4) for b, v in gm.items()},
                           "annual_excl_38": float(gm.drop([38]).mean() * k)}
# synthetic share for MU
sess = np.concatenate([np.arange(s, e + 1) for s, e in c.blp.loc[c.blp["full"], ["s", "e"]].to_numpy()])
mu = x7[(x7["ticker"] == "MU") & x7["i"].isin(sess)]
out["MU_synth"] = {"share_all_sessions_fund_synth": float(mu["fund_synth"].mean()),
                   "share_fund_sessions": float((mu["e_held"] > 1 + 1e-9).mean()),
                   "share_of_fund_sessions_synth": float(mu.loc[mu["e_held"] > 1 + 1e-9, "fund_synth"].mean()),
                   "first_actual_fund_session": str(mu.loc[(mu["e_held"] > 1 + 1e-9) & ~mu["fund_synth"], "date"].min())[:10],
                   "MU_fund": c.fmap.get("MU")}
# actual-fund residual screen
jm = {t: j for j, t in enumerate(c.names)}
R = np.full_like(c.C, np.nan); R[1:] = c.C[1:] / c.C[:-1] - 1
for nm, d in (("x7", x7), ("base", base)):
    dd = d[(d["e_held"] > 1 + 1e-9) & (~d["fund_synth"]) & d["i"].isin(sess)].copy()
    dd["R"] = [R[i, jm[t]] for i, t in zip(dd["i"], dd["ticker"])]
    dd["pred"] = np.log1p(dd["e_held"] * dd["R"])
    dd["res"] = dd["lr"] + dd["cost"] - dd["pred"] if "cost" in dd else dd["lr"] - dd["pred"]
    big = dd[dd["res"].abs() > 0.05].sort_values("res")
    out[f"{nm}_actual_fund_resid"] = {"n_actual_fund_sessions": int(len(dd)), "median_abs_res": float(dd["res"].abs().median()),
                                      "n_abs_res_gt_5pct": int(len(big)), "n_abs_res_gt_2pct": int((dd["res"].abs() > 0.02).sum()),
                                      "worst": big[["date", "ticker", "e_held", "R", "lr", "res", "state"]].astype(str).head(12).to_dict("records"),
                                      "sum_res_by_sign": [float(dd.loc[dd["res"] > 0, "res"].sum()), float(dd.loc[dd["res"] < 0, "res"].sum())]}
# base exposure by block
bb = E.block_of(base["i"].to_numpy(), c.blp)
out["base_mean_e_by_block"] = {int(b): round(float(v), 3) for b, v in base.groupby(bb)["e_held"].mean().items() if b in fullb}
bx = E.block_of(x7["i"].to_numpy(), c.blp)
out["x7_mean_e_by_block"] = {int(b): round(float(v), 3) for b, v in x7.groupby(bx)["e_held"].mean().items() if b in fullb}
out["x7_share_cash_by_block"] = {int(b): round(float(v), 3) for b, v in x7.groupby(bx)["e_held"].apply(lambda s: (s < 1e-9).mean()).items() if b in fullb}
json.dump(out, open(outp, "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
