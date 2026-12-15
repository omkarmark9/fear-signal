"""Adversarial review: M03-X7dd25-K1 restricted to (name, block) where the primary +2x fund actually traded at the
block start (point-in-time fund universe / actual-fund availability). DEV only.
Usage: python -I adv_m03b.py CODE_DIR DATA_DIR PAIRS_CSV FEAR_ROOT RESULTS_DEV OUT_JSON"""
import sys, json
code, data, pairs, fear, resdev, outp = sys.argv[1:7]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
c = U.setup(data, pairs, fear)
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
k = 252 / 21
bl = c.blp[c.blp["full"]]
avail = {}
for t in c.runs:
    f = c.fmap.get(t)
    vm = E.fund_valid_mask(c.panel, c.pairs, f) if f else np.zeros(c.n, bool)
    for _, r in bl.iterrows():
        avail[(t, int(r["block"]))] = bool(vm[int(r["s"])])
out = {"n_name_blocks_avail": int(sum(avail.values())), "n_name_blocks_total": len(avail)}
def tab(d):
    a = E.block_table(d, c.blp).rename(columns={"lr": "S"})
    b = E.block_table(st, c.blp).rename(columns={"lr": "B"})
    m = a.merge(b, on=["block", "ticker"])
    m = m[m["block"].isin(bl["block"])]
    m["av"] = [avail.get((t, int(b)), False) for t, b in zip(m["ticker"], m["block"])]
    m["D"] = m["S"] - m["B"]
    return m
for nm, path in (("x7", f"{resdev}/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet"), ("base", f"{resdev}/M03/daily_returns.parquet")):
    m = tab(pd.read_parquet(path))
    for lab, sel in (("all", m), ("actual_fund_available", m[m["av"]]), ("no_actual_fund", m[~m["av"]])):
        g = sel.groupby("block")["D"].mean()
        reg = g.index.map(c.regime)
        out[f"{nm}_{lab}"] = {"blocks": int(len(g)), "mean_names": float(sel.groupby("block").size().mean()),
                              "excess_annual": float(g.mean() * k), "t": float(E.t_stat(g.to_numpy())),
                              "calm": float(g[reg == "calm"].mean() * k), "volatile": float(g[reg == "volatile"].mean() * k),
                              "excess_drop_blocks_37_38": float(g.drop([37, 38], errors="ignore").mean() * k),
                              "by_block": {int(b): round(float(x), 4) for b, x in g.items()}}
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out, indent=1))
