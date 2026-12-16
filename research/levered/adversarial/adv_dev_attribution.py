"""Adversary, DEV ONLY (2024-03-07..2025-06-30, M pool; no HOLDOUT price is read): did the source of the HOLDOUT
excess (the model's month-by-month aggregate exposure level) exist on DEV? Context for the HOLDOUT diagnosis.

Same attribution as adversarial/adv_ho_forecast.py (d) on the frozen DEV paths of M03 and M03-X7dd25-K1 (re-simulated
from results/variants/M03/targets.parquet and checked against results/dev/M03/daily_returns.parquet and
results/dev/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet), plus the same counterfactuals as
adversarial/adv_ho_leverage.py: constant e at the base's mean held exposure, and the aggregate exposure path
(cross-name mean of the live decision targets applied to every name), each without and with X7; and the correlation of
the aggregate decision target with the next block's cross-name mean hold-stock log growth over the 15 DEV blocks.
Output: adversarial/adv_dev_attribution.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_dev_attribution.py"""
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E, U = A.E, A.U
import ml_x7 as X

c = U.setup(A.DATA, A.PAIRS, A.FEAR)
assert c.cal[-1] <= E.DEV_END
T, D = X.load_targets(c, "M03")
c.runs = {t: r for t, r in c.runs.items() if np.isfinite(T[:, c.names.index(t)]).any()}
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
base = A.sim(c, T, D)
fin = A.sim(c, T, D, x7=True)
ref_b = pd.read_parquet(os.path.join(A.W, "results", "dev", "M03", "daily_returns.parquet"))
ref_f = pd.read_parquet(os.path.join(A.W, "results", "dev", "exits_ml", "x7", "M03-X7dd25-K1", "daily_returns.parquet"))
res = {"label": "DEV ONLY (no HOLDOUT read); adversary context for the HOLDOUT diagnosis"}


def same(a, b):
    m = a.merge(b, on=["i", "ticker", "run"], suffixes=("", "_r"))
    return {"rows": int(len(m)), "rows_a": int(len(a)), "rows_b": int(len(b)), "max_abs_lr_diff": float(np.max(np.abs(m["lr"] - m["lr_r"])))}


res["reproduction"] = {"base": same(base, ref_b), "finalist": same(fin, ref_f)}
jm = {t: j for j, t in enumerate(c.names)}
n, k = T.shape
dec = np.flatnonzero(D)
LIVE = np.zeros((n, k), bool)
for t, rl in c.runs.items():
    for (i0, i1) in rl:
        for r in dec:
            if i0 <= r < i1:
                LIVE[r, jm[t]] = True
LIVE &= np.isfinite(T)
fb = c.blp[c.blp["full"]].reset_index(drop=True)


def attribution(daily, label):
    d = daily.sort_values(["ticker", "run", "i"]).reset_index(drop=True).copy()
    prev = d.groupby(["ticker", "run"])["e_held"].shift(1)
    first = prev.isna()
    op = []
    for q in np.flatnonzero(first.to_numpy()):
        t, i = d.at[q, "ticker"], int(d.at[q, "i"])
        e0 = T[i - 1, jm[t]]
        w = E.holdings(float(e0), "frontier") if np.isfinite(e0) else (0, 0, 0, 1)
        op.append(w[0] + 2 * w[1] - 2 * w[2])
    prev.loc[first] = op
    d["e"] = prev.to_numpy()
    R = np.full(len(d), np.nan)
    for t, g in d.groupby("ticker"):
        R[g.index.to_numpy()] = c.panel.stock_returns(t)[g["i"].to_numpy()]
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
    for col in ("x", "level", "timing", "xsec", "variance", "residual"):
        g = d.groupby(["block", "ticker"])[col].sum().groupby(level=0).mean()
        out[col] = {"annual": float(g.mean() * A.KB), "t": A.tstat(g.to_numpy())}
    return out


res["attribution"] = {"base": attribution(base, "M03 base (DEV)"), "finalist": attribution(fin, "M03-X7dd25-K1 (DEV)")}
e_base = float(base["e_held"].mean())
agg = np.full(n, np.nan)
for r in dec:
    agg[r] = T[r, LIVE[r]].mean()
rows = []
for lab, Xm in (("const_base_mean", np.where(np.isfinite(T), e_base, np.nan)),
                ("aggregate exposure path (const_per_date)", np.where(np.isfinite(T), agg[:, None], np.nan))):
    for x7 in (False, True):
        s = A.summ(c, A.sim(c, Xm, D, x7=x7), st, lab + (" + X7" if x7 else ""))
        rows.append(s)
rows = [A.summ(c, base, st, "M03 base (DEV)"), A.summ(c, fin, st, "M03-X7dd25-K1 (DEV)")] + rows
res["rows"] = rows
m = A.name_block_table(c, base, st)
Bs = m.groupby("block")["B"].mean()
tg_mean = np.array([T[int(b["s"]) - 1, LIVE[int(b["s"]) - 1]].mean() for _, b in fb.iterrows()])
res["aggregate_timing"] = {"mean_target_by_block": [float(x) for x in tg_mean], "B_by_block": [float(x) for x in Bs.to_numpy()],
                           "corr_mean_target_vs_B": float(np.corrcoef(tg_mean, Bs.to_numpy())[0, 1]),
                           "blocks": [int(b) for b in fb["block"]]}
A.jdump(res, os.path.join(A.ADV, "adv_dev_attribution.json"))
print(res["reproduction"])
for who in ("base", "finalist"):
    a = res["attribution"][who]
    print(who, "e_bar", round(a["e_bar"], 3), {kk: (round(a[kk]["annual"], 4), round(a[kk]["t"], 2)) for kk in
                                               ("x", "level", "timing", "xsec", "variance", "residual")})
for r in rows:
    print(f"{r['label']:45s} {r['excess_annual']:+.4f} t {r['t']:+.2f} calm {r['calm']:+.4f} vol {r['volatile']:+.4f} meanE {r['mean_exposure']:.3f}")
print({kk: v for kk, v in res["aggregate_timing"].items() if not isinstance(v, list)})
print([round(x, 3) for x in tg_mean], [round(x, 3) for x in Bs.to_numpy()])
