"""Independent checker: path finalist M03-X7dd25-K1 block excess vs hold-stock on DEV from its daily per-name series
and raw adjusted closes (own code). Usage: python -I m03_check.py DATA_DIR RESULTS_DIR OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd

data_dir, R, out_json = sys.argv[1:4]
frames = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "adj_close"])
          for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(frames); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
C = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
LS = np.log(C / C.shift(1))
vix = pd.read_csv(os.path.join(R, "vix_closes_dev.csv"))
out = {}
for vid in ("M03-X7dd25-K1", "M03"):
    p = os.path.join(R, "dev", "exits_ml", "x7", vid, "daily_returns.parquet") if "X7" in vid else os.path.join(R, "dev", vid, "daily_returns.parquet")
    x = pd.read_parquet(p)
    x["date"] = pd.to_datetime(x["date"])
    x["blk"] = x["i"] // 21
    rows = []
    for (b, tk), g in x.groupby(["blk", "ticker"]):
        sess = g.i.to_numpy()
        if len(sess) < 21:
            continue
        strat = g.lr.sum()
        stock = LS[tk].iloc[sess].sum()
        rows.append((b, tk, strat, stock, g.cost.sum()))
    D = pd.DataFrame(rows, columns=["blk", "tk", "strat", "stock", "cost"])
    for net in ("lr_as_is", "lr_minus_cost"):
        d = D.copy()
        if net == "lr_minus_cost":
            d["strat"] = d.strat - d.cost
        blk = d.groupby("blk").apply(lambda g: (g.strat - g.stock).mean())
        n = len(blk)
        t = blk.mean() / (blk.std(ddof=1) / np.sqrt(n))
        out[f"{vid}:{net}"] = dict(full_blocks=int(n), first_block=int(blk.index.min()), excess_annual=float(blk.mean() * 12),
                                   block_t=float(t), ir=float(blk.mean() / blk.std(ddof=1) * np.sqrt(12)),
                                   names_per_block=float(d.groupby("blk").size().mean()), block_D=[float(v) for v in blk.values])
sel = json.load(open(os.path.join(R, "selection.json")))
team = sel["path_finalists"][0]
out["team"] = dict(excess=team["excess"], ir=team["ir"], t=team["t"], blocks=team["blocks"], D=team["dev_block_D"])
mine = out["M03-X7dd25-K1:lr_as_is"]["block_D"]
out["max_abs_diff_block_D_vs_team"] = float(np.max(np.abs(np.array(mine) - np.array(team["dev_block_D"])))) if len(mine) == len(team["dev_block_D"]) else "length differs"
json.dump(out, open(out_json, "w"), indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "block_D" and kk != "D"}) for k, v in out.items()}, indent=1))
