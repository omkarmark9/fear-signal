"""Adversarial review: M03-X7dd25-K1 block concentration, leverage/beta and matched-exposure tests (DEV only).
Usage: python -I adv_m03.py CODE_DIR DATA_DIR PAIRS_CSV FEAR_ROOT RESULTS_DEV OUT_JSON"""
import sys, json, math
code, data, pairs, fear, resdev, outp = sys.argv[1:7]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
c = U.setup(data, pairs, fear)
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
out = {}
def blocks_of(d, bench):
    eb = E.excess_blocks(d, bench, c.blp)
    return eb[eb["full"]].copy()
x7 = pd.read_parquet(f"{resdev}/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet")
base = pd.read_parquet(f"{resdev}/M03/daily_returns.parquet")
k = 252 / 21
for nm, d in (("x7", x7), ("base", base)):
    fb = blocks_of(d, st)
    D = fb["D"].to_numpy()
    reg = fb["block"].map(c.regime)
    o = {"blocks": len(fb), "excess_annual": float(D.mean() * k), "t": float(E.t_stat(D)),
         "block_D_sorted_annualized": [round(float(x) * k, 3) for x in np.sort(D)[::-1]],
         "block_table": [{"block": int(b), "start": str(s)[:10], "D": round(float(dd), 4), "S": round(float(ss), 4),
                          "B": round(float(bb), 4), "regime": rg} for b, s, dd, ss, bb, rg in
                         zip(fb["block"], fb["start"], fb["D"], fb["S"], fb["B"], reg)]}
    order = np.argsort(D)[::-1]
    o["excess_drop_top1"] = float(np.delete(D, order[:1]).mean() * k)
    o["t_drop_top1"] = float(E.t_stat(np.delete(D, order[:1])))
    o["excess_drop_top2"] = float(np.delete(D, order[:2]).mean() * k)
    o["share_of_sum_top1"] = float(D[order[0]] / D.sum()) if D.sum() != 0 else None
    o["share_of_sum_top2"] = float(D[order[:2]].sum() / D.sum()) if D.sum() != 0 else None
    sess = np.concatenate([np.arange(s, e + 1) for s, e in c.blp.loc[c.blp["full"], ["s", "e"]].to_numpy()])
    dd = d[d["i"].isin(sess)]
    o["mean_e_held"] = float(dd["e_held"].mean())
    o["share_cash_sessions"] = float((dd["e_held"] < 1e-9).mean())
    o["share_fund_sessions"] = float((dd["e_held"] > 1 + 1e-9).mean())
    o["share_fund_synth_of_fund_sessions"] = float(dd.loc[dd["e_held"] > 1 + 1e-9, "fund_synth"].mean())
    m = dd.merge(st[["i", "ticker", "lr"]], on=["i", "ticker"], suffixes=("", "_b"))
    o["daily_vol_strat_xs_mean"] = float(m.groupby("i")["lr"].mean().std() * math.sqrt(252))
    o["daily_vol_bench_xs_mean"] = float(m.groupby("i")["lr_b"].mean().std() * math.sqrt(252))
    pn = m.groupby("ticker").agg(sd_s=("lr", "std"), sd_b=("lr_b", "std"))
    o["median_name_vol_ratio"] = float((pn["sd_s"] / pn["sd_b"]).median())
    # timing vs static decomposition on simple returns (per row): e_held * R_stock
    R = np.expm1(m["lr_b"].to_numpy())
    e = m["e_held"].to_numpy()
    m["eR"] = e * R
    g = m.groupby("ticker")
    stat = []; timing = []
    for t, gg in g:
        ee = gg["e_held"].to_numpy(); rr = np.expm1(gg["lr_b"].to_numpy())
        stat.append((ee.mean() - 1) * rr.mean()); timing.append(np.mean((ee - ee.mean()) * (rr - rr.mean())))
    o["per_name_mean_daily_static_part_annual"] = float(np.mean(stat) * 252)
    o["per_name_mean_daily_timing_part_annual"] = float(np.mean(timing) * 252)
    out[nm] = o
# constant-exposure benchmarks at the strategy's mean exposure and at the vol ratio
for lab, ev in (("e_mean_x7", out["x7"]["mean_e_held"]), ("e_mean_base", out["base"]["mean_e_held"]),
                ("e_volratio_x7", out["x7"]["median_name_vol_ratio"]), ("e_1p2", 1.2), ("e_0p8", 0.8)):
    cp = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, float(ev))
    fb_c = blocks_of(cp, st)
    r = {"e": float(ev), "const_excess_vs_stock_annual": float(fb_c["D"].mean() * k), "t": float(E.t_stat(fb_c["D"]))}
    for nm, d in (("x7", x7), ("base", base)):
        fb2 = blocks_of(d, cp)
        r[f"{nm}_excess_vs_const_annual"] = float(fb2["D"].mean() * k)
        r[f"{nm}_excess_vs_const_t"] = float(E.t_stat(fb2["D"]))
        reg = fb2["block"].map(c.regime)
        r[f"{nm}_vs_const_calm"] = float(fb2.loc[reg == "calm", "D"].mean() * k)
        r[f"{nm}_vs_const_volatile"] = float(fb2.loc[reg == "volatile", "D"].mean() * k)
    out[lab] = r
# MU one-stock
for nm, d in (("x7", x7), ("base", base)):
    for u in ("MU", "NVDA", "TSM"):
        du = d[d["ticker"] == u]; su = st[st["ticker"] == u]
        fb = blocks_of(du, su)
        D = fb["D"].to_numpy()
        order = np.argsort(D)[::-1]
        out[f"{nm}_{u}"] = {"blocks": len(fb), "excess_annual": float(D.mean() * k), "t": float(E.t_stat(D)),
                            "S_annual": float(fb["S"].mean() * k), "B_annual": float(fb["B"].mean() * k),
                            "D_by_block": {str(s)[:10]: round(float(x), 4) for s, x in zip(fb["start"], D)},
                            "excess_drop_top1": float(np.delete(D, order[:1]).mean() * k),
                            "t_drop_top1": float(E.t_stat(np.delete(D, order[:1]))),
                            "excess_drop_top2": float(np.delete(D, order[:2]).mean() * k),
                            "mean_e": float(du["e_held"].mean()),
                            "fund_synth_share_of_fund_sessions": float(du.loc[du["e_held"] > 1 + 1e-9, "fund_synth"].mean()) if (du["e_held"] > 1 + 1e-9).any() else None}
json.dump(out, open(outp, "w"), indent=1, default=str)
print(json.dumps({k2: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("block_table", "D_by_block")}) for k2, v in out.items()}, indent=1, default=str))
