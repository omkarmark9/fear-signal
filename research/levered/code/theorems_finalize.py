"""Collect the theorem family's DEV results into the plan's tables (no new strategy returns are fitted here).

Usage: nice -n 19 python -I -B theorems_finalize.py <data_dir> <pairs.csv> <config.json> <levered_root>

Writes results/dev/exits_theorems/summary.csv (one row per X7 and T10 exit combination), results/dev/
theorem_combinations_dev.csv (all 77 theorem combinations of config.json with their DEV one-sided p), results/dev/
pbo_T_paths.json (CSCV PBO of the T path pool, section 10), results/dev/T10/daily_x0.parquet (T10's daily exposure
path under X0) and results/dev/theorems_coverage.json.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    data_dir, pairs_path, config, root = argv[:4]
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(root, "code"))
    import engine as E
    cfg = json.load(open(config))
    K = int(cfg["multiple_testing"]["K"])
    dev = os.path.join(root, "results", "dev")
    exd = os.path.join(dev, "exits_theorems")
    base = pd.read_csv(os.path.join(dev, "theorem_paths_summary.csv"))
    x7 = pd.read_csv(os.path.join(exd, "x7_summary.csv"))
    t10 = pd.read_csv(os.path.join(exd, "t10_summary.csv"))

    # ---- exits summary: X7 + T10 rows ----
    ex = pd.concat([x7.assign(source="path X7"), t10.assign(source="T10 event exits")], ignore_index=True, sort=False).copy()
    pdev = np.where(ex["kind"] == "path", ex["one_sided_p_vs_stock"], ex["one_sided_p_vs_C3"])
    ex = pd.concat([ex, pd.DataFrame({"one_sided_p_dev": pdev,
                                      "p_test": np.where(ex["kind"] == "path",
                                                         "block t of excess vs hold-stock (df = blocks - 1)",
                                                         "episode t of per-trade log excess over its C3 entries (df = episodes - 1)"),
                                      "bonferroni_K285_bound": np.minimum(pdev * K, 1.0), "K_total": K},
                                     index=ex.index)], axis=1)
    ex.to_csv(os.path.join(exd, "summary.csv"), index=False)

    # ---- every theorem combination of config.json ----
    combos = [c for c in cfg["combinations"] if c["id"].startswith("T")]
    rows = []
    for c in combos:
        cid = c["id"]
        if c["kind"] == "path" and c["exit"] == "none":
            r = base[base["variant_id"] == cid]
            if r.empty:
                rows.append({"combination": cid, "status": "NOT RUN"}); continue
            r = r.iloc[0]
            rows.append({"combination": cid, "status": "run", "kind": "path base", "estimate_annual": r["excess_annual"],
                         "t": r["excess_t"], "df": int(r["blocks"]) - 1, "one_sided_p": r["one_sided_p_block_t"],
                         "ir": r["ir"], "calm": r.get("excess_annual_calm"), "volatile": r.get("excess_annual_volatile")})
        else:
            r = ex[ex["combination"] == cid]
            if r.empty:
                rows.append({"combination": cid, "status": "NOT RUN"}); continue
            r = r.iloc[0]
            if r["kind"] == "path":
                rows.append({"combination": cid, "status": "run", "kind": "path X7",
                             "estimate_annual": r["excess_vs_stock_annual"], "t": r["excess_vs_stock_t"],
                             "df": int(r["blocks"]) - 1, "one_sided_p": r["one_sided_p_vs_stock"], "ir": r["ir_vs_stock"],
                             "calm": r["excess_calm"], "volatile": r["excess_volatile"]})
            else:
                rows.append({"combination": cid, "status": "run", "kind": "T10 event",
                             "estimate_annual": r["signal_adds_G"] * E.TRADING_DAYS, "t": r["excess_over_C3_t"],
                             "df": int(r["excess_over_C3_episodes"]) - 1, "one_sided_p": r["one_sided_p_vs_C3"],
                             "G_own_annual": r["G_own_annual"], "calm": r["excess_over_C3_calm"],
                             "volatile": r["excess_over_C3_volatile"]})
    allc = pd.DataFrame(rows)
    allc["bonferroni_K285_bound"] = np.minimum(allc["one_sided_p"] * K, 1.0)
    p = allc["one_sided_p"].to_numpy(float)
    ok = np.isfinite(p)
    allc["holm_within_theorem_77_info"] = np.nan
    allc.loc[ok, "holm_within_theorem_77_info"] = E.holm(p[ok])
    allc["K_total"] = K
    allc.to_csv(os.path.join(dev, "theorem_combinations_dev.csv"), index=False)

    # ---- PBO of the T path pool (bases + X7 versions; daily cross-name excess vs hold-stock; S = 16) ----
    panel = E.load_panel(data_dir, end=E.DEV_END)
    pairs = E.load_pairs(pairs_path)
    fmap = E.primary_funds(pairs, panel)
    names = E.universe_names(pairs, panel)
    bl = E.blocks(panel.cal, "DEV")
    mem = E.block_universe(panel, names, bl)
    runs = E.member_runs(mem, bl, first_block=15)
    blp = bl[bl["block"] >= 15]
    hs = E.constant_paths(panel, pairs, runs, fmap, 1.0)
    fs = blp.loc[blp["full"], ["s", "e"]].to_numpy()
    sess = np.concatenate([np.arange(s, e + 1) for s, e in fs])
    hsx = hs[hs["i"].isin(sess)][["i", "ticker", "run", "lr"]]
    cols, names_c, blocks_c = [], [], []
    path_ids = [c["id"] for c in combos if c["kind"] == "path"]
    for cid in path_ids:
        f = os.path.join(dev, cid, "daily.parquet") if "-X7" not in cid else os.path.join(exd, "x7", cid, "daily.parquet")
        if not os.path.exists(f):
            continue
        d = pd.read_parquet(f, columns=["i", "ticker", "run", "lr"])
        d = d[d["i"].isin(sess)].merge(hsx, on=["i", "ticker", "run"], suffixes=("", "_b"))
        s = (d["lr"] - d["lr_b"]).groupby(d["i"]).mean().reindex(sess)
        cols.append(s.to_numpy(float)); names_c.append(cid)
        eb = E.excess_blocks(pd.read_parquet(f), hs, blp)
        blocks_c.append(eb.loc[eb["full"], "D"].to_numpy(float))
    M = np.column_stack(cols)
    pbo = E.pbo_cscv(np.nan_to_num(M), S=16)
    srs = np.array([b.mean() / b.std(ddof=1) for b in blocks_c])
    V = float(np.var(srs, ddof=1))
    sr0 = E.expected_max_sr(V, K)
    dsr = {cid: {"sr_block": float(sr), "dsr": E.deflated_sharpe(b, sr0)} for cid, sr, b in zip(names_c, srs, blocks_c)}
    out = {"pool": "T paths (T01-T09 bases and their X7 versions)", "columns": len(names_c), "sessions": int(M.shape[0]),
           "S": 16, **pbo, "dsr_info": {"V_sr_across_pool": V, "K": K, "SR0_per_block": sr0, "per_combination": dsr},
           "note": "PBO > 0.5 caps the pool's finalists at 'promising' (section 10); DSR here is information for every "
                   "T path combination (the plan computes it for finalists)"}
    with open(os.path.join(dev, "pbo_T_paths.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("PBO T paths", json.dumps({k: out[k] for k in ("columns", "sessions", "pbo", "n_splits", "median_logit")}))
    print("SR0", sr0, "max block SR", srs.max(), "best", names_c[int(np.argmax(srs))])

    # ---- T10 daily exposure path under X0 (per trade; the sleeve's legs drift; costs at entry and exit) ----
    tr = pd.read_parquet(os.path.join(dev, "T10", "exits", "T10-mix-X0-any", "trades.parquet"))
    rows = []
    for k, r in enumerate(tr.itertuples()):
        cs = panel.C[r.ticker].to_numpy(float)
        rf, act, _ = E.fund_returns(panel, pairs, r.ticker, fmap.get(r.ticker) if r.fund_vehicle == "fund_actual" else None,
                                    2.0)
        h = int(round(r.h_S))
        vS = r.wS * (1 - E.COST["stock"]); vF = r.wF * (1 - E.COST["fund"]); vC = 1 - r.wS - r.wF
        prev = 1.0                       # the entry cost falls in the first session
        for j in range(1, h + 1):
            t = r.i + j
            vS *= cs[t] / cs[t - 1]; vF *= 1 + rf[t]
            V = vS + vF + vC
            if j == h:
                V = vS * (1 - E.COST["stock"]) + vF * (1 - E.COST["fund"]) + vC
            rows.append({"trade": k, "ticker": r.ticker, "signal_date": r.date, "date": panel.cal[t], "i": t,
                         "e_held": (vS + 2 * vF) / (vS + vF + vC) if j < h else 0.0, "lr": math.log(V / prev),
                         "fund_vehicle": r.fund_vehicle})
            prev = V
    dx = pd.DataFrame(rows)
    dx.to_parquet(os.path.join(dev, "T10", "daily_x0.parquet"), index=False)
    chk = dx.groupby("trade")["lr"].sum().to_numpy() - np.log1p(tr["R"].to_numpy())
    print("T10 daily path check: max |sum daily lr - trade log return| =", float(np.max(np.abs(chk))))

    cov = {"window": "DEV 2022-01-03..2025-06-30 only (panel loaded through 2025-06-30; no HOLDOUT session read)",
           "path_pool": "T (from DEV block 15, opening close 2023-04-04; 26 full blocks)",
           "path_names": int(len(runs)), "universe_names_with_price": len(names),
           "named_pairs": {u: ("in T-pool runs" if u in runs else "no DEV member block (not in runs)")
                           for u in ("MU", "NVDA", "TSM", "ALAB", "CRDO", "CBRS", "ANT")},
           "combinations_run": int((allc["status"] == "run").sum()), "combinations_in_config": len(combos),
           "not_run": allc.loc[allc["status"] != "run", "combination"].tolist(), "K_total": K,
           "pbo_T_paths": out["pbo"]}
    with open(os.path.join(dev, "theorems_coverage.json"), "w") as fh:
        json.dump(cov, fh, indent=1)
    print(json.dumps(cov))


if __name__ == "__main__":
    main()
