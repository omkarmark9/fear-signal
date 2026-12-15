"""Actual-fund vs synthetic-fund split of the theorem path results on DEV (the brief: synthetic-fund results are
always flagged and reported separately from actual-fund results). Post-processing only: reads the daily files written
by theorems_paths.py and splits each (name, full block) by whether the name's primary +2x fund had a valid actual
return on every session of the block (engine.fund_returns 'use' mask: valid, not a bad bar).

Usage: nice -n 19 python -I -B theorems_actual_split.py <data_dir> <pairs.csv> <levered_root>
Writes results/dev/theorem_paths_actual_vs_synthetic.csv
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    data_dir, pairs_path, root = argv[:3]
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(root, "code"))
    import engine as E
    panel = E.load_panel(data_dir, end=E.DEV_END)
    pairs = E.load_pairs(pairs_path)
    fmap = E.primary_funds(pairs, panel)
    names = E.universe_names(pairs, panel)
    bl = E.blocks(panel.cal, "DEV")
    mem = E.block_universe(panel, names, bl)
    runs = E.member_runs(mem, bl, first_block=15)
    blp = bl[bl["block"] >= 15]
    full = blp[blp["full"]]
    hs = E.constant_paths(panel, pairs, runs, fmap, 1.0)
    hf = E.constant_paths(panel, pairs, runs, fmap, 2.0)
    act_blk = {}
    for t in runs:
        _, use, _ = E.fund_returns(panel, pairs, t, fmap.get(t), 2.0)
        for _, r in full.iterrows():
            act_blk[(t, int(r["block"]))] = bool(use[int(r["s"]):int(r["e"]) + 1].all())
    B = E.block_table(hs, blp).rename(columns={"lr": "B"})
    BF = E.block_table(hf, blp).rename(columns={"lr": "BF"})
    k = E.TRADING_DAYS / E.BLOCK
    dev = os.path.join(root, "results", "dev")
    ex = os.path.join(dev, "exits_theorems", "x7")
    ids = [f"T0{i}" for i in range(1, 10)] + sorted(os.listdir(ex)) if os.path.isdir(ex) else []
    rows = []
    for cid in ids:
        f = os.path.join(dev, cid, "daily.parquet") if "-X7" not in cid else os.path.join(ex, cid, "daily.parquet")
        if not os.path.exists(f):
            continue
        d = pd.read_parquet(f)
        S = E.block_table(d, blp).rename(columns={"lr": "S"})
        m = S.merge(B, on=["block", "ticker"]).merge(BF, on=["block", "ticker"])
        m = m[m["block"].isin(full["block"])]
        m["actual"] = [act_blk.get((t, int(b)), False) for t, b in zip(m["ticker"], m["block"])]
        m["D"] = m["S"] - m["B"]
        m["DF"] = m["BF"] - m["B"]
        for lab, sub in (("actual_fund_all_block", m[m["actual"]]), ("synthetic_some_session", m[~m["actual"]])):
            g = sub.groupby("block").agg(D=("D", "mean"), DF=("DF", "mean"), n=("ticker", "nunique"))
            rows.append({"combination": cid, "subset": lab, "name_blocks": int(len(sub)), "blocks": int(len(g)),
                         "mean_names_per_block": float(g["n"].mean()) if len(g) else float("nan"),
                         "excess_vs_stock_annual": float(g["D"].mean() * k) if len(g) else float("nan"),
                         "block_t": E.t_stat(g["D"].to_numpy()) if len(g) > 1 else float("nan"),
                         "hold_fund_minus_stock_annual_same_cells": float(g["DF"].mean() * k) if len(g) else float("nan")})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(dev, "theorem_paths_actual_vs_synthetic.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out[out["combination"].str.len() == 3].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
