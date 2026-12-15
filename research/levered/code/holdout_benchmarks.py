"""HOLDOUT benchmarks (hold stock, hold +2x fund, cash) on the 16 full HOLDOUT blocks, M-pool membership rules
(engine.block_universe point-in-time), for the pool and the named pairs. Usage: python -I -B holdout_benchmarks.py <root> <data_dir> <pairs>"""
import sys, os, json
import numpy as np, pandas as pd
ROOT, DATA, PAIRS = sys.argv[1:4]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "code"))
import engine as E
HO = os.path.join(ROOT, "results", "holdout")
panel = E.load_panel(DATA, end=E.HO_END, finalists_path=os.path.join(ROOT, "docs", "FINALISTS.json"),
                     log_path=os.path.join(HO, "holdout_reads.log"), purpose="HOLDOUT benchmarks (hold stock, hold fund, cash)")
pairs = E.load_pairs(PAIRS)
names = E.universe_names(pairs, panel)
fmap = E.primary_funds(pairs, panel)
bl = E.blocks(panel.cal, "HOLDOUT")
mem = E.block_universe(panel, names, bl)
runs = E.member_runs(mem, bl, first_block=int(bl["block"].min()))
st = E.constant_paths(panel, pairs, runs, fmap, 1.0)
fu = E.constant_paths(panel, pairs, runs, fmap, 2.0)
s = E.path_summary(fu, st, bl, bench_fund=None)
out = {"full_blocks": int(bl["full"].sum()), "names_with_runs": len(runs),
       "pool_hold_stock_annual": s["bench_annual_log_growth"], "pool_hold_fund_annual": s["annual_log_growth"],
       "pool_fund_minus_stock_annual": s["excess_annual"], "pool_fund_minus_stock_t": s["excess_t"],
       "share_fund_sessions_synthetic": s.get("share_sessions_fund_synthetic"), "cash_annual": 0.0, "named": {}}
for u in ("MU", "NVDA", "TSM", "ALAB", "CRDO"):
    a, b = fu[fu["ticker"] == u], st[st["ticker"] == u]
    if a.empty:
        out["named"][u] = "no HOLDOUT member run"
        continue
    x = E.path_summary(a, b, bl)
    out["named"][u] = {"fund": fmap.get(u), "blocks": x["blocks"], "hold_stock_annual": x["bench_annual_log_growth"],
                       "hold_fund_annual": x["annual_log_growth"], "fund_minus_stock_annual": x["excess_annual"],
                       "fund_minus_stock_t": x["excess_t"], "share_fund_sessions_synthetic": x.get("share_sessions_fund_synthetic")}
json.dump(out, open(os.path.join(HO, "benchmarks_holdout.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
