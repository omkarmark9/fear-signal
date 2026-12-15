"""Named-pair table (results/per_pair.csv), long format: one row per (pair, window, pool, strategy, metric).
Assembled from the round's own outputs; the only new computation is the DEV M-pool per-name path summary of the ML
variants (engine.path_summary, the same call holdout_report.py uses for the one-stock rule). No HOLDOUT data is read:
HOLDOUT rows come from results/holdout/benchmarks_holdout.json (computed in the one read).
Usage: python -I -B per_pair.py <levered_root> <data_dir> <pairs_csv>"""
import sys, os, json
import numpy as np, pandas as pd

ROOT, DATA, PAIRS = sys.argv[1], sys.argv[2], sys.argv[3]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "code"))
import engine as E

NAMED = [("MU", "MUU"), ("NVDA", "NVDL"), ("TSM", "TSMX"), ("ALAB", "LABX"), ("CRDO", "CRDU"), ("CBRS", "CBRX"), ("ANT", "ANUU")]
R = os.path.join(ROOT, "results")
rows = []
def add(u, f, window, pool, strategy, metric, value, source, note=""):
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    rows.append({"underlying": u, "fund_2x": f, "window": window, "pool": pool, "strategy": strategy, "metric": metric,
                 "value": value, "source": source, "note": note})

lp = pd.read_csv(PAIRS)
for u, f in NAMED:
    r = lp[lp["ticker"] == f]
    if len(r):
        r = r.iloc[0]
        add(u, f, "info", "", "fund facts", "aum_usd_2026-12-14", r.get("aum_usd"), "letf_pairs.csv")
        add(u, f, "info", "", "fund facts", "first_trade_date", r.get("first_trade_date"), "letf_pairs.csv")
        add(u, f, "info", "", "fund facts", "expense_ratio_pct", r.get("expense_ratio_pct"), "letf_pairs.csv")
    inv = lp[(lp["underlying"] == u) & (lp["direction"] == "inverse") & (lp["leverage"] == -2.0)]
    add(u, f, "info", "", "fund facts", "inverse_2x_funds", ";".join(inv["ticker"].tolist()) or "none", "letf_pairs.csv")

idf = pd.read_csv(os.path.join(R, "identity_actual_funds_dev.csv")).set_index("fund")
for u, f in NAMED:
    if f in idf.index:
        x = idf.loc[f]
        for m in ("sessions", "first", "last", "actual", "pred_syn_cost", "implied_carry", "slope", "resid_sd_bp", "underlying_vol"):
            add(u, f, "DEV", "actual fund", "daily-reset identity", m, x[m], "results/identity_actual_funds_dev.csv")
    else:
        add(u, f, "DEV", "actual fund", "daily-reset identity", "sessions", 0, "results/identity_actual_funds_dev.csv", "no DEV fund prices")
# per-pair drag slope (checker part 1, CHK-3; theory -1)
for u, f, b, se in (("MU", "MUU", -1.187, 0.069), ("NVDA", "NVDL", -1.073, 0.034), ("TSM", "TSMX", -0.847, 0.084)):
    add(u, f, "DEV", "actual fund", "drag regression (log fund - 2 log stock on squared log stock return)", "slope", b,
        "checker/extra_check.py (checker part 1, CHK-3)", "theory -1; SE %.3f" % se)

for v in ["T%02d" % k for k in range(1, 10)]:
    p = os.path.join(R, "dev", v, "per_name.csv")
    if not os.path.exists(p):
        continue
    pn = pd.read_csv(p).set_index("ticker")
    for u, f in NAMED:
        if u in pn.index:
            x = pn.loc[u]
            for m in ("blocks", "S_annual", "B_annual", "excess_annual", "t", "ir"):
                add(u, f, "DEV", "T (from 2023-04-05)", v, m, x[m], f"results/dev/{v}/per_name.csv",
                    "S = strategy log growth/yr, B = hold-stock log growth/yr, excess = S - B")

dev_panel = E.load_panel(DATA, end=E.DEV_END, purpose="per_pair: DEV per-name series (named pairs)")
pairs = E.load_pairs(PAIRS)
names = E.universe_names(pairs, dev_panel)
fmap = E.primary_funds(pairs, dev_panel)
bl = E.blocks(dev_panel.cal, "DEV")
mem = E.block_universe(dev_panel, names, bl)
runsM = E.member_runs(mem, bl, first_block=26)
blpM = bl[bl["block"] >= 26].copy()
stock = E.constant_paths(dev_panel, pairs, runsM, fmap, 1.0)
fund = E.constant_paths(dev_panel, pairs, runsM, fmap, 2.0)
srcs = [(f"M{k:02d}", os.path.join(R, "dev", f"M{k:02d}", "daily_returns.parquet")) for k in range(1, 10)]
srcs.append(("M03-X7dd25-K1", os.path.join(R, "dev", "exits_ml", "x7", "M03-X7dd25-K1", "daily_returns.parquet")))
for u, f in NAMED:
    su = stock[stock["ticker"] == u]; fu = fund[fund["ticker"] == u]
    if len(su) == 0:
        add(u, f, "DEV", "M (from 2024-03-07)", "hold stock", "blocks", 0, "engine.constant_paths", "no DEV member run")
        continue
    sf = E.path_summary(fu, su, blpM)
    add(u, f, "DEV", "M (from 2024-03-07)", "hold +2x fund (primary; synthetic before launch)", "annual_log_growth", sf["annual_log_growth"], "engine.constant_paths")
    add(u, f, "DEV", "M (from 2024-03-07)", "hold +2x fund (primary; synthetic before launch)", "share_sessions_fund_synthetic", sf.get("share_sessions_fund_synthetic"), "engine.constant_paths")
    add(u, f, "DEV", "M (from 2024-03-07)", "hold stock", "annual_log_growth", sf["bench_annual_log_growth"], "engine.constant_paths", "full blocks only (CHK-5)")
    add(u, f, "DEV", "M (from 2024-03-07)", "hold stock", "blocks", sf["blocks"], "engine.constant_paths")
    for v, p in srcs:
        d = pd.read_parquet(p)
        du = d[d["ticker"] == u]
        if len(du) == 0:
            continue
        s = E.path_summary(du, su, blpM, bench_fund=fu)
        for m in ("blocks", "annual_log_growth", "excess_annual", "excess_t", "ir", "excess_vs_fund_annual",
                  "max_drawdown_worst_run", "turnover_per_year", "share_sessions_fund_synthetic"):
            add(u, f, "DEV", "M (from 2024-03-07)", v, m, s.get(m), os.path.relpath(p, ROOT),
                "excess = vs hold-stock; share_sessions_fund_synthetic is a share of ALL sessions" if m == "share_sessions_fund_synthetic" else "")

bh = json.load(open(os.path.join(R, "holdout", "benchmarks_holdout.json")))
for u, f in NAMED:
    x = bh["named"].get(u)
    if not x:
        add(u, f, "HOLDOUT", "M membership", "hold stock / hold fund", "blocks", 0, "results/holdout/benchmarks_holdout.json", "no HOLDOUT member run")
        continue
    for m in ("fund", "blocks", "hold_stock_annual", "hold_fund_annual", "fund_minus_stock_annual", "fund_minus_stock_t", "share_fund_sessions_synthetic"):
        add(u, f, "HOLDOUT", "M membership (16 full blocks)", "hold stock / hold fund", m, x.get(m), "results/holdout/benchmarks_holdout.json")

ho = json.load(open(os.path.join(R, "holdout", "holdout_results.json")))
for u, f in NAMED:
    x = ho["one_stock"]["per_name"].get(u)
    if x:
        for m, v in x.items():
            add(u, f, "DEV", "M (from 2024-03-07)", "ONE-STOCK rule under M03-X7dd25-K1", m, v, "results/holdout/holdout_results.json",
                "DEV in-sample; HOLDOUT NOT RUN; fragile (ADV-1)")
out = pd.DataFrame(rows)
out.to_csv(os.path.join(R, "per_pair.csv"), index=False)
print(len(out), "rows")
piv = out[(out["window"] == "DEV") & (out["pool"].str.startswith("M")) & (out["metric"].isin(["excess_annual", "excess_t"]))]
print(piv.pivot_table(index=["strategy"], columns=["underlying", "metric"], values="value", aggfunc="first").round(3).to_string())
