"""HOLDOUT read-out for the pre-declared finalists (PREREG sections 10, 12, 13). Uses the DEV selection
(results/selection.json, docs/FINALISTS.json) and the one HOLDOUT run of T10 (code/theorems_t10_holdout.py).
M03-X7dd25-K1's HOLDOUT run is NOT RUN (time limit), so its hypotheses enter Holm as p = 1 (conservative).
Usage: python -I -B holdout_report.py <root> <data_dir> <pairs_csv>"""
import sys, os, json, math
import numpy as np, pandas as pd
from scipy import stats

ROOT, DATA, PAIRS = sys.argv[1], sys.argv[2], sys.argv[3]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "code"))
import engine as E

HO = os.path.join(ROOT, "results", "holdout")
sel = json.load(open(os.path.join(ROOT, "results", "selection.json")))
K = 285
K_AMENDED = 292  # Amendment 1 (ADV-10): + the 7 M03 100-tree sensitivity combinations that were run and seen
out = {"window": "HOLDOUT 2025-07-01..2026-11-27 (one read)", "selection_file": "results/selection.json",
       "finalists": sel["finalists"]}

# ------------------------------------------------------------------ T10 event finalist
FID = "T10-mix-X2_a10b10-K1"
summ = pd.read_csv(os.path.join(HO, "T10", "t10_holdout_summary.csv")).set_index("combination")
tr = pd.read_parquet(os.path.join(HO, "T10", "exits", FID, "trades.parquet"))
x0 = pd.read_parquet(os.path.join(HO, "T10", "exits", "T10-mix-X0-any", "trades.parquet"))
panel = E.load_panel(DATA, end=E.HO_END, finalists_path=os.path.join(ROOT, "docs", "FINALISTS.json"),
                     log_path=os.path.join(HO, "holdout_reads.log"), purpose="HOLDOUT report re-run after fixes H-1..H-4 and Amendment 1 (K 292): block calendar for T10 block series; same finalists, no re-selection")
blH = E.blocks(panel.cal, "HOLDOUT")
fullH = blH[blH["full"]]
years = (fullH["e"].max() - fullH["s"].min() + 1) / E.TRADING_DAYS
# Fix H-4 (2026-12-15): trades per year over the whole HOLDOUT span (356 sessions incl. the partial block),
# because the trade count includes trades in the partial block; the full-block rate is reported beside it.
years_all = (blH["e"].max() - blH["s"].min() + 1) / E.TRADING_DAYS


def ev_stats(tr, cid):
    r = summ.loc[cid]
    lg = np.log1p(tr["R"].to_numpy(float))
    et3 = E.episode_t(tr["x_c3"], tr["episode"])
    et1 = E.episode_t(tr["x_c1"], tr["episode"])
    etR = E.episode_t(tr["R"], tr["episode"])
    tr = tr.copy()
    tr["block"] = E.block_of(tr["exit_i"].to_numpy(), blH)
    bs = tr[tr["block"].isin(fullH["block"])].groupby("block")["R"].apply(lambda x: np.log1p(x).sum())
    bs = bs.reindex(fullH["block"]).fillna(0.0)
    sh = E.sharpe_lo(np.expm1(bs.to_numpy()), 12.0)
    m = tr.merge(x0[["ticker", "i", "R"]].rename(columns={"R": "R_x0"}), on=["ticker", "i"])
    m["x_x0"] = np.log1p(m["R"]) - np.log1p(m["R_x0"])
    etx0 = E.episode_t(m["x_x0"], m["episode"])
    hk = E.growth_half_kelly(tr["R"].to_numpy(float), tr["h"].to_numpy(float), tr["episode"].to_numpy())
    d = {"combination": cid, "trades": int(len(tr)), "episodes": int(tr["episode"].nunique()),
         "mean": float(tr["R"].mean()), "median": float(tr["R"].median()), "pct_lost": float((tr["R"] < 0).mean()),
         "worst": float(tr["R"].min()), "mean_log": float(lg.mean()), "mean_hold": float(tr["h"].mean()),
         "G_own_session": float(r["G_own_session"]), "G_own_annual": float(r["G_own_annual"]),
         "G_half_session_info": float(hk["G_session"]), "half_kelly_f_info": float(hk["f"]),
         "raw_episode_t_vs_0": etR["t"],
         "main_signal_minus_C3_mean": et3["mean"], "main_t": et3["t"], "main_df": et3["n_episodes"] - 1,
         "main_p_one_sided": E.one_sided_p(et3["t"], et3["n_episodes"] - 1),
         "exit_minus_C1_mean": et1["mean"], "exit_t": et1["t"], "exit_df": et1["n_episodes"] - 1,
         "exit_p_one_sided": E.one_sided_p(et1["t"], et1["n_episodes"] - 1),
         "C1_G_own_session": float(r["C1_G_own_session"]), "C2_percentile": float(r["C2_percentile"]),
         "C2_median_G": float(r["C2_median_G"]), "C2_p90_G": float(r["C2_p90_G"]),
         "excess_over_C2_mean_log": float(r["excess_over_C2_mean_log"]), "excess_over_C2_t": float(r["excess_over_C2_t"]),
         "C3_entries": int(r["C3_entries"]), "C3_G_own_session": float(r["C3_G_own_session"]),
         "signal_adds_G_session": float(r["signal_adds_G"]), "signal_adds_G_annual": float(r["signal_adds_G"]) * 252,
         "exit_adds_G_session": float(r["exit_adds_G"]),
         "vs_X0_G_session": float(r["G_own_session"] - summ.loc["T10-mix-X0-any", "G_own_session"]),
         # Fix H-2 (2026-12-15): the paired X0 difference was labelled "per trade" but is the mean of episode means.
         "vs_X0_paired_mean_log_per_episode": etx0["mean"], "vs_X0_paired_t_episodes": etx0["t"],
         "vs_X0_paired_mean_log_per_trade": float(m["x_x0"].mean()),
         "calm_excess_over_C3": float(r["excess_over_C3_calm"]), "volatile_excess_over_C3": float(r["excess_over_C3_volatile"]),
         "episodes_calm": int(r["episodes_calm"]), "episodes_volatile": int(r["episodes_volatile"]),
         "mean_log_calm": float(r["mean_log_calm"]), "mean_log_volatile": float(r["mean_log_volatile"]),
         "trades_with_fund_leg": int(r["trades_with_fund_leg"]), "fund_leg_actual": int(r["fund_leg_actual"]),
         "fund_leg_sessions_synthetic": int(r["fund_leg_sessions_synthetic"]), "mean_e": float(r["mean_e"]),
         "target_hit_rate_stock_leg": float(r["target_hit_rate_stock_leg"]),
         "stop_hit_rate_stock_leg": float(r["stop_hit_rate_stock_leg"]),
         "gap_through": int(r["gap_through"]), "gap_slippage_mean": float(r["gap_slippage_mean"]),
         "same_bar_ambiguous": int(r["same_bar_ambiguous"]),
         "block_sharpe_annual": sh["sr"], "block_sharpe_lo_se": sh["se"], "blocks": int(len(bs)),
         "max_drawdown_block_path": E.max_drawdown_log(bs.to_numpy()),
         "trades_per_year": float(len(tr) / years_all),
         "trades_per_year_full_blocks_only": float(tr["block"].isin(fullH["block"]).sum() / years),
         "gap_slippage_reference": "(stop level - open) / stop level, per gap-through stop fill",
         "exit_reasons_stock_leg": r["exit_reasons_stock_leg"]}
    for k in ("fp_P0_p_up_stock_leg", "fp_P0_p_dn_stock_leg", "fp_P1_p_up_stock_leg", "fp_P1_p_dn_stock_leg",
              "fp_target_minus_P0_t_stock_leg"):
        if k in r.index:
            d[k] = float(r[k])
    return d


t10 = {c: ev_stats(pd.read_parquet(os.path.join(HO, "T10", "exits", c, "trades.parquet")), c) for c in summ.index}
out["T10_holdout"] = t10
devT = [f for f in sel["event_finalists"] if f["id"] == FID][0]

# ------------------------------------------------------------------ hypotheses, Holm and the others
hyp = [{"id": "M03-X7dd25-K1:main", "p": None, "t": None, "df": 15, "run": False},
       {"id": "M03-X7dd25-K1:exit", "p": None, "t": None, "df": 15, "run": False},
       {"id": f"{FID}:main", "p": t10[FID]["main_p_one_sided"], "t": t10[FID]["main_t"], "df": t10[FID]["main_df"],
        "estimate": t10[FID]["main_signal_minus_C3_mean"], "episodes": t10[FID]["episodes"], "run": True},
       {"id": f"{FID}:exit", "p": t10[FID]["exit_p_one_sided"], "t": t10[FID]["exit_t"], "df": t10[FID]["exit_df"],
        "estimate": t10[FID]["exit_minus_C1_mean"], "episodes": t10[FID]["episodes"], "run": True}]
p_all = np.array([h["p"] if h["p"] is not None else 1.0 for h in hyp])
holm4 = E.holm(p_all); bh4 = E.benjamini_hochberg(p_all); bon4 = E.bonferroni(p_all)
run_idx = [k for k, h in enumerate(hyp) if h["run"]]
holm2 = E.holm(p_all[run_idx])
for k, h in enumerate(hyp):
    h["holm_declared_family_4"] = float(holm4[k]); h["bh_4"] = float(bh4[k]); h["bonferroni_4"] = float(bon4[k])
    h["allK_285xp"] = float(min(1.0, K * p_all[k])) if h["run"] else None
    h["allK_292xp_amendment1"] = float(min(1.0, K_AMENDED * p_all[k])) if h["run"] else None
    h["hlz_t_ge_3"] = bool(h["t"] is not None and np.isfinite(h["t"]) and h["t"] >= 3.0)
    if h["run"]:
        h["holm_run_only_2_info"] = float(holm2[run_idx.index(k)])
        h["bar_p_t2"] = E.one_sided_p(2.0, h["df"])
        h["label"] = E.label(h["estimate"], h["holm_declared_family_4"], h["df"], h["episodes"],
                             extra_ok=(t10[FID]["G_own_session"] > 0 and devT["pool_pbo"] <= 0.5), contaminated=True)
    else:
        h["label"] = "NOT RUN"
out["hypotheses"] = hyp
lab_main = hyp[2]["label"]; lab_exit = hyp[3]["label"]
out["labels"] = {"M03-X7dd25-K1": "NOT RUN on HOLDOUT (DEV: at most 'promising' until its HOLDOUT read)",
                 FID: {"main": lab_main, "exit": lab_exit,
                       "why": "R1-contaminated (cap 'promising'); R1-family pool PBO %.3f > 0.5; HOLDOUT G_own %.5f/session"
                              % (devT["pool_pbo"], t10[FID]["G_own_session"])}}

# ------------------------------------------------------------------ ONE-STOCK (DEV pick; HOLDOUT confirmation NOT RUN)
one = sel["one_stock"]
pk = one.get("pick")
dev_panel = E.load_panel(DATA, end=E.DEV_END, purpose="one-stock DEV per-name series")
pairs = E.load_pairs(PAIRS)
names = E.universe_names(pairs, dev_panel)
fmap = E.primary_funds(pairs, dev_panel)
bl = E.blocks(dev_panel.cal, "DEV")
mem = E.block_universe(dev_panel, names, bl)
runsM = E.member_runs(mem, bl, first_block=26)
blpM = bl[bl["block"] >= 26].copy()
stock = E.constant_paths(dev_panel, pairs, runsM, fmap, 1.0)
fund = E.constant_paths(dev_panel, pairs, runsM, fmap, 2.0)
d = pd.read_parquet(os.path.join(ROOT, "results", "dev", "exits_ml", "x7", "M03-X7dd25-K1", "daily_returns.parquet"))
base = pd.read_parquet(os.path.join(ROOT, "results", "dev", "M03", "daily_returns.parquet"))
per = {}
for u in ("MU", "NVDA", "TSM"):
    du = d[d["ticker"] == u]; su = stock[stock["ticker"] == u]; fu = fund[fund["ticker"] == u]
    s = E.path_summary(du, su, blpM, bench_fund=fu)
    sb = E.path_summary(base[base["ticker"] == u], su, blpM)
    # Fix H-3 (2026-12-15): share of FUND-HELD sessions that are synthetic (e_held > 1 = stock + fund on the frontier)
    fb = blpM[blpM["full"]]
    inb = np.zeros(len(du), bool)
    for _, bb in fb.iterrows():
        inb |= (du["i"].to_numpy() >= bb["s"]) & (du["i"].to_numpy() <= bb["e"])
    dd_ = du[inb]
    held = dd_["e_held"].to_numpy(float) > 1.0
    sh_held = float(held.mean()) if len(dd_) else float("nan")
    sh_held_syn = float(dd_["fund_synth"].to_numpy(bool)[held].mean()) if held.any() else float("nan")
    b = s["_blocks"]
    S = np.asarray(b["S"], float); D = np.asarray(b["D"], float)
    r = np.expm1(S)
    t_edge = E.t_stat(D)
    lam = (1 - 1 / t_edge ** 2) if (np.isfinite(t_edge) and t_edge > 1) else 0.0
    f_full = E.kelly_fraction(r, 1.0)
    f = 0.5 * lam * f_full
    f_cap = min(f, 0.25)
    g_f = float(np.mean(np.log1p(f_cap * r)) * 12)
    per[u] = {"dev_blocks": s["blocks"], "dev_annual_log_growth": s["annual_log_growth"],
              "dev_hold_stock_annual": s["bench_annual_log_growth"], "dev_excess_vs_stock_annual": s["excess_annual"],
              "dev_excess_t": s["excess_t"], "dev_ir": s["ir"], "dev_excess_vs_fund_annual": s.get("excess_vs_fund_annual"),
              "dev_sharpe": s["sharpe_blocks"], "dev_max_dd_worst_run": s["max_drawdown_worst_run"],
              "dev_turnover_per_year": s["turnover_per_year"], "dev_share_all_sessions_fund_synthetic": s.get("share_sessions_fund_synthetic"),
              "dev_share_sessions_fund_held": sh_held, "dev_share_fund_held_sessions_synthetic": sh_held_syn,
              "dev_base_M03_excess_annual": sb["excess_annual"],
              "kelly_full_fraction_of_sleeve": f_full, "shrink_1_minus_1_over_t2": lam, "half_kelly_shrunk_fraction": f,
              "fraction_after_25pct_name_cap": f_cap, "per_10000_allocated_usd": round(10000 * f_cap, 0),
              "per_10000_dev_in_sample_log_growth_per_year_usd": round(10000 * (math.exp(g_f) - 1), 0),
              "holdout": "NOT RUN (M03 HOLDOUT run not completed by the deadline)"}
out["one_stock"] = {"pick": pk, "under": one.get("under"), "rule": "PREREG 13 (DEV per-name IR under the best path finalist)",
                    "per_name": per, "holdout_confirmation": "NOT RUN",
                    "selection_bias": "best of 3 names under the best finalist (winner's curse); AUM snapshot 2026-12-14; "
                                      "funds missing from DEV excluded by construction"}

out["M03-X7dd25-K1"] = {"dev": {k: v for k, v in [f for f in sel["path_finalists"] if f["id"] == "M03-X7dd25-K1"][0].items()
                                if k != "dev_block_D"},
                        "holdout": "NOT RUN: two 500-tree random forests refit monthly on expanding windows (63k-110k rows) "
                                   "for 16 HOLDOUT blocks; the DEV run of the same model took about 25 minutes on smaller "
                                   "windows, so the run could not finish before the 18:00 ET deadline. No M03 HOLDOUT "
                                   "statistic was computed; the finalist and its hypotheses stay pre-declared for a later "
                                   "single read."}
out["T10_dev"] = devT
out["pools"] = sel["pools"]
with open(os.path.join(HO, "holdout_results.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
pd.DataFrame([t10[c] for c in t10]).to_csv(os.path.join(HO, "T10_holdout_combinations.csv"), index=False)
pd.DataFrame(hyp).to_csv(os.path.join(HO, "holm_family.csv"), index=False)
print(json.dumps({"hyp": hyp, "labels": out["labels"], "one_stock": out["one_stock"]["per_name"],
                  "T10": {c: {k: t10[c][k] for k in ("trades", "episodes", "mean", "median", "pct_lost", "worst", "mean_log",
                                                     "G_own_annual", "main_signal_minus_C3_mean", "main_t", "exit_minus_C1_mean",
                                                     "exit_t", "C2_percentile", "signal_adds_G_annual", "vs_X0_paired_mean_log_per_episode",
                                                     "vs_X0_paired_t_episodes", "vs_X0_paired_mean_log_per_trade", "calm_excess_over_C3", "volatile_excess_over_C3",
                                                     "episodes_calm", "episodes_volatile", "block_sharpe_annual",
                                                     "block_sharpe_lo_se", "max_drawdown_block_path", "trades_per_year", "trades_per_year_full_blocks_only",
                                                     "mean_hold", "target_hit_rate_stock_leg", "stop_hit_rate_stock_leg",
                                                     "gap_through", "same_bar_ambiguous", "trades_with_fund_leg")} for c in t10}},
                 indent=1, default=float))
