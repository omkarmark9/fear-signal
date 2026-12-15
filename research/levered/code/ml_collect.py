"""Collect the ML-family DEV outputs into results/dev/ml_paths_summary.csv (one row per path variant, with the kill
rules of PREREG section 6) and results/dev/ml_build_record.json (coverage, deviations, not-run items).
Usage: python -I -B code/ml_collect.py
"""
from __future__ import annotations

import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import ml_common as U

rows = []
for vid in ("M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09"):
    p = os.path.join(U.DEV_OUT, vid, "summary.json")
    if not os.path.exists(p):
        rows.append({"variant": vid, "status": "NOT RUN"})
        continue
    d = json.load(open(p))
    s = d["summary"]
    r = {"variant": vid, "status": "run", "names": s.get("names"), "full_blocks": s.get("blocks"),
         "annual_log_growth": s["annual_log_growth"], "hold_stock_annual": s["bench_annual_log_growth"],
         "excess_vs_stock_annual": s["excess_annual"], "excess_block_t": s["excess_t"], "excess_nw_t": s["excess_nw_t"],
         "ir": s["ir"], "excess_calm": s.get("excess_annual_calm"), "excess_volatile": s.get("excess_annual_volatile"),
         "excess_vs_fund_annual": s.get("excess_vs_fund_annual"), "T05_annual": s.get("T05_annual_log_growth"),
         "excess_vs_T05_annual": s.get("excess_vs_T05_annual"), "excess_vs_T05_t": s.get("excess_vs_T05_t"),
         "mean_exposure": s.get("mean_exposure"), "share_sessions_fund_held": s.get("share_sessions_fund_held"),
         "share_fund_sessions_synthetic": s.get("share_sessions_fund_synthetic"),
         "max_dd_median_run": s.get("max_drawdown_median_run"), "max_dd_worst_run": s.get("max_drawdown_worst_run"),
         "turnover_per_year": s.get("turnover_per_year"), "cost_drag_per_year": s.get("cost_drag_per_year"),
         "sharpe_blocks": s.get("sharpe_blocks", {}).get("sr"), "sharpe_lo_se": s.get("sharpe_blocks", {}).get("se")}
    kill = d.get("kill")
    if kill:
        r["kill_metric"] = json.dumps({k: v for k, v in kill.items() if k != "verdict"})[:300]
        r["kill_forecast_rule"] = kill.get("verdict")
    beats = (s["excess_annual"] > 0) and (s.get("excess_vs_T05_annual", -1) > 0)
    r["kill_growth_rule"] = "passes (beats hold-stock and T05)" if beats else \
        "KILLED (DEV log growth does not beat hold-stock and T05 on the M pool)"
    r["coverage"] = d.get("coverage", f"{s.get('names')} of 131 M-pool names")
    for u in ("MU", "NVDA", "TSM", "CRDO", "ALAB"):
        nm = s.get("named", {}).get(u)
        if isinstance(nm, dict):
            r[f"{u}_log_growth"] = nm["log_growth_per_year"]
            r[f"{u}_hold_stock"] = nm["hold_stock_per_year"]
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(U.DEV_OUT, "ml_paths_summary.csv"), index=False)
print(df[["variant", "status", "names", "annual_log_growth", "excess_vs_stock_annual", "excess_block_t",
          "excess_vs_T05_annual", "mean_exposure", "kill_growth_rule"]].to_string())
x7p = os.path.join(U.DEV_OUT, "exits_ml", "x7", "summary_x7.csv")
if os.path.exists(x7p):
    x7 = pd.read_csv(x7p)
    print(x7[["id", "excess_vs_stock_annual", "excess_vs_stock_t", "x7_minus_base_annual", "x7_minus_base_t",
              "placebo_p90_excess_over_base", "share_sessions_out"]].to_string())
exp = os.path.join(U.DEV_OUT, "exits_ml", "summary.csv")
if os.path.exists(exp):
    ex = pd.read_csv(exp)
    cols = [c for c in ("id", "trades", "episodes", "mean", "mean_log", "G_half", "C1_G_half", "C2_pctile",
                        "C3_G_half", "signal_adds", "exit_adds", "mean_hold", "eligible_dev") if c in ex.columns]
    print(ex[cols].to_string())

# ---- M09 event block series for DSR/PBO (PREREG 10: block sums of log(1 + f R) over trades exiting in the block,
#      f = the combination's DEV half-Kelly fraction with the shrink), same format as the R1 driver's __blocks.csv
import engine as E
if os.path.exists(exp):
    panel_cal = None
    bl = None
    try:
        import pandas as _pd
        cal = _pd.DatetimeIndex(_pd.read_csv(os.path.join(U.ROOT, "results", "vix_closes_dev.csv"))["date"])
    except Exception:
        cal = None
    for _, r in ex.iterrows():
        tp = os.path.join(U.DEV_OUT, "exits_ml", "trades", f"{r['id']}.parquet")
        if not os.path.exists(tp) or not np.isfinite(r.get("kelly_f_used", np.nan)):
            continue
        t = pd.read_parquet(tp, columns=["exit_i", "ret"])
        # DEV blocks are anchored at session 0 of the DEV calendar (2022-01-03), 21 sessions each, 42 blocks (41 full)
        xb = t["exit_i"].to_numpy() // E.BLOCK
        v = pd.Series(np.log1p(float(r["kelly_f_used"]) * t["ret"].to_numpy(float))).groupby(xb).sum().reindex(range(42)).fillna(0.0)
        pd.DataFrame({"id": r["id"], "block": v.index, "value": v.to_numpy()}).to_csv(
            os.path.join(U.DEV_OUT, "exits_ml", "trades", f"{r['id']}__blocks.csv"), index=False)
    print("M09 block series written")

# ---- build record (coverage, deviations, not-run items)
_m03 = os.path.join(U.DEV_OUT, "M03", "summary.json")
_m03dev = json.load(open(_m03)).get("deviation", "") if os.path.exists(_m03) else ""
if not _m03dev:
    try:
        _m03dev = json.load(open(os.path.join(U.ROOT, "results", "variants", "M03", "meta.json"))).get("deviation", "")
    except Exception:
        _m03dev = ""
if "none on trees" in str(_m03dev):
    M03_NOTE = ("M03: the pre-registered 500 trees were run (results/dev/M03); an earlier 100-tree run is kept as a "
                "sensitivity in results/dev/sensitivity_M03_trees100 (with its X7 rows).")
else:
    M03_NOTE = ("M03: results/dev/M03 is the 100-tree run (n_estimators 100 instead of the pre-registered 500, time "
                "limit); recorded deviation: " + str(_m03dev)[:200])
if os.path.exists(os.path.join(U.DEV_OUT, "M08", "summary.json")):
    M08_NOTE = {}
    rec_m08_dev = ("M08: ExtraTrees with 50 trees instead of 200 (time limit); the greedy policy is evaluated in one "
                   "batch per decision session (same decisions as the per-name loop); a first full run crashed after "
                   "training on a read-only array (unused forward-filled copy), fixed and rerun.")
else:
    M08_NOTE = {"M08 (fitted Q-iteration)": "NOT RUN: the first run crashed after all 16 refits had trained (read-only "
                "array in an unused forward-fill line, ValueError) and the rerun with the fix did not finish before the "
                "17:35 ET deadline; no M08 results exist"}
    rec_m08_dev = None
rec = {"window": "DEV only (2022-01-03..2025-06-30); M pool from block 26 (2024-03-07), 15 full blocks; no HOLDOUT date loaded",
       "frozen_hashes_verified": {"docs/PREREG.md": "b6666477a62304d73983b44073fed91a0ae1d50786688818259edb77e69322d2",
                                  "code/config.json": "137e7a7f95348afcdacb69d75346ba27e4a5fc06715ece35544ee7f605f667f5"},
       "engine": "code/engine.py unchanged (sha256 ab3a3ade...)",
       "variants": {r["variant"]: {k: r.get(k) for k in ("status", "coverage", "kill_forecast_rule", "kill_growth_rule")}
                    for r in rows},
       "deviations": [
           "All models: inside each training window the validation block (last 126 sessions; M02 last 10%) is separated "
           "from the fitting part by the same purge + embargo as engine.train_mask (stricter clarification); the model "
           "fitted on the fitting part is used (not refit on the whole window).",
           "M01/M07/M09 early stopping: warm start in steps of 10, patience 50, prediction at the best validation "
           "iteration via staged prediction (LightGBM's convention); the smallest possible best iteration is 10.",
           "M01: sklearn HistGradientBoosting max_features is per split (LightGBM colsample_bytree is per tree); no "
           "lambda_l1/subsample (already declared); Alpha158 rolling operators use full windows (qlib uses min_periods=1); "
           "rows with any non-finite feature are dropped (complete features).",
           "M07: back-transform s^2 = residual variance on the validation block (clarification).",
           "M02: the hidden size and alpha are chosen with one seed, then 5 seeds of the chosen configuration are averaged "
           "(time); its first two refits (2024-03-06, 2024-04-05) had < 250 training sessions because the DMN MACD "
           "normalisation needs 315 sessions, so M02 holds no view (cash) in blocks 26-27.",
           M03_NOTE,
           "M04: one-step state forecast uses statsmodels' regime_transition_matrix (P[i,j] = Pr(S_t=i|S_t-1=j)); fit on "
           "data with t + 1 <= refit - 5; seeds via np.random.seed(20261215) before fit(search_reps=10).",
           "M05/M06: lambda chosen by the trailing <=504-session pooled Sharpe of the online 0/1 rule using the centroids "
           "fitted on the whole training window (in-sample centroids, online states); state means from in-sample states.",
           "M09: entries only on the weekly grid (not at run-opening closes that fall off the grid); fund label uses the "
           "primary fund's actual return where valid, else synthetic (as the path simulator).",
           "X7 placebo: the moved spells are applied to the base variant's daily log returns (cash = 0) with one sale and "
           "one purchase of the base holdings charged per spell; checked against engine.path_summary on draw 0.",
           "Exits for M09: the drag decomposition reports variance drag per trade/session for the rule and X0 only (no "
           "identity residual and no C2 drag); n_synth_bars counts the vehicle's synthetic sessions within the bar window.",
       ] + ([rec_m08_dev] if rec_m08_dev else []),
       "not_run": {
           **M08_NOTE,
           "Chronos-Bolt, TimesFM, Moirai, Lag-Llama, Kronos": "need torch (PyPI torch ~1.75 GB CUDA wheels > 2 GB budget; "
                                                               "CPU wheel not on PyPI); config excluded_candidates",
           "LSTM / attention / graph nets (DMN-LSTM, ALSTM, TRA, HIST, Momentum Transformer)": "need torch/TensorFlow; M02 is the MLP stand-in",
           "deep RL (FinRL PPO/A2C/DDPG)": "need torch; M08 is the fitted-Q stand-in",
           "meta-labeling of R1": "too few R1 episodes; covered by M09's X6",
           "GJR-GARCH Kelly": "CPU budget; T01/T02 cover variance forecasters",
           "M09 X5": "X5 applies to drop signals only (R1, T10), not to M09 (config combinations)"},
       }
with open(os.path.join(U.DEV_OUT, "ml_build_record.json"), "w") as fh:
    json.dump(rec, fh, indent=1, default=str)
print("build record written")
