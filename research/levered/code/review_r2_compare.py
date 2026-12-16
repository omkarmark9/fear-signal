"""Independent reviewer (round 2): compare a DEV run of code/ml_holdout_m03_r1.py (500 trees, all refits) with the
frozen DEV outputs. Loads no prices (files only). Usage (from W):
  python -I -B code/review_r2_compare.py RUN_DIR
Compares: M03/forecasts.parquet and M03/targets.parquet vs results/variants/M03; per-refit info (leaf, val MSE, sizes)
vs results/variants/M03/meta.json; M03/daily_returns.parquet vs results/dev/M03; finalist, K2, K3 daily files vs
results/dev/exits_ml/x7; m03_holdout.json statistics vs results/dev/M03/summary.json, summary_x7.csv and
docs/FINALISTS.json (block D series, one-stock)."""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run = os.path.abspath(sys.argv[1])
J = lambda p: json.load(open(p))
out = {}


def frame_diff(a, b, keys, cols):
    m = a.merge(b, on=keys, how="outer", suffixes=("_run", "_frozen"), indicator=True)
    r = {"rows_run": len(a), "rows_frozen": len(b), "only_run": int((m["_merge"] == "left_only").sum()),
         "only_frozen": int((m["_merge"] == "right_only").sum())}
    both = m[m["_merge"] == "both"]
    for c in cols:
        x, y = both[f"{c}_run"], both[f"{c}_frozen"]
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            nan_eq = bool(np.array_equal(np.isnan(xa), np.isnan(ya)))
            f = np.isfinite(xa) & np.isfinite(ya)
            d = np.abs(xa[f] - ya[f])
            r[c] = {"max_abs_diff": float(d.max()) if d.size else 0.0, "bit_identical_share": float((xa[f] == ya[f]).mean()) if f.any() else 1.0,
                    "nan_positions_equal": nan_eq}
        else:
            r[c] = {"all_equal": bool((x.astype(str).to_numpy() == y.astype(str).to_numpy()).all())}
    return r


# 1. forecasts and targets vs the frozen DEV variant
fz = os.path.join(ROOT, "results", "variants", "M03")
fa, fb = pd.read_parquet(os.path.join(run, "M03", "forecasts.parquet")), pd.read_parquet(os.path.join(fz, "forecasts.parquet"))
out["forecasts"] = frame_diff(fa, fb, ["date", "ticker"], ["mu_hat", "var_hat", "horizon"])
ta, tb = pd.read_parquet(os.path.join(run, "M03", "targets.parquet")), pd.read_parquet(os.path.join(fz, "targets.parquet"))
out["targets"] = frame_diff(ta, tb, ["date", "ticker"], ["target", "m_hat", "v_hat", "decision", "mode", "window"])
ma, mb = J(os.path.join(run, "M03", "meta.json")), J(os.path.join(fz, "meta.json"))
ref = {}
for k in ("refits_ret", "refits_vol"):
    ra, rb = ma[k], mb[k]
    ref[k] = {"n": [len(ra), len(rb)],
              "leaf_equal": [x["leaf"] for x in ra] == [x["leaf"] for x in rb],
              "leaf_run": [x["leaf"] for x in ra],
              "sizes_equal": all(all(x[q] == y[q] for q in ("refit_close", "n_fit", "n_val", "n_pred", "span")) for x, y in zip(ra, rb)),
              "max_abs_val_mse_diff": max(abs(x["val_mse"] - y["val_mse"]) for x, y in zip(ra, rb)),
              "max_rel_val_mse_diff": max(abs(x["val_mse"] - y["val_mse"]) / abs(y["val_mse"]) for x, y in zip(ra, rb)),
              "secs_run_total": round(sum(x["secs"] for x in ra), 1), "secs_frozen_total": round(sum(x["secs"] for x in rb), 1)}
out["refit_info"] = ref
out["kill_r2"] = {"run": (ma.get("kill") or {}).get("oos_r2_vs_zero"), "frozen": (mb.get("kill") or {}).get("oos_r2_vs_zero")}

# 2. daily files
pairs = [("M03/daily_returns.parquet", "results/dev/M03/daily_returns.parquet"),
         ("M03-X7dd25-K1/daily_returns.parquet", "results/dev/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet"),
         ("M03-X7dd25-K1/sens/X7dd25-K2.parquet", "results/dev/exits_ml/x7/M03-X7dd25-K2/daily_returns.parquet"),
         ("M03-X7dd25-K1/sens/X7dd25-K3.parquet", "results/dev/exits_ml/x7/M03-X7dd25-K3/daily_returns.parquet")]
out["daily"] = {}
for a, b in pairs:
    A, B = pd.read_parquet(os.path.join(run, a)), pd.read_parquet(os.path.join(ROOT, b))
    out["daily"][a] = frame_diff(A, B, ["ticker", "run", "i"], ["lr", "cost", "turnover", "e_held", "fund_synth", "state"])

# 3. statistics
r = J(os.path.join(run, "m03_holdout.json"))
s_on = J(os.path.join(ROOT, "results", "dev", "M03", "summary.json"))["summary"]
s_run = r["base_M03"]
keys = [k for k in s_on if not isinstance(s_on[k], (dict, list)) and not k.startswith("T05") and "T05" not in k]
out["base_vs_summary_json"] = {k: [s_run.get(k), s_on[k]] for k in keys
                               if not (isinstance(s_on[k], float) and isinstance(s_run.get(k), float) and abs(s_run[k] - s_on[k]) <= 1e-9)
                               and s_run.get(k) != s_on[k]}
out["base_vs_summary_json_keys_compared"] = len(keys)
x7 = pd.read_csv(os.path.join(ROOT, "results", "dev", "exits_ml", "x7", "summary_x7.csv")).set_index("id")
f = r["finalist_M03-X7dd25-K1"]
ex = r["exit_X7_minus_base"]
row = x7.loc["M03-X7dd25-K1"]
cmp = {"annual_log_growth": (f["annual_log_growth"], row["annual_log_growth"]),
       "excess_vs_stock_annual": (f["excess_annual"], row["excess_vs_stock_annual"]),
       "excess_vs_stock_t": (f["excess_t"], row["excess_vs_stock_t"]), "ir": (f["ir"], row["ir_vs_stock"]),
       "calm": (f["excess_annual_calm"], row["calm_excess_vs_stock"]),
       "volatile": (f["excess_annual_volatile"], row["volatile_excess_vs_stock"]),
       "x7_minus_base_annual": (ex["annual"], row["x7_minus_base_annual"]), "x7_minus_base_t": (ex["t"], row["x7_minus_base_t"]),
       "mdd_median": (f["max_drawdown_median_run"], row["max_drawdown_median_run"]),
       "mdd_worst": (f["max_drawdown_worst_run"], row["max_drawdown_worst_run"]),
       "turnover": (f["turnover_per_year"], row["turnover_per_year"]), "cost_drag": (f["cost_drag_per_year"], row["cost_drag_per_year"])}
out["finalist_vs_summary_x7"] = {k: {"run": a, "frozen": float(b), "abs_diff": abs(a - float(b))} for k, (a, b) in cmp.items()}
for cad in ("K2", "K3"):
    sv = r["sensitivities"][f"cadence_{cad}"]
    rr = x7.loc[f"M03-X7dd25-{cad}"]
    out[f"cadence_{cad}_vs_summary_x7"] = {"excess": [sv["main"]["excess_annual"], float(rr["excess_vs_stock_annual"])],
                                           "t": [sv["main"]["excess_t"], float(rr["excess_vs_stock_t"])],
                                           "x7_minus_base": [sv["exit"]["annual"], float(rr["x7_minus_base_annual"])]}
fin = J(os.path.join(ROOT, "docs", "FINALISTS.json"))
pf = [p for p in fin["path_finalists"] if p["id"] == "M03-X7dd25-K1"][0]
D = np.array(f["block_series"]["D"])
out["finalist_vs_FINALISTS_json"] = {"blocks": [f["blocks"], pf["blocks"]], "max_abs_block_D_diff": float(np.max(np.abs(D - np.array(pf["dev_block_D"])))),
                                     "excess": [f["excess_annual"], pf["excess"]], "t": [f["excess_t"], pf["t"]],
                                     "p_one_sided": [f["excess_p_one_sided"], pf["dev_p_one_sided"]], "df": f["df"]}
os_ = {}
for u in ("MU", "NVDA", "TSM"):
    p = r["one_stock"]["per_name"][u]
    c = fin["one_stock"]["candidates"][u]
    os_[u] = {"excess": [p["excess_vs_stock_annual"], c["excess_annual"]], "t": [p["excess_t"], c["t"]],
              "max_abs_block_D_diff": float(np.max(np.abs(np.array(p["block_series"]["D"]) - np.array(c["block_D"]))))}
out["one_stock_vs_FINALISTS_json"] = os_
out["holm"] = [{k: h[k] for k in ("id", "p_used", "holm_4", "label")} for h in r["holm"]["family"]]
out["errors"] = r.get("errors")
out["calendar_check"] = r["calendar"].get("calendar_check")
out["base_from_run_m03_equals_base_from_targets_file"] = r["calendar"].get("base_from_run_m03_equals_base_from_targets_file")
print(json.dumps(out, indent=1, default=float))
