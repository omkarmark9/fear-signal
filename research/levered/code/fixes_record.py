"""Fix pass of 2026-12-15 (after the checker and adversary reports): before/after record of every number a confirmed
finding changed, plus Amendment 1 (K = 292: DSR and the all-K DEV Holm screen). DEV-only recomputation for the DSR;
HOLDOUT numbers are read from the finalists' re-run outputs (same finalists, no re-selection).
Usage: python -I -B fixes_record.py <levered_root>"""
import sys, os, json, math
import numpy as np, pandas as pd

ROOT = sys.argv[1]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "code"))
import engine as E

HO = os.path.join(ROOT, "results", "holdout")
bef = json.load(open(os.path.join(HO, "before_fix", "holdout_results.json")))
aft = json.load(open(os.path.join(HO, "holdout_results.json")))
FID = "T10-mix-X2_a10b10-K1"
rows = []
def add(fid, item, before, after, note):
    rows.append({"finding": fid, "item": item, "before": before, "after": after, "note": note})

tb, ta = bef["T10_holdout"][FID], aft["T10_holdout"][FID]
for k in ("fp_P1_p_up_stock_leg", "fp_P1_p_dn_stock_leg"):
    add("H-1", f"{FID} HOLDOUT {k}", tb.get(k), ta.get(k), "P1 drift now the DEV value 0.005722/session (was 0.002397, all-window)")
for c in ("T10-mix-X2_a10b10-K2", "T10-mix-X2_a10b10-K3"):
    for k in ("fp_P1_p_up_stock_leg", "fp_P1_p_dn_stock_leg"):
        add("H-1", f"{c} HOLDOUT {k}", bef["T10_holdout"][c].get(k), aft["T10_holdout"][c].get(k), "sensitivity cadence")
add("H-2", f"{FID} HOLDOUT vs X0 paired mean log", tb.get("vs_X0_paired_mean_log"), ta.get("vs_X0_paired_mean_log_per_episode"),
    "was labelled per trade; it is the mean of 37 episode means")
add("H-2", f"{FID} HOLDOUT vs X0 paired mean log per trade", None, ta.get("vs_X0_paired_mean_log_per_trade"), "new")
add("H-4", f"{FID} HOLDOUT trades per year", tb.get("trades_per_year"), ta.get("trades_per_year"),
    "185 trades / (356/252); full-block-only rate %.1f" % ta.get("trades_per_year_full_blocks_only"))
for u in ("MU", "NVDA", "TSM"):
    pb, pa = bef["one_stock"]["per_name"][u], aft["one_stock"]["per_name"][u]
    add("H-3", f"{u} DEV share of fund sessions synthetic (as labelled)", pb.get("dev_share_fund_sessions_synthetic"),
        pa.get("dev_share_fund_held_sessions_synthetic"), "old value is a share of ALL sessions (%.3f); fund held on %.3f of sessions"
        % (pa.get("dev_share_all_sessions_fund_synthetic"), pa.get("dev_share_sessions_fund_held")))

# Amendment 1: K = 292 (ADV-10)
sel = json.load(open(os.path.join(ROOT, "results", "selection.json")))
pools = sel["pools"]
VM, VE = pools["M_paths"]["V_sr_per_block"], pools["R1family_events"]["V_sr_per_block"]
amend = {}
for K in (285, 292):
    SR0M, SR0E = E.expected_max_sr(VM, K), E.expected_max_sr(VE, K)
    pf = [p for p in sel["path_finalists"] if p["id"] == "M03-X7dd25-K1"][0]
    D = np.asarray(pf["dev_block_D"], float)
    tb10 = pd.read_csv(os.path.join(ROOT, "results", "dev", "T10", "block_series_K1_any.csv"))
    x = tb10[(tb10["full"]) & (tb10["combination"] == FID)].sort_values("block")["sum_log_1pR"].to_numpy(float)
    amend[K] = {"SR0_M": SR0M, "SR0_E": SR0E, "dsr_M03": E.deflated_sharpe(D, SR0M), "dsr_T10": E.deflated_sharpe(x, SR0E),
                "sr_M03": float(D.mean() / D.std(ddof=1)), "sr_T10": float(x.mean() / x.std(ddof=1)), "n_T10_blocks": int(len(x))}
for nm in ("dsr_M03", "dsr_T10", "SR0_M", "SR0_E"):
    add("ADV-10", f"DEV {nm} (K 285 -> 292)", amend[285][nm], amend[292][nm], "Amendment 1: 7 M03 100-tree sensitivity combinations added to K")
scr = pd.read_csv(os.path.join(ROOT, "results", "selection_allK_dev_screen.csv"))
pcol = [c for c in scr.columns if c.lower() in ("p", "p_one_sided", "p_dev")]
pc = pcol[0] if pcol else [c for c in scr.columns if "p" == c[:1]][0]
p = scr[pc].fillna(1.0).to_numpy(float)
h285 = E.holm(p); h292 = E.holm(np.concatenate([p, np.ones(7)]))[:len(p)]
add("ADV-10", "DEV all-K Holm screen: smallest adjusted p", float(np.min(h285)), float(np.min(h292)),
    "the 7 added combinations enter at p = 1 (conservative); clears 0.05: %d -> %d" % ((h285 <= 0.05).sum(), (h292 <= 0.05).sum()))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results", "fixes_before_after.csv"), index=False)
json.dump({"amendment1_K": {str(k): v for k, v in amend.items()}, "screen_p_column": pc}, open(os.path.join(ROOT, "results", "amendment1_k292.json"), "w"), indent=1, default=float)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(out.to_string(index=False))
print(json.dumps({str(k): v for k, v in amend.items()}, indent=1, default=float))
