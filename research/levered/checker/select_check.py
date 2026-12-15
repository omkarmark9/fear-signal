"""Independent checker item (5): apply PREREG section 11 to the DEV result tables; compare with results/selection.json.
Usage: python -I select_check.py RESULTS_DIR OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd

R, out = sys.argv[1:3]
d = os.path.join(R, "dev")
res = {"paths": {}, "events": {}}


def regime_ok(v, n):
    return (n is not None and np.isfinite(n) and n < 3) or (np.isfinite(v) and v > 0)


# ---- T paths
tp = pd.read_csv(os.path.join(d, "theorem_paths_summary.csv"))
rows = []
for _, r in tp.iterrows():
    ok = (r.excess_annual > 0 and regime_ok(r.excess_annual_calm, r.blocks_calm) and regime_ok(r.excess_annual_volatile, r.blocks_volatile)
          and r.blocks >= 12)
    rows.append((r.variant_id, bool(ok), r.ir, r.excess_annual))
x7 = pd.read_csv(os.path.join(d, "exits_theorems", "x7_summary.csv"))
for _, r in x7.iterrows():
    ok = (r.cadence == "K1" and r.excess_vs_stock_annual > 0 and regime_ok(r.excess_calm, r.blocks_calm)
          and regime_ok(r.excess_volatile, r.blocks_volatile) and r.blocks >= 12
          and r.excess_vs_stock_annual > r.base_excess_vs_stock_annual and r.x7_minus_base_annual > r.placebo_p90_minus_base_annual)
    rows.append((r.combination, bool(ok), r.ir_vs_stock, r.excess_vs_stock_annual))
T = pd.DataFrame(rows, columns=["id", "eligible", "ir", "excess"])
res["paths"]["T_eligible"] = T[T.eligible].sort_values("ir", ascending=False).id.tolist()[:2]
res["paths"]["T_n_checked"] = int(len(T))
# ---- M paths
mp = pd.read_csv(os.path.join(d, "ml_paths_summary.csv"))
kill = {r.variant: (("KILLED" not in str(r.kill_forecast_rule)) and ("KILLED" not in str(r.kill_growth_rule))) for _, r in mp.iterrows()}
rows = []
for _, r in mp.iterrows():
    ok = (r.excess_vs_stock_annual > 0 and r.excess_calm > 0 and r.excess_volatile > 0 and r.full_blocks >= 12 and kill[r.variant])
    rows.append((r.variant, bool(ok), r.ir, r.excess_vs_stock_annual))
mx = pd.read_csv(os.path.join(d, "exits_ml", "x7", "summary_x7.csv"))
nb = dict(zip(mp.variant, mp.full_blocks))
for _, r in mx.iterrows():
    ok = (r.cadence == "K1" and r.excess_vs_stock_annual > 0 and r.calm_excess_vs_stock > 0 and r.volatile_excess_vs_stock > 0
          and nb[r.base] >= 12 and kill[r.base] and r.excess_vs_stock_annual > r.base_excess_vs_stock_annual
          and r.x7_minus_base_annual > r.placebo_p90_excess_over_base)
    rows.append((r.id, bool(ok), r.ir_vs_stock, r.excess_vs_stock_annual))
M = pd.DataFrame(rows, columns=["id", "eligible", "ir", "excess"])
res["paths"]["M_eligible_ranked"] = M[M.eligible].sort_values("ir", ascending=False)[["id", "ir", "excess"]].values.tolist()
res["paths"]["M_n_checked"] = int(len(M))
res["paths"]["T_eligible_ranked"] = T[T.eligible].sort_values("ir", ascending=False)[["id", "ir", "excess"]].values.tolist()


# ---- events
def ev_ok(r, G, C1, C2p, adds, calm, ncalm, vol, nvol, ex, cad, eps):
    reasons = []
    if not (cad == "K1" or (cad == "any" and ex in ("X0", "X6"))):
        reasons.append("cadence")
    if not eps >= 12:
        reasons.append("episodes<12")
    if not G > 0:
        reasons.append("G<=0")
    if not adds > 0:
        reasons.append("signal_adds<=0")
    if not regime_ok(calm, ncalm):
        reasons.append("calm")
    if not regime_ok(vol, nvol):
        reasons.append("volatile")
    if ex != "X0":
        if not G > C1:
            reasons.append("G<=C1")
        if not C2p >= 0.90:
            reasons.append("C2<0.90")
    return reasons


rows = []
r1 = pd.read_csv(os.path.join(d, "exits_r1", "summary.csv"))
for _, r in r1.iterrows():
    rs = ev_ok(r, r.G_half, r.C1_G_half, r.C2_pctile, r.signal_adds, r.excess_vs_C3_mean_log_calm, r.excess_vs_C3_episodes_calm,
               r.excess_vs_C3_mean_log_volatile, r.excess_vs_C3_episodes_volatile, r.exit, r.cadence, r.episodes)
    if r.vehicle not in ("stock", "fund_actual", "fund_synth"):
        rs.append("vehicle")
    rows.append(("R1family", r.id, r.G_half, ";".join(rs), r.eligible_dev))
t10 = pd.read_csv(os.path.join(d, "exits_theorems", "t10_summary.csv"))
for _, r in t10.iterrows():
    rs = ev_ok(r, r.G_own_session, r.C1_G_own_session, r.C2_percentile, r.signal_adds_G, r.excess_over_C3_calm, r.episodes_calm,
               r.excess_over_C3_volatile, r.episodes_volatile, r.exit, r.cadence, r.episodes)
    rows.append(("R1family", r.combination, r.G_own_session, ";".join(rs), None))
m9 = pd.read_csv(os.path.join(d, "exits_ml", "summary.csv"))
for _, r in m9.iterrows():
    rs = ev_ok(r, r.G_half, r.C1_G_half if pd.notna(r.C1_G_half) else -np.inf, r.C2_pctile if pd.notna(r.C2_pctile) else 0, r.signal_adds,
               r.excess_vs_C3_mean_log_calm, r.excess_vs_C3_episodes_calm, r.excess_vs_C3_mean_log_volatile,
               r.excess_vs_C3_episodes_volatile, r.exit, r.cadence, r.episodes)
    rows.append(("M09", r.id, r.G_half, ";".join(rs), r.eligible_dev))
E = pd.DataFrame(rows, columns=["source", "id", "G", "reasons", "team_flag"])
E["eligible"] = E.reasons == ""
E.to_csv(out.replace(".json", "_events.csv"), index=False)
for src in ("R1family", "M09"):
    e = E[(E.source == src) & E.eligible].sort_values("G", ascending=False)
    res["events"][src] = e[["id", "G"]].values.tolist()
res["events"]["flag_disagreements"] = E[E.team_flag.notna() & (E.team_flag.astype(object) != E.eligible)][["id", "reasons", "team_flag"]].values.tolist()
sel = json.load(open(os.path.join(R, "selection.json")))
res["team_finalists"] = sel.get("finalists")
mine = []
if res["paths"]["T_eligible"]:
    mine += res["paths"]["T_eligible"][:2]
mine += [x[0] for x in res["paths"]["M_eligible_ranked"][:2]]
for src in ("R1family", "M09"):
    if res["events"][src]:
        mine.append(res["events"][src][0][0])
res["checker_finalists"] = mine
res["same_finalists"] = sorted(mine) == sorted(sel.get("finalists", []))
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:5000])
