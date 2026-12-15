"""DEV-only mechanical selection of finalists (PREREG section 11), DSR (section 10) and PBO by CSCV.
Writes results/selection.json and docs/FINALISTS.json. Reads no HOLDOUT session (engine.load_panel end=DEV_END).
Usage: python -I -B select_finalists.py <root> <data_dir> <pairs_csv>"""
import sys, os, json, hashlib, math
import numpy as np, pandas as pd
from scipy import stats

ROOT, DATA, PAIRS = sys.argv[1], sys.argv[2], sys.argv[3]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "code"))
import engine as E

DEV = os.path.join(ROOT, "results", "dev")
K = 285


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


H = {"PREREG.md": sha(os.path.join(ROOT, "docs/PREREG.md")), "config.json": sha(os.path.join(ROOT, "code/config.json")),
     "engine.py": sha(os.path.join(ROOT, "code/engine.py"))}
FROZ = {"PREREG.md": "b6666477a62304d73983b44073fed91a0ae1d50786688818259edb77e69322d2",
        "config.json": "137e7a7f95348afcdacb69d75346ba27e4a5fc06715ece35544ee7f605f667f5",
        "engine.py": "ab3a3ade9f42355bb1aa85dd1b8c20aa9dbf7668a91fa2a4d7ab1ca9d1a52571"}
hash_ok = {k: H[k] == FROZ[k] for k in H}
assert all(hash_ok.values()), hash_ok


def fnum(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except Exception:
        return None


# ------------------------------------------------------------------ PATHS
rows = []
tb = pd.read_csv(os.path.join(DEV, "theorem_paths_summary.csv"))
for _, r in tb.iterrows():
    rows.append(dict(id=r.variant_id, pool="T", base=r.variant_id, cadence="any", kind="base", blocks=int(r.blocks),
                     excess=r.excess_annual, calm=r.excess_annual_calm, vol=r.excess_annual_volatile,
                     blocks_calm=int(r.blocks_calm), blocks_volatile=int(r.blocks_volatile), ir=r.ir, t=r.excess_t,
                     kill_ok=True, beats_base=None, beats_placebo=None))
tx = pd.read_csv(os.path.join(DEV, "exits_theorems/summary.csv"))
for _, r in tx[tx.kind == "path"].iterrows():
    rows.append(dict(id=r.combination, pool="T", base=r.base, cadence=r.cadence, kind="X7", blocks=int(r.blocks),
                     excess=r.excess_vs_stock_annual, calm=r.excess_calm, vol=r.excess_volatile,
                     blocks_calm=int(r.blocks_calm), blocks_volatile=int(r.blocks_volatile), ir=r.ir_vs_stock,
                     t=r.excess_vs_stock_t, kill_ok=True, beats_base=bool(r.x7_minus_base_annual > 0),
                     beats_placebo=bool(r.beats_placebo_p90)))
mb = pd.read_csv(os.path.join(DEV, "ml_paths_summary.csv"))
kill = {}
for _, r in mb.iterrows():
    fr = str(r.kill_forecast_rule)
    ok = str(r.kill_growth_rule).startswith("passes") and (fr == "nan" or fr.startswith("passes"))
    kill[r.variant] = ok
    sj = json.load(open(os.path.join(DEV, r.variant, "summary.json")))
    bc, bv = sj.get("blocks_calm"), sj.get("blocks_volatile")
    rows.append(dict(id=r.variant, pool="M", base=r.variant, cadence="any", kind="base", blocks=int(r.full_blocks),
                     excess=r.excess_vs_stock_annual, calm=r.excess_calm, vol=r.excess_volatile, blocks_calm=bc,
                     blocks_volatile=bv, ir=r.ir, t=r.excess_block_t, kill_ok=ok, beats_base=None, beats_placebo=None))
mbc = {r["id"]: (r["blocks_calm"], r["blocks_volatile"]) for r in rows if r["pool"] == "M"}
mx = pd.read_csv(os.path.join(DEV, "exits_ml/x7/summary_x7.csv"))
for _, r in mx.iterrows():
    bc, bv = mbc.get(r.base, (None, None))
    rows.append(dict(id=r.id, pool="M", base=r.base, cadence=r.cadence, kind="X7", blocks=15,
                     excess=r.excess_vs_stock_annual, calm=r.calm_excess_vs_stock, vol=r.volatile_excess_vs_stock,
                     blocks_calm=bc, blocks_volatile=bv, ir=r.ir_vs_stock, t=r.excess_vs_stock_t,
                     kill_ok=kill.get(r.base, False), beats_base=bool(r.x7_minus_base_annual > 0),
                     beats_placebo=(bool(r.beats_placebo_p90) if str(r.beats_placebo_p90) in ("True", "False")
                                    else None)))
P = pd.DataFrame(rows)


def path_elig(r):
    why = []
    if not (r.excess > 0):
        why.append("mean block excess <= 0")
    for lab, v, n in (("calm", r.calm, r.blocks_calm), ("volatile", r.vol, r.blocks_volatile)):
        if n is not None and np.isfinite(n) and n < 3:
            continue
        if not (v > 0):
            why.append(f"{lab} excess <= 0")
    if r.blocks < 12:
        why.append("< 12 blocks")
    if not r.kill_ok:
        why.append("kill rule")
    if r.kind == "X7":
        if r.cadence != "K1":
            why.append("X7 not K1")
        if not r.beats_base:
            why.append("does not beat base")
        if r.beats_placebo is not True:
            why.append("not above placebo p90")
    return "; ".join(why)


P["ineligible"] = P.apply(path_elig, axis=1)
P["eligible"] = P["ineligible"] == ""
path_fin = []
for pool in ("T", "M"):
    e = P[(P.pool == pool) & P.eligible].sort_values("ir", ascending=False).head(2)
    path_fin += e.to_dict("records")

# ------------------------------------------------------------------ EVENTS
ev = []
r1 = pd.read_csv(os.path.join(DEV, "exits_r1/summary.csv"))
for _, r in r1.iterrows():
    ev.append(dict(id=r.id, source="R1family", entry="R1", vehicle=r.vehicle, exit=r.exit, cadence=r.cadence,
                   episodes=r.episodes, G=r.G_half, C1=r.C1_G_half, C2pct=r.C2_pctile, adds=r.signal_adds,
                   calm=r.excess_vs_C3_mean_log_calm, ncalm=r.excess_vs_C3_episodes_calm,
                   vol=r.excess_vs_C3_mean_log_volatile, nvol=r.excess_vs_C3_episodes_volatile,
                   t_c3=r.excess_vs_C3_t, p_c3=r.p_one_sided, G_kind="G_half"))
for _, r in tx[tx.kind == "event"].iterrows():
    ev.append(dict(id=r.combination, source="R1family", entry="T10", vehicle="mix", exit=r.exit, cadence=r.cadence,
                   episodes=r.episodes, G=r.G_own_session, C1=r.C1_G_own_session, C2pct=r.C2_percentile,
                   adds=r.signal_adds_G, calm=r.excess_over_C3_calm, ncalm=r.episodes_calm,
                   vol=r.excess_over_C3_volatile, nvol=r.episodes_volatile, t_c3=r.excess_over_C3_t,
                   p_c3=r.one_sided_p_vs_C3, G_kind="G_own (T10 is pre-sized; PREREG 7.1)"))
m9 = pd.read_csv(os.path.join(DEV, "exits_ml/summary.csv"))
for _, r in m9.iterrows():
    ev.append(dict(id=r.id, source="M09", entry="M09", vehicle=r.vehicle, exit=r.exit, cadence=r.cadence,
                   episodes=r.episodes, G=r.G_half, C1=r.C1_G_half, C2pct=r.C2_pctile, adds=r.signal_adds,
                   calm=r.excess_vs_C3_mean_log_calm, ncalm=r.excess_vs_C3_episodes_calm,
                   vol=r.excess_vs_C3_mean_log_volatile, nvol=r.excess_vs_C3_episodes_volatile,
                   t_c3=r.excess_vs_C3_t, p_c3=r.p_one_sided, G_kind="G_half"))
V = pd.DataFrame(ev)


def ev_elig(r):
    why = []
    if "inverse" in str(r.vehicle):
        why.append("inverse arm")
    if not (r.cadence == "K1" or (r.cadence == "any" and r.exit in ("X0", "X6"))):
        why.append("cadence not K1")
    if not (r.episodes >= 12):
        why.append("< 12 episodes")
    if not (r.G > 0):
        why.append("G <= 0")
    if not (r.adds > 0):
        why.append("signal adds <= 0 vs C3")
    for lab, v, n in (("calm", r.calm, r.ncalm), ("volatile", r.vol, r.nvol)):
        if np.isfinite(n) and n < 3:
            continue
        if not (v > 0):
            why.append(f"{lab} excess over C3 <= 0")
    if r.exit != "X0":
        if not (r.G > r.C1):
            why.append("G not above C1")
        if not (r.C2pct >= 0.90):
            why.append("below C2 p90")
    return "; ".join(why)


V["ineligible"] = V.apply(ev_elig, axis=1)
V["eligible"] = V["ineligible"] == ""
ev_fin = []
for src in ("R1family", "M09"):
    e = V[(V.source == src) & V.eligible].sort_values("G", ascending=False).head(1)
    ev_fin += e.to_dict("records")

# ------------------------------------------------------------------ DSR and PBO (DEV)
out_pool = {}
panel = E.load_panel(DATA, end=E.DEV_END, purpose="DEV selection (DSR/PBO benchmarks)")
assert panel.cal[-1] <= E.DEV_END
pairs = E.load_pairs(PAIRS)
names = E.universe_names(pairs, panel)
fmap = E.primary_funds(pairs, panel)
bl = E.blocks(panel.cal, "DEV")
mem = E.block_universe(panel, names, bl)
runsM = E.member_runs(mem, bl, first_block=26)
blpM = bl[bl["block"] >= 26].copy()
stockM = E.constant_paths(panel, pairs, runsM, fmap, 1.0)
fullM = blpM[blpM["full"]]
sessM = np.concatenate([np.arange(s, e + 1) for s, e in fullM[["s", "e"]].to_numpy()])
bS = stockM.loc[stockM["i"].isin(sessM), ["i", "ticker", "lr"]]


def daily_excess(d):
    d = d[d["i"].isin(sessM)][["i", "ticker", "lr"]]
    m = d.merge(bS, on=["i", "ticker"], suffixes=("", "_b"))
    return (m["lr"] - m["lr_b"]).groupby(m["i"]).mean().reindex(sessM)


cols, mat, blockD = [], [], {}
for v in mb.variant:
    d = pd.read_parquet(os.path.join(DEV, v, "daily_returns.parquet"))
    cols.append(v); mat.append(daily_excess(d).to_numpy())
for cid in mx.id:
    f = os.path.join(DEV, "exits_ml/x7", cid, "daily_returns.parquet")
    if os.path.exists(f):
        d = pd.read_parquet(f)
        cols.append(cid); mat.append(daily_excess(d).to_numpy())
        if cid in [p["id"] for p in path_fin] or cid == "M03":
            blockD[cid] = E.path_summary(d, stockM, blpM)["_blocks"]
if "M03" not in blockD:
    blockD["M03"] = E.path_summary(pd.read_parquet(os.path.join(DEV, "M03", "daily_returns.parquet")), stockM,
                                   blpM)["_blocks"]
Mm = np.column_stack(mat)
Mm = np.nan_to_num(Mm, nan=0.0)
pboM = E.pbo_cscv(Mm, S=16)
srM = P[P.pool == "M"]["ir"].to_numpy(float) / math.sqrt(12.0)
VM = float(np.nanvar(srM, ddof=1))
SR0M = E.expected_max_sr(VM, K)
out_pool["M_paths"] = {"pbo": float(pboM["pbo"]), "S": 16, "columns": len(cols), "sessions": int(len(sessM)),
                       "pbo_detail": {k: (float(v) if isinstance(v, (int, float, np.floating)) else None)
                                      for k, v in pboM.items() if k != "logits"},
                       "V_sr_per_block": VM, "SR0_per_block": SR0M, "K": K, "combinations": len(srM)}
tpbo = json.load(open(os.path.join(DEV, "pbo_T_paths.json")))
out_pool["T_paths"] = {"pbo": tpbo["pbo"], "S": tpbo["S"], "columns": tpbo["columns"], "source": "results/dev/pbo_T_paths.json"}

# R1 family events (R1 + T10 under K1 or any; S = 8)
bs = pd.read_csv(os.path.join(DEV, "exits_r1/block_series_dev.csv")).set_index("block")
tb10 = pd.read_csv(os.path.join(DEV, "T10/block_series_K1_any.csv"))
fullb = sorted(tb10.loc[tb10["full"], "block"].unique())
r1c = [c for c in bs.columns if c.endswith("-K1") or c.endswith("-any")]
E1 = bs.reindex(fullb)[r1c].fillna(0.0)
t10w = tb10[tb10["full"]].pivot(index="block", columns="combination", values="sum_log_1pR").reindex(fullb).fillna(0.0)
EV = pd.concat([E1, t10w], axis=1)
pboE = E.pbo_cscv(EV.to_numpy(float), S=8)
sdE = EV.std(ddof=1)
srE = (EV.mean() / sdE.replace(0, np.nan)).fillna(0.0)
VE = float(srE.var(ddof=1))
SR0E = E.expected_max_sr(VE, K)
out_pool["R1family_events"] = {"pbo": float(pboE["pbo"]), "S": 8, "columns": int(EV.shape[1]), "blocks": len(fullb),
                               "V_sr_per_block": VE, "SR0_per_block": SR0E, "K": K}
out_pool["M09_events"] = {"pbo": None, "note": "not computed: no M09 combination is eligible, so no label depends on it"}

for p in path_fin:
    D = np.asarray(blockD[p["id"]]["D"], float)
    p["sr_block"] = float(D.mean() / D.std(ddof=1))
    p["dsr"] = E.deflated_sharpe(D, SR0M if p["pool"] == "M" else tpbo["dsr_info"]["SR0_per_block"])
    p["pool_pbo"] = out_pool["M_paths" if p["pool"] == "M" else "T_paths"]["pbo"]
    p["dev_block_D"] = D.tolist()
for e in ev_fin:
    x = EV[e["id"]].to_numpy(float) if e["id"] in EV.columns else None
    if x is not None:
        e["sr_block"] = float(x.mean() / x.std(ddof=1))
        e["dsr"] = E.deflated_sharpe(x, SR0E)
    e["pool_pbo"] = out_pool["R1family_events"]["pbo"] if e["source"] == "R1family" else None
    e["r1_contaminated"] = e["source"] == "R1family"

# ------------------------------------------------------------------ all-K DEV Holm screen (information)
pk = []
tc = pd.read_csv(os.path.join(DEV, "theorem_combinations_dev.csv"))
pcol = [c for c in tc.columns if "p" in c.lower() and "one_sided" in c.lower()]
idcol = [c for c in tc.columns if c in ("combination", "id")][0]
for _, r in tc.iterrows():
    pk.append((r[idcol], fnum(r[pcol[0]])))
for _, r in mb.iterrows():
    pk.append((r.variant, float(stats.t.sf(r.excess_block_t, 14))))
for _, r in mx.iterrows():
    pk.append((r.id, float(stats.t.sf(r.excess_vs_stock_t, 14))))
for _, r in m9.iterrows():
    pk.append((r.id, fnum(r.p_one_sided)))
for _, r in r1.iterrows():
    pk.append((r.id, fnum(r.p_one_sided)))
PK = pd.DataFrame(pk, columns=["id", "p"]).drop_duplicates("id")
PK["p"] = PK["p"].fillna(1.0)
PK["holm_allK"] = E.holm(PK["p"].to_numpy())
bar = {14: float(stats.t.sf(2.0, 14))}
screen = {"n_combinations_with_p": int(len(PK)), "K_plan": K, "pcol_theorems": pcol[0],
          "n_clear_holm_at_t2_bar_df14_approx": int((PK["holm_allK"] <= bar[14]).sum()),
          "min_p": float(PK["p"].min()), "argmin": str(PK.loc[PK["p"].idxmin(), "id"])}
for f in path_fin + ev_fin:
    m = PK[PK["id"] == f["id"]]
    f["dev_p_one_sided"] = float(m["p"].iloc[0]) if len(m) else None
    f["dev_holm_allK"] = float(m["holm_allK"].iloc[0]) if len(m) else None
PK.to_csv(os.path.join(ROOT, "results", "selection_allK_dev_screen.csv"), index=False)

# ------------------------------------------------------------------ ONE-STOCK rule (DEV)
one = {"rule": "PREREG 13", "pick": None}
if path_fin:
    best = sorted(path_fin, key=lambda r: -r["ir"])[0]
    pr = pd.read_csv(PAIRS)
    cand = {"MU": "MUU", "NVDA": "NVDL", "TSM": "TSMX"}
    per = {}
    fdir = os.path.join(DEV, "exits_ml/x7", best["id"]) if best["kind"] == "X7" else os.path.join(DEV, best["id"])
    d = pd.read_parquet(os.path.join(fdir, "daily_returns.parquet"))
    for u, f in cand.items():
        aum = pr.loc[pr["ticker"] == f, "aum_usd"]
        aum = float(aum.iloc[0]) if len(aum) else float("nan")
        du = d[d["ticker"] == u]
        su = stockM[stockM["ticker"] == u]
        if du.empty:
            per[u] = {"fund": f, "aum_usd": aum, "blocks": 0}
            continue
        s = E.path_summary(du, su, blpM)
        Dn = np.asarray(s["_blocks"]["D"], float)
        per[u] = {"fund": f, "aum_usd": aum, "blocks": int(s["blocks"]), "excess_annual": s["excess_annual"],
                  "ir": s["ir"], "t": s["excess_t"], "annual_log_growth": s["annual_log_growth"],
                  "hold_stock_annual": s["bench_annual_log_growth"], "block_D": Dn.tolist()}
    el = {u: v for u, v in per.items() if v.get("blocks", 0) >= 12 and v["aum_usd"] >= 50e6}
    ranked = sorted(el.items(), key=lambda kv: (-kv[1]["ir"], -kv[1]["aum_usd"]))
    one.update({"under": best["id"], "candidates": per})
    if ranked and ranked[0][1]["ir"] > 0:
        one["pick"] = ranked[0][0]
    else:
        one["pick"] = None
        one["why_none"] = "no candidate with a positive per-name DEV IR"

# ------------------------------------------------------------------ hypotheses
hyp = []
for p in path_fin:
    hyp.append({"id": f"{p['id']}:main", "finalist": p["id"], "H0": "mean HOLDOUT block excess log growth vs hold-stock <= 0",
                "test": "Student t over 16 full blocks, df 15, one-sided"})
    if p["kind"] == "X7":
        hyp.append({"id": f"{p['id']}:exit", "finalist": p["id"], "H0": "mean HOLDOUT block (X7 version - base) <= 0",
                    "test": "Student t over 16 full blocks, df 15, one-sided"})
for e in ev_fin:
    hyp.append({"id": f"{e['id']}:main", "finalist": e["id"],
                "H0": "mean per-episode (trade log return - mean log return of its 20 C3 entries, same rule and cadence) <= 0",
                "test": "Student t over non-chaining 5-session episodes, df = episodes - 1, one-sided"})
    if e["exit"] != "X0":
        hyp.append({"id": f"{e['id']}:exit", "finalist": e["id"], "H0": "mean per-episode (trade log return - its C1 log return) <= 0",
                    "test": "Student t over non-chaining 5-session episodes, df = episodes - 1, one-sided"})


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


fin_ids = [p["id"] for p in path_fin] + [e["id"] for e in ev_fin]
carried = []
for p in path_fin:
    carried.append(p["base"] + " (base variant of " + p["id"] + ")")
for e in ev_fin:
    src_x0 = {"T10": "T10-mix-X0-any", "R1": f"R1-{e['vehicle']}-X0-any", "M09": f"M09-{e['vehicle']}-X0-any"}[e["entry"]]
    carried.append(src_x0 + " (X0 of the finalist's source and vehicle)")
carried += ["hold stock", "hold +2x fund", "cash"]
sel = {"written_utc": pd.Timestamp.now(tz="UTC").isoformat(), "window": "DEV only (2022-01-03..2025-06-30)",
       "hashes": H, "hashes_match_FROZEN": hash_ok, "K": K,
       "finalists": fin_ids,
       "path_finalists": clean(path_fin), "event_finalists": clean(ev_fin),
       "carried_for_comparison_outside_holm": carried, "hypotheses": hyp,
       "pools": clean(out_pool), "allK_dev_screen": clean(screen), "one_stock": clean(one),
       "path_eligibility": clean(P.to_dict("records")),
       "event_eligibility_summary": {
           "eligible": clean(V[V.eligible][["id", "source", "G", "G_kind", "C1", "C2pct", "adds", "episodes"]].to_dict("records")),
           "n_rows": int(len(V)), "n_eligible": int(V.eligible.sum())},
       "notes": ["T10 ranks by G_own (sum log(1+R)/sum h, no re-sizing) where the plan uses G_half (PREREG 7.1).",
                 "R1-family finalists are R1-contaminated (PREREG 7.1/15): at most 'promising'.",
                 "X7 placebo exists for K1 only (selection cadence)."]}
V.to_csv(os.path.join(ROOT, "results", "selection_event_eligibility_dev.csv"), index=False)
P.to_csv(os.path.join(ROOT, "results", "selection_path_eligibility_dev.csv"), index=False)
with open(os.path.join(ROOT, "results", "selection.json"), "w") as fh:
    json.dump(sel, fh, indent=1)
fin = dict(sel)
fin.pop("path_eligibility")
with open(os.path.join(ROOT, "docs", "FINALISTS.json"), "w") as fh:
    json.dump(fin, fh, indent=1)
print(json.dumps({"finalists": fin_ids, "pools": clean(out_pool), "one_stock": {k: v for k, v in clean(one).items() if k != "candidates"},
                  "one_stock_candidates": {u: {k: v for k, v in c.items() if k != "block_D"} for u, c in clean(one).get("candidates", {}).items()},
                  "path_fin": [{k: v for k, v in clean(p).items() if k != "dev_block_D"} for p in path_fin],
                  "ev_fin": clean(ev_fin), "screen": clean(screen)}, indent=1))
