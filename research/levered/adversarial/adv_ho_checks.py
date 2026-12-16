"""POST-HOC (adversary) item 6 on HOLDOUT: does anything in the read look wrong? Not a test; nothing selected.

(a) VIX: the runner's VIX at each block open (calendar.json, research/edge/scoreedge series) vs an independent read of
    ^VIX in ant/data/core.parquet at the same close; regimes under both; the VIX range inside each block (core).
(b) Calendar: HOLDOUT sessions (SPY dates 2025-07-01..2026-11-27), full blocks, partial-block length, refit closes =
    the close before each block = the targets' decision dates = the forests' refit dates (M03/meta.json).
(c) Synthetic fund use in the finalist (full blocks): fund-held sessions with a synthetic fund return, by name, and the
    finalist's excess on (block, name) cells with any synthetic fund-held session vs the rest.
(d) Sanity of the daily files: e_held range, NaN, extreme sleeve log returns, the floor of the synthetic fund.
(e) Where the excess sits by regime label vs the realized market move of each block.
Output: adversarial/adv_ho_checks.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_checks.py"""
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E = A.E

c, T, D, bench = A.setup("adv_ho_checks.py")
cal_j = json.load(open(os.path.join(A.HO, A.FIN, "calendar.json")))
m03 = json.load(open(os.path.join(A.HO, "m03_holdout.json")))
meta = json.load(open(os.path.join(A.HO, "M03", "meta.json")))
res = {"label": A.LABEL, "what": "item 6: checks of the read"}

# (a) VIX
core = pd.read_parquet(os.path.join(A.DATA, "core.parquet"), columns=["date", "ticker", "close"])
vx = core[core["ticker"] == "^VIX"].copy()
vx["date"] = pd.to_datetime(vx["date"]).dt.normalize()
vx = vx.drop_duplicates("date").set_index("date")["close"].astype(float)
vrows = []
for b in cal_j["blp"]:
    s, e_ = int(b["s"]), int(b["e"])
    d0 = c.cal[s - 1]
    v_run = float(cal_j["vix_at_block_open"][str(b["block"])])
    v_core = float(vx.get(d0, np.nan))
    inside = vx[(vx.index >= c.cal[s]) & (vx.index <= c.cal[e_])]
    vrows.append({"block": b["block"], "decision_close": str(d0.date()), "vix_runner": v_run, "vix_core": v_core,
                  "abs_diff": abs(v_run - v_core) if np.isfinite(v_core) else None,
                  "regime_runner": cal_j["regime"][str(b["block"])],
                  "regime_core": ("calm" if v_core < 20 else "volatile") if np.isfinite(v_core) else None,
                  "vix_max_inside_block": float(inside.max()), "sessions_vix_ge_20_inside": int((inside >= 20).sum()),
                  "full": b["full"]})
V = pd.DataFrame(vrows)
res["vix"] = {"rows": vrows, "max_abs_diff_runner_vs_core": float(V["abs_diff"].max()),
              "regime_agree_all": bool((V["regime_runner"] == V["regime_core"]).all()),
              "full_calm_volatile_runner": V[V.full]["regime_runner"].value_counts().to_dict(),
              "full_blocks_with_vix_ge_20_inside_but_calm_label": V[(V.full) & (V.regime_runner == "calm") & (V.sessions_vix_ge_20_inside > 0)]["block"].tolist()}

# (b) calendar
ho = c.cal[(c.cal >= pd.Timestamp("2025-07-01")) & (c.cal <= pd.Timestamp("2026-11-27"))]
blp = c.blp
ref = [str(c.cal[r].date()) for r in c.refits]
dec_dates = sorted(str(d.date()) for d in c.cal[np.flatnonzero(D)])
res["calendar"] = {"holdout_sessions": int(len(ho)), "full_blocks": int(blp["full"].sum()),
                   "partial_sessions": int((blp["e"] - blp["s"] + 1)[~blp["full"]].sum()),
                   "first_session": str(ho[0].date()), "last_session": str(ho[-1].date()),
                   "refit_closes": ref, "decision_dates_equal_refit_closes": dec_dates == ref,
                   "forest_refit_dates_equal": [r["refit_date"] for r in meta["refits_ret"]] == ref and
                                               [r["refit_date"] for r in meta["refits_vol"]] == ref,
                   "block_starts_after_refit_close": all(int(b["s"]) - 1 == r for (_, b), r in zip(blp.iterrows(), c.refits)),
                   "n_fit_increasing": all(a["n_fit"] < b["n_fit"] for a, b in zip(meta["refits_ret"], meta["refits_ret"][1:]))}

# (c) synthetic fund use in the finalist
fin = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))
base = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
st = bench["stock"]
fin["block"] = E.block_of(fin["i"].to_numpy(), c.blp)
full = set(int(b) for b in c.blp.loc[c.blp["full"], "block"])
ff = fin[fin["block"].isin(full)]
held = ff[ff["e_held"] > 1.0]
syn = held[held["fund_synth"]]
res["synthetic"] = {"fund_held_sessions": int(len(held)), "synthetic_fund_held_sessions": int(len(syn)),
                    "share": float(len(syn) / len(held)),
                    "names_with_synthetic_fund_held": int(syn["ticker"].nunique()),
                    "top_names": syn["ticker"].value_counts().head(15).to_dict(),
                    "primary_fund_of_top": {t: c.fmap.get(t) for t in syn["ticker"].value_counts().head(15).index}}
cells_syn = set(map(tuple, syn[["block", "ticker"]].drop_duplicates().to_numpy()))
mf = A.name_block_table(c, fin, st)
mf["syn_cell"] = [(int(b), t) in cells_syn for b, t in zip(mf["block"], mf["ticker"])]
for lab, sel in (("cells_with_synthetic_fund_held", mf["syn_cell"]), ("other_cells", ~mf["syn_cell"])):
    g = mf[sel].groupby("block")["D"].mean()
    res["synthetic"][lab] = {"cells": int(sel.sum()), "annual_mean_D": float(g.mean() * A.KB), "t": A.tstat(g.to_numpy())}

# (d) sanity
san = {}
for lab, d in (("finalist", fin), ("base", base)):
    san[lab] = {"e_held_min": float(d["e_held"].min()), "e_held_max": float(d["e_held"].max()),
                "nan_lr": int(d["lr"].isna().sum()), "lr_min": float(d["lr"].min()), "lr_max": float(d["lr"].max()),
                "worst_rows": d.nsmallest(5, "lr")[["date", "ticker", "lr", "e_held", "fund_synth", "state"]].astype(str).to_dict("records"),
                "rows_lr_below_minus_0p5": int((d["lr"] < -0.5).sum())}
res["sanity"] = san

# (e) excess by regime label vs realized market move
bt = pd.DataFrame({"block": m03["finalist_M03-X7dd25-K1"]["block_series"]["block"],
                   "D_fin": m03["finalist_M03-X7dd25-K1"]["block_series"]["D"],
                   "D_base": m03["base_M03"]["block_series"]["D"], "B": m03["base_M03"]["block_series"]["B"],
                   "regime": m03["base_M03"]["block_series"]["regime"]})
bt["market_down"] = bt["B"] < 0
res["regime_vs_market"] = {
    "blocks": bt.to_dict("records"),
    "calm_blocks_market_down": bt[(bt.regime == "calm") & bt.market_down]["block"].tolist(),
    "finalist_excess_from_calm_down_blocks_share": float(bt[(bt.regime == "calm") & bt.market_down]["D_fin"].sum() / bt["D_fin"].sum()),
    "finalist_annual_in_market_down_blocks": float(bt[bt.market_down]["D_fin"].mean() * A.KB),
    "finalist_annual_in_market_up_blocks": float(bt[~bt.market_down]["D_fin"].mean() * A.KB),
    "base_annual_in_market_down_blocks": float(bt[bt.market_down]["D_base"].mean() * A.KB),
    "base_annual_in_market_up_blocks": float(bt[~bt.market_down]["D_base"].mean() * A.KB),
    "n_down": int(bt.market_down.sum()), "n_up": int((~bt.market_down).sum())}
res["read_log_sha256_unchanged"] = A.assert_read_log_unchanged()
A.jdump(res, os.path.join(A.ADV, "adv_ho_checks.json"))
print(V.to_string())
print(json.dumps({k: v for k, v in res["vix"].items() if k != "rows"}))
print(json.dumps(res["calendar"]))
print(json.dumps(res["synthetic"]))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "worst_rows"} for k, v in res["sanity"].items()}))
print(json.dumps(res["sanity"]["finalist"]["worst_rows"]))
print(json.dumps({k: v for k, v in res["regime_vs_market"].items() if k != "blocks"}))
