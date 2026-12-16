"""POST-HOC (adversary) items 2 and 5a on HOLDOUT, from the runner's own daily files (no simulation, no price read).
Not a test; nothing selected; no rule.

Item 2, concentration of the main excess (finalist vs hold stock), the base's excess and the exit (X7 - base):
  leave-one-block-out mean and t; the top-2 blocks' share of the summed block excess; excess and t without them;
  per-name contributions to the annual excess (12/16 x sum_b D_bj / n_b), the top-5 names' share, and the excess and
  t recomputed without the top-5 / top-10 names (cross-name means without them).
Item 5a, the one-stock comparison in context: every run name's own block t of (finalist - hold stock) over its full
  member blocks (the same per-name statistic the runner reports for MU, NVDA, TSM); TSM's rank among names with 16
  blocks; multiplicity-adjusted p for 'best of the 3 named candidates' (Bonferroni/Holm, Sidak) and for 'best of all
  names'; TSM's leave-one-block-out t and its top block's share.
Output: adversarial/adv_ho_concentration.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_concentration.py"""
import json, math, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
import adv_ho_common as A
E = A.E


class Ctx:
    pass


cal = json.load(open(os.path.join(A.HO, A.FIN, "calendar.json")))
c = Ctx()
c.blp = pd.DataFrame(cal["blp"])
c.regime = pd.Series({int(k): v for k, v in cal["regime"].items()})
st = pd.read_parquet(os.path.join(A.HO, A.FIN, "bench", "hold_stock.parquet"))
base = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))
KB = A.KB


def block_conc(D, label):
    D = np.asarray(D, float)
    nB = len(D)
    lobo = []
    for b in range(nB):
        x = np.delete(D, b)
        lobo.append({"block": b, "D": float(D[b]), "annual_without": float(x.mean() * KB), "t_without": A.tstat(x)})
    order = np.argsort(-D)
    top2 = order[:2]
    rest = np.delete(D, top2)
    pos = D[D > 0].sum()
    return {"label": label, "annual": float(D.mean() * KB), "t": A.tstat(D), "sum_D": float(D.sum()),
            "top2_blocks": [int(b) for b in top2], "top2_D": [float(D[b]) for b in top2],
            "top2_share_of_sum": float(D[top2].sum() / D.sum()) if D.sum() != 0 else None,
            "annual_without_top2": float(rest.mean() * KB), "t_without_top2": A.tstat(rest),
            "p_one_sided_without_top2": A.p1(A.tstat(rest), len(rest) - 1),
            "lobo_t_min": float(min(x["t_without"] for x in lobo)), "lobo_t_max": float(max(x["t_without"] for x in lobo)),
            "lobo_annual_min": float(min(x["annual_without"] for x in lobo)),
            "lobo_annual_max": float(max(x["annual_without"] for x in lobo)),
            "n_blocks_positive": int((D > 0).sum()), "positive_sum": float(pos), "lobo": lobo}


def name_conc(m, label):
    """m: per (block, ticker) table with D (full blocks only)."""
    nb = m.groupby("block")["ticker"].nunique()
    m = m.copy()
    m["w"] = m["block"].map(nb)
    blocks = sorted(m["block"].unique())
    B = len(blocks)
    contrib = (m["D"] / m["w"]).groupby(m["ticker"]).sum() * KB / B
    total = float(contrib.sum())
    srt = contrib.sort_values(ascending=False)

    def without(names):
        x = m[~m["ticker"].isin(names)]
        g = x.groupby("block")["D"].mean()
        return float(g.mean() * KB), A.tstat(g.to_numpy())

    a5, t5 = without(list(srt.index[:5]))
    a10, t10 = without(list(srt.index[:10]))
    ab5, tb5 = without(list(srt.index[-5:]))
    return {"label": label, "annual_total": total, "n_names": int(len(contrib)),
            "n_names_positive": int((contrib > 0).sum()),
            "top5": [{"ticker": t, "contribution_annual": float(v), "share": float(v / total)} for t, v in srt.iloc[:5].items()],
            "top5_share": float(srt.iloc[:5].sum() / total), "top10_share": float(srt.iloc[:10].sum() / total),
            "bottom5": [{"ticker": t, "contribution_annual": float(v)} for t, v in srt.iloc[-5:].items()],
            "annual_without_top5": a5, "t_without_top5": t5, "annual_without_top10": a10, "t_without_top10": t10,
            "annual_without_bottom5": ab5, "t_without_bottom5": tb5}


res = {"label": A.LABEL, "what": "items 2 and 5a: concentration by block and by name; per-name t distribution"}
mf = A.name_block_table(c, fin, st)
mb = A.name_block_table(c, base, st)
# exit: finalist minus base per (block, name)
me = mf[["block", "ticker", "S"]].merge(mb[["block", "ticker", "S"]], on=["block", "ticker"], suffixes=("", "_b"))
me["D"] = me["S"] - me["S_b"]
Df = mf.groupby("block")["D"].mean().to_numpy()
Db = mb.groupby("block")["D"].mean().to_numpy()
De = me.groupby("block")["D"].mean().to_numpy()
m03 = json.load(open(os.path.join(A.HO, "m03_holdout.json")))
assert np.allclose(Df, m03["finalist_M03-X7dd25-K1"]["block_series"]["D"], atol=1e-12)
assert np.allclose(Db, m03["base_M03"]["block_series"]["D"], atol=1e-12)
assert np.allclose(De, m03["exit_X7_minus_base"]["block_series"]["D"], atol=1e-12)
res["blocks"] = {"finalist_main": block_conc(Df, "M03-X7dd25-K1 - hold stock"),
                 "base_main": block_conc(Db, "M03 - hold stock"),
                 "exit": block_conc(De, "M03-X7dd25-K1 - M03 (exit)")}
res["names"] = {"finalist_main": name_conc(mf, "M03-X7dd25-K1 - hold stock"), "base_main": name_conc(mb, "M03 - hold stock"),
                "exit": name_conc(me, "M03-X7dd25-K1 - M03 (exit)")}
# block-level drivers: the B (hold stock) series and the regime
res["block_table"] = [{"block": int(b), "regime": c.regime.get(int(b)), "B_hold_stock": float(mf[mf.block == b]["B"].mean()),
                       "D_finalist": float(Df[i]), "D_base": float(Db[i]), "D_exit": float(De[i]),
                       "n_names": int(mf[mf.block == b]["ticker"].nunique())} for i, b in enumerate(sorted(mf.block.unique()))]

# item 5a: per-name t distribution under the finalist
per = []
for t, g in mf.groupby("ticker"):
    x = g.sort_values("block")["D"].to_numpy()
    per.append({"ticker": t, "blocks": int(len(x)), "annual": float(x.mean() * KB), "t": A.tstat(x)})
per = pd.DataFrame(per)
p16 = per[per["blocks"] == 16].dropna(subset=["t"]).sort_values("t", ascending=False).reset_index(drop=True)
named = {}
for u in ("MU", "NVDA", "TSM"):
    r = per[per["ticker"] == u].iloc[0]
    named[u] = {"annual": float(r["annual"]), "t": float(r["t"]), "blocks": int(r["blocks"]),
                "rank_among_16block_names": int(p16.index[p16["ticker"] == u][0]) + 1 if (p16["ticker"] == u).any() else None}
tsm = mf[mf["ticker"] == "TSM"].sort_values("block")
x = tsm["D"].to_numpy()
p_raw = float(stats.t.sf(named["TSM"]["t"], 15))
n16 = len(p16)
res["one_stock"] = {
    "named": named, "n_names_with_16_blocks": int(n16),
    "n_16block_names_t_ge_tsm": int((p16["t"] >= named["TSM"]["t"]).sum()),
    "share_16block_names_t_ge_2": float((p16["t"] >= 2.0).mean()),
    "n_16block_names_t_ge_2": int((p16["t"] >= 2.0).sum()),
    "n_16block_names_t_le_minus2": int((p16["t"] <= -2.0).sum()),
    "per_name_t_quantiles": {q: float(p16["t"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
    "per_name_t_mean": float(p16["t"].mean()), "per_name_t_sd": float(p16["t"].std(ddof=1)),
    "top10_names_by_t": p16.head(10).to_dict("records"),
    "tsm_p_one_sided_raw": p_raw, "tsm_p_bonferroni_3": min(1.0, 3 * p_raw), "tsm_p_sidak_3": 1 - (1 - p_raw) ** 3,
    "tsm_p_bonferroni_all_16block_names": min(1.0, n16 * p_raw),
    "tsm_block_D": [float(v) for v in x], "tsm_blocks": [int(b) for b in tsm["block"]],
    "tsm_top_block": int(tsm["block"].iloc[int(np.argmax(x))]), "tsm_top_block_D": float(x.max()),
    "tsm_top_block_share_of_sum": float(x.max() / x.sum()),
    "tsm_t_without_top_block": A.tstat(np.delete(x, int(np.argmax(x)))),
    "tsm_annual_without_top_block": float(np.delete(x, int(np.argmax(x))).mean() * KB),
    "tsm_lobo_t_min": float(min(A.tstat(np.delete(x, b)) for b in range(len(x)))),
    "tsm_n_blocks_positive": int((x > 0).sum()),
    "note": "per-name t treats each name's 16 block excesses as independent; names share market blocks, so the 157 t "
            "values are correlated and a Bonferroni over all names is conservative"}
# the same for the base
pb = []
for t, g in mb.groupby("ticker"):
    xx = g.sort_values("block")["D"].to_numpy()
    pb.append({"ticker": t, "blocks": int(len(xx)), "annual": float(xx.mean() * KB), "t": A.tstat(xx)})
pb = pd.DataFrame(pb)
res["one_stock"]["base_named"] = {u: pb[pb.ticker == u][["annual", "t", "blocks"]].iloc[0].to_dict() for u in ("MU", "NVDA", "TSM")}
A.jdump(res, os.path.join(A.ADV, "adv_ho_concentration.json"))
for k_, v in res["blocks"].items():
    print(k_, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "lobo"})
for k_, v in res["names"].items():
    print(k_, json.dumps({kk: vv for kk, vv in v.items()}, default=str)[:900])
print(json.dumps({k_: v for k_, v in res["one_stock"].items() if k_ not in ("top10_names_by_t",)}, default=str)[:2500])
print(p16.head(12).to_string())
