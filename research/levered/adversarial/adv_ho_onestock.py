"""POST-HOC (adversary) item 5b on HOLDOUT: the one-stock comparison (MU pick; NVDA, TSM beside it) against simple
exposure rules on the same name, same runs, same mechanics. Not a test; nothing selected; no rule.

Per name (runs restricted to the name; engine.run_paths via ml_common.run_policy): the as-read finalist and base
(check), constant e = the name's own mean held exposure under the finalist / the base (frontier, monthly, band 0.10),
constant e = 1 (hold stock), hold +2x fund, the model's aggregate exposure path (cross-name mean of the base's live
decision targets, applied to this name), and the finalist rule with its target replaced by the name's own mean target
(timing removed). Excess vs hold stock per full block (16), annualized x 12, block t, and the leave-one-block-out t.
Output: adversarial/adv_ho_onestock.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_onestock.py"""
import copy, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E = A.E

c0, T, D, bench0 = A.setup("adv_ho_onestock.py")
jm = {t: j for j, t in enumerate(c0.names)}
n, k = T.shape
dec = np.flatnonzero(D)
LIVE = np.zeros((n, k), bool)
for t, rl in c0.runs.items():
    for (i0, i1) in rl:
        for r in dec:
            if i0 <= r < i1:
                LIVE[r, jm[t]] = True
LIVE &= np.isfinite(T)
agg = np.full(n, np.nan)
for r in dec:
    agg[r] = T[r, LIVE[r]].mean()
base_all = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin_all = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))
res = {"label": A.LABEL, "what": "item 5b: MU / NVDA / TSM vs simple exposure rules on the same name", "names": {}}


def stats_of(daily, stn):
    m = A.name_block_table(c, daily, stn)
    x = m.sort_values("block")["D"].to_numpy()
    lobo = [A.tstat(np.delete(x, b)) for b in range(len(x))]
    return {"annual": float(x.mean() * A.KB), "t": A.tstat(x), "blocks": int(len(x)),
            "lobo_t_min": float(np.nanmin(lobo)), "lobo_t_max": float(np.nanmax(lobo)),
            "mean_e_held": float(daily["e_held"].mean()), "block_D": [float(v) for v in x]}


for u in ("MU", "NVDA", "TSM"):
    c = copy.copy(c0)
    c.runs = {u: c0.runs[u]}
    stn = bench0["stock"][bench0["stock"]["ticker"] == u]
    fun = bench0["fund"][bench0["fund"]["ticker"] == u]
    j = jm[u]
    fin_u = fin_all[fin_all.ticker == u]
    base_u = base_all[base_all.ticker == u]
    out = {"runs": [[int(a), int(b)] for a, b in c.runs[u]]}
    chk_f = A.sim(c, T, D, x7=True)
    chk_b = A.sim(c, T, D)
    out["check_identical"] = {"finalist": bool(np.allclose(chk_f.sort_values("i")["lr"].to_numpy(), fin_u.sort_values("i")["lr"].to_numpy(), atol=0, rtol=0)),
                              "base": bool(np.allclose(chk_b.sort_values("i")["lr"].to_numpy(), base_u.sort_values("i")["lr"].to_numpy(), atol=0, rtol=0))}
    rows = {"finalist (as read)": stats_of(fin_u, stn), "base M03 (as read)": stats_of(base_u, stn),
            "hold +2x fund": stats_of(fun, stn)}
    mf, mb = float(fin_u["e_held"].mean()), float(base_u["e_held"].mean())
    mt = float(T[LIVE[:, j], j].mean())
    for lab, e in (("const e = finalist mean e_held", mf), ("const e = base mean e_held", mb), ("const e = 1", 1.0),
                   ("const e = mean live decision target", mt)):
        X = np.where(np.isfinite(T), e, np.nan)
        rows[lab] = stats_of(A.sim(c, X, D), stn)
        rows[lab + " + X7"] = stats_of(A.sim(c, X, D, x7=True), stn)
    Xa = np.where(np.isfinite(T), agg[:, None], np.nan)
    rows["aggregate exposure path"] = stats_of(A.sim(c, Xa, D), stn)
    rows["aggregate exposure path + X7"] = stats_of(A.sim(c, Xa, D, x7=True), stn)
    out["rows"] = rows
    out["finalist_minus"] = {}
    for lab in rows:
        if lab.startswith("finalist"):
            continue
        d = np.array(rows["finalist (as read)"]["block_D"]) - np.array(rows[lab]["block_D"])
        out["finalist_minus"][lab] = {"annual": float(d.mean() * A.KB), "t": A.tstat(d)}
    res["names"][u] = out
    print(u, out["check_identical"])
    for lab, r in rows.items():
        print(f"   {lab:40s} {r['annual']:+.4f} t {r['t']:+.2f} meanE {r['mean_e_held']:.3f} lobo t {r['lobo_t_min']:+.2f}..{r['lobo_t_max']:+.2f}")
    for lab, r in out["finalist_minus"].items():
        print(f"   finalist - {lab:40s} {r['annual']:+.4f} t {r['t']:+.2f}")
res["read_log_sha256_unchanged"] = A.assert_read_log_unchanged()
A.jdump(res, os.path.join(A.ADV, "adv_ho_onestock.json"))
