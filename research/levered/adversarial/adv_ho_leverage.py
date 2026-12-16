"""POST-HOC (adversary) item 1, leverage vs skill, on HOLDOUT. Not a test; nothing selected; no rule.

Counterfactual exposure rules on the same runs, the same monthly decision closes (the 17 refit closes), band 0.10,
frontier holdings (stock + cash up to e = 1, stock + fund above), costs and fills as the as-run paths (engine.run_paths
via ml_common.run_policy), each without and with the same X7 breaker (dd 0.25, K1, monthly re-entry):
  const_base_mean     e = the base M03's mean held exposure (pooled over name-sessions), every name, every decision
  const_fin_mean      e = the finalist's mean held exposure (includes its out-of-market zeros)
  const_1             e = 1 rebalanced monthly (= hold stock up to the band; a check)
  const_per_name      e_j = name j's own mean held exposure under the base (uses the base's realized exposure: post hoc)
  const_per_date      e_r = cross-name mean of the base target at decision close r, the same for every name (the
                      model's aggregate exposure path; removes all cross-sectional information)
  vol_only            the model's own volatility forecast with the return forecast replaced by its cross-name mean at
                      the decision close: m' = 12 mean_r(mu21) + v/2, e = kelly_frontier(m', v)
  ret_only            the model's own return forecast with the variance replaced by its cross-name median at the
                      decision close: v' = median_r(v), m' = 12 mu21 + v'/2, e = kelly_frontier(m', v')
  inv_var_matched     e = k / v_hat capped at 2, k set so that the mean decision target equals the base's (no return
                      forecast at all)
(mu21, v recovered from targets.parquet: m_hat = 12 mu21 + v/2, v = v_hat; target == kelly_frontier(m_hat, v_hat).)
Output: adversarial/adv_ho_leverage.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_leverage.py"""
import os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E = A.E

c, T, D, bench = A.setup("adv_ho_leverage.py")
st = bench["stock"]
names = c.names
jm = {t: j for j, t in enumerate(names)}
tg = pd.read_parquet(os.path.join(A.HO, "M03", "targets.parquet"))
n, k = T.shape
Mh = np.full((n, k), np.nan); Vh = np.full((n, k), np.nan)
ii = c.cal.get_indexer(tg["date"]); jj = tg["ticker"].map(jm).to_numpy()
Mh[ii, jj] = tg["m_hat"].to_numpy(float); Vh[ii, jj] = tg["v_hat"].to_numpy(float)
assert np.nanmax(np.abs(E.kelly_frontier(Mh, Vh) - np.where(np.isfinite(T), T, 0)) * np.isfinite(T)) == 0.0
MU = (Mh - Vh / 2.0) / 12.0
dec = np.flatnonzero(D)
assert list(dec) == list(c.refits)

base_ref = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin_ref = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))


def live_mask():
    """live[r, j]: name j's target at decision close r is used (a run of j covers the block after r)."""
    L = np.zeros((n, k), bool)
    for t, rl in c.runs.items():
        j = jm[t]
        for (i0, i1) in rl:
            for r in dec:
                if i0 <= r < i1:
                    L[r, j] = True
    return L & np.isfinite(T)


LIVE = live_mask()
fin_mask = np.isfinite(T)


def const(e):
    X = np.where(fin_mask, float(e), np.nan)
    return X


res = {"label": A.LABEL, "what": "item 1: leverage vs skill (counterfactual exposure rules, same mechanics)",
       "hold_stock_annual": None, "rows": []}
s_base = A.summ(c, base_ref, st, "M03 base (as read)")
s_fin = A.summ(c, fin_ref, st, "M03-X7dd25-K1 (as read)")
res["hold_stock_annual"] = s_base["annual_log_growth"] - s_base["excess_annual"]
res["rows"] += [s_base, s_fin]
s_hf = A.summ(c, bench["fund"], st, "hold +2x fund")
res["rows"].append(s_hf)
e_base = float(base_ref["e_held"].mean()); e_fin = float(fin_ref["e_held"].mean())
dec_live_mean = float(T[LIVE].mean())
res["exposure_levels"] = {"base_mean_e_held": e_base, "finalist_mean_e_held": e_fin,
                          "base_mean_decision_target_live": dec_live_mean,
                          "base_share_sessions_fund_held": float((base_ref["e_held"] > 1 + 1e-9).mean()),
                          "finalist_share_sessions_fund_held": float((fin_ref["e_held"] > 1 + 1e-9).mean())}

# per-name mean exposure under the base
pn = base_ref.groupby("ticker")["e_held"].mean()
Tpn = np.full((n, k), np.nan)
for t, e in pn.items():
    Tpn[:, jm[t]] = np.where(fin_mask[:, jm[t]], e, np.nan)
# per-date cross-name mean of the live base targets
Tpd = np.full((n, k), np.nan)
for r in dec:
    Tpd[r, :] = np.where(fin_mask[r], T[r, LIVE[r]].mean(), np.nan)
# fill non-decision rows of Tpd with the last decision value (only decision / re-entry rows are read; re-entry is
# on the same monthly closes)
# vol_only / ret_only
Tvo = np.full((n, k), np.nan); Tro = np.full((n, k), np.nan); Tiv = np.full((n, k), np.nan)
for r in dec:
    lv = LIVE[r]
    mu_bar = np.nanmean(MU[r, lv])
    v = Vh[r]
    m1 = 12.0 * mu_bar + v / 2.0
    Tvo[r] = np.where(fin_mask[r], E.kelly_frontier(m1, v), np.nan)
    v_med = np.nanmedian(Vh[r, lv])
    m2 = 12.0 * MU[r] + v_med / 2.0
    Tro[r] = np.where(fin_mask[r], E.kelly_frontier(m2, np.full(k, v_med)), np.nan)
# inverse variance matched to the base's mean live decision target
iv = 1.0 / Vh
kk_lo, kk_hi = 1e-4, 10.0
for _ in range(80):
    kk = 0.5 * (kk_lo + kk_hi)
    m = np.minimum(kk * iv[LIVE], 2.0).mean()
    if m > dec_live_mean:
        kk_hi = kk
    else:
        kk_lo = kk
kk = 0.5 * (kk_lo + kk_hi)
for r in dec:
    Tiv[r] = np.where(fin_mask[r], np.minimum(kk * iv[r], 2.0), np.nan)
res["inv_var_k"] = kk

rules = [("const_base_mean", const(e_base)), ("const_fin_mean", const(e_fin)), ("const_1", const(1.0)),
         ("const_per_name", Tpn), ("const_per_date", Tpd), ("vol_only", Tvo), ("ret_only", Tro),
         ("inv_var_matched", Tiv)]
t0 = time.time()
for lab, X in rules:
    for x7 in (False, True):
        d = A.sim(c, X, D, x7=x7)
        s = A.summ(c, d, st, lab + (" + X7dd25-K1" if x7 else ""))
        s["mean_decision_target_live"] = float(np.nanmean(X[LIVE]))
        res["rows"].append(s)
        print(f"{s['label']:32s} excess {s['excess_annual']:+.4f} t {s['t']:+.2f} calm {s['calm']:+.4f} vol "
              f"{s['volatile']:+.4f} meanE {s['mean_exposure']:.3f} fund {s['share_fund_held']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        A.jdump(res, os.path.join(A.ADV, "adv_ho_leverage.json"))

# paired differences: as-read path minus each comparator (block t), for the base (no X7) and finalist (X7)
rows = {r["label"]: r for r in res["rows"]}
pairs = []
for lab, _ in rules:
    for who, ref, suf in (("M03 base", s_base, ""), ("M03-X7dd25-K1", s_fin, " + X7dd25-K1")):
        cmp_ = rows[lab + suf]
        d = np.array(ref["block_D"]) - np.array(cmp_["block_D"])
        t = A.tstat(d)
        pairs.append({"strategy": who, "minus": lab + suf, "annual": float(d.mean() * A.KB), "t": t,
                      "p_one_sided": A.p1(t, len(d) - 1),
                      "share_of_strategy_excess_explained": float(cmp_["excess_annual"] / ref["excess_annual"])})
res["strategy_minus_comparator"] = pairs
res["read_log_sha256_unchanged"] = A.assert_read_log_unchanged()
A.jdump(res, os.path.join(A.ADV, "adv_ho_leverage.json"))
for p in pairs:
    print(f"{p['strategy']:14s} - {p['minus']:32s} {p['annual']:+.4f} t {p['t']:+.2f} explained {p['share_of_strategy_excess_explained']:+.2f}")
