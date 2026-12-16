"""POST-HOC (adversary) item 1, addendum: constant mixes that use the +2x fund, on HOLDOUT. Not a test; nothing
selected; no rule.

adv_ho_leverage.py held the constant exposure with the frontier mix (stock + cash below e = 1). Here the same average
exposure is held with the +2x fund instead:
  fund_cash e        e/2 in the +2x fund, the rest cash (engine mode 'fund_cash'), same runs, the same monthly
                     decision closes, band 0.10, costs and fills as the as-run paths; without and with the X7 breaker
  avg_weights_mix    the base's (or finalist's) average holdings, w_stock = mean min(e, 2 - e), w_fund = mean
                     max(e - 1, 0), w_cash = the rest, held as a fixed-weight mix rebalanced every session with no
                     trading cost (lr = log(1 + w_s r_stock + w_f r_fund), fund returns as engine.fund_returns)
  stock_cash_daily   e in the stock, the rest cash, rebalanced every session, no cost (the daily analogue of
                     adv_ho_leverage's const_base_mean, to size the rebalancing difference)
Each is compared with hold stock (the plan's block statistic) and paired with the strategy (block differences).
Output: adversarial/adv_ho_mix.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_mix.py"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E, U = A.E, A.U

c, T, D, bench = A.setup("adv_ho_mix.py")
st = bench["stock"]
base = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))


def avg_weights(daily):
    e = daily["e_held"].to_numpy(float)
    ws = np.minimum(e, 2.0 - e).clip(0.0, 1.0)
    wf = np.maximum(e - 1.0, 0.0)
    return float(ws.mean()), float(wf.mean()), float(1.0 - ws.mean() - wf.mean()), float(e.mean())


def run_fund_cash(e, x7):
    tg = {t: np.where(np.isfinite(T[:, c.names.index(t)]), e, np.nan) for t in c.runs}
    dc = {t: D.copy() for t in tg}
    re = {t: c.monthly for t in tg} if x7 else None
    return E.run_paths(c.panel, c.pairs, tg, dc, c.runs, band=A.BAND, mode="fund_cash", fund_map=c.fmap,
                       breaker_dd=A.DD if x7 else None, breaker_cadence="K1", reentry=re)


def fixed_mix(ws, wf):
    rows = []
    for t, rl in c.runs.items():
        rs = np.nan_to_num(c.panel.stock_returns(t))
        rf, act, _ = E.fund_returns(c.panel, c.pairs, t, c.fmap.get(t), 2.0, E.SYN_COST[2.0])
        for k, (i0, i1) in enumerate(rl):
            idx = np.arange(i0 + 1, i1 + 1)
            lr = np.log1p(ws * rs[idx] + wf * rf[idx])
            rows.append(pd.DataFrame({"i": idx, "date": c.panel.cal[idx], "ticker": t, "run": k, "lr": lr,
                                      "cost": 0.0, "turnover": 0.0, "e_held": ws + 2 * wf,
                                      "fund_synth": (wf > 0) & ~act[idx], "state": "in"}))
    return pd.concat(rows, ignore_index=True)


def paired(sa, sb):
    d = np.asarray(sa["block_D"]) - np.asarray(sb["block_D"])
    t = A.tstat(d)
    return {"annual": float(d.mean() * A.KB), "t": t, "p_one_sided": A.p1(t, len(d) - 1)}


res = {"label": A.LABEL, "what": "item 1 addendum: constant mixes using the +2x fund at the same average exposure",
       "hold_stock_annual": A.summ(c, st, st, "hold stock")["annual_log_growth"]}
sb = A.summ(c, base, st, "M03 base (as read)")
sf = A.summ(c, fin, st, "M03-X7dd25-K1 (as read)")
rows = [sb, sf]
wb, wfn = avg_weights(base), avg_weights(fin)
res["avg_weights"] = {"base": dict(zip(("w_stock", "w_fund", "w_cash", "mean_e"), wb)),
                      "finalist": dict(zip(("w_stock", "w_fund", "w_cash", "mean_e"), wfn))}
pairs = []
for lab, e in (("base mean e", wb[3]), ("finalist mean e", wfn[3])):
    for x7 in (False, True):
        s = A.summ(c, run_fund_cash(e, x7), st, f"fund_cash e={e:.3f} ({lab})" + (" + X7" if x7 else ""))
        rows.append(s)
        pairs.append({"strategy": "M03-X7dd25-K1" if x7 else "M03 base", "minus": s["label"],
                      **paired(sf if x7 else sb, s)})
for lab, w, strat in (("base", wb, sb), ("finalist", wfn, sf)):
    s = A.summ(c, fixed_mix(w[0], w[1]), st, f"avg_weights_mix ({lab}: stock {w[0]:.3f}, fund {w[1]:.3f}, cash {w[2]:.3f})")
    rows.append(s)
    pairs.append({"strategy": strat["label"], "minus": s["label"], **paired(strat, s)})
    s2 = A.summ(c, fixed_mix(w[3], 0.0), st, f"stock_cash_daily e={w[3]:.3f} ({lab} mean e)")
    rows.append(s2)
    pairs.append({"strategy": strat["label"], "minus": s2["label"], **paired(strat, s2)})
res["rows"] = rows
res["strategy_minus_comparator"] = pairs
A.assert_read_log_unchanged()
res["read_log_sha256_unchanged"] = A.READ_LOG_SHA0
A.jdump(res, os.path.join(A.ADV, "adv_ho_mix.json"))
print(res["avg_weights"])
for r in rows:
    print(f"{r['label']:70s} {r['excess_annual']:+.4f} t {r['t']:+.2f} meanE {r['mean_exposure']:.3f} calm {r['calm']:+.4f} vol {r['volatile']:+.4f}")
for p in pairs:
    print(f"{p['strategy']:28s} - {p['minus']:70s} {p['annual']:+.4f} t {p['t']:+.2f}")
