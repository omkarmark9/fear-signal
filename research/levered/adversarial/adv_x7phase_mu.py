"""Adversarial review: MU (one-stock pick) and the named pairs under shifted X7 re-entry calendars; plus, for X7 K1
breaker exits with an actual-fund leg, whether the fund's own low reached the sleeve stop implied by the stock bar.
DEV only. Usage: python -I adv_x7phase_mu.py CODE DATA PAIRS FEAR RESDEV OUT_JSON"""
import sys, json
code, data, pairs, fear, resdev, outp = sys.argv[1:7]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
import ml_x7 as X
c = U.setup(data, pairs, fear)
T, D = X.load_targets(c, "M03")
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
k = 252 / 21
def shifted(s):
    m = np.zeros(c.n, bool)
    idx = np.flatnonzero(c.monthly) + s
    idx = idx[(idx >= c.i_open) & (idx < c.n)]
    m[idx] = True
    return m
out = {"per_name": []}
for s in (0, -10, -5, -3, -1, 1, 3, 5, 10):
    x = U.run_policy(c, T, D, 0.1, breaker_dd=0.25, breaker_cad="K1", reentry=shifted(s))
    row = {"shift": s}
    for u in ("MU", "NVDA", "TSM"):
        ps = E.path_summary(x[x["ticker"] == u], st[st["ticker"] == u], c.blp)
        row[u] = [round(ps["excess_annual"], 4), round(ps["excess_t"], 2)]
    out["per_name"].append(row); print(row, flush=True)
# fund-bar check on the as-run X7 daily
x7 = pd.read_parquet(f"{resdev}/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet").sort_values(["ticker", "run", "i"])
x7["prev_state"] = x7.groupby(["ticker", "run"])["state"].shift(1)
x7["prev_e"] = x7.groupby(["ticker", "run"])["e_held"].shift(1)
x7["prev_synth"] = x7.groupby(["ticker", "run"])["fund_synth"].shift(1)
ex = x7[(x7["state"] == "out") & (x7["prev_state"] == "in")].copy()
P = c.panel
rows = []
for _, r in ex.iterrows():
    i = int(r["i"]); t = r["ticker"]; e = float(r["prev_e"]) if pd.notna(r["prev_e"]) else np.nan
    if not (np.isfinite(e) and e > 1 + 1e-9) or bool(r["prev_synth"]):
        continue
    f = c.fmap.get(t)
    if not f or not P.has(f):
        continue
    Sp, Sl, So = P.C[t].iloc[i - 1], P.L[t].iloc[i], P.O[t].iloc[i]
    Fp, Fl, Fo = P.C[f].iloc[i - 1], P.L[f].iloc[i], P.O[f].iloc[i]
    ws, wf = 2 - e, e - 1
    stock_impl = ws * (Sl / Sp - 1) + wf * 2 * (Sl / Sp - 1)
    actual_low = ws * (Sl / Sp - 1) + wf * (Fl / Fp - 1)
    fill = float(np.expm1(r["lr"] + r["cost"]))
    rows.append({"date": str(r["date"])[:10], "ticker": t, "fund": f, "e": round(e, 3), "fill_ret": round(fill, 4),
                 "stock_implied_low": round(float(stock_impl), 4), "actual_bars_low": round(float(actual_low), 4),
                 "fund_low_reached_fill": bool(actual_low <= fill + 1e-6),
                 "fund_low_ret": round(float(Fl / Fp - 1), 4), "two_x_stock_low_ret": round(float(2 * (Sl / Sp - 1)), 4)})
fb = pd.DataFrame(rows)
out["fund_bar_check"] = {"breaker_exits_total": int(len(ex)), "with_actual_fund_leg": int(len(fb)),
                         "fill_not_reached_by_actual_bars": int((~fb["fund_low_reached_fill"]).sum()) if len(fb) else 0,
                         "median_fund_low_minus_2x_stock_low": float((fb["fund_low_ret"] - fb["two_x_stock_low_ret"]).median()) if len(fb) else None,
                         "examples_not_reached": fb[~fb["fund_low_reached_fill"]].head(10).to_dict("records") if len(fb) else []}
json.dump(out, open(outp, "w"), indent=1, default=str)
print(json.dumps(out["fund_bar_check"], indent=1, default=str))
