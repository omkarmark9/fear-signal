"""Does the daily-reset math hold on real single-stock 2x funds (2022-26)?
For each +/-2x fund with >= 120 sessions overlapping its underlying (market-price closes, adjusted):
  1. Effective leverage and all-in annual cost (Dimson lag-1 regression, Newey-West).
  2. Non-overlapping 30-session windows: actual ln(fund_T/fund_0) - L ln(S_T/S_0) against the exact NAV-identity
     prediction drag2 + drag3 + rest + carry (expense ratio from the table, cash 4%); slope, R^2, median error.
  3. The first-order rule L(L-1)/2 x realized variance alone, for comparison.
python -I letf_check.py -> results/tier1/letf_check.json"""
import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import levmath as LM  # noqa: E402

px = pd.concat([pd.read_parquet(C.ST / "data" / "panel_ndx_letf.parquet"), pd.read_parquet(C.ST / "data" / "core.parquet"),
                pd.read_parquet(C.REPO / "data/raw/edge/yahoo/daily_2021_20261210.parquet")], ignore_index=True)
px["date"] = pd.to_datetime(px["date"]).dt.normalize()
px = px.drop_duplicates(["ticker", "date"], keep="first")
W = px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
spy = px[px.ticker == "SPY"]["date"].sort_values().unique()
W = W.reindex(spy)
tab = pd.read_csv(C.ST / "panel" / "letf_pairs.csv")
tab = tab[tab["leverage"].abs() == 2]
rows, win = [], []
for r in tab.itertuples():
    f, u = r.ticker, str(r.underlying).replace(".", "-")
    if f not in W or u not in W:
        continue
    d = W[[f, u]].dropna()
    d = d[d.index >= pd.Timestamp("2022-01-03")]
    if len(d) < 121:
        continue
    rf, ru = d[f].pct_change().dropna(), d[u].pct_change().dropna()
    L = float(r.leverage)
    try:
        cf = LM.implied_cost(rf, ru, cash_rate=0.04, lags=1)
    except Exception as e:  # noqa: BLE001
        continue
    er = float(r.expense_ratio_pct) / 100.0 if np.isfinite(r.expense_ratio_pct) else 0.0105
    rows.append({"fund": f, "underlying": u, "L": L, "n": cf.n, "L_eff": cf.L_eff, "L_se": cf.L_eff_se, "cost_annual": cf.annual_cost,
                 "cost_se": cf.annual_cost_se, "r2": cf.r2, "resid_sd": cf.resid_sd, "expense_ratio": er,
                 "status": r.status})
    lf, lu = np.log(d[f].to_numpy()), np.log(d[u].to_numpy())
    ru_a = np.diff(d[u].to_numpy()) / d[u].to_numpy()[:-1]
    for s in range(0, len(d) - 31, 30):
        rr = ru_a[s:s + 30]
        if np.any(1 + L * rr <= 0):
            continue
        dec = LM.log_nav_decomposition(rr, L, annual_cost=er, cash_rate=0.04)
        actual = (lf[s + 30] - lf[s]) - L * (lu[s + 30] - lu[s])
        pred = dec["drag2"] + dec["drag3"] + dec["rest"] + dec["carry"]
        win.append({"fund": f, "L": L, "start": str(d.index[s].date()), "actual_gap": float(actual), "pred_gap": float(pred),
                    "first_order": float(dec["drag2"]), "rv_ann": float(dec["realized_var"] * 252 / 30)})
R = pd.DataFrame(rows)
Wd = pd.DataFrame(win)
out = {"n_funds": int(len(R)), "n_windows": int(len(Wd))}
for L, g in Wd.groupby("L"):
    x, y = g["pred_gap"].to_numpy(), g["actual_gap"].to_numpy()
    b = float(np.polyfit(x, y, 1)[0])
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    e = y - x
    x1 = g["first_order"].to_numpy()
    out[f"L={L:+.0f}"] = {"windows": int(len(g)), "funds": int(g.fund.nunique()), "slope_actual_on_pred": b, "r2": r2,
                          "median_error": float(np.median(e)), "mad_error": float(np.median(np.abs(e - np.median(e)))),
                          "mean_actual_gap": float(y.mean()), "mean_pred_gap": float(x.mean()),
                          "slope_on_first_order": float(np.polyfit(x1, y, 1)[0]),
                          "r2_first_order": float(np.corrcoef(x1, y)[0, 1] ** 2),
                          "median_rv_ann": float(np.sqrt(g["rv_ann"].median()))}
for L, g in R.groupby("L"):
    out[f"fit L={L:+.0f}"] = {"funds": int(len(g)), "median_L_eff": float(g.L_eff.median()),
                              "median_cost_annual": float(g.cost_annual.median()),
                              "median_expense_ratio": float(g.expense_ratio.median()),
                              "median_excess_cost": float((g.cost_annual - g.expense_ratio).median()),
                              "median_resid_sd_bp": float(g.resid_sd.median() * 1e4), "median_r2": float(g.r2.median())}
(C.RES / "tier1" / "letf_check.json").write_text(json.dumps(out, indent=1))
R.to_csv(C.RES / "tier1" / "letf_fund_fits.csv", index=False)
Wd.to_csv(C.RES / "tier1" / "letf_windows.csv", index=False)
print(json.dumps(out, indent=1))
for t in ("ANUU", "ANDD"):
    print(R[R.fund == t].to_string() if (R.fund == t).any() else f"{t}: under 120 sessions")
