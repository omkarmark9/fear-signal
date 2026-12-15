"""Independent checker: X7 dd25 K1 breaker fills of the path finalist M03-X7dd25-K1 from raw stock bars.
Sleeve value V from the daily log returns; peak = running max of post-trade closes since the run start or re-entry;
K1 trigger level 0.75 x peak; intraday sleeve value V_prev (1 + e (X / S_prev - 1)) with X = open, then low.
Usage: python -I x7_check.py DATA_DIR DAILY_PARQUET DD OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd

data_dir, dpath, dd, out_json = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
PEAK_INCL_OPEN = len(sys.argv) > 5 and sys.argv[5] == "open"
fr = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "open", "high", "low", "close", "adj_close"])
      for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(fr); P["date"] = pd.to_datetime(P.date); P = P.drop_duplicates(["date", "ticker"])
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
fac = P.adj_close / P.close
for c in ("open", "low"):
    P[c] = P[c] * fac
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
O = P.pivot(index="date", columns="ticker", values="open").reindex(cal)
Lo = P.pivot(index="date", columns="ticker", values="low").reindex(cal)
Cl = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
x = pd.read_parquet(dpath).sort_values(["ticker", "run", "i"]).reset_index(drop=True)
exits = []; missed = 0; checked_days = 0
for (tk, run), g in x.groupby(["ticker", "run"]):
    V = 1.0; peak = None; prev_state = None; e_prev = 0.0
    for _, r in g.iterrows():
        i = int(r.i)
        if prev_state == "in" and peak is not None and e_prev > 0:
            thr = (1 - dd) * peak
            Sp = Cl[tk].iat[i - 1]
            vO = V * (1 + e_prev * (O[tk].iat[i] / Sp - 1)); vL = V * (1 + e_prev * (Lo[tk].iat[i] / Sp - 1))
            trig = vO <= thr or vL <= thr
            checked_days += 1
            if r.state == "out":
                fill = vO if vO <= thr else thr
                pred_lr_gross = np.log(fill / V)
                exits.append(dict(ticker=tk, date=str(r.date)[:10], gap=bool(vO <= thr), lr_team=float(r.lr), cost=float(r.cost),
                                  pred_gross=float(pred_lr_gross), pred_net=float(pred_lr_gross + np.log(1 - r.cost) if r.cost < 1 else np.nan),
                                  triggered_by_bar=bool(trig)))
            elif trig:
                missed += 1
        V_before = V
        V = V * np.exp(r.lr)
        if r.state == "in":
            peak = (max(V, V_before) if PEAK_INCL_OPEN else V) if (prev_state != "in" or peak is None) else max(peak, V)
        else:
            peak = None
        prev_state = r.state; e_prev = float(r.e_held)
X = pd.DataFrame(exits)
res = dict(breaker_exits=int(len(X)), gaps=int(X.gap.sum()) if len(X) else 0, days_checked=checked_days,
           missed_triggers=missed, exits_not_triggered_by_bar=int((~X.triggered_by_bar).sum()) if len(X) else 0)
if len(X):
    d1 = (X.lr_team - X.pred_gross).abs(); d2 = (X.lr_team - X.pred_net).abs()
    res.update(max_abs_diff_lr_vs_gross=float(d1.max()), median_abs_diff_gross=float(d1.median()),
               max_abs_diff_lr_vs_net=float(d2.max()), median_abs_diff_net=float(d2.median()),
               share_within_1e6_net=float((d2 < 1e-6).mean()), share_within_1e6_gross=float((d1 < 1e-6).mean()))
    X.to_csv(out_json.replace(".json", ".csv"), index=False)
json.dump(res, open(out_json, "w"), indent=1)
print(json.dumps(res, indent=1)); print(X.head(8).to_string() if len(X) else "")
