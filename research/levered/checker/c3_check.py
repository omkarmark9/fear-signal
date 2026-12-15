"""Independent checker: C3 random-entry placebo of R1-stock-X0-any (PREREG 7.5). Checks each random entry's name, quarter,
eligibility ($1B mean dollar volume over sessions -20..-1, no earnings report on the entry session, a later session
exists) and its X0 return from raw bars; recomputes C3 G_half. Usage: python -I c3_check.py DATA_DIR EARN TRADES_DIR SUMMARY OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd
from scipy import optimize

data_dir, earn_path, tdir, summ, out_json = sys.argv[1:6]
frames = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "close", "adj_close", "volume"])
          for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(frames); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
C = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
DV = (P.pivot(index="date", columns="ticker", values="close") * P.pivot(index="date", columns="ticker", values="volume")).reindex(cal)
DVm = DV.shift(1).rolling(20, min_periods=20).mean()
E = pd.read_parquet(earn_path, columns=["symbol", "report_date"]); E["report_date"] = pd.to_datetime(E["report_date"])
LAST = len(cal) - 1
real = pd.read_parquet(os.path.join(tdir, "R1-stock-X0-any.parquet"))
c3 = pd.read_parquet(os.path.join(tdir, "R1-stock-X0-any__C3.parquet"))
k = 0.0005
bad = {"name": 0, "quarter": 0, "dv": 0, "earn_on_entry": 0, "earn_on_entry_or_prev": 0, "ret": 0}
rets = []
for _, x in c3.iterrows():
    r = real.iloc[int(x.trade_row)]
    if x.ticker != r.ticker:
        bad["name"] += 1
    d = cal[int(x.entry_i)]
    if pd.Timestamp(d).to_period("Q") != pd.Timestamp(r.signal_date).to_period("Q"):
        bad["quarter"] += 1
    if not DVm[x.ticker].iat[int(x.entry_i)] >= 1e9:
        bad["dv"] += 1
    ed = E.loc[E.symbol == x.ticker, "report_date"]
    pos = set(int(p) for p in np.searchsorted(cal.values, ed.values))
    if int(x.entry_i) in pos:
        bad["earn_on_entry"] += 1
    if int(x.entry_i) in pos or int(x.entry_i) - 1 in pos:
        bad["earn_on_entry_or_prev"] += 1
    j = min(int(x.entry_i) + 5, LAST)
    rr = C[x.ticker].iat[j] / C[x.ticker].iat[int(x.entry_i)] * (1 - k) / (1 + k) - 1
    rets.append(rr)
    if abs(rr - x.ret) > 1e-9:
        bad["ret"] += 1
R = c3.ret.to_numpy(float); h = c3.hold.to_numpy(float); ep = c3.episode.to_numpy()
s = pd.Series(R).groupby(ep).mean().to_numpy(); t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
lam = 1 - 1 / t ** 2 if t > 1 else 0.0
def kelly(R):
    if R.mean() <= 0: return 0.0
    hi = min(1.0, 0.999999 / -R.min()) if R.min() < 0 else 1.0
    return float(optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * R)), bounds=(0, hi), method="bounded", options={"xatol": 1e-8}).x)
f = 0.5 * lam * kelly(R)
G = float(np.log1p(f * R).sum() / h.sum())
S = pd.read_csv(summ).set_index("id").loc["R1-stock-X0-any"]
res = dict(c3_rows=int(len(c3)), real_trades=int(len(real)), per_trade=float(len(c3) / len(real)), violations=bad,
           C3_episode_t_chk=float(t), C3_episode_t_team=float(S.C3_episode_t), C3_G_half_chk=G, C3_G_half_team=float(S.C3_G_half),
           C3_mean_log_chk=float(np.log1p(R).mean()), C3_mean_log_team=float(S.C3_mean_log),
           C3_lgps_chk=float(np.log1p(R).sum() / h.sum()), C3_lgps_team=float(S.C3_log_growth_per_session))
json.dump(res, open(out_json, "w"), indent=1)
print(json.dumps(res, indent=1))
