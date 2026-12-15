"""P10 companions (not new tests): overnight and intraday legs, age profile, leave-one-name-out, by year,
trimmed, and the overnight-hold trade net of assumed costs. python -I p10_diag.py"""
from __future__ import annotations

import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

px = C.load_prices()
cal = C.sessions(px)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv")
ipos = ipos[ipos["ticker"] != "ANT"].copy()
ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])
W = {f: px.pivot(index="date", columns="ticker", values=f).reindex(cal) for f in ("adj_close", "close", "open")}
vix = C.vix_series(px).reindex(cal)

long_rows = []
for r in ipos[ipos["tier"].isin(("primary", "secondary"))].itertuples():
    tk = r.ticker
    if tk not in W["adj_close"].columns:
        continue
    s = W["adj_close"][tk].dropna().index
    s = s[s >= r.first_trade_date]
    f = W["adj_close"][tk] / W["close"][tk]
    ovn = np.log(W["open"][tk] * f / W["adj_close"][tk].shift(1))
    intr = np.log(W["close"][tk] / W["open"][tk])
    for age, d in enumerate(s[:120], start=1):
        if age < 2 or d < C.SPAN0 or d > C.SPAN1:
            continue
        long_rows.append((tk, r.tier, r.first_trade_date, age, d, float(ovn.loc[d]), float(intr.loc[d]),
                          float(vix.shift(1).loc[d])))
L = pd.DataFrame(long_rows, columns=["tk", "tier", "ftd", "age", "date", "ovn", "intr", "vix_prev"]).dropna()
L["diff"] = L["ovn"] - L["intr"]
P = L[(L.tier == "primary") & (L.age <= 60)]


def cal_series(df, col):
    return df.groupby("date")[col].mean()


out = {}
for col in ("diff", "ovn", "intr"):
    out[col] = C.nw_mean_test(cal_series(P, col), 10)
# age profile (primary)
prof = {}
for lo, hi in ((2, 10), (11, 20), (21, 40), (41, 60), (61, 90), (91, 120)):
    q = L[(L.tier == "primary") & (L.age >= lo) & (L.age <= hi)]
    prof[f"{lo}-{hi}"] = {c: C.nw_mean_test(cal_series(q, c), 10) for c in ("diff", "ovn", "intr")}
out["age_profile"] = prof
# ANT's window: sessions 18-60
q = P[P.age >= 18]
out["ages_18_60"] = {c: C.nw_mean_test(cal_series(q, c), 10) for c in ("diff", "ovn", "intr")}
# by year
out["by_year"] = {int(y): C.nw_mean_test(cal_series(g, "diff"), 10) for y, g in P.groupby(P.date.dt.year)}
# leave one name out
lono = {tk: C.nw_mean_test(cal_series(P[P.tk != tk], "diff"), 10)["t_nw"] for tk in P.tk.unique()}
out["leave_one_name_out_t"] = {"min": min(lono.values()), "max": max(lono.values()),
                               "argmin": min(lono, key=lono.get)}
# per-name means (equal weight per name), sign count
pn = P.groupby("tk")[["diff", "ovn", "intr"]].mean()
out["per_name"] = {"n": int(len(pn)), "frac_diff_pos": float((pn["diff"] > 0).mean()),
                   "median_diff": float(pn["diff"].median()), "frac_ovn_pos": float((pn["ovn"] > 0).mean()),
                   "median_ovn": float(pn["ovn"].median()), "median_intr": float(pn["intr"].median())}
# winsorized at 1/99 pct of name-days
lo_, hi_ = P["diff"].quantile([0.01, 0.99])
Pw = P.assign(diff=P["diff"].clip(lo_, hi_))
out["winsor_1_99"] = C.nw_mean_test(cal_series(Pw, "diff"), 10)
# overnight-hold trade (stock): buy at close, sell at next open, every session 2-60; assumed costs per round trip
for cost_bp in (0, 5, 10, 20):
    net = cal_series(P.assign(x=np.expm1(P["ovn"]) - cost_bp / 1e4), "x")
    out[f"overnight_trade_cost{cost_bp}bp"] = C.nw_mean_test(net, 10)
# regime: calm vs volatile at the prior close
for nm, m in (("calm", P.vix_prev < 20), ("volatile", P.vix_prev >= 20)):
    out[f"regime_{nm}"] = {c: C.nw_mean_test(cal_series(P[m], c), 10) for c in ("diff", "ovn", "intr")}
C.save("P10_companions", out)


def fmt(d):
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}


for k in ("diff", "ovn", "intr", "ages_18_60", "winsor_1_99", "per_name", "leave_one_name_out_t"):
    v = out[k]
    print(k, fmt(v) if not isinstance(next(iter(v.values())), dict) else {a: fmt(b) for a, b in v.items()})
for k, v in prof.items():
    print("age", k, {a: (round(b["mean"], 5), round(b["t_nw"], 2), b["n_days"]) for a, b in v.items()})
print("by_year", {y: (round(v["mean"], 5), round(v["t_nw"], 2), v["n_days"]) for y, v in out["by_year"].items()})
for c in (0, 5, 10, 20):
    print("trade cost", c, fmt(out[f"overnight_trade_cost{c}bp"]))
for nm in ("calm", "volatile"):
    print(nm, {a: (round(b["mean"], 5), round(b["t_nw"], 2), b["n_days"]) for a, b in out[f"regime_{nm}"].items()})
