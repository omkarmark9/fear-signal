"""P10 control (companion): the same overnight/intraday split for the 134 AI names (all ages), SPY and QQQ,
2022-01-03 to 2026-12-11. python -I p10_control.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np, pandas as pd
import common as C
from fearsignal import universe
px = C.load_prices(); cal = C.sessions(px)
W = {f: px.pivot(index="date", columns="ticker", values=f).reindex(cal) for f in ("adj_close", "close", "open")}
f = W["adj_close"] / W["close"]
ovn = np.log(W["open"] * f / W["adj_close"].shift(1)); intr = np.log(W["close"] / W["open"])
span = (cal >= C.SPAN0) & (cal <= C.SPAN1)
names = [t for t in universe.tickers() if t in W["close"].columns]
vix = C.vix_series(px).reindex(cal).shift(1)
out = {}
for lab, cols in (("AI134", names), ("SPY", ["SPY"]), ("QQQ", ["QQQ"])):
    o = ovn.loc[span, cols].mean(axis=1); i = intr.loc[span, cols].mean(axis=1)
    out[lab] = {"diff": C.nw_mean_test(o - i), "ovn": C.nw_mean_test(o), "intr": C.nw_mean_test(i)}
    v = vix[span]
    out[lab]["calm_diff"] = C.nw_mean_test((o - i)[v < 20]); out[lab]["volatile_diff"] = C.nw_mean_test((o - i)[v >= 20])
C.save("P10_control", out)
for k, v in out.items():
    print(k, {a: (round(b["mean"], 5), round(b["t_nw"], 2), b["n_days"]) for a, b in v.items()})
