"""Exploratory (not pre-registered, not used to select anything): does the market's trend at the signal close
separate the years when the drop rebound worked from the years it failed? Trend = QQQ close above its 200-session
simple average. Reads results/final/solution_test_trades.csv.gz. python -I trend_split.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import math, json
import numpy as np, pandas as pd
import common as C

s = pd.read_csv(C.RES / "final" / "solution_test_trades.csv.gz", parse_dates=["signal_date"])
px = C.load_prices()
q = px[px.ticker == "QQQ"].set_index("date")["close"].sort_index()
up = (q > q.rolling(200).mean()).rename("qqq_up")
s = s.merge(up, left_on="signal_date", right_index=True, how="left")


def ep_t(g, col):
    ep = C.nonchain_episodes(g.entry_sess.to_numpy(), 5)
    y = pd.Series(g[col].to_numpy(float)).groupby(ep).mean().dropna()
    n = len(y)
    return n, (y.mean() / (y.std(ddof=1) / math.sqrt(n))) if n > 2 else float("nan")


out = {}
print(f"{'cohort|trend|regime':34s} {'n':>5s} {'ep':>4s} {'mean':>7s} {'med':>7s} {'lost':>5s} {'t':>6s} {'hedged':>7s} {'t':>6s} {'nextO':>7s} {'t':>6s}")
for coh, m in (("all", np.ones(len(s), bool)), ("antlike", s.antlike.to_numpy(bool))):
    for tr in (True, False):
        for rg in ("all", "calm", "volatile"):
            g = s[m & (s.qqq_up == tr).to_numpy() & ((s.regime == rg).to_numpy() if rg != "all" else True)]
            if len(g) < 5:
                print(f"{coh}|{'QQQ>200d' if tr else 'QQQ<200d'}|{rg}: n {len(g)}"); continue
            n, t = ep_t(g, "ret"); _, th = ep_t(g, "r_hedged"); _, tn = ep_t(g.dropna(subset=["r_nextopen"]), "r_nextopen")
            k = f"{coh}|{'QQQ>200d' if tr else 'QQQ<200d'}|{rg}"
            out[k] = {"n": int(len(g)), "ep": int(n), "mean": float(g.ret.mean()), "median": float(g.ret.median()),
                      "lost": float((g.ret < 0).mean()), "t": float(t), "hedged": float(g.r_hedged.mean()), "t_h": float(th),
                      "next_open": float(g.r_nextopen.mean()), "t_n": float(tn),
                      "years": g.signal_date.dt.year.value_counts().sort_index().to_dict()}
            print(f"{k:34s} {len(g):5d} {n:4d} {g.ret.mean():7.4f} {g.ret.median():7.4f} {(g.ret<0).mean():5.2f} {t:6.2f} {g.r_hedged.mean():7.4f} {th:6.2f} {g.r_nextopen.mean():7.4f} {tn:6.2f}  {out[k]['years']}")
json.dump(out, open(C.RES / "final" / "trend_split.json", "w"), indent=1)
print("QQQ above 200d on 2026-12-11/14:", up.iloc[-3:].to_dict(), "QQQ last", q.iloc[-1], "sma200", q.rolling(200).mean().iloc[-1])
