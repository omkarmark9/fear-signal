"""Re-count backtest episodes with the pre-registered non-chaining rule (Amendment 1, item 5) and split every
strategy by regime (calm: VIX < 20 at entry; volatile: >= 20) and by year. The backtest module's 'day0' rule
chains (a trade within 5 sessions of the previous one joins its episode), which merges frequent signals into a
handful of episodes; the PREREG rule anchors each episode at its first event. python -I bt_episodes.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import math
import numpy as np, pandas as pd
from scipy import stats
import common as C

T = pd.read_csv(C.RES / "backtests" / "trades_events.csv.gz", low_memory=False)
T["year"] = pd.to_datetime(T["entry_date"]).dt.year


def ep_stats(g):
    g = g.dropna(subset=["ret"])
    if g.empty:
        return {}
    ep = C.nonchain_episodes(g["entry_sess"].to_numpy(), 5)
    y = pd.Series(g["ret"].to_numpy(float)).groupby(ep).mean().to_numpy()
    n = len(y)
    sd = float(y.std(ddof=1)) if n > 1 else float("nan")
    t = float(y.mean() / (sd / math.sqrt(n))) if n > 1 and sd > 0 else float("nan")
    return {"n_trades": len(g), "n_episodes": n, "trade_mean": float(g["ret"].mean()),
            "trade_median": float(g["ret"].median()), "pct_losers": float((g["ret"] < 0).mean()),
            "worst": float(g["ret"].min()), "ep_mean": float(y.mean()), "ep_t": t,
            "ep_p_two": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else float("nan")}


rows = []
for s, g in T.groupby("strategy"):
    r = {"strategy": s, **ep_stats(g)}
    for reg in ("calm", "volatile"):
        for k, v in ep_stats(g[g["regime"] == reg]).items():
            if k in ("n_episodes", "ep_mean", "ep_t", "trade_mean"):
                r[f"{reg}_{k}"] = v
    for y_, gy in g.groupby("year"):
        r[f"y{y_}_mean"] = float(gy["ret"].mean())
    rows.append(r)
S = pd.DataFrame(rows).sort_values("ep_t", ascending=False)
S.to_csv(C.RES / "backtests" / "summary_nonchain.csv", index=False)
pd.set_option("display.width", 250)
cols = ["strategy", "n_trades", "n_episodes", "trade_mean", "trade_median", "pct_losers", "worst", "ep_mean", "ep_t",
        "calm_n_episodes", "calm_ep_mean", "calm_ep_t", "volatile_n_episodes", "volatile_ep_mean", "volatile_ep_t"]
print(S[cols].round(4).to_string(index=False, max_colwidth=46))
