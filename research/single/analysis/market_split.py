"""Split the R1 drop-rebound trades (results/final/solution_test_trades.csv.gz) by whether the drop was
single-name or market-wide: QQQ's own close-to-close return on the signal day above -2% (single-name) or at or
below -2% (market-wide), the same cut as the tier-2 grid (Amendment 6, item 3). Exploratory (tier 2): this split
was looked at after the pooled result was known, so nothing here can be more than *promising*.

Per cohort (all; liquid = ADV >= $1B; ANT-like = liquid and 60-session vol >= 60%) x split x regime (all, calm,
volatile): trades, episodes (non-chaining 5-session, formed within the cell), mean and median net return,
share of trades that gained, episode t, and the same mean/t for the QQQ-hedged and next-open-fill versions.
Writes results/final/market_split.json and market_split.txt.   python -I market_split.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import json, math
import numpy as np, pandas as pd
import common as C

OUT = C.RES / "final"
K = 5
T = pd.read_csv(OUT / "solution_test_trades.csv.gz", low_memory=False)

px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
sess = C.sessions(px)
q = px[px.ticker == "QQQ"].set_index("date")["close"].reindex(sess)
q0 = (q / q.shift(1) - 1).to_numpy()
# the trades' entry_sess indexes the backtest's own session list, so locate the signal date in this one
# (as solution_test.py does); entries are at the signal close
pos = {d: i for i, d in enumerate(sess)}
idx = [pos.get(d) for d in pd.to_datetime(T.signal_date)]
assert all(i is not None for i in idx) and (pd.to_datetime(T.signal_date) == pd.to_datetime(T.entry_date)).all()
T["qqq0"] = [q0[i] if i > 0 else np.nan for i in idx]
T["split"] = np.where(T.qqq0 <= -0.02, "marketwide", "single")


def ep_stats(v, entry_sess):
    m = np.isfinite(v)
    v, es = v[m], entry_sess[m]
    if len(v) == 0:
        return {"n": 0}
    ep = C.nonchain_episodes(es, K)
    y = pd.Series(v).groupby(ep).mean().to_numpy()
    n = len(y)
    sd = y.std(ddof=1) if n >= 3 else float("nan")
    t = float(y.mean() / (sd / math.sqrt(n))) if n >= 3 and sd > 0 else float("nan")
    return {"n": int(len(v)), "episodes": int(n), "mean": float(v.mean()), "median": float(np.median(v)),
            "share_up": float(np.mean(v > 0)), "worst": float(v.min()), "ep_t": t}


rows = {}
for coh, cm in (("all", np.ones(len(T), bool)), ("liquid", T.liquid.to_numpy(bool)),
                ("antlike", T.antlike.to_numpy(bool))):
    for sp in ("single", "marketwide"):
        for rg in ("all", "calm", "volatile"):
            m = cm & (T.split == sp).to_numpy()
            if rg != "all":
                m &= (T.regime == rg).to_numpy()
            g = T[m]
            es = g.entry_sess.to_numpy(int)
            rows[f"{coh}|{sp}|{rg}"] = {
                "net": ep_stats(g.ret.to_numpy(float), es),
                "hedged": ep_stats(g.r_hedged.to_numpy(float), es),
                "next_open": ep_stats(g.r_nextopen.to_numpy(float), es),
            }

json.dump({"rows": rows, "qqq0_missing": int(T.qqq0.isna().sum()), "n_trades": int(len(T))},
          open(OUT / "market_split.json", "w"), indent=1)
L = ["R1 drop rebound split by QQQ's signal-day return (single-name: > -2%; market-wide: <= -2%). Exploratory.",
     f"trades {len(T)}, QQQ day-0 missing {int(T.qqq0.isna().sum())}",
     f"{'cell':28s} {'n':>5s} {'ep':>4s} {'mean':>8s} {'med':>8s} {'up':>5s} {'worst':>7s} {'t':>6s} | "
     f"{'hedged':>7s} {'t':>5s} | {'nextO':>7s} {'t':>5s}"]
for k, r in rows.items():
    a, h, o = r["net"], r["hedged"], r["next_open"]
    if a["n"] == 0:
        L.append(f"{k:28s} (none)")
        continue
    L.append(f"{k:28s} {a['n']:5d} {a['episodes']:4d} {a['mean']:8.4f} {a['median']:8.4f} {a['share_up']:5.3f} "
             f"{a['worst']:7.3f} {a['ep_t']:6.2f} | {h.get('mean', float('nan')):7.4f} {h.get('ep_t', float('nan')):5.2f} | "
             f"{o.get('mean', float('nan')):7.4f} {o.get('ep_t', float('nan')):5.2f}")
open(OUT / "market_split.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
