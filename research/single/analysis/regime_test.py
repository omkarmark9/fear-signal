"""Final test of every rule in calm and volatile markets (calm: VIX below 20 on the signal day; volatile: 20 or more).

Collects, from the pre-registered outputs: tier-1 tests (episode means and t by regime), backtests (non-chaining
episodes by regime), the drop-rebound rule in liquid names (ADV >= $1B) by regime and by year, and the P-model's
out-of-sample calibration by regime. Writes results/final/regime_test.csv and results/final/regime_test.txt.
python -I regime_test.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import json, math
import numpy as np, pandas as pd
import common as C

OUT = C.RES / "final"; OUT.mkdir(parents=True, exist_ok=True)
rows = []

def tstat(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return (x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")

# 1. tier-1 tests
T1 = [("P1", "Lock-up expiry, CAR[-5,+1], predicted down"), ("P1_companion_post_2_10", "Lock-up expiry, CAR[+2,+10], predicted down"),
      ("P2", "Nasdaq-100 add, announcement to day before entry, predicted up"), ("P3", "S&P 500 add, announcement jump, predicted up"),
      ("P4", "Index adds pooled, after entry, predicted down"), ("P5", "Research initiation, CAR[-5,0], predicted up"),
      ("P6", "First earnings run-up, CAR[-5,-1], predicted up"), ("P7", "Fear trigger rebound, 10 sessions, predicted up"),
      ("P8", "10% non-earnings moves fade, [1,5], pooled"), ("P8_companion_down", "10% non-earnings drops rebound, [1,5] (sign flipped: negative = rebound)"),
      ("P9", "Earnings drift, [2,20]"), ("P10", "IPO overnight minus intraday"), ("P11", "IPO daily alpha, first year")]
for key, lab in T1:
    f = C.RES / "tier1" / f"{key}.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text())
    cm, vo = d.get("calm", {}) or {}, d.get("volatile", {}) or {}
    rows.append({"block": "tier1", "rule": key, "label": lab, "n_episodes": d.get("n_episodes"), "mean": d.get("mean"),
                 "t": d.get("t", d.get("t_episode")), "calm_n": cm.get("n"), "calm_mean": cm.get("mean"), "calm_t": cm.get("t"),
                 "volatile_n": vo.get("n"), "volatile_mean": vo.get("mean"), "volatile_t": vo.get("t"),
                 "regime_consistent": d.get("regime_consistent")})
# 2. backtests (non-chaining episodes)
bt = pd.read_csv(C.RES / "backtests" / "summary_nonchain.csv")
for r in bt.itertuples():
    rows.append({"block": "backtest", "rule": r.strategy, "label": "episode mean return (non-chaining 5-session episodes)",
                 "n_episodes": r.n_episodes, "mean": r.ep_mean, "t": r.ep_t, "calm_n": r.calm_n_episodes, "calm_mean": r.calm_ep_mean,
                 "calm_t": r.calm_ep_t, "volatile_n": r.volatile_n_episodes, "volatile_mean": r.volatile_ep_mean, "volatile_t": r.volatile_ep_t,
                 "regime_consistent": (np.sign(r.calm_ep_mean) == np.sign(r.volatile_ep_mean))})
# 3. drop rebound in liquid names: trades by regime and by year (trade level; episode counts from signal months)
tr = pd.read_csv(C.RES / "backtests" / "trades_events.csv.gz", low_memory=False)
s8 = tr[tr.strategy == "S8_fade_noearn_after_down|stock|time"].copy()
s8["signal_date"] = pd.to_datetime(s8.signal_date)
liq = s8[s8.adv_usd >= 1e9]
def blk(x, lab):
    return {"block": "drop_rebound_liquid", "rule": "S8 stock, ADV >= $1B", "label": lab, "n_trades": len(x),
            "mean": x.ret.mean(), "median": x.ret.median(), "share_pos": (x.ret > 0).mean(), "worst": x.ret.min(),
            "t_trades_clustered_by_date": tstat(x.groupby("signal_date").ret.mean())}
rows.append(blk(liq, "all"))
for reg in ("calm", "volatile"):
    rows.append(blk(liq[liq.regime == reg], reg))
for band in ("calm", "elevated", "high"):
    rows.append(blk(liq[liq.vix_band == band], f"VIX band {band}"))
for y in range(2022, 2027):
    rows.append(blk(liq[liq.signal_date.dt.year == y], f"year {y}"))
# 4. P-model calibration by regime (out of sample, 76 analog IPOs)
o = json.loads((C.RES / "oos" / "pmodel_oos.json").read_text())
for reg in ("all", "calm", "volatile"):
    d = o[reg]
    for h in ("h12", "h45", "h65"):
        if h not in d:
            continue
        x = d[h]
        rows.append({"block": "pmodel_oos", "rule": f"P-model {h}", "label": reg, "n_episodes": d.get("n"),
                     "mean": x.get("mean_pit"), "cover50": x.get("cover50"), "cover80": x.get("cover80"), "cover90": x.get("cover90"),
                     "crps_model_minus_b1": (x.get("crps_m_minus_b1") or [None])[0], "crps_t_vs_b1": (x.get("crps_m_minus_b1") or [None, None, None])[2],
                     "crps_model_minus_b2": (x.get("crps_m_minus_b2") or [None])[0], "crps_t_vs_b2": (x.get("crps_m_minus_b2") or [None, None, None])[2]})
    for k, v in d.items():
        if k.startswith("barrier") and isinstance(v, dict):
            rows.append({"block": "pmodel_oos_barrier", "rule": k, "label": reg, **{kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}})
X = pd.DataFrame(rows)
X.to_csv(OUT / "regime_test.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
with open(OUT / "regime_test.txt", "w") as fh:
    for b, g in X.groupby("block", sort=False):
        g = g.dropna(axis=1, how="all")
        fh.write(f"== {b}\n{g.round(4).to_string(index=False)}\n\n")
print(open(OUT / "regime_test.txt").read()[:12000])
