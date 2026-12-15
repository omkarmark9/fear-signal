"""Append (never edit) a corrected drop-rebound conditional forecast to outputs/single/forecasts.csv.
Row ANT-20261214-conditional-078 names single-name drops (QQQ above -2% that day) but its model numbers came from all
liquid drops. This row computes them from the drops the event names. Run before the 2026-12-15 open.
python -I append_conditional_fix.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import csv, datetime as dt, math
import numpy as np, pandas as pd
import common as C

OUTF = C.REPO / "outputs" / "single" / "forecasts.csv"
now = dt.datetime.now(dt.timezone.utc)
assert now < dt.datetime(2026, 12, 15, 14, 30, tzinfo=dt.timezone.utc), "must be logged before the Dec 15 open"
s = pd.read_csv(C.RES / "final" / "solution_test_trades.csv.gz", parse_dates=["signal_date"])
px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
q = px[px.ticker == "QQQ"].set_index("date")["close"].sort_index()
s = s.merge((q / q.shift(1) - 1).rename("qqq_day0"), left_on="signal_date", right_index=True, how="left")
g = s[s.liquid.astype(bool) & (s.qqq_day0 > -0.02)]
ep = C.nonchain_episodes(g.entry_sess.to_numpy(), 5)
y = pd.Series(g.ret.to_numpy()).groupby(ep).mean()
t = float(y.mean() / (y.std(ddof=1) / math.sqrt(len(y))))
p, m, med = float((g.ret > 0).mean()), float(g.ret.mean()), float(g.ret.median())
qs = np.quantile(g.ret, [0.05, 0.25, 0.5, 0.75, 0.95])
reg = {rg: (int((g.regime == rg).sum()), float((g[g.regime == rg].ret > 0).mean()), float(g[g.regime == rg].ret.mean()))
       for rg in ("calm", "volatile")}
old = pd.read_csv(OUTF, dtype=str)
fid = "ANT-20261214-conditional-079"
assert fid not in set(old.forecast_id), "already logged"
base = old[old.forecast_id == "ANT-20261214-conditional-078"].iloc[0].to_dict()
row = dict(base)
row.update({"forecast_id": fid, "made_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "model_version": "ant-p1.0",
            "model_prob": f"{p:.6f}", "model_value": f"{m:.6f}", "model_q05": f"{qs[0]:.6f}", "model_q25": f"{qs[1]:.6f}",
            "model_q50": f"{qs[2]:.6f}", "model_q75": f"{qs[3]:.6f}", "model_q95": f"{qs[4]:.6f}",
            "notes": (f"supersedes ANT-20261214-conditional-078, whose model numbers came from all liquid drops; these come "
                      f"from the drops its event names: names with average daily value traded >= $1B and QQQ above -2% on "
                      f"the drop day, 2022-26, stock, entry at the drop close, exit 5 sessions later: {len(g)} trades, "
                      f"{len(y)} episodes, mean {m:+.4f} (episode t {t:.2f}), median {med:+.4f}, share above zero {p:.3f}; "
                      f"calm {reg['calm'][0]} trades, share {reg['calm'][1]:.3f}, mean {reg['calm'][2]:+.4f}; volatile "
                      f"{reg['volatile'][0]} trades, share {reg['volatile'][1]:.3f}, mean {reg['volatile'][2]:+.4f}. "
                      f"Logged before the 2026-12-15 open and before any trigger. Label: promising (tier 2).")})
with open(OUTF, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(old.columns))
    w.writerow(row)
print(fid, row["made_at_utc"], "p", p, "mean", m, "median", med, "n", len(g), "ep", len(y), "t", t, reg)
