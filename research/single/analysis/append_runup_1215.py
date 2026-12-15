"""Append (never edit) one dated forecast for the first-earnings run-up (P6, label promising) before the Dec 15 open.
Model number: the P6/S6 panel (first report after an IPO of $1B+, close 6 sessions before the reaction session to the
close 1 session before); the P-model's path number for the same window is in the notes. Market: the Q-base paths.
python -I append_runup_1215.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import csv, math, datetime as dt
import numpy as np, pandas as pd
import common as C

OUTF = C.REPO / "outputs" / "single" / "forecasts.csv"
now = dt.datetime.now(dt.timezone.utc)
assert now < dt.datetime(2026, 12, 15, 14, 30, tzinfo=dt.timezone.utc), "must be logged before the Dec 15 open"
old = pd.read_csv(OUTF, dtype=str, keep_default_na=False)
assert len(old) == 101
fid = "ANT-20261215-window-102"
t = pd.read_csv(C.RES / "backtests" / "trades_events.csv.gz", low_memory=False)
g = t[t.strategy == "S6_first_earn_runup|stock|time"].copy()
assert len(g) == 33 and (g.holding_days == 5).all() and not g.open_at_end.astype(bool).any()
g["r"] = g.underlying_exit / g.underlying_entry - 1
ep = C.nonchain_episodes(g.entry_sess.to_numpy(), 5)
y = pd.Series(g.r.to_numpy()).groupby(ep).mean()
tt = float(y.mean() / (y.std(ddof=1) / math.sqrt(len(y))))
qs = np.quantile(g.r, [0.05, 0.25, 0.5, 0.75, 0.95])
ZP, ZQ = np.load(C.RES / "ant" / "ant_paths.npz"), np.load(C.RES / "ant" / "ant_qpaths.npz")
d = pd.DatetimeIndex(ZP["dates"])
a, b = int(d.get_loc(pd.Timestamp("2027-02-17"))), int(d.get_loc(pd.Timestamp("2027-02-24")))
assert b - a == 5
cp, cq = ZP["close"].astype(float), ZQ["close"].astype(float)
wq = np.load(C.RES / "ant" / "ant_qbase_weights.npy").astype(float)
rp, rq = cp[:, b] / cp[:, a] - 1, cq[:, b] / cq[:, a] - 1
row = {c: "" for c in old.columns}
row.update({"forecast_id": fid, "made_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_asof": "2026-12-14 16:00 ET close (S0 123.21)", "model_version": "ant-p1.0", "underlying": "ANT",
            "family": "window", "kind": "binary", "window_start": "2027-02-17", "window_end": "2027-02-24",
            "event": ("ANT's total return from the 2027-02-17 close to the 2027-02-24 close is above zero (the first-earnings "
                      "run-up, CAR[-5,-1] of P6, with the reaction session assumed 2027-02-25; void if ANT's first earnings "
                      "reaction session is not 2027-02-25)"),
            "model_prob": f"{(g.r > 0).mean():.6f}", "market_prob": f"{float(wq @ (rq > 0)):.6f}",
            "model_value": f"{g.r.mean():.6f}", "market_value": f"{float(wq @ rq):.6f}",
            "model_q05": f"{qs[0]:.6f}", "model_q25": f"{qs[1]:.6f}", "model_q50": f"{qs[2]:.6f}",
            "model_q75": f"{qs[3]:.6f}", "model_q95": f"{qs[4]:.6f}",
            "market_method": "Q-base paths (model dynamics, carry drift) tilted to reprice the Dec 14 close chain, with martingale and fair-exit constraints",
            "resolves_on": "2027-02-24 (void if the reaction session is announced as another date; a new row is then logged before its window opens)",
            "scoring": "Brier and log loss, model vs market; skill = market loss - model loss; the return quantiles get a PIT",
            "notes": (f"Model numbers from the P6/S6 panel (tier 1, label promising: episode t 1.95, Holm p 0.278): first reports "
                      f"after US IPOs of $1B or more, 2022-26, close 6 sessions before the reaction session to the close 1 session "
                      f"before: {len(g)} trades, {len(y)} episodes, share above zero {(g.r > 0).mean():.3f}, mean {g.r.mean():+.4f} "
                      f"(after 5 bp a side {g.ret.mean():+.4f}; episode t {tt:.2f}), median {g.r.median():+.4f}; calm "
                      f"{int((g.regime == 'calm').sum())} trades, mean {g[g.regime == 'calm'].r.mean():+.4f}; volatile "
                      f"{int((g.regime == 'volatile').sum())}, mean {g[g.regime == 'volatile'].r.mean():+.4f}. The P-model's paths "
                      f"(event overlays included) give {float((rp > 0).mean()):.3f} and mean {float(rp.mean()):+.4f}. "
                      f"model_value/market_value: expected total return. Logged before the 2026-12-15 open.")})
assert fid not in set(old.forecast_id)
with open(OUTF, "a", newline="") as fh:
    csv.DictWriter(fh, fieldnames=list(old.columns)).writerow(row)
print(fid, row["model_prob"], row["market_prob"], row["model_value"], row["market_value"], tt)
