"""Tier-2 grid for moves of 10% or more (PREREG Amendment 6). Every result here is at most 'promising'.

Types: non-earnings down/up (P8 sample), earnings down/up (P9 sample). Windows [1, b], b in {1, 3, 5, 10, 20}
(entry at the day-0 close). Filters, one at a time: none; calm / volatile (VIX at day 0 < 20 / >= 20); market-wide /
single-name (QQQ day-0 return <= -2% / > -2%); liquidity top fifth of the type (20-session average dollar volume to
day -1) / ANT-like (>= $1B a day); size 10-15% / > 15%. Each cell is traded long (CAR) and short (-CAR).
Per cell: episode t (Amendment 1 item 5), leave-one-year-out means; across the grid: Romano-Wolf StepM on the
calendar-month series, the deflated Sharpe ratio of the best cell with the grid's trial count, and PBO by CSCV.
Also the leave-one-year-out cross-validation of the selection itself (pick the best training cell, score the
held-out year). python -I tier2_moves.py
"""
from __future__ import annotations

import importlib.util as _iu
import json
import math
import sys
import types

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import events as ev  # noqa: E402

# the repo's multiple-testing module (read/import only); its relative import of ..spa is satisfied by a stub
# package pointing at the real files
_pkg = types.ModuleType("fs_trading"); _pkg.__path__ = ["/home/user/fear-signal/src/fearsignal/trading"]
sys.modules["fs_trading"] = _pkg
_root = types.ModuleType("fs_root"); _root.__path__ = ["/home/user/fear-signal/src/fearsignal"]
sys.modules["fs_root"] = _root
_spa_spec = _iu.spec_from_file_location("fs_root.spa", "/home/user/fear-signal/src/fearsignal/spa.py")
_spa = _iu.module_from_spec(_spa_spec); sys.modules["fs_root.spa"] = _spa; _spa_spec.loader.exec_module(_spa)
_src = open("/home/user/fear-signal/src/fearsignal/trading/multitest.py").read().replace("from .. import spa", "import fs_root.spa as spa")
mt = types.ModuleType("fs_multitest"); exec(compile(_src, "multitest.py", "exec"), mt.__dict__)

OUT = C.RES / "tier2"
OUT.mkdir(parents=True, exist_ok=True)
px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
cal = C.sessions(px)
vix = C.vix_series(px).reindex(cal).ffill()
SMP = C.RES / "tier1" / "samples"
E = pd.concat([pd.read_csv(SMP / "move_noearn.csv").assign(src="noearn"),
               pd.read_csv(SMP / "move_earn.csv").assign(src="earn")], ignore_index=True)
E["event_date"] = pd.to_datetime(E["event_date"])
E["type"] = E["src"] + "_" + np.where(E["sign"] < 0, "down", "up")
evt = E[["ticker", "type", "event_date"]].rename(columns={"type": "event_type"})
panel = ev.build_panel(px, evt, benchmark="QQQ", model="market", days=(-30, 25), est_window="all",
                       shrink="nk", shrink_k=60.0, episode_rule="day0")
meta = panel.meta.copy()
print("events placed", meta["event_type"].value_counts().to_dict(), "dropped", len(panel.dropped), flush=True)

# day-0 features
wide_c = px.pivot_table(index="date", columns="ticker", values="adj_close").reindex(cal)
wide_raw = px.pivot_table(index="date", columns="ticker", values="close").reindex(cal)
wide_v = px.pivot_table(index="date", columns="ticker", values="volume").reindex(cal)
dollar = (wide_raw * wide_v).rolling(20, min_periods=10).mean().shift(1)
ret = wide_c.pct_change()
qqq = ret["QQQ"]
i0 = meta["i0"].astype(int).to_numpy()
tk = meta["ticker"].to_numpy()
meta["r0"] = [ret[t].iloc[i] if t in ret.columns else np.nan for t, i in zip(tk, i0)]
meta["vix0"] = vix.to_numpy()[i0]
meta["qqq0"] = qqq.to_numpy()[i0]
meta["adv20"] = [dollar[t].iloc[i] if t in dollar.columns else np.nan for t, i in zip(tk, i0)]
meta["year"] = pd.to_datetime(meta["day0"]).dt.year
meta["month"] = pd.to_datetime(meta["day0"]).dt.to_period("M").astype(str)
q80 = meta.groupby("event_type")["adv20"].transform(lambda s: s.quantile(0.8))
FILTERS = {
    "none": np.ones(len(meta), bool),
    "calm": (meta["vix0"] < 20).to_numpy(), "volatile": (meta["vix0"] >= 20).to_numpy(),
    "marketwide": (meta["qqq0"] <= -0.02).to_numpy(), "single": (meta["qqq0"] > -0.02).to_numpy(),
    "liq_top5th": (meta["adv20"] >= q80).to_numpy(), "liq_ge1B": (meta["adv20"] >= 1e9).to_numpy(),
    "size_10_15": (meta["r0"].abs() <= 0.15).to_numpy(), "size_gt15": (meta["r0"].abs() > 0.15).to_numpy(),
}
B_LIST = [1, 3, 5, 10, 20]
CAR = {b: ev.car(panel, 1, b).reindex(meta.index) for b in B_LIST}
months = sorted(meta["month"].unique())
years = sorted(meta["year"].unique())

cells, series = [], {}
for typ in sorted(meta["event_type"].unique()):
    is_t = (meta["event_type"] == typ).to_numpy()
    for fname, fmask in FILTERS.items():
        m = is_t & fmask
        if m.sum() < 20:
            continue
        sub = meta[m]
        for b in B_LIST:
            v = CAR[b][m]
            ok = v.notna().to_numpy()
            if ok.sum() < 20:
                continue
            ep = C.nonchain_episodes(sub["i0"].to_numpy()[ok], 5)
            y = pd.Series(v.to_numpy()[ok]).groupby(ep).mean().to_numpy()
            n = len(y)
            sd = y.std(ddof=1) if n > 1 else np.nan
            t = y.mean() / (sd / math.sqrt(n)) if n > 1 and sd > 0 else np.nan
            mon = pd.Series(v.to_numpy()[ok]).groupby(sub["month"].to_numpy()[ok]).mean().reindex(months).fillna(0.0)
            yr = pd.Series(v.to_numpy()[ok]).groupby(sub["year"].to_numpy()[ok]).mean().reindex(years)
            for direction in (1, -1):
                key = f"{typ}|{fname}|[1,{b}]|{'long' if direction > 0 else 'short'}"
                cells.append({"cell": key, "type": typ, "filter": fname, "b": b, "dir": direction,
                              "n_events": int(ok.sum()), "n_episodes": int(n), "ep_mean": float(direction * y.mean()),
                              "ep_t": float(direction * t), "event_mean": float(direction * np.nanmean(v)),
                              "event_median": float(direction * np.nanmedian(v)),
                              **{f"y{yy}": (float(direction * yr[yy]) if np.isfinite(yr[yy]) else np.nan) for yy in years}})
                series[key] = direction * mon.to_numpy()
G = pd.DataFrame(cells)
M = np.column_stack([series[c] for c in G["cell"]])
print("grid cells (incl. both directions):", len(G), "months:", len(months), flush=True)

# StepM on the monthly series (one-sided mean > 0), block of 3 months
sm = mt.stepm(M, alpha=0.10, block=3.0, B=2000, seed=0)
rej = np.zeros(len(G), bool)
for k in ("rejected", "reject", "rejections"):
    if k in sm:
        r = np.asarray(sm[k])
        rej = r.astype(bool) if r.dtype == bool and len(r) == len(G) else np.isin(np.arange(len(G)), r)
        break
G["stepm_reject_10pct"] = rej
# PBO by CSCV (Sharpe), 10 blocks of months
S_blocks = 10 if len(months) >= 40 else 6
pbo = mt.pbo_cscv(M, S=S_blocks)
# DSR of the best cell by episode t
sr_trials = M.mean(0) / np.where(M.std(0, ddof=1) > 0, M.std(0, ddof=1), np.nan)
sr_trials = sr_trials[np.isfinite(sr_trials)]
best = int(np.nanargmax(G["ep_t"].to_numpy()))
dsr = mt.deflated_sharpe(M[:, best], sr_trials, float(len(G)))

# leave-one-year-out CV of the selection (pick the best training cell with >= 30 events, score held-out year)
cv = []
for Y in years:
    tr_rows = []
    for c in G.itertuples():
        yrs = [yy for yy in years if yy != Y]
        vals = [getattr(c, f"y{yy}") for yy in yrs]
        vals = [x for x in vals if np.isfinite(x)]
        if len(vals) >= 3 and c.n_events >= 30:
            tr_rows.append((np.mean(vals) / (np.std(vals, ddof=1) / math.sqrt(len(vals)) + 1e-12), c.cell,
                            getattr(c, f"y{Y}")))
    if tr_rows:
        tr_rows.sort(reverse=True)
        cv.append({"held_out": int(Y), "chosen": tr_rows[0][1], "train_score": float(tr_rows[0][0]),
                   "held_out_mean": (float(tr_rows[0][2]) if np.isfinite(tr_rows[0][2]) else None)})
G.to_csv(OUT / "moves_grid.csv", index=False)
res = {"n_cells": int(len(G)), "n_months": len(months), "stepm_n_rejected_10pct": int(rej.sum()),
       "stepm_raw": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in sm.items() if k not in ("boot",)},
       "pbo": {k: (float(v) if isinstance(v, (int, float, np.floating)) else None) for k, v in pbo.items()
               if not hasattr(v, "__len__")},
       "best_cell": G.iloc[best]["cell"], "best_ep_t": float(G.iloc[best]["ep_t"]), "dsr_best": dsr, "loyo_cv": cv}
(OUT / "moves_tier2.json").write_text(json.dumps(res, indent=1, default=str))
pd.set_option("display.width", 250)
show = ["cell", "n_events", "n_episodes", "ep_mean", "ep_t", "event_median", "stepm_reject_10pct"] + [f"y{y}" for y in years]
print("\nTOP 25 by episode t:")
print(G.sort_values("ep_t", ascending=False).head(25)[show].round(4).to_string(index=False))
print("\nANT-relevant rows (non-earnings down, long):")
foc = G[(G["type"] == "noearn_down") & (G["dir"] == 1)]
print(foc[show].round(4).to_string(index=False))
print("\nStepM rejections:", int(rej.sum()), "| PBO:", res["pbo"], "| DSR best:", {k: dsr[k] for k in list(dsr)[:6]})
print("LOYO CV of the selection:", cv)
