"""X7 drawdown circuit-breaker on the ML path variants (PREREG 7.2, 7.3 note 6, 7.5; config combinations
<variant>-X7<dd15|dd25>-<K1|K2|K3>), DEV only, with the spell-placement placebo (200 draws, seed 20261215).

Re-entry: the variant's next scheduled decision (weekly, or monthly for M03; the weekly calendar for the daily M05).
Placebo (7.5): each run's out-of-market spells of the X7 path (same lengths) are moved to random non-overlapping starts
within the run; the placebo path = the base variant's daily log returns with the moved spells in cash (0), charged one
sale and one purchase of the base holdings at each moved spell (frontier weights, 5 bp stock / 10 bp fund). X7 must
beat its base by more than the 90th percentile of the placebo's excess over the base (mean full-block excess x 12).
Usage: python -I -B code/ml_x7.py DATA_DIR PAIRS_CSV FEAR_ROOT M01,M03,...
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import engine as E
import ml_common as U

BAND = {"M01": 0.1, "M02": 0.1, "M03": 0.1, "M04": 0.1, "M05": 0.1, "M07": 0.1, "M08": 0.0, "M09": 0.0}
OUT = os.path.join(U.DEV_OUT, "exits_ml", "x7")


def load_targets(c, vid):
    tg = pd.read_parquet(os.path.join(U.VAR_OUT, vid, "targets.parquet"))
    n, k = c.C.shape
    T = np.full((n, k), np.nan)
    D = np.zeros(n, bool)
    jm = {t: j for j, t in enumerate(c.names)}
    ii = c.cal.get_indexer(tg["date"])
    jj = tg["ticker"].map(jm).to_numpy()
    T[ii, jj] = tg["target"].to_numpy(float)
    D[np.unique(ii[tg["decision"].to_numpy(bool)])] = True
    return T, D


def spells(state):
    out, i = [], 0
    s = np.asarray(state) == "out"
    while i < len(s):
        if s[i]:
            j = i
            while j < len(s) and s[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def placebo(c, base, x7, n_draws=200, seed=E.SEED):
    rng = np.random.default_rng(seed)
    b = base.sort_values(["ticker", "run", "i"]).reset_index(drop=True)
    x = x7.sort_values(["ticker", "run", "i"]).reset_index(drop=True)
    assert len(b) == len(x)
    groups = [(g.index.to_numpy(), x.loc[g.index, "state"].to_numpy()) for _, g in b.groupby(["ticker", "run"])]
    lr = b["lr"].to_numpy(float)
    eh = b["e_held"].to_numpy(float)
    cost_side = np.array([np.dot(np.array(E.holdings(float(e), "frontier"))[:2], [E.COST["stock"], E.COST["fund"]])
                          for e in eh])
    blk = E.block_of(b["i"].to_numpy(), c.blp)
    fullset = set(c.blp.loc[c.blp["full"], "block"].tolist())
    inb = np.isin(blk, list(fullset))
    tick = b["ticker"].to_numpy()
    key = pd.MultiIndex.from_arrays([blk[inb], tick[inb]])

    def excess_of(pv):
        # same statistic as engine.path_summary(...)['excess_annual']: mean over full blocks of the cross-name mean
        # of per-name block sums of (placebo - base), x 252/21
        dsum = pd.Series((pv - lr)[inb], index=key).groupby(level=[0, 1]).sum()
        return float(dsum.groupby(level=0).mean().mean() * E.TRADING_DAYS / E.BLOCK)

    res = []
    for d in range(n_draws):
        p = lr.copy()
        for idx, st in groups:
            sp = spells(st)
            if not sp:
                continue
            L = len(idx)
            occ = np.zeros(L, bool)
            for (_, ln) in sp:
                for _try in range(50):
                    s0 = int(rng.integers(0, max(1, L - ln + 1)))
                    if not occ[s0:s0 + ln].any():
                        break
                occ[s0:s0 + ln] = True
                rows = idx[s0:s0 + ln]
                c_out = cost_side[idx[max(s0 - 1, 0)]]
                p[rows] = 0.0
                p[rows[0]] += np.log1p(-c_out) * 2.0          # sale at the spell start and purchase at its end
        if d == 0:     # check the fast statistic against the engine once
            pb = b[["i", "ticker", "run", "turnover", "cost", "e_held", "fund_synth"]].copy()
            pb["lr"] = p
            chk = E.path_summary(pb, base, c.blp)["excess_annual"]
            assert abs(chk - excess_of(p)) < 1e-9, (chk, excess_of(p))
        res.append(excess_of(p))
    return np.array(res)


def main(argv):
    data_dir, pairs, fear, vids = argv[1], argv[2], argv[3], argv[4].split(",")
    t0 = time.time()
    c = U.setup(data_dir, pairs, fear)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for vid in vids:
        if not os.path.exists(os.path.join(U.VAR_OUT, vid, "targets.parquet")):
            U.log(f"{vid}: no targets on disk, skipped")
            continue
        T, D = load_targets(c, vid)
        # coverage: the runs of the names this variant has a view on (M04 may cover fewer names); benchmarks follow
        if not hasattr(c, "_runs_all"):
            c._runs_all = dict(c.runs)
        cov = {t: r for t, r in c._runs_all.items() if np.isfinite(T[:, c.names.index(t)]).any()}
        if set(cov) != set(c.runs):
            c.runs = cov
            if hasattr(c, "_bench"):
                del c._bench
        reentry = c.monthly if vid == "M03" else c.weekly
        base = U.run_policy(c, T, D, BAND[vid])
        bs = U.summarize(c, vid, base)
        for dd in (0.15, 0.25):
            for cad in ("K1", "K2", "K3"):
                cid = f"{vid}-X7dd{int(dd * 100)}-{cad}"
                tt = time.time()
                x7 = U.run_policy(c, T, D, BAND[vid], breaker_dd=dd, breaker_cad=cad, reentry=reentry)
                s = U.summarize(c, cid, x7)
                ex = E.path_summary(x7, base, c.blp, c.regime)
                pl = placebo(c, base, x7) if cad == "K1" else np.array([])
                row = {"id": cid, "base": vid, "dd": dd, "cadence": cad,
                       "annual_log_growth": s["annual_log_growth"], "excess_vs_stock_annual": s["excess_annual"],
                       "excess_vs_stock_t": s["excess_t"], "ir_vs_stock": s["ir"],
                       "calm_excess_vs_stock": s.get("excess_annual_calm"), "volatile_excess_vs_stock": s.get("excess_annual_volatile"),
                       "x7_minus_base_annual": ex["excess_annual"], "x7_minus_base_t": ex["excess_t"],
                       "base_excess_vs_stock_annual": bs["excess_annual"],
                       "share_sessions_out": float((x7["state"] == "out").mean()),
                       "max_drawdown_median_run": s["max_drawdown_median_run"], "max_drawdown_worst_run": s["max_drawdown_worst_run"],
                       "base_max_drawdown_worst_run": bs["max_drawdown_worst_run"],
                       "turnover_per_year": s["turnover_per_year"], "cost_drag_per_year": s["cost_drag_per_year"],
                       "placebo_draws": int(len(pl)),
                       "placebo_p90_excess_over_base": float(np.quantile(pl, 0.9)) if len(pl) else None,
                       "placebo_mean_excess_over_base": float(pl.mean()) if len(pl) else None,
                       "beats_placebo_p90": bool(ex["excess_annual"] > np.quantile(pl, 0.9)) if len(pl) else None,
                       "seconds": round(time.time() - tt, 1)}
                rows.append(row)
                d = os.path.join(OUT, cid)
                os.makedirs(d, exist_ok=True)
                x7.to_parquet(os.path.join(d, "daily_returns.parquet"), index=False)
                sp = os.path.join(OUT, "summary_x7.csv")
                prev = pd.read_csv(sp) if os.path.exists(sp) else pd.DataFrame(columns=["id"])
                done = pd.DataFrame(rows)
                pd.concat([prev[~prev["id"].isin(done["id"])], done], ignore_index=True).to_csv(sp, index=False)
                U.log(f"{cid}: excess vs stock {s['excess_annual']:.4f} (t {s['excess_t']:.2f}); X7-base {ex['excess_annual']:.4f} "
                      f"placebo p90 {row['placebo_p90_excess_over_base']} out {row['share_sessions_out']:.3f}")
    U.log(f"X7 done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv)
