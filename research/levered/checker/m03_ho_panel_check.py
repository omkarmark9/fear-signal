"""Independent checker (2026-12-16), part 2: the checks that need prices.

Window DEV   (validation of this file's code, no HOLDOUT access): the panel through 2025-06-30, compared with the DEV
             rehearsal of the runner (results/rehearsal_m03_r1: 20-tree forests, same code path as the HOLDOUT read).
Window HOLDOUT (the one verification read): engine.load_panel(end=2026-11-27) with docs/FINALISTS.json and
             results/holdout/holdout_reads.log (logged, purpose "checker spot re-fit, verification only ..."),
             compared with the HOLDOUT outputs in results/holdout. Nothing is selected or tuned.

engine.py is imported ONLY for load_panel (the guarded, logged read the task prescribes); the loader's adjusted bars
are re-derived here from the raw files and compared. Everything else is this file's own code:
  A. calendar, blocks, point-in-time membership, runs, primary funds (vs calendar.json of the reference run)
  B. adjusted bars re-derived from the raw parquet files (vs the panel)
  C. pooled OOS R^2 of the 21-session return forecast vs zero (forecasts file + realized 21-session log returns),
     with the circular 21-session block bootstrap (1000 draws, seed 20261215)
  D. actual-fund flags per (full block, run name) (vs cells.parquet)
  E. path re-simulation from targets.parquet and prices with this file's own simulator: hold stock, hold fund, cash,
     base M03, finalist X7dd25-K1, K2, K3, next close (both), synthetic cost (both) (vs the saved daily files)
  F. forest spot re-fit: the walk-forward refits given by --refits (positions; 0 = the first refit) of BOTH forests
     with the frozen settings (500 trees, max_features 1/3, min_samples_leaf in {50, 200, 1000} on the last 126
     sessions, random_state 20261215; n_jobs as given), compared with M03_forest_checkpoint (input sha256,
     chosen leaf, validation MSE, predictions)

Usage (from W):
  OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B checker/m03_ho_panel_check.py \
      --window DEV|HOLDOUT [--trees N] [--refits 0,1] [--n-jobs 2] [--skip-forests] [--skip-paths]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANT = os.path.join(os.path.dirname(W), "ant")
DATA = os.path.join(ANT, "data")
PAIRS = os.path.join(ANT, "panel", "letf_pairs.csv")
FEAR = "/home/user/fear-signal"
FINALISTS = os.path.join(W, "docs", "FINALISTS.json")
READ_LOG = os.path.join(W, "results", "holdout", "holdout_reads.log")
PURPOSE = ("checker spot re-fit, verification only (same read also supplies the checker's R^2 labels, calendar and "
           "universe, fund-cell flags and path re-simulation checks; nothing selected or tuned)")
sys.path.insert(0, os.path.join(W, "code"))
import engine as E  # noqa: E402  (load_panel only)

PRICE_FILES = ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")
DATA_START = pd.Timestamp("2022-01-03")
WIN = {"DEV": (pd.Timestamp("2022-01-03"), pd.Timestamp("2025-06-30")),
       "HOLDOUT": (pd.Timestamp("2025-07-01"), pd.Timestamp("2026-11-27"))}
NAMED = {"MU": "MUU", "NVDA": "NVDL", "TSM": "TSMX", "ALAB": "LABX", "CRDO": "CRDU", "CBRS": "CBRX", "ANT": "ANUU"}
SEED = 20261215
BLK, H21, EMB = 21, 21, 5
COST_S, COST_F = 0.0005, 0.0010
SYN, SYN_SENS = 0.118, 0.122
PHI, K2 = 0.5, 0.118
BAND, DD = 0.10, 0.25
TOUCH = 1e-9
FCOLS = ["ret5", "ret21", "ret63", "ret126", "ret252", "pvol5", "pvol21", "pvol63", "dist_sma200", "dd252",
         "QQQ_ret21", "QQQ_ret63", "SMH_ret21", "SMH_ret63", "vix_lag", "vix_ch21"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def jdump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def maxabs(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    nanmis = int((np.isfinite(a) != np.isfinite(b)).sum())
    return {"max_abs": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None, "nan_mismatch": nanmis,
            "n": int(len(a))}


# =====================================================================================================
# own pieces
# =====================================================================================================

def read_pairs(path):
    p = pd.read_csv(path)
    p["underlying"] = p["underlying"].astype(str).str.replace(".", "-", regex=False)
    p["ticker"] = p["ticker"].astype(str)
    ftd = pd.to_datetime(p["first_trade_date"], errors="coerce")
    lcd = pd.to_datetime(p["leverage_change_date"].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0], errors="coerce")
    chg = p["prior_leverage"].notna() & lcd.notna()
    eff = ftd.copy()
    eff[chg & ftd.notna()] = np.maximum(ftd[chg & ftd.notna()], lcd[chg & ftd.notna()])
    eff[chg & ftd.isna()] = lcd[chg & ftd.isna()]
    p["eff"] = eff
    p["last"] = pd.to_datetime(p["closure_last_trade_date"], errors="coerce")
    p["aum"] = pd.to_numeric(p["aum_usd"], errors="coerce")
    return p


def own_bars(cal, tickers, end):
    """Adjusted O/H/L/C re-derived from the raw files (priority by file order on duplicates, session dates only,
    factor adj_close/close, invalid O/H/L -> close, H/L widened to cover O and C)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close"]
    fr = []
    for k, f in enumerate(PRICE_FILES):
        x = pd.read_parquet(os.path.join(DATA, f))
        x = x[x["ticker"].isin(tickers)][[c for c in cols if c in x.columns]].copy()
        x["_p"] = k
        fr.append(x)
    x = pd.concat(fr, ignore_index=True)
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    x = x[(x["date"] >= DATA_START) & (x["date"] <= end)]
    x["close"] = pd.to_numeric(x["close"], errors="coerce")
    x = x[np.isfinite(x["close"]) & (x["close"] > 0)]
    x = x.sort_values(["ticker", "date", "_p"]).drop_duplicates(["ticker", "date"], keep="first")
    x = x[x["date"].isin(cal)]
    f = pd.to_numeric(x["adj_close"], errors="coerce") / x["close"]
    f = f.where(np.isfinite(f) & (f > 0), 1.0)
    out = {}
    for k in ("open", "high", "low"):
        v = pd.to_numeric(x[k], errors="coerce")
        x[k] = v.where(np.isfinite(v) & (v > 0), x["close"])
    for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
        out[k] = (x[c] * f).groupby([x["date"], x["ticker"]]).first().unstack().reindex(index=cal, columns=tickers)
    out["H"] = np.fmax(np.fmax(out["H"], out["O"]), out["C"])
    out["L"] = np.fmin(np.fmin(out["L"], out["O"]), out["C"])
    return out


def own_calendar_and_tickers(end):
    """Sessions = dates of SPY's valid bars (close > 0) in any panel file from 2022-01-03 through `end`; tickers =
    those with at least one valid bar on a session date in that range."""
    fr = []
    for f in PRICE_FILES:
        x = pd.read_parquet(os.path.join(DATA, f), columns=["date", "ticker", "close"])
        x["date"] = pd.to_datetime(x["date"]).dt.normalize()
        x["close"] = pd.to_numeric(x["close"], errors="coerce")
        fr.append(x[np.isfinite(x["close"]) & (x["close"] > 0) & (x["date"] >= DATA_START) & (x["date"] <= end)])
    x = pd.concat(fr, ignore_index=True)
    cal = pd.DatetimeIndex(sorted(x.loc[x["ticker"] == "SPY", "date"].unique()))
    tick = set(x.loc[x["date"].isin(cal), "ticker"].unique())
    return cal, tick


def own_blocks(cal, window):
    s0, e0 = WIN[window]
    idx = np.flatnonzero((cal >= s0) & (cal <= e0))
    a, b = int(idx[0]), int(idx[-1])
    rows = []
    for k, s in enumerate(range(a, b + 1, BLK)):
        e = min(s + BLK - 1, b)
        rows.append({"block": k, "s": s, "e": e, "full": (e - s + 1) == BLK})
    return pd.DataFrame(rows)


def own_members(C, CR, V, bl, names):
    """member(b, t): >= 252 valid closes from 2022-01-03 through the session before the block and median raw dollar
    volume over the 20 sessions before the block >= $50M."""
    cnt = np.cumsum(np.isfinite(C), axis=0)
    dv = CR * V
    mem = {}
    for _, r in bl.iterrows():
        s = int(r["s"])
        if s < 1:
            continue
        hist = cnt[s - 1]
        win = dv[max(0, s - 20):s]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(np.isfinite(win), win, np.nan), axis=0)
        for j, t in enumerate(names):
            mem[(int(r["block"]), t)] = bool(hist[j] >= 252 and np.isfinite(med[j]) and med[j] >= 5e7)
    return mem


def own_runs(mem, bl, first_block, names):
    bs_of = bl.set_index("block")
    runs = {}
    for t in names:
        bs = sorted(b for b in bl["block"] if b >= first_block and mem.get((int(b), t), False))
        if not bs:
            continue
        cur = [bs[0]]
        for b in bs[1:] + [None]:
            if b is not None and b == cur[-1] + 1:
                cur.append(b)
                continue
            runs.setdefault(t, []).append((int(bs_of.loc[cur[0], "s"]) - 1, int(bs_of.loc[cur[-1], "e"])))
            if b is not None:
                cur = [b]
    return runs


def own_primary(pairs, has, firstpx):
    f2 = pairs[(pairs["leverage"] == 2.0) & (pairs["direction"] == "long")]
    out = {}
    for u, g in f2.groupby("underlying"):
        cands = g[g["ticker"].map(has)].copy()
        if NAMED.get(u) in set(cands["ticker"]):
            out[u] = NAMED[u]
            continue
        if cands.empty:
            out[u] = None
            continue
        cands["_s"] = cands["eff"].fillna(cands["ticker"].map(firstpx))
        cands = cands.sort_values(["_s", "aum"], ascending=[True, False], na_position="last")
        out[u] = cands["ticker"].iloc[0]
    return out


def own_fund(cal, Cs, Cf, prow, cost):
    """(daily fund return, actual-used mask): actual where both closes exist, close t-1 on/after the stated leverage
    start, t on/before a closed fund's last date and |R_f - 2 r| <= 0.25; synthetic 2 r - cost/252 (floor -100%)."""
    n = len(Cs)
    rs = np.full(n, np.nan)
    rs[1:] = Cs[1:] / Cs[:-1] - 1.0
    syn = np.maximum(2.0 * np.nan_to_num(rs) - cost / 252.0, -1.0)
    if Cf is None:
        return syn, np.zeros(n, bool)
    rf = np.full(n, np.nan)
    rf[1:] = Cf[1:] / Cf[:-1] - 1.0
    ok = np.zeros(n, bool)
    ok[1:] = np.isfinite(Cf[1:]) & np.isfinite(Cf[:-1])
    if prow is not None:
        if pd.notna(prow["eff"]):
            prev = np.r_[np.datetime64("NaT", "ns"), cal[:-1].to_numpy().astype("datetime64[ns]")]
            ok &= ~np.isnat(prev) & (prev >= np.datetime64(pd.Timestamp(prow["eff"])))
        if pd.notna(prow["last"]):
            ok &= np.asarray(cal <= pd.Timestamp(prow["last"]), bool)
    ok &= np.isfinite(rf)
    bad = ok & np.isfinite(rs) & (np.abs(rf - 2.0 * np.nan_to_num(rs)) > 0.25)
    use = ok & ~bad
    return np.where(use, rf, syn), use


def hold_w(e):
    if not np.isfinite(e) or e < 0:
        raise ValueError(f"exposure {e}")
    if e <= 1.0:
        return np.array([e, 0.0, 1.0 - e])
    e = min(e, 2.0)
    return np.array([2.0 - e, e - 1.0, 0.0])


def own_sim(rs, rf, fact, T, D, i0, i1, band, O=None, Hh=None, L=None, C=None, dd=None, cad=None, reentry=None):
    """One sleeve, opening decision at close i0, sold at close i1. Weights [stock, +2x fund, cash]; frontier holdings;
    costs |dw| x (5 bp stock, 10 bp fund); decisions trade when |target - exposure| > band; X7: stop at (1 - dd) x
    running peak (K1: open gap fills at the open value, else an intraday low through the level fills at the level;
    K2: close; K3: open gap or close), cost from the pre-session weights, re-entry at the next reentry session at the
    target, peak restarts at re-entry."""
    n = i1 - i0 + 1
    lr = np.zeros(n); eh = np.zeros(n); cst = np.zeros(n); tov = np.zeros(n)
    fs = np.zeros(n, bool); st = np.array(["in"] * n, dtype=object)
    w = np.array([0.0, 0.0, 1.0])

    def trade(e_new, value, wcur):
        wt = hold_w(float(e_new))
        dw = np.abs(wt - wcur)
        c = dw[0] * COST_S + dw[1] * COST_F
        return value * (1.0 - c), wt, c, dw[0] + dw[1]

    val = 1.0
    if np.isfinite(T[i0]):
        val, w, cst[0], tov[0] = trade(T[i0], val, w)
    lr[0], eh[0] = math.log(val), w[0] + 2 * w[1]
    peak, out = val, False
    for j in range(1, n):
        t = i0 + j
        prev, ep = val, w[0] + 2 * w[1]
        g = np.array([1.0 + (rs[t] if np.isfinite(rs[t]) else 0.0), 1.0 + (rf[t] if np.isfinite(rf[t]) else 0.0), 1.0])
        parts = w * prev * g
        vclose = float(parts.sum())
        if w[1] > 0 and not fact[t]:
            fs[j] = True
        exited = False
        if dd is not None and not out and ep != 0:
            level = (1.0 - dd) * peak
            fill = None
            if cad in ("K1", "K3") and np.isfinite(C[t - 1]):
                pc = C[t - 1]
                vo = prev * (1.0 + ep * (O[t] / pc - 1.0)) if np.isfinite(O[t]) else np.inf
                if vo <= level * (1 + TOUCH):
                    fill = vo
                elif cad == "K1":
                    ext = L[t] if ep > 0 else Hh[t]
                    vx = prev * (1.0 + ep * (ext / pc - 1.0)) if np.isfinite(ext) else np.inf
                    if vx <= level * (1 + TOUCH):
                        fill = level
            if fill is None and cad in ("K2", "K3") and vclose <= level * (1 + TOUCH):
                fill = vclose
            if fill is not None:
                c = w[0] * COST_S + w[1] * COST_F
                val = max(fill, 0.0) * (1.0 - c)
                cst[j] += c
                tov[j] += w[0] + w[1]
                w = np.array([0.0, 0.0, 1.0])
                out = exited = True
        if not exited:
            val = vclose
            w = parts / val if val > 0 else np.array([0.0, 0.0, 1.0])
            if j == n - 1:
                val, w, c, to = trade(0.0, val, w)
                cst[j] += c; tov[j] += to
            elif out:
                if reentry is not None and reentry[t] and np.isfinite(T[t]):
                    val, w, c, to = trade(T[t], val, w)
                    cst[j] += c; tov[j] += to
                    out = False
                    peak = val
            elif D[t] and np.isfinite(T[t]) and abs(T[t] - (w[0] + 2 * w[1])) > band + 1e-12:
                val, w, c, to = trade(T[t], val, w)
                cst[j] += c; tov[j] += to
        lr[j] = math.log(max(val, 1e-12) / max(prev, 1e-12))
        eh[j] = w[0] + 2 * w[1]
        st[j] = "out" if out else "in"
        if not out:
            peak = max(peak, val)
    # fold the opening trade into the first session of the run (rows i0+1..i1)
    lr[1] += lr[0]; cst[1] += cst[0]; tov[1] += tov[0]
    return pd.DataFrame({"i": np.arange(i0 + 1, i1 + 1), "lr": lr[1:], "cost": cst[1:], "turnover": tov[1:],
                         "e_held": eh[1:], "fund_synth": fs[1:], "state": st[1:]})


def own_paths(runs, data, T, D, band, dd=None, cad=None, reentry=None, fund_key="rf", shift=False):
    out = []
    for t in sorted(runs):
        d = data[t]
        Tt = T[t]
        Dt = D
        Rt = reentry
        if shift:
            Tt = np.r_[np.nan, Tt[:-1]]
            Dt = np.r_[False, D[:-1]]
            Rt = None if reentry is None else np.r_[False, reentry[:-1]]
        for k, (i0, i1) in enumerate(runs[t]):
            a = i0 + 1 if shift else i0
            x = own_sim(d["rs"], d[fund_key], d["fact"], Tt, Dt, a, i1, band, d["O"], d["H"], d["L"], d["C"], dd, cad, Rt)
            if shift:   # session i0+1: still in cash, e_held = the opening target's exposure
                w0 = hold_w(float(T[t][i0])) if np.isfinite(T[t][i0]) else np.array([0, 0, 1.0])
                x = pd.concat([pd.DataFrame({"i": [i0 + 1], "lr": [0.0], "cost": [0.0], "turnover": [0.0],
                                             "e_held": [w0[0] + 2 * w0[1]], "fund_synth": [False], "state": ["in"]}), x],
                              ignore_index=True)
            x["ticker"] = t
            x["run"] = k
            out.append(x)
    return pd.concat(out, ignore_index=True)


def compare_paths(mine, ref):
    m = mine.merge(ref, on=["ticker", "run", "i"], how="outer", suffixes=("", "_r"), indicator=True)
    both = m["_merge"] == "both"
    mm = m[both]
    return {"rows_mine": int(len(mine)), "rows_ref": int(len(ref)), "rows_only_one_side": int((~both).sum()),
            "lr": maxabs(mm["lr"], mm["lr_r"])["max_abs"], "cost": maxabs(mm["cost"], mm["cost_r"])["max_abs"],
            "turnover": maxabs(mm["turnover"], mm["turnover_r"])["max_abs"],
            "e_held": maxabs(mm["e_held"], mm["e_held_r"])["max_abs"],
            "fund_synth_mismatch": int((mm["fund_synth"].astype(bool) != mm["fund_synth_r"].astype(bool)).sum()),
            "state_mismatch": int((mm["state"].astype(str) != mm["state_r"].astype(str)).sum())}


def excess_stats(a, b, bl, regime):
    full = bl[bl["full"]]
    bo = np.full(int(bl["e"].max()) + 1, -1)
    for _, r in full.iterrows():
        bo[int(r["s"]):int(r["e"]) + 1] = int(r["block"])

    def bs(d):
        x = d[["i", "ticker", "lr"]].copy()
        x["block"] = bo[x["i"].to_numpy()]
        return x[x["block"] >= 0].groupby(["block", "ticker"])["lr"].sum()

    m = pd.concat([bs(a).rename("S"), bs(b).rename("B")], axis=1, join="inner").reset_index()
    m["D"] = m["S"] - m["B"]
    g = m.groupby("block")[["D", "S", "B"]].mean()
    D = g["D"].to_numpy()
    t = float(D.mean() / (D.std(ddof=1) / math.sqrt(len(D))))
    reg = np.array([regime.get(int(k)) for k in g.index])
    return {"blocks": int(len(D)), "annual": float(D.mean() * 12), "t": t, "S_annual": float(g["S"].mean() * 12),
            "calm": float(D[reg == "calm"].mean() * 12) if (reg == "calm").any() else None,
            "volatile": float(D[reg == "volatile"].mean() * 12) if (reg == "volatile").any() else None}


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


# =====================================================================================================
# main
# =====================================================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True, choices=["DEV", "HOLDOUT"])
    ap.add_argument("--trees", type=int, default=None)
    ap.add_argument("--refits", default="0,1")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--skip-forests", action="store_true")
    ap.add_argument("--skip-paths", action="store_true")
    a = ap.parse_args()
    win = a.window
    ref = os.path.join(W, "results", "holdout" if win == "HOLDOUT" else "rehearsal_m03_r1")
    trees = a.trees or (500 if win == "HOLDOUT" else 20)
    out_json = os.path.join(W, "checker", f"m03_ho_panel_check_{win}.json")
    pred_dir = os.path.join(W, "checker", f"m03_ho_refit_preds_{win}")
    os.makedirs(pred_dir, exist_ok=True)
    R = {"window": win, "reference_dir": os.path.relpath(ref, W), "trees": trees, "n_jobs": a.n_jobs,
         "refits_checked": a.refits, "started_utc": pd.Timestamp.now(tz="UTC").isoformat(), "errors": []}
    t_all = time.time()

    # ------------------------------------------------------------------ the read
    end = WIN[win][1]
    if win == "HOLDOUT":
        panel = E.load_panel(DATA, end=end, finalists_path=FINALISTS, log_path=READ_LOG, purpose=PURPOSE)
    else:
        panel = E.load_panel(DATA, end=end, purpose="checker DEV validation (no HOLDOUT)")
    R["read"] = panel.info.get("guard")
    R["panel_info"] = {k: v for k, v in panel.info.items() if k != "guard"}
    cal = panel.cal
    n = len(cal)
    log(f"panel {win}: {n} sessions {cal[0].date()}..{cal[-1].date()}, {panel.C.shape[1]} tickers; read {R['read']}")
    jdump(out_json, R)

    with open(os.path.join(ref, "M03-X7dd25-K1", "calendar.json")) as fh:
        rcal = json.load(fh)

    # ------------------------------------------------------------------ A. calendar / universe / runs / funds
    pairs = read_pairs(PAIRS)
    f2 = pairs[(pairs["leverage"] == 2.0) & (pairs["direction"] == "long")]
    has = lambda t: t is not None and t in panel.C.columns  # noqa: E731
    names = [t for t in sorted(set(f2["underlying"])) if has(t)]
    bl = own_blocks(cal, win)
    first_block = 26 if win == "DEV" else 0
    C = panel.C[names].to_numpy(float)
    CR = panel.CR[names].to_numpy(float)
    V = panel.V[names].to_numpy(float)
    mem = own_members(C, CR, V, bl, names)
    runs = own_runs(mem, bl, first_block, names)
    blp = bl[bl["block"] >= first_block].reset_index(drop=True)
    refits = [int(s) - 1 for s in blp["s"]]
    firstpx = {t: panel.C[t].first_valid_index() for t in f2["ticker"] if has(t)}
    fmap = own_primary(pairs, has, firstpx)
    ref_runs = {t: [tuple(x) for x in v] for t, v in rcal["runs"].items()}
    A = {"sessions": n, "names_with_price": len(names), "ref_names_with_price": rcal["universe_names_with_price"],
         "names_with_runs": len(runs), "ref_names_with_runs": len(ref_runs),
         "runs_equal": {t: v for t, v in runs.items()} == ref_runs,
         "runs_only_mine": sorted(set(runs) - set(ref_runs)), "runs_only_ref": sorted(set(ref_runs) - set(runs)),
         "runs_differ": sorted(t for t in set(runs) & set(ref_runs) if runs[t] != ref_runs[t]),
         "refits": refits, "ref_refits": rcal["refits"], "refits_equal": refits == rcal["refits"],
         "blocks_equal": [{"block": int(r["block"]) - (first_block if win == "DEV" else 0), "s": int(r["s"]),
                           "e": int(r["e"]), "full": bool(r["full"])} for _, r in blp.iterrows()] ==
                         [{"block": b["block"] - (first_block if win == "DEV" else 0), "s": b["s"], "e": b["e"],
                           "full": b["full"]} for b in rcal["blp"]],
         "fmap_equal_on_run_names": {t: fmap.get(t) for t in sorted(ref_runs)} == rcal["fmap_used"],
         "fmap_differ": {t: [fmap.get(t), rcal["fmap_used"].get(t)] for t in sorted(ref_runs)
                         if fmap.get(t) != rcal["fmap_used"].get(t)},
         "open_close": str(cal[refits[0]].date()), "full_blocks": int(blp["full"].sum()),
         "partial_sessions": int((blp["e"] - blp["s"] + 1)[~blp["full"]].sum()),
         "names_per_full_block": [int(sum(mem.get((int(b), t), False) for t in names)) for b in blp.loc[blp["full"], "block"]]}
    R["A_calendar_universe"] = A
    log(f"A: runs equal {A['runs_equal']}, refits equal {A['refits_equal']}, blocks equal {A['blocks_equal']}, "
        f"fmap equal {A['fmap_equal_on_run_names']}, names {A['names_with_price']}/{A['ref_names_with_price']}")
    jdump(out_json, R)

    # ------------------------------------------------------------------ B. adjusted bars from the raw files
    try:
        ocal, otick = own_calendar_and_tickers(end)
        B = {"calendar_equal": bool(len(ocal) == len(cal) and (ocal == cal).all()), "calendar_sessions_mine": len(ocal),
             "tickers_equal": otick == set(panel.C.columns), "tickers_mine": len(otick), "tickers_panel": int(panel.C.shape[1])}
        tick = sorted(set(names) | {fmap[t] for t in runs if fmap.get(t)} | {"QQQ", "SMH", "SPY"})
        ob = own_bars(cal, tick, end)
        for k in ("O", "H", "L", "C"):
            pv = getattr(panel, k)[tick]
            B[k] = maxabs(ob[k].to_numpy(float).ravel(), pv.to_numpy(float).ravel())
        B["tickers"] = len(tick)
        R["B_adjusted_bars"] = B
        log(f"B: adjusted bars vs panel {B}")
    except Exception as ex:
        R["errors"].append({"stage": "B", "error": f"{type(ex).__name__}: {ex}"})
        log(f"ERROR B {ex}")
    jdump(out_json, R)

    # ------------------------------------------------------------------ C. R^2 of the return forecast
    try:
        fc = pd.read_parquet(os.path.join(ref, "M03", "forecasts.parquet"))
        jm = {t: j for j, t in enumerate(names)}
        mu = np.full(C.shape, np.nan)
        mu[cal.get_indexer(fc["date"]), fc["ticker"].map(jm).to_numpy()] = fc["mu_hat"].to_numpy(float)
        y = np.full(C.shape, np.nan)
        with np.errstate(all="ignore"):
            y[:-H21] = np.log(C[H21:] / C[:-H21])
        ok = np.isfinite(mu) & np.isfinite(y)
        ok[:refits[0]] = False
        ii, jj = np.nonzero(ok)
        e2 = (y[ii, jj] - mu[ii, jj]) ** 2
        y2 = y[ii, jj] ** 2
        r2 = float(1.0 - e2.sum() / y2.sum())
        sse = pd.Series(e2).groupby(ii).sum()
        sst = pd.Series(y2).groupby(ii).sum()
        sess = np.array(sorted(set(sse.index) & set(sst.index)))
        aa, bb = sse.reindex(sess).to_numpy(), sst.reindex(sess).to_numpy()
        nb = int(math.ceil(len(sess) / 21))
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(1000):
            st0 = rng.integers(0, len(sess), nb)
            ix = (st0[:, None] + np.arange(21)[None, :]).ravel() % len(sess)
            boot.append(1.0 - aa[ix].sum() / bb[ix].sum())
        ci = [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))]
        corr = float(np.corrcoef(mu[ii, jj], y[ii, jj])[0, 1])
        if win == "HOLDOUT":
            with open(os.path.join(ref, "m03_holdout.json")) as fh:
                rr = json.load(fh)["forests"]["oos_r2_return_forecast"]
        else:
            with open(os.path.join(ref, "M03", "meta.json")) as fh:
                mm = json.load(fh)
            rr = mm.get("kill_recomputed_here") or mm.get("kill")
        # extra (own reading, report only): sessions, last session used, member-run cells only
        memcell = np.zeros(C.shape, bool)
        for t, rl in runs.items():
            for (i0, i1) in rl:
                memcell[i0:i1 + 1, jm[t]] = True
        okm = ok & memcell
        e2m = (y[okm] - mu[okm]) ** 2
        r2_mem = float(1.0 - e2m.sum() / (y[okm] ** 2).sum())
        R["C_r2"] = {"oos_r2_vs_zero": r2, "boot90": ci, "n": int(len(ii)), "corr": corr,
                     "sessions": int(len(sess)), "first_session": str(cal[int(sess[0])].date()),
                     "last_session": str(cal[int(sess[-1])].date()), "names": int(len(set(jj))),
                     "reported": {k: rr.get(k) for k in ("oos_r2_vs_zero", "boot90", "n", "corr_forecast_label")},
                     "diff_r2": r2 - float(rr["oos_r2_vs_zero"]),
                     "diff_ci": [ci[0] - rr["boot90"][0], ci[1] - rr["boot90"][1]],
                     "info_member_run_cells_only": {"r2": r2_mem, "n": int(okm.sum())},
                     "info_mse_forecast": float(e2.mean()), "info_mse_zero": float(y2.mean())}
        log(f"C: R^2 {r2:.6f} CI {ci} n {len(ii)} corr {corr:.4f} | reported {R['C_r2']['reported']}")
    except Exception as ex:
        R["errors"].append({"stage": "C", "error": f"{type(ex).__name__}: {ex}"})
        log(f"ERROR C {ex}")
    jdump(out_json, R)

    # ------------------------------------------------------------------ D. fund data, actual-fund flags
    data = {}
    for t in sorted(runs):
        f = fmap.get(t)
        prow = pairs[pairs["ticker"] == f].iloc[0] if f is not None and (pairs["ticker"] == f).any() else None
        Cs = panel.C[t].to_numpy(float)
        Cf = panel.C[f].to_numpy(float) if has(f) else None
        rf, fact = own_fund(cal, Cs, Cf, prow, SYN)
        rf2, fact2 = own_fund(cal, Cs, Cf, prow, SYN_SENS)
        rs = np.full(n, np.nan)
        rs[1:] = Cs[1:] / Cs[:-1] - 1.0
        data[t] = {"rs": rs, "rf": rf, "rf_sens": rf2, "fact": fact, "O": panel.O[t].to_numpy(float),
                   "H": panel.H[t].to_numpy(float), "L": panel.L[t].to_numpy(float), "C": Cs}
    try:
        cells = pd.read_parquet(os.path.join(ref, "M03-X7dd25-K1", "cells.parquet"))
        mine = []
        for _, r in blp[blp["full"]].iterrows():
            s, e = int(r["s"]), int(r["e"])
            for t in sorted(runs):
                na = int(data[t]["fact"][s:e + 1].sum())
                mine.append({"block": int(r["block"]) - first_block if win == "DEV" else int(r["block"]),
                             "ticker": t, "n_act": na, "act_only": na == e - s + 1, "primary": fmap.get(t)})
        mine = pd.DataFrame(mine)
        rb = cells.copy()
        if win == "DEV":   # rehearsal cells carry the engine's block numbers
            rb["block"] = rb["block"] - first_block
        m = mine.merge(rb, on=["block", "ticker"], how="outer", indicator=True)
        both = m["_merge"] == "both"
        R["D_actual_fund_flags"] = {"cells_mine": int(len(mine)), "cells_ref": int(len(cells)),
                                    "only_one_side": int((~both).sum()),
                                    "n_actual_sessions_mismatch": int((m.loc[both, "n_act"] != m.loc[both, "n_actual_sessions"]).sum()),
                                    "actual_only_mismatch": int((m.loc[both, "act_only"] != m.loc[both, "actual_only"]).sum()),
                                    "primary_mismatch": int((m.loc[both, "primary"].fillna("") != m.loc[both, "primary_fund"].fillna("")).sum()),
                                    "actual_only_true": int(mine["act_only"].sum())}
        log(f"D: {R['D_actual_fund_flags']}")
    except Exception as ex:
        R["errors"].append({"stage": "D", "error": f"{type(ex).__name__}: {ex}"})
        log(f"ERROR D {ex}")
    jdump(out_json, R)

    # ------------------------------------------------------------------ E. path re-simulation
    if not a.skip_paths:
        try:
            tg = pd.read_parquet(os.path.join(ref, "M03", "targets.parquet"))
            ti = cal.get_indexer(tg["date"])
            T = {}
            for t, g in tg.groupby("ticker"):
                arr = np.full(n, np.nan)
                arr[cal.get_indexer(g["date"])] = g["target"].to_numpy(float)
                T[t] = arr
            D = np.zeros(n, bool)
            D[np.unique(ti[tg["decision"].to_numpy(bool)])] = True
            monthly = np.zeros(n, bool)
            monthly[refits] = True
            Ecmp = {"decision_flags_equal_refit_closes": bool((D == monthly).all()),
                    "targets_names_cover_runs": sorted(set(runs) - set(T)) == []}
            # own Kelly check of the targets from m_hat, v_hat (frontier phi 0.5, K2 0.118)
            mh, vh = tg["m_hat"].to_numpy(float), tg["v_hat"].to_numpy(float)
            with np.errstate(all="ignore"):
                e1, e2_ = PHI * mh / vh, PHI * (mh - K2) / vh
            ek = np.where(e1 <= 1, e1, np.where(e2_ <= 1, 1.0, np.minimum(e2_, 2.0)))
            ek = np.where(np.isfinite(ek) & (mh > 0) & (vh > 0), ek, 0.0)
            ek = np.clip(ek, 0, 2)
            Ecmp["targets_vs_own_kelly_from_mhat_vhat_maxabs"] = float(np.nanmax(np.abs(ek - tg["target"].to_numpy(float))))
            # m_hat / v_hat vs the forecasts file (m = 12 mu21 + v/2, v = 252/21 var21)
            fc2 = pd.read_parquet(os.path.join(ref, "M03", "forecasts.parquet"))
            mg = tg.merge(fc2, on=["date", "ticker"], how="left")
            v_own = mg["var_hat"].to_numpy(float) * 252.0 / 21.0
            m_own = 12.0 * mg["mu_hat"].to_numpy(float) + v_own / 2.0
            Ecmp["v_hat_vs_forecasts_maxrel"] = float(np.nanmax(np.abs(v_own / mg["v_hat"].to_numpy(float) - 1)))
            Ecmp["m_hat_vs_forecasts_maxabs"] = float(np.nanmax(np.abs(m_own - mg["m_hat"].to_numpy(float))))
            rd = lambda rel: pd.read_parquet(os.path.join(ref, "M03-X7dd25-K1", rel))  # noqa: E731
            ones = {t: np.full(n, 1.0) for t in runs}
            twos = {t: np.full(n, 2.0) for t in runs}
            zeros = {t: np.full(n, 0.0) for t in runs}
            nod = np.zeros(n, bool)
            jobs = [
                ("hold_stock", lambda: own_paths(runs, data, ones, nod, 0.0), rd("bench/hold_stock.parquet")),
                ("hold_fund", lambda: own_paths(runs, data, twos, nod, 0.0), rd("bench/hold_fund.parquet")),
                ("cash", lambda: own_paths(runs, data, zeros, nod, 0.0), rd("bench/cash.parquet")),
                ("base_M03", lambda: own_paths(runs, data, T, D, BAND),
                 pd.read_parquet(os.path.join(ref, "M03", "daily_returns.parquet"))),
                ("finalist_X7dd25_K1", lambda: own_paths(runs, data, T, D, BAND, DD, "K1", monthly), rd("daily_returns.parquet")),
                ("X7dd25_K2", lambda: own_paths(runs, data, T, D, BAND, DD, "K2", monthly), rd("sens/X7dd25-K2.parquet")),
                ("X7dd25_K3", lambda: own_paths(runs, data, T, D, BAND, DD, "K3", monthly), rd("sens/X7dd25-K3.parquet")),
                ("nextclose_X7dd25_K1", lambda: own_paths(runs, data, T, D, BAND, DD, "K1", monthly, shift=True),
                 rd("sens/nextclose_X7dd25-K1.parquet")),
                ("nextclose_M03", lambda: own_paths(runs, data, T, D, BAND, shift=True), rd("sens/nextclose_M03.parquet")),
                ("syncost_X7dd25_K1", lambda: own_paths(runs, data, T, D, BAND, DD, "K1", monthly, fund_key="rf_sens"),
                 rd("sens/syncost_X7dd25-K1.parquet")),
                ("syncost_M03", lambda: own_paths(runs, data, T, D, BAND, fund_key="rf_sens"), rd("sens/syncost_M03.parquet")),
            ]
            # regime for the stats of the re-simulated paths
            regime = {}
            if win == "HOLDOUT":
                regime = {int(k): v for k, v in rcal["regime"].items()}
            else:
                regime = {int(k) - first_block: v for k, v in rcal["regime"].items()}
            blq = blp.copy()
            blq["block"] = blq["block"] - (first_block if win == "DEV" else 0)
            sims = {}
            for nm, fn, refdf in jobs:
                t0 = time.time()
                try:
                    mine = fn()
                    sims[nm] = mine
                    Ecmp[nm] = compare_paths(mine, refdf)
                    Ecmp[nm]["secs"] = round(time.time() - t0, 1)
                    log(f"E: {nm}: {Ecmp[nm]}")
                except Exception as ex:
                    R["errors"].append({"stage": f"E.{nm}", "error": f"{type(ex).__name__}: {ex}"})
                    log(f"ERROR E.{nm} {ex}")
                R["E_paths"] = Ecmp
                jdump(out_json, R)
            if "hold_stock" in sims:
                st_ = sims["hold_stock"]
                stats_ = {}
                for nm in ("base_M03", "finalist_X7dd25_K1", "X7dd25_K2", "X7dd25_K3", "nextclose_X7dd25_K1",
                           "syncost_X7dd25_K1", "hold_fund"):
                    if nm in sims:
                        stats_[nm] = excess_stats(sims[nm], st_, blq, regime)
                if "finalist_X7dd25_K1" in sims and "base_M03" in sims:
                    stats_["exit_X7_minus_base"] = excess_stats(sims["finalist_X7dd25_K1"], sims["base_M03"], blq, regime)
                Ecmp["stats_from_resimulated_paths"] = stats_
                log(f"E: stats from re-simulated paths {json.dumps(stats_)}")
            R["E_paths"] = Ecmp
        except Exception as ex:
            R["errors"].append({"stage": "E", "error": f"{type(ex).__name__}: {ex}"})
            log(f"ERROR E {ex}")
        jdump(out_json, R)

    # ------------------------------------------------------------------ F. forests
    if not a.skip_forests:
        from sklearn.ensemble import RandomForestRegressor
        import sklearn
        Fres = {"sklearn": sklearn.__version__, "trees": trees, "n_jobs": a.n_jobs}
        try:
            Hh = panel.H[names].to_numpy(float)
            L = panel.L[names].to_numpy(float)
            O = panel.O[names].to_numpy(float)
            with np.errstate(all="ignore"):
                pk = np.log(Hh / L) ** 2 / (4 * math.log(2))
            feats = {}
            for d in (5, 21, 63, 126, 252):
                x = np.full_like(C, np.nan)
                with np.errstate(all="ignore"):
                    x[d:] = np.log(C[d:] / C[:-d])
                feats[f"ret{d}"] = x
            for d in (5, 21, 63):
                feats[f"pvol{d}"] = np.sqrt(pd.DataFrame(pk).rolling(d, min_periods=d).mean().to_numpy(float))
            sma200 = pd.DataFrame(C).rolling(200, min_periods=200).mean().to_numpy(float)
            hi252 = pd.DataFrame(C).rolling(252, min_periods=252).max().to_numpy(float)
            with np.errstate(all="ignore"):
                feats["dist_sma200"] = np.log(C / sma200)
                feats["dd252"] = C / hi252 - 1.0
            for tk in ("QQQ", "SMH"):
                cc = panel.C[tk].to_numpy(float)
                for d in (21, 63):
                    x = np.full(n, np.nan)
                    with np.errstate(all="ignore"):
                        x[d:] = np.log(cc[d:] / cc[:-d])
                    feats[f"{tk}_ret{d}"] = x
            # VIX: same source as the runner (scoreedge, cached files, cutoff = window end), carried forward
            if FEAR not in sys.path:
                sys.path.insert(0, FEAR)
            from research.edge import scoreedge
            vser, vrec = scoreedge.vix_closes(cutoff=end, refresh=False)
            vser = vser[vser.index <= end].sort_index()
            vix = vser.reindex(cal, method="ffill").to_numpy(float)
            vl = np.full(n, np.nan); vl[1:] = vix[:-1]
            vch = np.full(n, np.nan); vch[22:] = vix[21:-1] - vix[:-22]
            feats["vix_lag"], feats["vix_ch21"] = vl, vch
            assert list(feats) == FCOLS
            # labels
            y_ret = np.full_like(C, np.nan)
            with np.errstate(all="ignore"):
                y_ret[:-H21] = np.log(C[H21:] / C[:-H21])
                pkr = np.log(Hh / L) ** 2 / (4.0 * math.log(2.0))
                gap = np.full_like(C, np.nan)
                gap[1:] = np.log(O[1:] / C[:-1]) ** 2
            rv = pkr + gap
            rv = np.where(np.isfinite(rv), np.maximum(rv, 1e-8), np.nan)
            s_ = pd.DataFrame(rv)
            y_vol = np.sqrt(s_[::-1].rolling(H21, min_periods=H21).mean()[::-1].shift(-1).to_numpy(float))
            nn, kk = C.shape
            I_all = np.repeat(np.arange(nn), kk)
            J_all = np.tile(np.arange(kk), nn)
            X_all = np.column_stack([(feats[c] if feats[c].ndim == 2 else np.repeat(feats[c][:, None], kk, axis=1)).ravel().astype(np.float32)
                                     for c in FCOLS])
            okf = np.isfinite(X_all).all(1)
            X_all, I_all, J_all = X_all[okf], I_all[okf], J_all[okf]
            Fres["long_frame_rows"] = int(okf.sum())
            for tgt, ylab in (("ret", y_ret), ("vol", y_vol)):
                yv_ = ylab.ravel()[okf]
                h_ = hashlib.sha256()
                h_.update(f"rows {int(okf.sum())};".encode())
                for col, arr in [("i", I_all), ("j", J_all)] + [(cn, X_all[:, q]) for q, cn in enumerate(FCOLS)] + [("y", yv_)]:
                    a_ = np.ascontiguousarray(arr)
                    h_.update(f"{col}:{a_.dtype.str};".encode())
                    h_.update(a_.tobytes())
                with open(os.path.join(ref, "M03_forest_checkpoint", f"M03-{tgt}", "walk_forward.json")) as fh:
                    spec_sha = json.load(fh)["spec"]["input_sha256"]
                Fres[f"frame_sha256_{tgt}"] = {"mine": h_.hexdigest(), "checkpoint_spec": spec_sha,
                                               "equal": h_.hexdigest() == spec_sha,
                                               "label_finite_rows": int(np.isfinite(yv_).sum())}
                log(f"F: whole long frame {tgt}: equal {h_.hexdigest() == spec_sha}")
            jdump(out_json, dict(R, F_forests=Fres))
            ref_wf = {}
            for tgt in ("ret", "vol"):
                with open(os.path.join(ref, "M03_forest_checkpoint", f"M03-{tgt}", "walk_forward.json")) as fh:
                    ref_wf[tgt] = json.load(fh)
            Fres["refits_equal_checkpoint_spec"] = refits == ref_wf["ret"]["spec"]["refits"]
            Fres["fcols_equal"] = FCOLS == ref_wf["ret"]["spec"]["fcols"]
            last = n - 1
            ks = [int(x) for x in a.refits.split(",") if x != ""]
            Fres["refits"] = {}
            for k in ks:
                r = refits[k]
                nxt = refits[k + 1] if k + 1 < len(refits) else last + 1
                for tgt, ylab in (("ret", y_ret), ("vol", y_vol)):
                    key = f"M03-{tgt} refit_{k:02d}"
                    t0 = time.time()
                    try:
                        yv_all = ylab.ravel()[okf]
                        has_y = np.isfinite(yv_all)
                        tr = (I_all + H21 <= r - EMB) & has_y
                        span = int(I_all[tr].max() - I_all[tr].min() + 1)
                        sess = np.unique(I_all[tr])
                        v0 = sess[-126]
                        val = tr & (I_all >= v0)
                        fit = tr & (I_all + H21 <= v0 - EMB)
                        prm = (I_all >= r) & (I_all < nxt)
                        Xf, yf = X_all[fit], yv_all[fit].astype(float)
                        Xv, yv = X_all[val], yv_all[val].astype(float)
                        Xp = X_all[prm]
                        dig = digest(Xf, yf, Xv, yv, Xp)
                        with open(os.path.join(ref, "M03_forest_checkpoint", f"M03-{tgt}", f"refit_{k:02d}.json")) as fh:
                            rj = json.load(fh)
                        rinfo = ref_wf[tgt]["infos"][k]
                        cand = {}
                        best = (np.inf, None, None)
                        for leaf in (50, 200, 1000):
                            m = RandomForestRegressor(n_estimators=trees, max_features=1 / 3, min_samples_leaf=leaf,
                                                      random_state=SEED, n_jobs=a.n_jobs)
                            m.fit(Xf, yf)
                            mse = float(np.mean((m.predict(Xv) - yv) ** 2))
                            cand[leaf] = mse
                            if mse < best[0]:
                                best = (mse, leaf, m)
                        pred = best[2].predict(Xp)
                        np.save(os.path.join(pred_dir, f"M03-{tgt}_refit_{k:02d}.npy"), pred)
                        refpred = np.load(os.path.join(ref, "M03_forest_checkpoint", f"M03-{tgt}", rj["pred_file"]))
                        wfp = pd.read_parquet(os.path.join(ref, "M03_forest_checkpoint", f"M03-{tgt}", "walk_forward.parquet"))
                        wfk = wfp[wfp["refit"] == r].sort_values(["i", "j"])
                        mine_ij = pd.DataFrame({"i": I_all[prm], "j": J_all[prm], "pred": pred}).sort_values(["i", "j"])
                        same_rows = bool(len(wfk) == len(mine_ij) and (wfk["i"].to_numpy() == mine_ij["i"].to_numpy()).all()
                                         and (wfk["j"].to_numpy() == mine_ij["j"].to_numpy()).all())
                        # forecasts file: mu_hat (ret) and var_hat = sigma^2 x 21 (vol) on the predicted rows
                        fcf = pd.read_parquet(os.path.join(ref, "M03", "forecasts.parquet"))
                        fcf["i"] = cal.get_indexer(fcf["date"])
                        fcf["j"] = fcf["ticker"].map({t: j for j, t in enumerate(names)})
                        mm_ = mine_ij.merge(fcf, on=["i", "j"], how="left")
                        if tgt == "ret":
                            vs_fc = maxabs(mm_["pred"], mm_["mu_hat"])
                        else:
                            vs_fc = maxabs(mm_["pred"] ** 2 * 21.0, mm_["var_hat"])
                        Fres["refits"][key] = {
                            "refit_close": r, "refit_date": str(cal[r].date()), "pred_sessions": [r, nxt - 1],
                            "input_sha256_mine": dig, "input_sha256_checkpoint": rj["input_sha256"],
                            "input_sha256_equal": dig == rj["input_sha256"],
                            "n_fit": int(fit.sum()), "n_val": int(val.sum()), "n_pred": int(prm.sum()), "span": span,
                            "ref_n_fit": rinfo["n_fit"], "ref_n_val": rinfo["n_val"], "ref_n_pred": rinfo["n_pred"],
                            "ref_span": rinfo["span"],
                            "val_mse_by_leaf": cand, "leaf_mine": best[1], "leaf_checkpoint": rj["info"]["leaf"],
                            "val_mse_mine": best[0], "val_mse_checkpoint": rj["info"]["val_mse"],
                            "val_mse_rel_diff": best[0] / rj["info"]["val_mse"] - 1.0,
                            "val_mse_zero_mine": float(np.mean(yv ** 2)), "val_mse_zero_checkpoint": rj["info"]["val_mse_zero"],
                            "pred_vs_checkpoint_npy": maxabs(pred, refpred),
                            "pred_vs_checkpoint_rel_max": float(np.max(np.abs(pred - refpred) / np.maximum(np.abs(refpred), 1e-300))),
                            "pred_equal_bitwise": bool(np.array_equal(pred, refpred)),
                            "rows_equal_walk_forward_parquet": same_rows,
                            "pred_vs_walk_forward_parquet": maxabs(mine_ij["pred"].to_numpy(), wfk["pred"].to_numpy()) if same_rows else None,
                            "pred_vs_forecasts_file": vs_fc,
                            "secs": round(time.time() - t0, 1)}
                        log(f"F: {key}: {json.dumps({kk_: Fres['refits'][key][kk_] for kk_ in ('input_sha256_equal', 'leaf_mine', 'leaf_checkpoint', 'val_mse_rel_diff', 'pred_vs_checkpoint_npy', 'pred_equal_bitwise', 'secs')})}")
                    except Exception as ex:
                        R["errors"].append({"stage": f"F.{key}", "error": f"{type(ex).__name__}: {ex}"})
                        log(f"ERROR F.{key} {type(ex).__name__}: {ex}")
                    R["F_forests"] = Fres
                    jdump(out_json, R)
        except Exception as ex:
            R["errors"].append({"stage": "F", "error": f"{type(ex).__name__}: {ex}"})
            log(f"ERROR F {type(ex).__name__}: {ex}")
        R["F_forests"] = Fres
    R["seconds"] = round(time.time() - t_all, 1)
    R["finished_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    jdump(out_json, R)
    log(f"done in {R['seconds']}s; errors {len(R['errors'])}; {out_json}")


if __name__ == "__main__":
    main()
