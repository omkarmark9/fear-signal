"""Driver for the pre-registered P-model tests (research/edge/PREREG_P.md sections 6-7, 9).

  python -m research.edge.evalrun select   [--paths 4000]   -> results/select_*.csv, select_summary.json
  python -m research.edge.evalrun select1  --kind K [--paths 4000]   (one candidate; run K1-K3 in parallel)
  python -m research.edge.evalrun selectsum                 (summary and rule from the three select_K*.csv)
  python -m research.edge.evalrun confirm  --kind K         -> results/confirm_*.csv, confirm_summary.json
  python -m research.edge.evalrun dry      (2023 H1 origins, a code check only)

Fits are cached in results/fits_<kind>_<fit_end>.pkl (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evalp, pmodel

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
KINDS = {"K1": "gjr", "K2": "garchx", "K3": "cgarchx"}
BUCKETS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 63)]


def universe() -> list:
    sys.path.insert(0, str(ROOT / "src"))
    from fearsignal import universe as u
    return list(u.tickers())


def load(names: list, end: pd.Timestamp):
    d = data.apply_listing_start(data.load_daily())
    d = d[d["date"] <= end]
    f = data.bar_features(d)
    spy = f[f.ticker == "SPY"].set_index("date")["r"]
    fu = f[f.ticker.isin(names)]
    p = pmodel.build_panel(fu, data.earnings_reaction_days(fu), names)
    opens, highs, closes = data.panel_ohlc(p)
    cal = data.earnings_calendar_all()
    return p, spy, opens, highs, closes, cal


def get_fit(p, kind: str, fit_end: pd.Timestamp, spy) -> evalp.YearFit:
    OUT.mkdir(exist_ok=True)
    fn = OUT / f"fits_{kind}_{fit_end:%Y%m%d}_{p.dates[-1]:%Y%m%d}.pkl"
    if fn.exists():
        return pickle.load(open(fn, "rb"))
    t = time.time()
    yf = evalp.fit_year(p, kind, fit_end, spy)
    print(f"  fit {kind} through {fit_end:%Y-%m-%d}: a={yf.params.a:.4f} g={yf.params.g:.4f} b={yf.params.b:.4f} "
          f"rho={yf.params.rho:.4f} phi={yf.params.phi:.4f} ll={yf.params.loglik:.1f} ({time.time() - t:.0f}s)", flush=True)
    pickle.dump(yf, open(fn, "wb"))
    return yf


def origins_between(p, start, last_exit, step=evalp.STEP):
    s = p.dates[(p.dates >= start) & (p.dates <= last_exit)]
    return list(s[::step])


def climatology(p, opens, highs, closes, cal, fit_end, start=data.FIT_START) -> dict:
    """B2: frequency of A/B/C by horizon bucket over name-origins (every 5th session from start) whose exit
    is on or before fit_end."""
    rows = []
    sessions = p.dates
    for t0 in origins_between(p, start, fit_end):
        i0 = sessions.get_loc(t0)
        for j, nm in enumerate(p.names):
            if np.isfinite(p.r[: i0 + 1, j]).sum() < evalp.MIN_HIST or not np.isfinite(closes[i0, j]):
                continue
            H = evalp.horizon_for(t0, nm, cal, sessions)
            if H < 1 or i0 + H >= len(sessions) or sessions[i0 + H] > fit_end:
                continue
            out = evalp.realized(p, j, i0, H, opens, highs, closes)
            if out is not None:
                rows.append((H, out[0]))
    df = pd.DataFrame(rows, columns=["H", "y"])
    res = {}
    for lo, hi in BUCKETS:
        x = df[(df.H >= lo) & (df.H <= hi)]["y"]
        cnt = np.array([(x == k).sum() for k in range(3)], float) + 0.5      # Jeffreys smoothing
        res[(lo, hi)] = (cnt / cnt.sum()).tolist()
    return res


def add_b2(df: pd.DataFrame, clim: dict) -> pd.DataFrame:
    df = df.copy()
    pb = np.array([next(v for (lo, hi), v in clim.items() if lo <= h <= hi) for h in df["H"]])
    df["b2_target"], df["b2_stop"], df["b2_time"] = pb[:, 0], pb[:, 1], pb[:, 2]
    return df


def logscore(df: pd.DataFrame, cols, floor=1e-4) -> np.ndarray:
    P = np.clip(df[list(cols)].to_numpy(float), floor, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y = df["outcome"].to_numpy()
    return np.log(P[np.arange(len(P)), y])


def brier(df: pd.DataFrame, cols) -> np.ndarray:
    P = df[list(cols)].to_numpy(float)
    P = P / P.sum(axis=1, keepdims=True)
    Y = np.eye(3)[df["outcome"].to_numpy()]
    return np.sum((P - Y) ** 2, axis=1)


def block_bootstrap_se(x: np.ndarray, block: int = 13, n: int = 2000, seed: int = evalp.SEED) -> float:
    """Moving-block bootstrap SE of the mean of a date-ordered series."""
    x = np.asarray(x, float)
    T = len(x)
    if T < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, max(T - block + 1, 1), size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :T]
    return float(x[idx].mean(axis=1).std(ddof=1))


def per_date(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("date")[col].mean().sort_index()


def run_window(kind_id, p, spy, opens, highs, closes, cal, years, last_exit, n_paths, start):
    kind = KINDS[kind_id]
    rf = data.fred("DTB3")
    fits = {}
    for y in years:
        fit_end = p.dates[p.dates <= pd.Timestamp(f"{y - 1}-12-31")][-1]
        fits[y] = get_fit(p, kind, fit_end, spy)
    orig = [t for t in origins_between(p, start, last_exit) if t.year in years]
    t = time.time()
    df = evalp.run(p, opens, highs, closes, fits, orig, cal, rf, w_xs=0.3, n_paths=n_paths,
                   seed=evalp.SEED, last_exit=last_exit)
    df["kind"] = kind_id
    print(f"  {kind_id}: {len(df)} forecasts on {df['date'].nunique()} dates ({time.time() - t:.0f}s)", flush=True)
    return df


def summarize(frames: dict, base: str | None = None) -> dict:
    """frames: id -> forecast frame with matching rows. Returns mean per-date log score and paired SEs."""
    out = {}
    keys = list(frames)
    ls = {}
    for k, df in frames.items():
        cols = ("p_target", "p_stop", "p_time") if k.startswith("K") else (f"{k.lower()}_target", f"{k.lower()}_stop", f"{k.lower()}_time")
        d = df.copy()
        d["ls"] = logscore(d, cols)
        d["br"] = brier(d, cols)
        ls[k] = d
        s = per_date(d, "ls")
        out[k] = {"mean_logscore": float(s.mean()), "mean_brier": float(per_date(d, "br").mean()),
                  "n_forecasts": int(len(d)), "n_dates": int(len(s))}
    pairs = {}
    for a in keys:
        for b in keys:
            if a >= b:
                continue
            m = ls[a][["date", "name", "ls"]].merge(ls[b][["date", "name", "ls"]], on=["date", "name"], suffixes=("_a", "_b"))
            dd = (m["ls_a"] - m["ls_b"]).groupby(m["date"]).mean().sort_index().to_numpy()
            se = block_bootstrap_se(dd)
            pairs[f"{a}-{b}"] = {"mean_diff": float(dd.mean()), "se": se, "t": float(dd.mean() / se) if se > 0 else np.nan,
                                 "n_dates": int(len(dd))}
    return {"models": out, "pairs": pairs}


def calibration(df: pd.DataFrame, pcol: str, ycode: int, bins: int = 10) -> list:
    y = (df["outcome"] == ycode).astype(float)
    q = pd.qcut(df[pcol], bins, duplicates="drop")
    g = pd.DataFrame({"p": df[pcol], "y": y, "q": q}).groupby("q", observed=True)
    return [{"bin": str(k), "n": int(len(v)), "mean_p": float(v["p"].mean()), "freq": float(v["y"].mean())} for k, v in g]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "select1", "selectsum", "confirm", "dry"])
    ap.add_argument("--paths", type=int, default=4000)
    ap.add_argument("--kind", default=None)
    a = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    names = universe()
    end = data.FIT_END
    p, spy, opens, highs, closes, cal = load(names, end)
    print(f"panel {p.dates[0]:%Y-%m-%d}..{p.dates[-1]:%Y-%m-%d}, {len(names)} names", flush=True)
    if a.mode == "dry":
        df = run_window("K2", p, spy, opens, highs, closes, cal, [2023], pd.Timestamp("2023-06-30"), 1000, pd.Timestamp("2023-01-03"))
        clim = climatology(p, opens, highs, closes, cal, p.dates[p.dates <= pd.Timestamp("2022-12-31")][-1])
        df = add_b2(df, clim)
        print(json.dumps(summarize({"K2": df, "B1": df, "B2": df}), indent=1))
        return
    if a.mode in ("select", "select1", "selectsum"):
        frames = {}
        for kid in ("K1", "K2", "K3"):
            if a.mode == "select1" and kid != a.kind:
                continue
            if a.mode == "selectsum":
                frames[kid] = pd.read_csv(OUT / f"select_{kid}.csv", parse_dates=["date"])
                continue
            df = run_window(kid, p, spy, opens, highs, closes, cal, [2024, 2025], pd.Timestamp("2025-12-31"), a.paths,
                            pd.Timestamp("2024-01-02"))
            df.to_csv(OUT / f"select_{kid}.csv", index=False)
            frames[kid] = df
        if a.mode == "select1":
            return
        summ = summarize(frames)
        # B1 reported beside the candidates (not part of the rule), on K1's rows
        summ["reported_B1"] = summarize({"B1": frames["K1"].dropna(subset=["b1_target"]),
                                         "K1": frames["K1"].dropna(subset=["b1_target"])})
        best = max(frames, key=lambda k: summ["models"][k]["mean_logscore"])
        chosen = best
        for kid in ("K1", "K2", "K3"):
            if kid == best:
                break
            pr = summ["pairs"].get(f"{kid}-{best}")
            if pr is not None and abs(pr["mean_diff"]) <= pr["se"]:
                chosen = kid
                break
        summ["best"], summ["chosen"] = best, chosen
        json.dump(summ, open(OUT / "select_summary.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))
        return
    if a.mode == "confirm":
        kid = a.kind
        df = run_window(kid, p, spy, opens, highs, closes, cal, [2026], data.FIT_END, a.paths, pd.Timestamp("2026-01-02"))
        clim = climatology(p, opens, highs, closes, cal, p.dates[p.dates <= pd.Timestamp("2025-12-31")][-1])
        df = add_b2(df, clim)
        df.to_csv(OUT / f"confirm_{kid}.csv", index=False)
        summ = summarize({kid: df, "B1": df.dropna(subset=["b1_target"]), "B2": df})
        summ["calibration"] = {"target": calibration(df, "p_target", 0), "stop": calibration(df, "p_stop", 1)}
        summ["in_the_large"] = {k: {"forecast": float(df[c].mean()), "freq": float((df["outcome"] == i).mean())}
                                for i, (k, c) in enumerate([("target", "p_target"), ("stop", "p_stop"), ("time", "p_time")])}
        json.dump(summ, open(OUT / f"confirm_summary_{kid}.json", "w"), indent=1, default=str)
        print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
