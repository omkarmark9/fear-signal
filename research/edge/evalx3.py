"""Drop-list engine choice (research/edge/PREREG_P.md section 9 and Amendment A2).

Event: x >= 3 at the session after the origin, ln(prev close / low) >= 3 sigma_MAD (model 1's scale).
Candidates, simplicity order F250 < B1 < K1:
  F250  the name's x >= 3 frequency over its prior 250 non-earnings sessions, (k + 0.5) / (n + 1)
  B1    closed-form probability that a Brownian day (no gap) at B1's daily vol and drift falls 3 sigma_MAD
  K1    the selected candidate's simulated next-session low (p_x3 in the select/confirm files)
Rule (A2): section 6's rule on the 2024-2025 selection rows (per-date mean binary log score, floor 1e-4;
moving-block bootstrap SE, 13 origins; simplest within one SE of the best). 2026 is reported only.

  python -m research.edge.evalx3      -> results/x3_engine.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import data, evalp, evalrun

OUT = Path(__file__).resolve().parent / "results"
X3 = 3.0
WIN = 250
ORDER = ["F250", "B1", "K1"]


def x3_matrix(p, opens, closes) -> np.ndarray:
    """x3[i, j] in {0, 1, nan}: session i's low at least 3 sigma_MAD(i-1) below close i-1."""
    T, N = closes.shape
    absr = pd.DataFrame(np.abs(p.r))
    sm = evalp.MAD_TO_SIGMA * absr.rolling(evalp.SIGMA_WINDOW, min_periods=evalp.SIGMA_WINDOW).median().to_numpy()
    low = opens * np.exp(p.dn)
    out = np.full((T, N), np.nan)
    prev_c = np.vstack([np.full((1, N), np.nan), closes[:-1]])
    prev_sm = np.vstack([np.full((1, N), np.nan), sm[:-1]])
    ok = np.isfinite(prev_c) & np.isfinite(low) & np.isfinite(prev_sm) & (low > 0)
    out[ok] = (np.log(prev_c[ok] / low[ok]) >= X3 * prev_sm[ok]).astype(float)
    return out


def f250(x3: np.ndarray, earn: np.ndarray, i0: int, j: int) -> float:
    lo = max(0, i0 - WIN + 1)
    x = x3[lo:i0 + 1, j]
    e = earn[lo:i0 + 1, j]
    v = x[np.isfinite(x) & ~e]
    return float((v.sum() + 0.5) / (len(v) + 1.0))


def b1_x3(s: float, mu_log: float, a: float) -> float:
    """P(min over the day of nu t + s W_t <= -a), nu = mu_log - s^2 / 2 (no overnight gap)."""
    if not (np.isfinite(s) and np.isfinite(a)) or s <= 0:
        return np.nan
    nu = mu_log - 0.5 * s * s
    return float(norm.cdf((-a - nu) / s) + math.exp(-2.0 * nu * a / (s * s)) * norm.cdf((-a + nu) / s))


def binary_logscore(p: np.ndarray, y: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    p = np.clip(p, floor, 1 - floor)
    return np.where(y > 0.5, np.log(p), np.log(1 - p))


def add_candidates(df: pd.DataFrame, p, opens, closes, rf) -> pd.DataFrame:
    x3 = x3_matrix(p, opens, closes)
    di = {d: i for i, d in enumerate(p.dates)}
    nj = {n: j for j, n in enumerate(p.names)}
    F, B = [], []
    for r in df.itertuples():
        i0, j = di[pd.Timestamp(r.date)], nj[r.name]
        F.append(f250(x3, p.earn, i0, j))
        s = evalp.trailing_vol(p, i0, j)
        r_f = float(rf.asof(pd.Timestamp(r.date))) / 100.0
        mu = math.log1p(r_f + r.beta * evalp.LAMBDA) / 252.0
        B.append(b1_x3(s, mu, X3 * r.sig_mad))
    df = df.copy()
    df["F250"], df["B1"], df["K1"] = F, B, df["p_x3"]
    return df


def score(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["x3"] + ORDER).copy()
    y = d["x3"].astype(float).to_numpy()
    out = {"n_forecasts": int(len(d)), "n_dates": int(d["date"].nunique()), "event_rate": float(y.mean()),
           "models": {}, "pairs": {}}
    per = {}
    for m in ORDER:
        d[f"ls_{m}"] = binary_logscore(d[m].to_numpy(float), y)
        d[f"br_{m}"] = (d[m].to_numpy(float) - y) ** 2
        per[m] = evalrun.per_date(d, f"ls_{m}")
        out["models"][m] = {"mean_logscore": float(per[m].mean()), "mean_brier": float(evalrun.per_date(d, f"br_{m}").mean()),
                            "mean_forecast": float(d[m].mean())}
    for a_ in ORDER:
        for b_ in ORDER:
            if a_ < b_:
                x = (per[a_] - per[b_]).to_numpy()
                se = evalrun.block_bootstrap_se(x)
                out["pairs"][f"{a_}-{b_}"] = {"mean_diff": float(x.mean()), "se": se, "t": float(x.mean() / se) if se else np.nan}
    # calibration in deciles of each forecast
    out["calibration"] = {}
    for m in ORDER:
        q = pd.qcut(d[m], 10, duplicates="drop")
        g = d.groupby(q, observed=True).agg(n=("x3", "size"), mean_p=(m, "mean"), freq=("x3", "mean"))
        out["calibration"][m] = [{"bin": str(k), **{c: float(v) for c, v in row.items()}} for k, row in g.iterrows()]
    out["_per_date"] = per
    return out


def rule(s: dict) -> dict:
    ls = {m: s["models"][m]["mean_logscore"] for m in ORDER}
    best = max(ORDER, key=lambda m: ls[m])
    chosen = best
    for m in ORDER:                          # simplest first
        if m == best:
            break
        x = (s["_per_date"][m] - s["_per_date"][best]).to_numpy()
        se = evalrun.block_bootstrap_se(x)
        if ls[best] - ls[m] <= se:
            chosen = m
            break
    return {"best": best, "chosen": chosen}


def main():
    names = evalrun.universe()
    end = pd.Timestamp("2026-11-27")
    p, spy, opens, highs, closes, cal = evalrun.load(names, end)
    rf = data.fred("DTB3")
    sel = add_candidates(pd.read_csv(OUT / "select_K1.csv", parse_dates=["date"]), p, opens, closes, rf)
    con = add_candidates(pd.read_csv(OUT / "confirm_K1.csv", parse_dates=["date"]), p, opens, closes, rf)
    s_sel, s_con = score(sel), score(con)
    decision = rule(s_sel)
    for s in (s_sel, s_con):
        s.pop("_per_date")
    res = {"rule": "A2: section 6 rule on 2024-2025 selection rows; 2026 reported only",
           "selection_2024_2025": s_sel, "decision": decision, "confirmation_2026_reported": s_con}
    json.dump(res, open(OUT / "x3_engine.json", "w"), indent=1)
    print(json.dumps({"decision": decision,
                      "sel": {m: s_sel["models"][m] for m in ORDER}, "sel_pairs": s_sel["pairs"],
                      "con": {m: s_con["models"][m] for m in ORDER}, "con_pairs": s_con["pairs"],
                      "rates": [s_sel["event_rate"], s_con["event_rate"]]}, indent=1))


if __name__ == "__main__":
    main()
