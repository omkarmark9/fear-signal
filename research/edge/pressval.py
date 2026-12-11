"""Validation of the ask-2 pressure models (research/edge/PRESSURE.md section 3).

Every fit, residual pool and outcome ends on or before FIT_END (2026-11-27): an origin is used only when its
whole outcome window (21 sessions) is observed by then. Fits are refitted yearly on data before the year.

  rates   2y and 30y official par yields and ^TYX (bp changes): rw63_fhs (production: random walk at the
          trailing-63 RMS change, bootstrapped standardized changes) vs GJR-GARCH-FHS on the prior 5 years,
          the same GARCH variance-targeted to the trailing 252 sessions, rw21_fhs and a 21/252 mix.
          Events: the h-session max (min) change at or beyond k sqrt(h) rms63, k = 0.5..2.5, both sides,
          h = 1, 5, 14, 21; origins every 3rd session 2016..
  vix     VIX/VIX3M at or above c (1.00, 1.05, 1.10, 1.15) on a close within h = 1, 5, 21: AR(1)-GARCH-FHS on
          10 ln(VIX/VIX3M) (production; expanding fit) vs a kernel-conditional frequency (past origins with
          a similar ratio) vs climatology; origins every 2nd session 2012..
  credit  ICE BofA HY OAS (public history starts 2023-12-11, so origins from 2024-04) and the long proxy
          Moody's Baa minus 10-year (1990..): rw63_fhs on log changes (production for the OAS row) vs rw21
          and, on Baa only, GJR-GARCH-FHS.
  spy     SPY close at or below S0 exp(-k sigma63 sqrt(h)) within h: B1 (lognormal at the trailing-63 std of
          close log returns, CAPM drift, realised dividend drops; production P of the C9 row) vs
          GJR-GARCH-FHS (K1's family) vs rw21; k = 0.25..2.5; origins every 3rd session 2012..
  gauge   the replica of the owner's market gauge against the owner's reference readings, and the
          historical share of SPY closes at or below 0.90 x the 252-session high with the replica below 20.

Scores: mean log loss (probabilities clipped to [2e-4, 1 - 2e-4]); mean p vs frequency; a logistic
recalibration (intercept, slope; slope < 1 = over-confident); paired log-loss difference vs the production
model per origin with a moving-block bootstrap over origins (blocks of 63 sessions).

  python -m research.edge.pressval [--part rates|vix|credit|spy|gauge|all] [--paths 4000]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import pressdata as pdx
from .pressure import FIT_END, LINES, gauge_replica, rms_trailing, spx_panel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "edge" / "results" / "pressure_validation.json"
DET = pdx.PDIR / "val"
EPS = 2e-4
BINS = [0.0, 0.01, 0.03, 0.07, 0.15, 0.30, 0.50, 0.70, 0.90, 1.0001]
# owner's market-gauge readings quoted in the owner's own daily notes (closing readings)
REFERENCE_GAUGE = {"2026-12-03": 33.5, "2026-12-08": 21.0, "2026-12-09": 15.6, "2026-12-10": 6.5}


# =================================================================== scoring helpers

def ll(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def mbb(x: np.ndarray, block: int, B: int = 2000, seed: int = 0) -> dict:
    """Moving-block bootstrap of the mean of x (ordered by origin)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3 * block:
        return {"mean": float(x.mean()) if n else math.nan, "se": math.nan, "t": math.nan, "n_origins": n}
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n - block + 1, (B, nb))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    se = float(x[idx].mean(1).std(ddof=1))
    return {"mean": float(x.mean()), "se": se, "t": float(x.mean() / se) if se > 0 else math.nan, "n_origins": n}


def recal(p, y) -> dict:
    """Logistic recalibration y ~ a + b logit(p) by Newton's method."""
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    X = np.c_[np.ones(len(p)), np.log(p / (1 - p))]
    w = np.array([0.0, 1.0])
    ok = False
    if 0 < y.sum() < len(y) and np.ptp(X[:, 1]) > 1e-6:
        for _ in range(50):
            q = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            g = X.T @ (y - q)
            Hm = (X * (q * (1 - q))[:, None]).T @ X + 1e-9 * np.eye(2)
            step = np.linalg.solve(Hm, g)
            w = w + step
            if np.abs(step).max() < 1e-8:
                ok = True
                break
    if not ok or np.abs(w).max() > 25:     # separation, no spread in p, or no events: not identified
        return {"intercept": math.nan, "slope": math.nan}
    return {"intercept": float(w[0]), "slope": float(w[1])}


def calib(p, y) -> list:
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)})
    d["b"] = pd.cut(d["p"], BINS, right=False)
    return [{"bin": str(k), "n": int(len(g)), "mean_p": round(float(g.p.mean()), 4), "freq": round(float(g.y.mean()), 4)}
            for k, g in d.groupby("b", observed=True)]


def summarize(df: pd.DataFrame, models: list, prod: str, by: list, step: int) -> list:
    """Per cell: n, event frequency, mean log loss and mean p per model, the paired difference of each model
    minus production (per-origin means, moving-block bootstrap), production's recalibration and table."""
    out = []
    block = max(2, int(round(63 / step)))
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(by, [k if not isinstance(k, (np.integer, np.floating)) else k.item() for k in key]))
        rec.update(n=int(len(g)), n_origins=int(g["date"].nunique()), freq=round(float(g["y"].mean()), 4))
        rec["logloss"] = {m: round(float(ll(g[m], g["y"]).mean()), 5) for m in models}
        rec["mean_p"] = {m: round(float(g[m].mean()), 4) for m in models}
        lp = ll(g[prod], g["y"])
        diffs = {}
        for m in models:
            if m == prod:
                continue
            per = pd.Series(ll(g[m], g["y"]) - lp, index=g.index).groupby(g["date"]).mean().sort_index()
            b = mbb(per.to_numpy(), block)
            diffs[m] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in b.items()}
        rec["model_minus_production_logloss"] = diffs   # > 0: production better
        rec["production_recalibration"] = recal(g[prod], g["y"])
        rec["production_table"] = calib(g[prod], g["y"])
        out.append(rec)
    return out


# =================================================================== GJR-GARCH-FHS helpers

def gjr_fit(x: pd.Series, mean: str = "Zero") -> dict:
    from arch import arch_model
    r = arch_model(x, mean=mean, vol="GARCH", p=1, o=1, q=1, dist="normal").fit(disp="off")
    pr = r.params
    mu = float(pr["mu"]) if "mu" in pr else 0.0
    z = ((x - mu) / r.conditional_volatility).dropna().to_numpy()
    return {"mu": mu, "om": float(pr["omega"]), "al": float(pr["alpha[1]"]), "ga": float(pr["gamma[1]"]),
            "be": float(pr["beta[1]"]), "z": z / z.std()}


def gjr_filter(e: np.ndarray, i0: int, s20: float, m: dict) -> np.ndarray:
    """s2[t] = conditional variance of e[t] given e[..t-1]; e already demeaned."""
    s2 = np.full(len(e), np.nan)
    s2[i0] = s20
    om, al, ga, be = m["om"], m["al"], m["ga"], m["be"]
    for t in range(i0 + 1, len(e)):
        if not np.isfinite(e[t - 1]):
            s2[t] = s2[t - 1]
            continue
        s2[t] = om + (al + ga * (e[t - 1] < 0)) * e[t - 1] ** 2 + be * s2[t - 1]
    return s2


def gjr_paths(m: dict, s2n: float, Z: np.ndarray, om: float | None = None, drift=None) -> np.ndarray:
    """[n, h] cumulative sums of simulated changes; drift(s2) adds a per-step mean."""
    n, h = Z.shape
    om = m["om"] if om is None else om
    s2 = np.full(n, s2n)
    x = np.zeros(n)
    out = np.empty((n, h))
    for t in range(h):
        e = np.sqrt(s2) * Z[:, t]
        x = x + e + (drift(s2) if drift is not None else 0.0)
        out[:, t] = x
        s2 = om + (m["al"] + m["ga"] * (e < 0)) * e * e + m["be"] * s2
    return out


def _last_index(D: pd.DatetimeIndex) -> int:
    return int(np.searchsorted(D, FIT_END, side="right")) - 1


def _pool(e: np.ndarray, rr: np.ndarray, sel: np.ndarray) -> np.ndarray:
    sel = sel[sel >= 1]
    z = e[sel] / rr[sel - 1]
    z = z[np.isfinite(z)]
    return z / z.std()


# =================================================================== A. rates

def rates_series() -> dict:
    out = {}
    for tenor in ("2 Yr", "30 Yr"):
        y = pdx.par_series(tenor, start="1995-01-01").dropna()
        out[f"par_{tenor.split()[0]}y"] = (y.diff() * 100).dropna()
    t = pdx.ywide(pdx.yahoo(), "close")["^TYX"].dropna()
    out["tyx"] = (t.diff() * 100).dropna()
    return {k: v[v.index <= FIT_END] for k, v in out.items()}


def val_barrier_rw_garch(name: str, d: pd.Series, H=(1, 5, 14, 21), K=(0.5, 1.0, 1.5, 2.0, 2.5), step: int = 3,
                         n: int = 4000, start_year: int = 2016, seed: int = 11, fit_years: int = 5,
                         sides=("up", "dn")) -> pd.DataFrame:
    """Barrier events on cumulative changes of d (bp or log units): rw63/rw21/mix FHS and GJR-GARCH-FHS."""
    e = d.to_numpy(float)
    D = d.index
    last = _last_index(D)
    rr63, rr21, rr252 = rms_trailing(e, 63), rms_trailing(e, 21), rms_trailing(e, 252)
    rng = np.random.default_rng(seed)
    Hm = max(H)
    rows = []
    for Y in range(start_year, FIT_END.year + 1):
        lo = pd.Timestamp(f"{Y}-01-01")
        sel = np.flatnonzero((D >= lo - pd.DateOffset(years=fit_years)) & (D < lo))
        if len(sel) < 500:
            continue
        m = gjr_fit(pd.Series(e[sel], index=D[sel]))
        s2 = gjr_filter(e, sel[0], float(np.var(e[sel])), m)
        zr = _pool(e, rr63, sel)
        vt_scale = 1 - m["al"] - m["ga"] / 2 - m["be"]
        idx = np.flatnonzero((D >= lo) & (D < pd.Timestamp(f"{Y + 1}-01-01")))[::step]
        for i in idx:
            if i + Hm > last or not np.isfinite(rr252[i]):
                continue
            s2n = m["om"] + (m["al"] + m["ga"] * (e[i] < 0)) * e[i] ** 2 + m["be"] * s2[i]
            Zg = m["z"][rng.integers(0, len(m["z"]), (n, Hm))]
            cz = np.cumsum(zr[rng.integers(0, len(zr), (n, Hm))], 1)
            P = {"garch5y": gjr_paths(m, s2n, Zg),
                 "garch_vt252": gjr_paths(m, s2n, Zg, om=rr252[i] ** 2 * max(vt_scale, 1e-3)),
                 "rw63_fhs": rr63[i] * cz,
                 "rw21_fhs": rr21[i] * cz,
                 "rw_mix": math.sqrt(0.5 * rr21[i] ** 2 + 0.5 * rr252[i] ** 2) * cz}
            for h in H:
                real = np.cumsum(e[i + 1:i + 1 + h])
                mx, mn = real.max(), real.min()
                pm = {k_: (v[:, :h].max(1), -v[:, :h].min(1)) for k_, v in P.items()}
                for k in K:
                    dist = k * math.sqrt(h) * rr63[i]
                    for side in sides:
                        rex = mx if side == "up" else -mn
                        rec = [name, D[i], h, k, side, int(rex >= dist)]
                        rec += [float((pm[k_][0 if side == "up" else 1] >= dist).mean()) for k_ in P]
                        rows.append(rec)
    return pd.DataFrame(rows, columns=["series", "date", "h", "k", "side", "y", "garch5y", "garch_vt252", "rw63_fhs",
                                       "rw21_fhs", "rw_mix"])


def part_rates(n: int) -> dict:
    M = ["rw63_fhs", "garch5y", "garch_vt252", "rw21_fhs", "rw_mix"]
    out = {"models": M, "production": "rw63_fhs", "design": "barrier on cumulative bp change at k sqrt(h) rms63; "
           "origins every 3rd session from 2016; refit yearly on the prior 5 years"}
    det = []
    for name, d in rates_series().items():
        t = time.time()
        df = val_barrier_rw_garch(name, d, n=n)
        det.append(df)
        res = {}
        for per, g in (("2016+", df), ("2022+", df[df["date"] >= "2022-01-01"])):
            res[per] = summarize(g, M, "rw63_fhs", ["h"], 3)
        out[name] = res
        print(f"rates {name}: {len(df)} rows, {time.time() - t:.0f}s", flush=True)
    DET.mkdir(parents=True, exist_ok=True)
    pd.concat(det).to_parquet(DET / "rates.parquet")
    return out


# =================================================================== B. VIX / VIX3M

def part_vix(n: int) -> dict:
    from arch import arch_model
    v, v3 = pdx.cboe("VIX"), pdx.cboe("VIX3M")
    x = np.log(v / v3).dropna()
    x = x[x.index <= FIT_END]
    X = x.to_numpy()
    D = x.index
    H, C = (1, 5, 21), (1.00, 1.05, 1.10, 1.15)
    rng = np.random.default_rng(5)
    E = np.full((len(X), len(H), len(C)), np.nan)
    for i in range(len(X) - 21):
        for a, h in enumerate(H):
            mx = X[i + 1:i + 1 + h].max()
            for b, c in enumerate(C):
                E[i, a, b] = float(mx >= math.log(c))
    rows = []
    xs = x * 10
    for Y in range(2012, FIT_END.year + 1):
        fit = xs[xs.index < f"{Y}-01-01"]
        r = arch_model(fit, mean="AR", lags=1, vol="GARCH", p=1, o=0, q=1, dist="normal").fit(disp="off")
        c0, phi = float(r.params["Const"]), float(r.params.iloc[1])
        om, al, be = float(r.params["omega"]), float(r.params["alpha[1]"]), float(r.params["beta[1]"])
        res = r.resid.dropna()
        z = (res / r.conditional_volatility.loc[res.index]).to_numpy()
        z = z / z.std()
        xv = xs.to_numpy()
        s2 = np.full(len(xv), np.nan)
        s2[1] = float(np.var(np.diff(fit.to_numpy())))
        for t in range(1, len(xv) - 1):
            ee = xv[t] - c0 - phi * xv[t - 1]
            s2[t + 1] = om + al * ee * ee + be * s2[t]
        idx = np.flatnonzero((D.year == Y))[::2]
        for i in idx:
            if i + 21 >= len(X):
                continue
            xx = np.full(n, xv[i])
            ss = np.full(n, s2[i + 1])
            cur = np.full(n, -np.inf)
            mx = {}
            for t in range(1, 22):
                ee = np.sqrt(ss) * z[rng.integers(0, len(z), n)]
                xx = c0 + phi * xx + ee
                ss = om + al * ee * ee + be * ss
                cur = np.maximum(cur, xx)
                if t in H:
                    mx[t] = cur.copy()
            past = np.arange(0, i - 21)
            w = np.exp(-0.5 * ((X[past] - X[i]) / 0.02) ** 2)
            for a, h in enumerate(H):
                for b, c in enumerate(C):
                    if X[i] >= math.log(c):
                        continue
                    pk = float(np.sum(w * E[past, a, b]) / np.sum(w)) if w.sum() > 1e-6 else np.nan
                    rows.append((D[i], h, c, X[i], float((mx[h] >= math.log(c) * 10).mean()), pk,
                                 float(np.nanmean(E[past, a, b])), E[i, a, b]))
    df = pd.DataFrame(rows, columns=["date", "h", "c", "x0", "garch_fhs", "kernel", "climatology", "y"])
    df["kernel"] = df["kernel"].fillna(df["climatology"])
    DET.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DET / "vix.parquet")
    M = ["garch_fhs", "kernel", "climatology"]
    out = {"models": M, "production": "garch_fhs",
           "design": "origins every 2nd session 2012..; expanding fit refit yearly; kernel bandwidth 0.02 in ln ratio"}
    for per, g in (("2012+", df), ("2022+", df[df["date"] >= "2022-01-01"]),
                   ("high_state_x0_ge_ln0.98", df[df["x0"] >= math.log(0.98)])):
        out[per] = summarize(g, M, "garch_fhs", ["h", "c"], 2)
    return out


# =================================================================== C. credit spreads

def part_credit(n: int) -> dict:
    out = {"production": "rw63_fhs"}
    baa = pdx.fred("BAA10Y")
    baa = baa[(baa > 0) & (baa.index <= FIT_END)]
    db = np.log(baa).diff().dropna()
    t = time.time()
    df = val_barrier_rw_garch("baa10y_log", db, H=(1, 5, 21), start_year=1995, n=n, seed=21)
    M = ["rw63_fhs", "garch5y", "garch_vt252", "rw21_fhs", "rw_mix"]
    out["baa10y_proxy"] = {"models": M, "design": "Moody's Baa minus 10y (FRED BAA10Y), log changes; origins every "
                           "3rd session 1995..; the same model class as the HY OAS row",
                           "1995+": summarize(df, M, "rw63_fhs", ["h"], 3),
                           "2008-2009": summarize(df[(df["date"] >= "2008-01-01") & (df["date"] < "2010-01-01")], M, "rw63_fhs", ["h"], 3),
                           "2022+": summarize(df[df["date"] >= "2022-01-01"], M, "rw63_fhs", ["h"], 3),
                           "widening_side": summarize(df[df["side"] == "up"], M, "rw63_fhs", ["h"], 3)}
    print(f"credit baa: {len(df)} rows, {time.time() - t:.0f}s", flush=True)
    # HY OAS: short public history -> rw63 vs rw21 only, pool expanding from the first observations
    hy = pdx.fred("BAMLH0A0HYM2")
    hy = hy[hy.index <= FIT_END]
    dh = np.log(hy).diff().dropna()
    e = dh.to_numpy()
    D = dh.index
    last = _last_index(D)
    rr63, rr21 = rms_trailing(e, 63), rms_trailing(e, 21)
    rng = np.random.default_rng(31)
    rows = []
    for i in range(130, last - 21 + 1, 2):
        zr = _pool(e, rr63, np.arange(64, i + 1))
        cz = np.cumsum(zr[rng.integers(0, len(zr), (n, 21))], 1)
        for h in (1, 5, 21):
            real = np.cumsum(e[i + 1:i + 1 + h])
            for k in (0.5, 1.0, 1.5, 2.0, 2.5):
                dist = k * math.sqrt(h) * rr63[i]
                for side, rex in (("up", real.max()), ("dn", -real.min())):
                    f63 = rr63[i] * cz[:, :h]
                    f21 = rr21[i] * cz[:, :h]
                    p63 = float(((f63.max(1) if side == "up" else -f63.min(1)) >= dist).mean())
                    p21 = float(((f21.max(1) if side == "up" else -f21.min(1)) >= dist).mean())
                    rows.append(("hy_oas_log", D[i], h, k, side, int(rex >= dist), p63, p21))
    dfh = pd.DataFrame(rows, columns=["series", "date", "h", "k", "side", "y", "rw63_fhs", "rw21_fhs"])
    out["hy_oas"] = {"models": ["rw63_fhs", "rw21_fhs"], "design": "ICE BofA HY OAS log changes; FRED keeps only "
                     "2023-12-11 onward; origins every 2nd session from 2024-06; pool expanding",
                     "all": summarize(dfh, ["rw63_fhs", "rw21_fhs"], "rw63_fhs", ["h"], 2),
                     "widening_side": summarize(dfh[dfh["side"] == "up"], ["rw63_fhs", "rw21_fhs"], "rw63_fhs", ["h"], 2)}
    # how far is 4.61 in today's units, and how often has HY OAS moved that far in 21 sessions (BAA proxy)
    DET.mkdir(parents=True, exist_ok=True)
    pd.concat([df, dfh]).to_parquet(DET / "credit.parquet")
    return out


# =================================================================== D. SPY down-barrier (C9's SPY leg)

def part_spy(n: int) -> dict:
    y = pdx.yahoo()
    c = pdx.ywide(y, "close")["SPY"].dropna()
    a = pdx.ywide(y, "adj_close")["SPY"].dropna()
    c, a = c[c.index <= FIT_END], a[a.index <= FIT_END]
    lr = np.log(c).diff()                                    # price log return (as B1's sd)
    tr = np.log(a).diff()                                    # total-return log return (GARCH fit)
    q = ((c / c.shift()) / (a / a.shift())).clip(upper=1.0)  # dividend drop factor on ex-dates
    rf = pdx.fred("DTB3").reindex(c.index).ffill() / 100.0
    D = c.index
    e_lr, e_tr, qv = lr.to_numpy(), tr.to_numpy(), np.log(q.to_numpy())
    last = _last_index(D)
    rng = np.random.default_rng(41)
    H, K = (1, 5, 21), (0.25, 0.5, 1.0, 1.5, 2.0, 2.5)
    rows = []
    sd63 = lr.rolling(63).std(ddof=1).to_numpy()
    rr21 = np.sqrt(pd.Series(e_tr ** 2).rolling(21).mean().to_numpy())
    for Y in range(2012, FIT_END.year + 1):
        lo = pd.Timestamp(f"{Y}-01-01")
        sel = np.flatnonzero((D >= lo - pd.DateOffset(years=5)) & (D < lo) & np.isfinite(e_tr))
        m = gjr_fit(pd.Series(e_tr[sel] * 100, index=D[sel]), mean="Constant")
        ee = e_tr * 100 - m["mu"]
        s2 = gjr_filter(ee, sel[0], float(np.var(ee[sel])), m)
        idx = np.flatnonzero((D >= lo) & (D < pd.Timestamp(f"{Y + 1}-01-01")))[::3]
        for i in idx:
            if i + 21 > last or not np.isfinite(sd63[i]):
                continue
            mu = math.log1p(float(rf.iloc[i]) + 0.05) / 252.0
            sd = sd63[i]
            dq = np.cumsum(np.nan_to_num(qv[i + 1:i + 22]))       # realised dividend drops (known ex-dates)
            Zn = rng.standard_normal((n, 21))
            b1 = np.cumsum((mu - 0.5 * sd * sd) + sd * Zn, 1) + dq
            s2n = m["om"] + (m["al"] + m["ga"] * (ee[i] < 0)) * ee[i] ** 2 + m["be"] * s2[i]
            Zg = m["z"][rng.integers(0, len(m["z"]), (n, 21))]
            g = gjr_paths(m, s2n, Zg, drift=lambda v: (mu - 0.5 * v / 1e4) * 100) / 100.0 + dq
            rw = np.cumsum((mu - 0.5 * rr21[i] ** 2) + rr21[i] * Zn, 1) + dq
            real = np.cumsum(e_lr[i + 1:i + 22])
            for h in H:
                mins = {"B1": b1[:, :h].min(1), "gjr_fhs": g[:, :h].min(1), "rw21": rw[:, :h].min(1)}
                rmin = real[:h].min()
                for k in K:
                    bar = -k * sd * math.sqrt(h)
                    rows.append(("spy", D[i], h, k, int(rmin <= bar)) + tuple(float((v <= bar).mean()) for v in mins.values()))
    df = pd.DataFrame(rows, columns=["series", "date", "h", "k", "y", "B1", "gjr_fhs", "rw21"])
    DET.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DET / "spy.parquet")
    M = ["B1", "gjr_fhs", "rw21"]
    out = {"models": M, "production": "B1", "design": "SPY close at or below S0 exp(-k sd63 sqrt(h)) within h; "
           "origins every 3rd session 2012..; GJR fitted yearly on the prior 5 years of total-return logs"}
    for per, g in (("2012+", df), ("2022+", df[df["date"] >= "2022-01-01"])):
        out[per] = summarize(g, M, "B1", ["h", "k"], 3)
    return out


# =================================================================== E. gauge replica

def part_gauge() -> dict:
    y = pdx.yahoo()
    G = gauge_replica(y, spx_panel())
    fg = G["FG"].dropna()
    ref = []
    for d, v in REFERENCE_GAUGE.items():
        d_ = pd.Timestamp(d)
        rv = float(fg.loc[d_]) if d_ in fg.index else math.nan
        ref.append({"date": d, "reference": v, "replica": round(rv, 2), "diff": round(rv - v, 2)})
    # SPY at or below 0.90 x its 252-session closing high: how often was the replica below 20 (by episode)?
    c = pdx.ywide(y, "close")["SPY"].dropna()
    hi = c.rolling(LINES["c9_win"], min_periods=200).max()
    below = (c <= LINES["c9_frac"] * hi)
    idx = below[below].index.intersection(fg.index)
    idx = idx[idx <= FIT_END]
    e = pd.DataFrame({"g": fg.reindex(idx)}, index=idx)
    pos = c.index.get_indexer(idx)
    e["ep"] = (np.diff(np.r_[-99, pos]) > 5).cumsum()
    ep = e.groupby("ep").agg(start=("g", lambda s: f"{s.index[0]:%Y-%m-%d}"), end=("g", lambda s: f"{s.index[-1]:%Y-%m-%d}"),
                             n=("g", "size"), share_lt20=("g", lambda s: float((s < 20).mean())),
                             any_lt20=("g", lambda s: bool((s < 20).any())), min_g=("g", "min"))
    return {"reference_readings": ref, "mae": float(np.nanmean([abs(r["diff"]) for r in ref])),
            "spy_below_c9_line_closes": int(len(e)), "share_of_those_closes_with_replica_lt20": float((e["g"] < 20).mean()),
            "episodes": ep.reset_index(drop=True).to_dict("records"),
            "replica_history_start": f"{fg.index[0]:%Y-%m-%d}",
            "note": "the owner's gauge uses ~700 liquid tickers; the replica uses the 503 S&P 500 constituents "
                    "(today's list, so survivorship) for its strength and breadth legs"}


# =================================================================== main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["rates", "vix", "credit", "spy", "gauge", "all"])
    ap.add_argument("--paths", type=int, default=4000)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    res = json.load(open(OUT)) if OUT.exists() else {}
    parts = ["gauge", "spy", "vix", "credit", "rates"] if a.part == "all" else [a.part]
    for p in parts:
        t = time.time()
        res[p] = part_gauge() if p == "gauge" else globals()[f"part_{p}"](a.paths)
        res.setdefault("_meta", {})[p] = {"seconds": round(time.time() - t, 1), "paths": a.paths,
                                          "fit_end": f"{FIT_END:%Y-%m-%d}", "run_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M")}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(OUT, "w"), indent=1, default=str)
        print(f"part {p} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
