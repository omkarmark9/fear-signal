"""Shared setup for the ML family M01-M09 (levered-fund round, DEV only).

Uses the frozen engine (code/engine.py) unchanged: panel, universe, blocks, M-pool runs (first block 26), the pooled
HAR walk-forward, the Kelly frontier, the path simulator and the metric suite. Walk-forward rules (PREREG section 6):
expanding window from 2022-01-03, >= 250 training sessions, monthly refits at the close before each 21-session block,
purge + embargo 5 sessions (engine.train_mask), the model of the last refit is used until the next one. Inside each
training window the time-ordered validation block is the last 126 sessions (M01 family) or the last 10% (M02), and
the same purge + embargo separates the fitting part from the validation block (clarification, stricter).
No HOLDOUT date is ever loaded: engine.load_panel(end=DEV_END) and engine.check_window guard it.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import engine as E

FIRST_BLOCK_M = 26
ROOT = os.path.dirname(HERE)
CONFIG = os.path.join(HERE, "config.json")
DEV_OUT = os.path.join(ROOT, "results", "dev")
VAR_OUT = os.path.join(ROOT, "results", "variants")
PHI, K2, MPRIOR, BAND = 0.5, 0.118, 0.10, 0.10


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Ctx:
    pass


def setup(data_dir: str, pairs_path: str, fear_root: str | None) -> Ctx:
    c = Ctx()
    c.data_dir = data_dir
    c.panel = E.load_panel(data_dir, end=E.DEV_END, purpose="ML family DEV build")
    c.pairs = E.load_pairs(pairs_path)
    c.names = E.universe_names(c.pairs, c.panel)
    c.fmap = E.primary_funds(c.pairs, c.panel)
    c.cal = c.panel.cal
    c.n = len(c.cal)
    assert c.cal[-1] <= E.DEV_END
    c.bl = E.blocks(c.cal, "DEV")
    c.mem = E.block_universe(c.panel, c.names, c.bl)
    vix, vinfo = E.load_vix(fear_root, os.path.join(data_dir, "core.parquet"), E.DEV_END, None)
    c.vix = E.vix_on(vix, c.cal)
    c.vinfo = {k: v for k, v in vinfo.items() if k != "record"}
    c.regime = E.block_regime(c.bl, c.vix)
    c.runs = E.member_runs(c.mem, c.bl, first_block=FIRST_BLOCK_M)
    c.blp = c.bl[c.bl["block"] >= FIRST_BLOCK_M].copy()
    c.refits = E.refit_schedule(c.bl, FIRST_BLOCK_M)
    c.i_open = c.refits[0]
    c.last = c.n - 1
    w = np.zeros(c.n, bool)
    w[c.i_open::5] = True
    c.weekly = w
    m = np.zeros(c.n, bool)
    m[c.refits] = True
    c.monthly = m
    d = np.zeros(c.n, bool)
    d[c.i_open:] = True
    c.daily = d
    # wide arrays (sessions x names) of adjusted bars
    P = c.panel
    c.C = P.C[c.names].to_numpy(float)
    c.O = P.O[c.names].to_numpy(float)
    c.H = P.H[c.names].to_numpy(float)
    c.L = P.L[c.names].to_numpy(float)
    f = (P.C[c.names] / P.CR[c.names]).to_numpy(float)
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    c.Vol = P.V[c.names].to_numpy(float) / f            # split-adjusted volume (qlib $volume = volume / factor)
    with np.errstate(divide="ignore", invalid="ignore"):
        c.r = np.full_like(c.C, np.nan)
        c.r[1:] = np.log(c.C[1:] / c.C[:-1])
    c.rv = np.column_stack([E.rv_daily(c.O[:, j], c.H[:, j], c.L[:, j], c.C[:, j]) for j in range(len(c.names))])
    c.mkt = {}
    for t in ("QQQ", "SMH"):
        if P.has(t):
            cc = P.C[t].to_numpy(float)
            c.mkt[t] = {"C": cc, "rv": E.rv_daily(P.O[t].to_numpy(float), P.H[t].to_numpy(float),
                                                  P.L[t].to_numpy(float), cc)}
    return c


def har_vhat(c: Ctx) -> np.ndarray:
    """Pooled walk-forward HAR forecast (annualized variance of the next 21 sessions), engine.har_walkforward."""
    if not hasattr(c, "_har"):
        rv = pd.DataFrame(c.rv, index=c.cal, columns=c.names)
        c._har = E.har_walkforward(rv, c.refits).to_numpy(float)
    return c._har


def lagged_vix(c: Ctx) -> tuple:
    """VIX enters lagged one session (it settles after the equity close): level at t-1 and log change t-6 -> t-1."""
    v = np.full(c.n, np.nan)
    v[1:] = c.vix[:-1]
    ch5 = np.full(c.n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ch5[6:] = np.log(c.vix[5:-1] / c.vix[:-6])
    return v, ch5


def fwd_logret(c: Ctx, h: int) -> np.ndarray:
    y = np.full_like(c.C, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        y[:-h] = np.log(c.C[h:] / c.C[:-h])
    return y


def fwd_mean_rv(c: Ctx, h: int = 21) -> np.ndarray:
    s = pd.DataFrame(c.rv)
    fwd = s[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1)
    return fwd.to_numpy(float)


def to_long(c: Ctx, feats: dict, label: np.ndarray | None) -> pd.DataFrame:
    """Stack wide (sessions x names) feature arrays into a long frame with i, j (name index), features, y."""
    n, k = c.C.shape
    ii, jj = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")
    cols = {"i": ii.ravel(), "j": jj.ravel()}
    for name, a in feats.items():
        a = np.asarray(a, float)
        if a.ndim == 1:
            a = np.repeat(a[:, None], k, axis=1)
        cols[name] = a.ravel().astype(np.float32)
    if label is not None:
        cols["y"] = np.asarray(label, float).ravel()
    df = pd.DataFrame(cols)
    fcols = list(feats)
    ok = np.isfinite(df[fcols].to_numpy()).all(1)
    return df[ok].reset_index(drop=True), fcols


def walk_forward(c: Ctx, df: pd.DataFrame, fcols: list, h: int, fit_predict, name: str,
                 val_sessions: int | None = 126, val_frac: float | None = None, log_every: int = 1) -> pd.DataFrame:
    """Generic walk-forward: for each refit close r, training rows have i + h <= r - 5 (engine.train_mask) and a
    finite label; the span must be >= 250 sessions; the validation block = the last `val_sessions` sessions (or the
    last `val_frac` of the sessions) of the training rows, separated from the fitting part by the same purge + embargo.
    fit_predict(Xfit, yfit, Xval, yval, Xpred) -> (pred array, info dict). Predictions cover sessions r..next refit-1."""
    out = []
    infos = []
    has_y = np.isfinite(df["y"].to_numpy()) if "y" in df.columns else np.zeros(len(df), bool)
    I = df["i"].to_numpy()
    for k, r in enumerate(c.refits):
        nxt = c.refits[k + 1] if k + 1 < len(c.refits) else c.last + 1
        tr = E.train_mask(I, r, h) & has_y
        if not tr.any():
            continue
        span = I[tr].max() - I[tr].min() + 1
        if span < 250:
            log(f"{name} refit {r}: span {span} < 250, skipped")
            continue
        sess = np.unique(I[tr])
        nv = val_sessions if val_sessions is not None else max(1, int(round(len(sess) * val_frac)))
        v0 = sess[-nv]
        val = tr & (I >= v0)
        fit = tr & E.train_mask(I, v0, h)
        pr = (I >= r) & (I < nxt)
        t0 = time.time()
        pred, info = fit_predict(df.loc[fit, fcols].to_numpy(np.float32), df.loc[fit, "y"].to_numpy(float),
                                 df.loc[val, fcols].to_numpy(np.float32), df.loc[val, "y"].to_numpy(float),
                                 df.loc[pr, fcols].to_numpy(np.float32))
        info = dict(info)
        info.update({"refit_close": int(r), "refit_date": str(c.cal[r].date()), "n_fit": int(fit.sum()),
                     "n_val": int(val.sum()), "n_pred": int(pr.sum()), "span": int(span), "secs": round(time.time() - t0, 1)})
        infos.append(info)
        if k % log_every == 0:
            log(f"{name} refit {k + 1}/{len(c.refits)} {info}")
        o = df.loc[pr, ["i", "j"]].copy()
        if isinstance(pred, dict):
            for kk, vv in pred.items():
                o[kk] = vv
        else:
            o["pred"] = pred
        o["refit"] = r
        out.append(o)
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["i", "j", "pred", "refit"])
    res.attrs["infos"] = infos
    return res


def wide(c: Ctx, res: pd.DataFrame, col: str = "pred") -> np.ndarray:
    a = np.full(c.C.shape, np.nan)
    a[res["i"].to_numpy(int), res["j"].to_numpy(int)] = res[col].to_numpy(float)
    return a


def hgb_early_stop(model_factory, Xf, yf, Xv, yv, step=10, max_iter=1000, patience=50, classifier=False):
    """Time-ordered early stopping (PREREG M01): warm start in steps of `step` iterations on the fitting part, track
    the validation loss after each step, stop when it has not improved for `patience` iterations; the model is used as
    fitted on the fitting part at its best validation iteration (staged prediction), LightGBM's convention."""
    m = model_factory()
    m.set_params(warm_start=True, early_stopping=False, max_iter=step)
    best, best_it, it = np.inf, step, 0
    while True:
        m.fit(Xf, yf)
        it = m.n_iter_
        if classifier:
            p = m.predict_proba(Xv)
            cls = list(m.classes_)
            idx = np.array([cls.index(v) for v in yv])
            loss = float(-np.mean(np.log(np.clip(p[np.arange(len(yv)), idx], 1e-12, 1))))
        else:
            loss = float(np.mean((m.predict(Xv) - yv) ** 2))
        if loss < best - 1e-15:
            best, best_it = loss, it
        if it - best_it >= patience or it >= max_iter or m.n_iter_ < m.max_iter:
            break
        m.set_params(max_iter=min(it + step, max_iter))
    return m, best_it, best


def staged_at(m, X, n_it, proba=False):
    gen = m.staged_predict_proba(X) if proba else m.staged_predict(X)
    out = None
    for k, p in enumerate(gen, start=1):
        out = p
        if k >= n_it:
            break
    return out


# ---------------------------------------------------------------- paths, benchmarks, outputs

def run_policy(c: Ctx, target_w: np.ndarray, decision: np.ndarray, band: float, breaker_dd=None, breaker_cad="K2",
               reentry=None) -> pd.DataFrame:
    tg = {t: target_w[:, j] for j, t in enumerate(c.names) if t in c.runs}
    dc = {t: decision.copy() for t in tg}
    re = None if reentry is None else {t: reentry for t in tg}
    return E.run_paths(c.panel, c.pairs, tg, dc, c.runs, band=band, mode="frontier", fund_map=c.fmap,
                       breaker_dd=breaker_dd, breaker_cadence=breaker_cad, reentry=re)


def benchmarks(c: Ctx) -> dict:
    if not hasattr(c, "_bench"):
        st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
        fu = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 2.0)
        # T05 (200-day rule: +2x fund above the SMA200 of the adjusted close, cash below; daily, no band)
        tw = np.full(c.C.shape, np.nan)
        for j in range(len(c.names)):
            s = E.sma(c.C[:, j], 200)
            ok = np.isfinite(s) & np.isfinite(c.C[:, j])
            tw[ok, j] = np.where(c.C[ok, j] > s[ok], 2.0, 0.0)
        t05 = run_policy(c, tw, c.daily, 0.0)
        c._bench = {"stock": st, "fund": fu, "T05": t05}
    return c._bench


def summarize(c: Ctx, vid: str, daily: pd.DataFrame) -> dict:
    b = benchmarks(c)
    s = E.path_summary(daily, b["stock"], c.blp, c.regime, bench_fund=b["fund"])
    s.pop("_blocks", None)
    t5 = E.path_summary(daily, b["T05"], c.blp, c.regime)
    s["excess_vs_T05_annual"] = t5["excess_annual"]
    s["excess_vs_T05_t"] = t5["excess_t"]
    s["T05_annual_log_growth"] = t5["bench_annual_log_growth"]
    s["names"] = int(daily["ticker"].nunique())
    s["mean_exposure"] = float(daily["e_held"].mean())
    s["share_sessions_fund_held"] = float((daily["e_held"] > 1 + 1e-9).mean())
    s["share_sessions_cash_only"] = float((daily["e_held"] < 1e-9).mean())
    named = {}
    for u in ("MU", "NVDA", "TSM", "ALAB", "CRDO", "CBRS"):
        d1 = daily[daily["ticker"] == u]
        if d1.empty:
            named[u] = "not in the M pool"
            continue
        s1 = b["stock"][b["stock"]["ticker"] == u]
        yrs = len(d1) / E.TRADING_DAYS
        named[u] = {"sessions": int(len(d1)), "log_growth_per_year": float(d1["lr"].sum() / yrs),
                    "hold_stock_per_year": float(s1["lr"].sum() / yrs), "mean_exposure": float(d1["e_held"].mean()),
                    "share_fund_sessions_synthetic": float(d1.loc[d1["e_held"] > 1, "fund_synth"].mean())
                    if (d1["e_held"] > 1).any() else None}
    s["named"] = named
    return s


def write_outputs(c: Ctx, vid: str, daily: pd.DataFrame, summary: dict, frames: dict, meta: dict, extra: dict | None = None):
    d = os.path.join(DEV_OUT, vid)
    os.makedirs(d, exist_ok=True)
    daily.to_parquet(os.path.join(d, "daily_returns.parquet"), index=False)
    rec = {"variant_id": vid, "window": "DEV", "pool": "M", "first_block": FIRST_BLOCK_M,
           "first_session": str(c.cal[int(c.blp["s"].iloc[0])].date()), "full_blocks": int(c.blp["full"].sum()),
           "vix_source": c.vinfo.get("source"), "summary": summary}
    if extra:
        rec.update(extra)
    with open(os.path.join(d, "summary.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    line = (f"{vid}: names {summary.get('names')}, full blocks {summary.get('blocks')}, log growth/yr "
            f"{summary['annual_log_growth']:.4f} vs hold stock {summary['bench_annual_log_growth']:.4f} "
            f"(excess {summary['excess_annual']:.4f}, block t {summary['excess_t']:.2f}, IR {summary['ir']:.2f}); "
            f"vs T05 {summary['excess_vs_T05_annual']:.4f} (t {summary['excess_vs_T05_t']:.2f}); mean exposure "
            f"{summary['mean_exposure']:.3f}; fund held {summary['share_sessions_fund_held']:.3f} of sessions")
    if extra and "kill" in extra:
        line += f"; kill rule: {extra['kill'].get('verdict')}"
    with open(os.path.join(d, "summary.txt"), "w") as fh:
        fh.write(line + "\n")
    if frames:
        E.write_variant(VAR_OUT, vid, frames, meta, c.cal, CONFIG)
    log(line)
    return line


def targets_frame(c: Ctx, vid: str, target_w: np.ndarray, decision: np.ndarray, m_hat=None, v_hat=None) -> pd.DataFrame:
    rows = []
    for j, t in enumerate(c.names):
        if t not in c.runs:
            continue
        ii = np.arange(c.i_open, c.n)
        ok = np.isfinite(target_w[ii, j])
        ii = ii[ok]
        df = pd.DataFrame({"variant_id": vid, "date": c.cal[ii], "ticker": t, "target": target_w[ii, j],
                           "decision": decision[ii].astype(bool), "mode": "frontier", "window": "DEV"})
        if m_hat is not None:
            df["m_hat"] = m_hat[ii, j]
        if v_hat is not None:
            df["v_hat"] = v_hat[ii, j]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def forecasts_frame(c: Ctx, vid: str, mu: np.ndarray, var: np.ndarray, h: int) -> pd.DataFrame:
    ii, jj = np.nonzero(np.isfinite(mu) | np.isfinite(var))
    keep = ii >= c.i_open
    ii, jj = ii[keep], jj[keep]
    return pd.DataFrame({"variant_id": vid, "date": c.cal[ii], "ticker": np.array(c.names)[jj], "horizon": int(h),
                         "mu_hat": mu[ii, jj], "var_hat": var[ii, jj]})


def block_bootstrap_ci(c: Ctx, num_by_i: pd.Series, den_by_i: pd.Series, n_boot=1000, q=(0.05, 0.95), seed=E.SEED):
    """R^2 = 1 - sum SSE / sum SST with 21-session blocks of decision sessions resampled (pooled, circular)."""
    i = np.array(sorted(set(num_by_i.index) & set(den_by_i.index)))
    a, b = num_by_i.reindex(i).to_numpy(), den_by_i.reindex(i).to_numpy()
    nb = max(1, int(math.ceil(len(i) / 21)))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        st = rng.integers(0, len(i), nb)
        idx = (st[:, None] + np.arange(21)[None, :]).ravel() % len(i)
        out.append(1 - a[idx].sum() / b[idx].sum())
    return [float(np.quantile(out, q[0])), float(np.quantile(out, q[1]))]


def r2_kill(c: Ctx, mu: np.ndarray, h: int) -> dict:
    """Pooled out-of-sample R^2 of the h-session log-return forecast against the zero forecast, on every
    (session, member-run name) from the pool's opening close whose label ends inside DEV."""
    y = fwd_logret(c, h)
    ok = np.isfinite(mu) & np.isfinite(y)
    ok[:c.i_open] = False
    ii, jj = np.nonzero(ok)
    e2 = (y[ii, jj] - mu[ii, jj]) ** 2
    y2 = y[ii, jj] ** 2
    sse = pd.Series(e2).groupby(ii).sum()
    sst = pd.Series(y2).groupby(ii).sum()
    r2 = float(1 - e2.sum() / y2.sum())
    ci = block_bootstrap_ci(c, sse, sst)
    corr = float(np.corrcoef(mu[ii, jj], y[ii, jj])[0, 1])
    return {"oos_r2_vs_zero": r2, "boot90": ci, "n": int(len(ii)), "corr_forecast_label": corr,
            "verdict": "KILLED (R^2 <= 0)" if r2 <= 0 else "passes R^2 > 0"}
