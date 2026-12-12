"""Walk-forward evaluation of the P model on the owner's exit event (research/edge/PREREG_P.md).

For each origin session t0 (every STEP-th session) and each eligible name: S0 = close of t0, the trade
starts the next session, target 1.20*S0 (session high), stop = a close below 0.85*S0, time exit at the
last session before the next earnings report (capped at HMAX). Forecast probabilities come from the
batched engine with parameters fitted on data through the last session before the origin's year; the
realized outcome comes from the actual bars. Scores: categorical log score and Brier over
{target, stop, time}.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, pmodel, simbatch
from .qmodel import gbm_exit as _gbm_exit


def qmodel_gbm(sd, mu_log, H, rng, n_paths):
    """B1 paths: lognormal closes at daily sd with per-session log drift mu_log (expected gross return)."""
    return _gbm_exit(sd, mu_log, H, rng, UP, DN, n_paths)

HMAX = 63
STEP = 5
MIN_HIST = 250
LAMBDA = 0.05          # equity risk premium per year (fixed prior, not fitted)
BETA_PRIOR_SD = 0.5
UP, DN = 1.20, 0.85
S2_CAP = 50.0          # simulated variance cap, x the name's long-run target (Amendment A1; never binds on 2022-24 data)


@dataclass
class YearFit:
    kind: str
    params: pmodel.VolParams
    s2: np.ndarray          # filtered variance [T+1, N] under these params
    pools: dict
    xs: np.ndarray
    beta: dict
    q: np.ndarray = None    # long-run component [T+1, N] (cgarchx)


def sessions_index(p: pmodel.Panel) -> pd.DatetimeIndex:
    return p.dates


def betas(p: pmodel.Panel, spy_r: pd.Series, fit_start, fit_end) -> dict:
    """Vasicek-shrunk OLS betas vs SPY on non-earnings fit-window days (prior mean 1, sd BETA_PRIOR_SD); the OLS beta
    when its sampling variance is zero or not finite (an exact fit; A10)."""
    m = spy_r.reindex(p.dates).to_numpy()
    tmask = (p.dates >= fit_start) & (p.dates <= fit_end)
    out = {}
    for j, nm in enumerate(p.names):
        ok = tmask & np.isfinite(p.r[:, j]) & np.isfinite(m) & ~p.earn[:, j]
        if ok.sum() < 60:
            out[nm] = 1.0
            continue
        x, y = m[ok], p.r[ok, j]
        vx = np.var(x)
        bh = np.cov(x, y, bias=True)[0, 1] / vx
        resid = y - y.mean() - bh * (x - x.mean())
        se2 = np.var(resid) / (vx * ok.sum())
        if not np.isfinite(se2) or se2 <= 0:
            # Amendment A10 (EX5): an exact fit (SPY on itself: zero residual) has infinite precision, so the shrunk
            # beta is the OLS beta; the formula below gave inf/inf = nan, and B1 and K1 then forecast SPY's 2024 exits
            # at (0, 0, 1) in results/evalb_rows.csv. A beta whose sampling variance is positive and finite is
            # unchanged.
            out[nm] = float(bh)
            continue
        prec = 1 / se2 + 1 / BETA_PRIOR_SD ** 2
        out[nm] = float((bh / se2 + 1.0 / BETA_PRIOR_SD ** 2) / prec)
    return out


def fit_year(p: pmodel.Panel, kind: str, fit_end: pd.Timestamp, spy_r: pd.Series,
             fit_start=data.FIT_START) -> YearFit:
    vp = pmodel.fit(p, kind, fit_start, fit_end)
    tg = np.array([vp.target[n] for n in p.names])
    ra = np.array([vp.rv_ratio[n] for n in p.names])
    s2, q = pmodel.filter_variance(p, kind, vp.a, vp.g, vp.b, tg, ra, None, vp.rho, vp.phi, return_q=True)
    pools = pmodel.standardized_pool(p, s2, fit_start, fit_end)
    xs = np.concatenate([pools[n] for n in p.names if len(pools[n]) >= 100])
    return YearFit(kind, vp, s2, pools, xs, betas(p, spy_r, fit_start, fit_end), q)


def intercept(vp: pmodel.VolParams, name: str) -> float:
    return float(pmodel.intercept(vp.kind, vp.a, vp.g, vp.b, np.array([vp.target[name]]),
                                  np.array([vp.rv_ratio[name]]), vp.rho)[0])


def horizon_for(t0: pd.Timestamp, name: str, cal: pd.DataFrame, sessions: pd.DatetimeIndex) -> int:
    """Sessions from t0+1 through the last session before the next report (BMO: the session before the
    report day; AMC: the report day), capped at HMAX; 0 if that exit session is t0 or earlier."""
    i0 = sessions.get_loc(t0)
    # A report dated on the origin session counts unless it was before the open (its reaction is then
    # already in the origin close): an after-close or untimed report that day gives H = 0 (Amendment A1).
    on_t0 = (cal["report_date"] == t0) & (cal["timing"] != "am")
    c = cal[(cal["ticker"] == name) & ((cal["report_date"] > t0) | on_t0)].sort_values("report_date")
    if c.empty:
        return HMAX
    r = c.iloc[0]
    k = sessions.searchsorted(r["report_date"])          # index of the report day (or next session)
    exit_i = k if (r["timing"] == "pm" and k < len(sessions) and sessions[k] == r["report_date"]) else k - 1
    return int(min(max(exit_i - i0, 0), HMAX))


SEED = 20261211
SIGMA_WINDOW = 126          # model 1's robust scale window (sessions, origin included, next session excluded)
MAD_TO_SIGMA = 1.4826


def sigma_mad(p: pmodel.Panel, i0: int, j: int) -> float:
    r = p.r[max(0, i0 - SIGMA_WINDOW + 1): i0 + 1, j]
    r = r[np.isfinite(r)]
    if len(r) < SIGMA_WINDOW:
        return np.nan
    return float(MAD_TO_SIGMA * np.median(np.abs(r)))


def trailing_vol(p: pmodel.Panel, i0: int, j: int, n: int = 63) -> float:
    """B1's daily volatility: std of the prior n close-to-close log returns, own-earnings days excluded."""
    r = p.r[max(0, i0 - n + 1): i0 + 1, j]
    e = p.earn[max(0, i0 - n + 1): i0 + 1, j]
    r = r[np.isfinite(r) & ~e]
    return float(np.std(r, ddof=1)) if len(r) >= 20 else np.nan


def realized(p: pmodel.Panel, j: int, i0: int, H: int, opens, highs, closes):
    s0 = closes[i0, j]
    for k in range(1, H + 1):
        o, h, c = opens[i0 + k, j], highs[i0 + k, j], closes[i0 + k, j]
        if not np.isfinite(c):
            return None
        if o >= UP * s0:
            return 0, k, o / s0 - 1
        if h >= UP * s0:
            return 0, k, UP - 1
        if c <= DN * s0:
            return 1, k, c / s0 - 1
    return 2, H, closes[i0 + H, j] / s0 - 1


def run(p: pmodel.Panel, opens, highs, closes, fits: dict, origins: list, cal: pd.DataFrame, rf: pd.Series,
        w_xs: float, n_paths: int, seed: int, last_exit: pd.Timestamp) -> pd.DataFrame:
    """fits: {year: YearFit} (fit through the last session before that year). Returns one row per forecast."""
    rows = []
    sessions = p.dates
    for t0 in origins:
        i0 = sessions.get_loc(t0)
        yf = fits[t0.year]
        bp_names, js, Hs, w, s2_0, mu, q0, rat = [], [], [], [], [], [], [], []
        for j, nm in enumerate(p.names):
            hist = np.isfinite(p.r[: i0 + 1, j]).sum()
            if hist < MIN_HIST or len(yf.pools.get(nm, [])) < 100 or not np.isfinite(closes[i0, j]):
                continue
            H = horizon_for(t0, nm, cal, sessions)
            if H < 1 or i0 + H >= len(sessions) or sessions[i0 + H] > last_exit:
                continue
            bp_names.append(nm)
            js.append(j)
            Hs.append(H)
            w.append(intercept(yf.params, nm))
            s2_0.append(yf.s2[i0 + 1, j])
            q0.append(yf.q[i0 + 1, j] if yf.q is not None else yf.s2[i0 + 1, j])
            rat.append(yf.params.rv_ratio[nm])
            r_f = float(rf.asof(t0)) / 100.0 if len(rf) else 0.04
            mu.append(np.log1p(r_f + yf.beta[nm] * LAMBDA) / 252.0)
        if not js:
            continue
        own = [yf.pools[nm] for nm in bp_names]
        bp = simbatch.BatchPools.build(own, yf.xs, w_xs)
        J = len(js)
        jj = np.repeat(np.arange(J), n_paths)
        rng = np.random.default_rng([seed, int(t0.strftime("%Y%m%d"))])
        et, ed, rr, _, low1 = simbatch.simulate_batch(
            bp, jj, yf.kind, yf.params.a, yf.params.g, yf.params.b,
            np.repeat(w, n_paths), np.repeat(s2_0, n_paths), np.repeat(mu, n_paths),
            np.repeat(Hs, n_paths), rng, UP, DN, rho=yf.params.rho, phi=yf.params.phi,
            q_0=np.repeat(q0, n_paths), ratio=np.repeat(rat, n_paths), return_low1=True,
            s2_cap=np.repeat([S2_CAP * yf.params.target[nm] for nm in bp_names], n_paths))
        et = et.reshape(J, n_paths)
        rr = rr.reshape(J, n_paths)
        low1 = low1.reshape(J, n_paths)
        # B1 on the same name-origins (independent stream)
        sd_b1 = np.array([trailing_vol(p, i0, j) for j in js])
        okb = np.isfinite(sd_b1)
        pb1 = np.full((J, 3), np.nan)
        if okb.any():
            pb, _ = qmodel_gbm(sd_b1[okb], np.array(mu)[okb], np.array(Hs)[okb],
                               np.random.default_rng([seed, int(t0.strftime("%Y%m%d")), 1]), n_paths)
            pb1[okb] = pb
        for q, (nm, j, H) in enumerate(zip(bp_names, js, Hs)):
            out = realized(p, j, i0, H, opens, highs, closes)
            if out is None:
                continue
            o_type, o_day, o_ret = out
            pt = [(et[q] == k).mean() for k in range(3)]
            sm = sigma_mad(p, i0, j)
            lo_next = opens[i0 + 1, j] * np.exp(p.dn[i0 + 1, j]) if i0 + 1 < len(sessions) else np.nan
            x3 = (np.log(closes[i0, j] / lo_next) >= 3 * sm) if np.isfinite(sm) and np.isfinite(lo_next) else np.nan
            rows.append({"date": t0, "name": nm, "H": H, "p_target": pt[0], "p_stop": pt[1], "p_time": pt[2],
                         "e_ret": float(rr[q].mean()), "e_ret_stop": float(rr[q][et[q] == 1].mean()) if (et[q] == 1).any() else np.nan,
                         "p_le25": float((rr[q] <= -0.25).mean()), "e_days": float(ed.reshape(J, n_paths)[q].mean()),
                         "sigma_ann": float(np.sqrt(252 * s2_0[q])), "beta": yf.beta[nm],
                         "b1_target": pb1[q, 0], "b1_stop": pb1[q, 1], "b1_time": pb1[q, 2],
                         "sig_mad": sm, "p_x3": float((low1[q] <= np.exp(-3 * sm)).mean()) if np.isfinite(sm) else np.nan,
                         "x3": x3, "outcome": int(o_type), "out_day": int(o_day), "out_ret": float(o_ret)})
    return pd.DataFrame(rows)


def scores(df: pd.DataFrame, floor: float = 1e-4) -> pd.DataFrame:
    P = df[["p_target", "p_stop", "p_time"]].to_numpy()
    P = np.clip(P, floor, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y = np.eye(3)[df["outcome"].to_numpy()]
    df = df.copy()
    df["logscore"] = np.log(np.sum(P * y, axis=1))
    df["brier"] = np.sum((P - y) ** 2, axis=1)
    return df


# ------------------------------------------------------------------ Amendment A10: A4's section 8 read, restated

RESULTS = Path(__file__).resolve().parent / "results"
LABEL_2026 = "seen data; not used for any choice"
CHOICE_END = pd.Timestamp("2025-12-31")     # PREREG_P.md: a P-model variant may be chosen on data through this date


def _ep_stats(eps: list) -> dict:
    """Section 10's statistic over episode first days: n, mean, t, and the same without the most influential one."""
    x = np.array([e["d"] for e in eps], float)
    out = {"n": int(len(x))}
    if len(x):
        out["mean"] = float(x.mean())
    if len(x) >= 2:
        sd = x.std(ddof=1)
        out["t"] = float(x.mean() / (sd / np.sqrt(len(x)))) if sd > 0 else float("nan")
        i = int(np.argmax(np.abs(x - x.mean())))
        xr = np.delete(x, i)
        out.update(most_influential=eps[i]["date"], d_most_influential=float(x[i]),
                   mean_without_most_influential=float(xr.mean()))
        if len(xr) >= 2 and xr.std(ddof=1) > 0:
            out["t_without_most_influential"] = float(xr.mean() / (xr.std(ddof=1) / np.sqrt(len(xr))))
    return out


def _a4_read(df: pd.DataFrame, vix: pd.Series, m: str) -> dict:
    """A4's two statistics of model m ('b1' or 'k1') minus B0_IV on the rows given, computed by evalb.summarize: pooled
    over all dates (the per-date mean over underlyings; moving-block bootstrap SE, block 63) and over the selloff-
    episode first days of `vix` inside the rows' date range (d_e = mean over the day's underlyings)."""
    from . import evalb
    if df.empty:
        return {"n_rows": 0}
    s = evalb.summarize(df, vix)
    eps = [{"date": e["date"], "n_names": e["n_names"], "d": e[f"d_{m}"]} for e in s["episodes"]["episodes"]]
    ep = _ep_stats(eps)
    ep["by_episode"] = {e["date"]: {"n_names": e["n_names"], "d": e["d"]} for e in eps}
    return {"n_rows": s["n_rows"], "pooled_all_dates": s["pooled"][f"{m}_minus_iv"], "episodes": ep}


def _a4_split(d: pd.DataFrame, eps: list, m: str) -> dict:
    """MISSED-2's split of model m minus B0_IV (log score, per row): SPY, whose B0_IV reads VIX3M (a 3-month index),
    apart from the rows whose B0_IV reads a 30-day index at 26..63-session horizons (QQQ, SMH, the single names); on
    the selloff-episode first days `eps`, by underlying, and on the other dates."""
    from . import evalb
    d = d.dropna(subset=[f"{m}_target", "iv_target"])
    y = d["outcome"].to_numpy()
    x = pd.Series(evalb.logscore3(d[[f"{m}_target", f"{m}_stop", f"{m}_time"]].to_numpy(float), y)
                  - evalb.logscore3(d[["iv_target", "iv_stop", "iv_time"]].to_numpy(float), y), index=d.index)
    kind = pd.Series(np.where(d["name"] == "SPY", "SPY (B0_IV on VIX3M)", "30-day index rows"), index=d.index)
    on = d["date"].isin(pd.DatetimeIndex(eps))

    def agg(mask, by):
        g = x[mask].groupby(by[mask])
        return {str(k): {"n": int(v.count()), "mean": float(v.mean())} for k, v in g}
    return {"episode_first_days": {"n_days": int(d.loc[on, "date"].nunique()), "n_rows": int(on.sum()),
                                   "days": [f"{t:%Y-%m-%d}" for t in sorted(d.loc[on, "date"].unique())],
                                   "by_index": agg(on, kind), "by_name": agg(on, d["name"]),
                                   "outcomes": {k: int((d.loc[on, "outcome"] == i).sum())
                                                for i, k in enumerate(("target", "stop", "time"))}},
            "other_dates": {"n_rows": int((~on).sum()), "by_index": agg(~on, kind)}}


def _spy_beta_record(p: pmodel.Panel, spy_r: pd.Series, fit_end: pd.Timestamp) -> dict:
    """SPY's OLS beta on itself and its sampling variance (betas()'s steps), for the record."""
    m = spy_r.reindex(p.dates).to_numpy()
    j = list(p.names).index("SPY")
    ok = (p.dates >= data.FIT_START) & (p.dates <= fit_end) & np.isfinite(p.r[:, j]) & np.isfinite(m) & ~p.earn[:, j]
    x, y = m[ok], p.r[ok, j]
    bh = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    resid = y - y.mean() - bh * (x - x.mean())
    return {"fit_end": f"{fit_end:%Y-%m-%d}", "ols_beta": float(bh), "se2": float(np.var(resid) / (np.var(x) * ok.sum())),
            "beta_used": float(betas(p, spy_r, data.FIT_START, fit_end)["SPY"])}


def _a4_spy_b1(df: pd.DataFrame, p: pmodel.Panel, spy_r: pd.Series) -> tuple[pd.DataFrame, dict]:
    """SPY's B1 odds drawn exactly as evalb.main draws them, with the betas of the fixed betas(): SPY is the first
    underlying of every origin's batch and qmodel.gbm_exit draws name by name, so SPY alone with
    default_rng([SEED, yyyymmdd, 9]) reproduces its draws. Every SPY row whose beta was finite (2023, 2025, 2026) is
    redrawn as a check against the logged odds and B1 vol; the 2024 rows (beta NaN as logged) get the fixed beta.
    Returns (the rows with SPY's 2024 B1 odds replaced, the record)."""
    from . import evalb
    rf = data.fred("DTB3")
    j = list(p.names).index("SPY")
    years = sorted(int(y) for y in df["date"].dt.year.unique())
    fit_ends = {y: p.dates[p.dates <= pd.Timestamp(f"{y - 1}-12-31")][-1] for y in years}
    rec = {"spy_beta_by_fit": {str(y): _spy_beta_record(p, spy_r, fit_ends[y]) for y in years}}
    beta = {y: rec["spy_beta_by_fit"][str(y)]["beta_used"] for y in years}
    cols = ["b1_target", "b1_stop", "b1_time"]
    fixed = df.copy()
    n_chk = n_ok = n_vol_ok = 0
    worst = 0.0
    for i in df.index[(df["name"] == "SPY").to_numpy()]:
        t0 = df.at[i, "date"]
        i0 = p.dates.get_loc(t0)
        sd = trailing_vol(p, i0, j)
        mu = np.log1p(float(rf.asof(t0)) / 100.0 + beta[t0.year] * LAMBDA) / 252.0
        pb, _ = qmodel_gbm(np.array([sd]), np.array([mu]), np.array([int(df.at[i, "H"])]),
                           np.random.default_rng([SEED, int(f"{t0:%Y%m%d}"), 9]), evalb.N_PATHS)
        n_vol_ok += int(float(f"{sd * np.sqrt(252):.6g}") == float(df.at[i, "b1_vol"]))
        if t0.year == 2024:
            fixed.loc[i, cols] = pb[0]
            continue
        n_chk += 1
        diff = max(abs(float(f"{v:.6g}") - float(df.at[i, c])) for v, c in zip(pb[0], cols))
        worst = max(worst, diff)
        n_ok += int(diff == 0.0)
    n_spy = int((df["name"] == "SPY").sum())
    rec["check"] = {"spy_rows_redrawn_with_their_logged_beta": n_chk, "odds_reproduced_exactly_at_6_digits": n_ok,
                    "max_abs_difference": worst, "b1_vol_reproduced_at_6_digits": f"{n_vol_ok}/{n_spy}"}
    bad = (df["name"] == "SPY") & (df["date"].dt.year == 2024)
    rec["spy2024_redrawn"] = {"rows": int(bad.sum()), "beta": beta.get(2024),
                              "mean_odds": {c: float(fixed.loc[bad, c].mean()) for c in cols}}
    return fixed, rec


def restate_a4(out_dir: Path | None = None) -> dict:
    """Amendment A10 (EX5, MISSED-2): A4's section 8 read restated from the logged rows (results/evalb_rows.csv).

    The defect: betas() gave SPY a NaN beta in the 2024 fit (SPY on itself: zero residual), so B1 and K1 forecast all
    252 SPY origins of 2024 at (0, 0, 1); all were time exits, which handed both a near-zero loss there. Restated rows:
    B1's 252 rows redrawn with the fixed beta and evalb's own seeds (exact; checked on SPY's other rows); K1's dropped
    (redrawing them needs the 2024 K1 fit, which is not kept, and each origin's whole batch); and a common sample with
    both dropped. Episode first days two ways: A4's (FRED VIXCLS as stored, non-session dates included) and section
    10's as A10 implements it (scoreedge.vix_closes: NYSE sessions only, cut at 2026-11-27). Only logged evaluation
    rows enter (scheduled exits on or before 2026-11-27); nothing is fitted or chosen. Rows from 2026 are seen data,
    not used for any choice. Writes results/a4_restated.json and results/a4_restated.md."""
    from . import evalb, evalrun, scoreedge
    out_dir = Path(out_dir) if out_dir is not None else RESULTS
    df = pd.read_csv(RESULTS / "evalb_rows.csv", parse_dates=["date"])
    pub = json.load(open(RESULTS / "evalb_summary.json"))
    bad = ((df["name"] == "SPY") & (df["date"].dt.year == 2024)).to_numpy()
    names = evalrun.universe()
    p, spy_r, *_ = evalrun.load(sorted(set(names) | set(evalb.ETFS)), evalb.LAST_EXIT)
    fixed, sim = _a4_spy_b1(df, p, spy_r)
    pos = p.dates.get_indexer(df["date"])
    ex_sched = pd.Series([p.dates[i + h] if 0 <= i and i + h < len(p.dates) else pd.NaT
                          for i, h in zip(pos, df["H"])], index=df.index)
    assert bool((ex_sched <= evalb.LAST_EXIT).all()), "a logged row exits after 2026-11-27"
    t25 = ex_sched <= CHOICE_END                  # scheduled exit on or before 2025-12-31 (index of df and fixed)
    vix_a4 = data.fred("VIXCLS")
    vix_a4 = vix_a4[vix_a4.index <= evalb.LAST_EXIT]
    vix_s, vinfo = scoreedge.vix_closes(cutoff=evalb.LAST_EXIT, refresh=False)
    rep = evalb.summarize(df, vix_a4)
    same = all(abs(rep["pooled"][k][f] - pub["pooled"][k][f]) < 1e-12 for k in pub["pooled"] for f in ("mean", "se", "t")) \
        and all(abs(rep["episodes"][k][f] - pub["episodes"][k][f]) < 1e-12 for k in ("b1_minus_iv", "k1_minus_iv")
                for f in ("mean", "t", "t_without_most_influential"))
    lo, hi = df["date"].min(), df["date"].max()
    ep_dates = {"a4": [f"{d:%Y-%m-%d}" for d in evalb.selloff_episodes(vix_a4, lo, hi)],
                "sessions_only": [f"{d:%Y-%m-%d}" for d in evalb.selloff_episodes(vix_s, lo, hi)]}
    ep_dates["moved"] = {"a4_only": sorted(set(ep_dates["a4"]) - set(ep_dates["sessions_only"])),
                         "sessions_only_only": sorted(set(ep_dates["sessions_only"]) - set(ep_dates["a4"]))}
    samples = {"b1": (fixed, "SPY's 2024 rows redrawn with the fixed beta (same seeds)"),
               "k1": (df[~bad], "SPY's 2024 rows dropped (not redrawn: the 2024 K1 fit is not kept)")}
    common = df[~bad]
    years = sorted(int(y) for y in df["date"].dt.year.unique())
    restated = {}
    for vk, vix in (("episodes_sessions_only", vix_s), ("episodes_as_a4", vix_a4)):
        r = {}
        for m, (rows, how) in samples.items():
            r[f"{m}_minus_iv"] = {
                "rows": how, **_a4_read(rows, vix, m),
                "by_year": {str(y): dict(_a4_read(rows[rows["date"].dt.year == y], vix, m),
                                         **({"label": LABEL_2026} if y == 2026 else {})) for y in years},
                "exits_through_2025": _a4_read(rows[t25.loc[rows.index].to_numpy()], vix, m)}
            r[f"{m}_minus_iv_common_sample"] = _a4_read(common, vix, m)
        restated[vk] = r
    split = {}
    for vk, vix in (("episodes_sessions_only", vix_s), ("episodes_as_a4", vix_a4)):
        eps = evalb.selloff_episodes(vix[vix.index <= CHOICE_END], pd.Timestamp("2023-01-03"), CHOICE_END)
        split[vk] = {"b1_spy2024_redrawn": _a4_split(fixed[t25.to_numpy()], eps, "b1"),
                     "b1_spy2024_dropped": _a4_split(df[t25.to_numpy() & ~bad], eps, "b1"),
                     "k1_spy2024_dropped": _a4_split(df[t25.to_numpy() & ~bad], eps, "k1")}
    out = {"amendment": "A10", "dated": "2026-12-11", "items": ["EX5", "MISSED-2"],
           "source": "research/edge/results/evalb_rows.csv (A4's logged rows; scheduled exits on or before 2026-11-27)",
           "origin_dates": [f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}"], "n_rows": int(len(df)),
           "code": "research/edge/evalp.py restate_a4 (python -m research.edge.evalp --restate-a4)",
           "defect": {"rows": int(bad.sum()),
                      "b1_at_0_0_1": int((df.loc[bad, "b1_time"] == 1).sum()),
                      "k1_at_0_0_1": int((df.loc[bad, "k1_time"] == 1).sum()),
                      "outcomes": {k: int((df.loc[bad, "outcome"] == i).sum()) for i, k in enumerate(("target", "stop", "time"))}},
           "redraw": sim, "labels": {"2026": LABEL_2026, "pooled": "pooled over all dates"},
           "published": {"pooled_all_dates": pub["pooled"],
                         "episodes": {k: v for k, v in pub["episodes"].items() if k != "episodes"}},
           "reproduced_from_rows": {"matches_published": bool(same), "pooled_all_dates": rep["pooled"],
                                    "episodes": {k: v for k, v in rep["episodes"].items() if k != "episodes"}},
           "episode_first_days": ep_dates, "vix_sessions_only_source": vinfo,
           "restated": restated, "missed2_split_2023_2025": split}
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_dir / "a4_restated.json", "w"), indent=1, default=float)
    (out_dir / "a4_restated.md").write_text(_a4_markdown(out))
    return out


def _f(x, nd=4):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _ft(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.2f}"


def _a4_markdown(o: dict) -> str:
    """results/a4_restated.md from the record."""
    R = o["restated"]["episodes_sessions_only"]
    A = o["restated"]["episodes_as_a4"]
    pub = o["published"]
    L = ["# A4's section 8 read, restated (Amendment A10, 2026-12-11)", "",
         "Source: `research/edge/results/evalb_rows.csv`, the rows A4 logged (scheduled exits on or before 2026-11-27). "
         "Code: `research/edge/evalp.py` (`restate_a4`). Full numbers: `a4_restated.json`. Nothing here is fitted or "
         "chosen; the rows from 2026 are seen data; not used for any choice.", "",
         "## What was wrong", "",
         f"`evalp.betas` gave SPY a NaN beta in the 2024 walk-forward fit (fit end "
         f"{o['redraw']['spy_beta_by_fit']['2024']['fit_end']}): SPY regressed on itself has zero residual, so the "
         "shrinkage formula was inf/inf. B1 and K1 then forecast all "
         f"{o['defect']['rows']} SPY origins of 2024 at (0, 0, 1) (B1: {o['defect']['b1_at_0_0_1']}, K1: "
         f"{o['defect']['k1_at_0_0_1']} rows). All {o['defect']['outcomes']['time']} were time exits, so both models "
         "scored almost no loss there, a free advantage over B0_IV. A10 returns the OLS beta when its sampling variance "
         "is zero or not finite (SPY: 1.0); a beta whose sampling variance is positive and finite is unchanged, and the "
         "production fit's betas (SPY 1.0) are unchanged, so no live forecast changes.", "",
         "## Restated rows", "",
         f"* B1: SPY's {o['redraw']['spy2024_redrawn']['rows']} rows of 2024 are redrawn with the fixed beta "
         f"({o['redraw']['spy2024_redrawn']['beta']:.4f}) and evalb's own seeds. The same redraw reproduces "
         f"{o['redraw']['check']['odds_reproduced_exactly_at_6_digits']} of the "
         f"{o['redraw']['check']['spy_rows_redrawn_with_their_logged_beta']} other SPY rows exactly at the file's six "
         f"digits (largest difference {o['redraw']['check']['max_abs_difference']:.2g}).",
         "* K1: redrawing needs the 2024 K1 fit, which is not kept, and each origin's whole batch, so SPY's 2024 rows "
         "are dropped for K1 (not redrawn).",
         "* Common sample: both models with SPY's 2024 rows dropped.",
         "* Episode first days: A4 read FRED VIXCLS as stored, which carries non-session dates; section 10 counts NYSE "
         "sessions (A10's `scoreedge.vix_closes`, cut at 2026-11-27). In this window that moves "
         + ", ".join(f"{a} to {b}" for a, b in zip(o["episode_first_days"]["moved"]["a4_only"],
                                                    o["episode_first_days"]["moved"]["sessions_only_only"]))
         + ". The tables use the session dates; A4's dates are in the JSON (`episodes_as_a4`).", "",
         "## Pooled over all dates", "",
         "Mean over dates of the per-date mean log-score difference (model minus B0_IV), moving-block bootstrap SE "
         f"(block 63). Origin dates {o['origin_dates'][0]} to {o['origin_dates'][1]}; the 2026 dates are seen data; "
         "not used for any choice.", "",
         "| | A4 as published | restated | common sample (SPY 2024 dropped) |", "|---|---|---|---|"]
    for m, nm in (("b1", "B1 - IV"), ("k1", "K1 - IV")):
        P, Q, C = pub["pooled_all_dates"][f"{m}_minus_iv"], R[f"{m}_minus_iv"]["pooled_all_dates"], \
            R[f"{m}_minus_iv_common_sample"]["pooled_all_dates"]
        L.append(f"| {nm} | {_f(P['mean'])} (t {_ft(P['t'])}, {P['n_dates']} dates) | {_f(Q['mean'])} (t {_ft(Q['t'])}, "
                 f"{Q['n_dates']} dates) | {_f(C['mean'])} (t {_ft(C['t'])}, {C['n_dates']} dates) |")
    L += ["", "## By year (pooled over the year's dates)", "", "| year | B1 - IV | K1 - IV | |", "|---|---|---|---|"]
    for y, b in R["b1_minus_iv"]["by_year"].items():
        k = R["k1_minus_iv"]["by_year"][y]
        pb, pk = b.get("pooled_all_dates", {}), k.get("pooled_all_dates", {})
        L.append(f"| {y} | {_f(pb.get('mean'))} (t {_ft(pb.get('t'))}, {pb.get('n_dates', 0)} dates) | "
                 f"{_f(pk.get('mean'))} (t {_ft(pk.get('t'))}, {pk.get('n_dates', 0)} dates) | {b.get('label', '')} |")
    L += ["", "## Selloff-episode first days", "",
          "Section 10's statistic: d_e = mean over the day's underlyings; mean and t over episodes, and without the "
          "most influential episode.", "",
          "| | episodes | n | mean | t | without the most influential (date): mean, t |", "|---|---|---|---|---|---|"]
    for lab, X in (("A4 as published", None), ("restated, session dates", R), ("restated, A4's dates", A)):
        for m, nm in (("b1", "B1 - IV"), ("k1", "K1 - IV")):
            if X is None:
                e = pub["episodes"][f"{m}_minus_iv"]
                L.append(f"| {nm} | {lab} | {pub['episodes']['n_episodes']} | {_f(e['mean'])} | {_ft(e['t'])} | "
                         f"t {_ft(e['t_without_most_influential'])} |")
            else:
                e = X[f"{m}_minus_iv"]["episodes"]
                L.append(f"| {nm} | {lab} | {e['n']} | {_f(e.get('mean'))} | {_ft(e.get('t'))} | "
                         f"{_f(e.get('mean_without_most_influential'))}, t {_ft(e.get('t_without_most_influential'))} "
                         f"({e.get('most_influential', '')}) |")
    e25 = R["b1_minus_iv"]["exits_through_2025"]
    k25 = R["k1_minus_iv"]["exits_through_2025"]
    L += ["", "Rows with scheduled exits on or before 2025-12-31 only (the data a variant may be chosen on): B1 - IV "
          f"pooled {_f(e25['pooled_all_dates']['mean'])} (t {_ft(e25['pooled_all_dates']['t'])}), episodes "
          f"{_f(e25['episodes'].get('mean'))} (t {_ft(e25['episodes'].get('t'))}, n {e25['episodes']['n']}); K1 - IV "
          f"pooled {_f(k25['pooled_all_dates']['mean'])} (t {_ft(k25['pooled_all_dates']['t'])}), episodes "
          f"{_f(k25['episodes'].get('mean'))} (t {_ft(k25['episodes'].get('t'))}, n {k25['episodes']['n']}).", ""]
    S = o["missed2_split_2023_2025"]
    L += ["## Where the 2023-25 episode advantage comes from (MISSED-2)", "",
          "Episode first days in 2023-2025, rows with scheduled exits on or before 2025-12-31; B1 - IV log score per row. "
          "SPY's B0_IV reads VIX3M (a 3-month index, matching its 63-session horizon); every other row's B0_IV reads a "
          "30-day index (QQQ, SMH, the single names) at 26 to 63 sessions.", "",
          "| sample | days | SPY (VIX3M): n, mean | 30-day-index rows: n, mean | other dates: SPY; 30-day |",
          "|---|---|---|---|---|"]
    for lab, vk, sk in (("restated: SPY 2024 redrawn, session dates", "episodes_sessions_only", "b1_spy2024_redrawn"),
                        ("SPY 2024 dropped, session dates", "episodes_sessions_only", "b1_spy2024_dropped"),
                        ("SPY 2024 dropped, A4's dates (the review's sample)", "episodes_as_a4", "b1_spy2024_dropped")):
        x = S[vk][sk]
        e, oth = x["episode_first_days"], x["other_dates"]["by_index"]
        sp = e["by_index"].get("SPY (B0_IV on VIX3M)", {"n": 0, "mean": float("nan")})
        th = e["by_index"].get("30-day index rows", {"n": 0, "mean": float("nan")})
        L.append(f"| {lab} | {e['n_days']} | {sp['n']}, {_f(sp['mean'], 3)} | {th['n']}, {_f(th['mean'], 3)} | "
                 f"{_f(oth.get('SPY (B0_IV on VIX3M)', {}).get('mean'), 3)}; "
                 f"{_f(oth.get('30-day index rows', {}).get('mean'), 3)} |")
    def grp(vk, sk, g):
        return S[vk][sk]["episode_first_days"]["by_index"].get(g, {"n": 0, "mean": float("nan")})
    SPYK, THK = "SPY (B0_IV on VIX3M)", "30-day index rows"
    rev_s, rev_t = grp("episodes_as_a4", "b1_spy2024_dropped", SPYK), grp("episodes_as_a4", "b1_spy2024_dropped", THK)
    ses_s, ses_t = grp("episodes_sessions_only", "b1_spy2024_dropped", SPYK), grp("episodes_sessions_only", "b1_spy2024_dropped", THK)
    red_s, red_t = grp("episodes_sessions_only", "b1_spy2024_redrawn", SPYK), grp("episodes_sessions_only", "b1_spy2024_redrawn", THK)
    k1_s, k1_t = grp("episodes_sessions_only", "k1_spy2024_dropped", SPYK), grp("episodes_sessions_only", "k1_spy2024_dropped", THK)
    x = S["episodes_sessions_only"]["b1_spy2024_redrawn"]["episode_first_days"]
    mv = o["episode_first_days"]["moved"]
    L += ["", "By underlying on those days (restated sample): " + ", ".join(
        f"{k} {_f(v['mean'], 3)} ({v['n']})" for k, v in x["by_name"].items()) + f". Outcomes: {x['outcomes']['target']} "
          f"target, {x['outcomes']['stop']} stop, {x['outcomes']['time']} time. K1 - IV on the same days (SPY 2024 "
          f"dropped): SPY {_f(k1_s['mean'], 3)} ({k1_s['n']}), 30-day-index rows {_f(k1_t['mean'], 3)} ({k1_t['n']}).", "",
          f"Reading: on A4's dates (the review's sample) B1 - IV is {_f(rev_s['mean'], 3)} over SPY's {rev_s['n']} rows "
          f"and {_f(rev_t['mean'], 3)} over the {rev_t['n']} rows priced off 30-day indices, so A4's 2023-25 episode "
          "advantage for B1 came from SPY's few rows. It does not survive counting sessions: with "
          + ", ".join(f"{a} moved to {b}" for a, b in zip(mv["a4_only"], mv["sessions_only_only"]))
          + f", SPY's rows give {_f(ses_s['mean'], 3)} ({ses_s['n']} rows; {_f(red_s['mean'], 3)} over {red_s['n']} rows "
          f"with SPY's 2024 rows redrawn) and the 30-day-index rows {_f(ses_t['mean'], 3)}. A4 is not evidence that B1 "
          "beats the options on selloff days, on single names, sector ETFs or SPY, and today's selloff-day reading should "
          "not lean on it. No model changes.", ""]
    return "\n".join(L)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--restate-a4", action="store_true", help="write results/a4_restated.json and .md (Amendment A10)")
    a = ap.parse_args(argv)
    if a.restate_a4:
        o = restate_a4()
        print(json.dumps({k: o[k] for k in ("defect", "reproduced_from_rows", "episode_first_days")}, indent=1,
                         default=float))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
