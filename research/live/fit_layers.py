"""Fit the frozen parameters of model 1's live layers on data through 2026-11-23 (docs/LAYERS.md).

The layers sit on top of frozen v3 and change nothing in it: v3's spec, its outputs, its
pre-registered statistics and src/fearsignal stay as they are. Each layer is fitted once, here,
on v3's estimation window, written to its own spec in config/, and judged only on sessions after
that spec's commit.

  F2  earnings layer on q_next (the review of 2026-12-01, tail-probability lens):
        q' = p_E                         on a stock's earnings reaction session,
        q' = sigmoid(logit q + d_N)      on every other stock-day.
      The reaction session is the report date for 'am' reports and the next session for 'pm'
      reports (trading/explore.py, earnings_sessions). p_E is the reaction-session hit rate; d_N keeps
      the other stock-days calibrated.
  H   half-day layer on q_next: on an NYSE early-close session the drawdown scale is c times a full
      session's, q_half = sum_k pred_k (1 - z0) 2 Phi(-3 / (c s_k)). c is the maximum-likelihood
      scale of the x observed on v3's in-sample half-days.
  V1  volatility layer on the sizing yardstick (trading/sizing.py) at h = 5 and 20:
        log F'_h = c_h + b_h log F_h  (+ g_5 E5_t at h = 5),
      F_h = (kappa_h sigma-tilde_h)^2 with frozen v3's A and s and the committed dev kappa, and
      E5_t = 1 if a reaction session falls in t+1..t+5. Fitted by QLIKE. The power b shrinks the
      yardstick's over-dispersed levels (the review's D4); g_5 prices scheduled earnings, which no
      forecaster here used. The earnings term is left out at h = 20 because it was unstable inside
      dev: fitted on 2024 and tested on 2025 it lost 0.019 in QLIKE, fitted on 2025 and tested on
      2024 it gained 0.039 (docs/LAYERS.md gives these and the 2026 disclosure numbers).

Inputs (read only): outputs/v3/stock_fear_v3_insample.csv.gz, the v3 estimation panel,
config/frozen_v3.json, outputs/trading/sizing_calibration.json and data/raw/earnings_calendar.json.
The calendar was fetched on 2026-11-28, after the fact; the layers' live use takes the calendar
point-in-time instead (research/live/earnings_pit.py).

Usage: python research/live/fit_layers.py [--write]
--write refuses once any layers file exists (outputs/live/layers_*.json): the specs are frozen from
their first use, and config/layers_lock.json pins their SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm

from fearsignal import data, features, frozen
from fearsignal.config import V3_ESTIMATION_END
from fearsignal.forecast import HALF_DAYS
from fearsignal.trading import explore, sizing

ROOT = Path(__file__).resolve().parents[2]
ST = ROOT / "outputs/v3/stock_fear_v3_insample.csv.gz"
CAL = ROOT / "data/raw/earnings_calendar.json"
KAPPA = ROOT / "outputs/trading/sizing_calibration.json"
SPECS = {"F2": ROOT / "config/layer_earnings_f2.json", "H": ROOT / "config/layer_halfday_h.json",
         "V1": ROOT / "config/layer_vol_v1.json"}
F2_FROM = pd.Timestamp("2023-11-01")          # the stored calendar starts with 2023-11
V1_FROM = pd.Timestamp("2024-01-02")          # as the yardstick's own calibration (sizing_calibration.json)
END = V3_ESTIMATION_END                       # 2026-11-23: nothing later is read
CLIP = 1e-6


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def v3_tables() -> dict:
    """v3's in-sample stock outputs as (T x N) frames on its own session grid."""
    st = pd.read_csv(ST, parse_dates=["date"],
                     usecols=["date", "ticker", "x", "q_next", "P_calm", "P_stressed", "P_panic"])
    if st["date"].max() > END:
        raise ValueError("v3's in-sample outputs run past 2026-11-23")
    spec = json.loads(frozen.FROZEN_V3_PATH.read_text())
    tick = list(spec["universe"])
    grid = pd.DatetimeIndex(sorted(st["date"].unique()))
    wide = {k: st.pivot(index="date", columns="ticker", values=k).reindex(index=grid, columns=tick)
            for k in ("x", "q_next", "P_calm", "P_stressed", "P_panic")}
    return {"grid": grid, "tickers": tick, "spec": spec, **wide}


def reaction_sessions(grid: pd.DatetimeIndex, tickers: list[str], path: Path = CAL) -> pd.DataFrame:
    """The repo's own rule (trading/explore.py, earnings_sessions) on ``grid``."""
    prices = types.SimpleNamespace(dates=grid, adj_close=pd.DataFrame(columns=tickers))
    ctx = types.SimpleNamespace(earnings=None, earnings_path=path, prices=prices)
    return explore.earnings_sessions(ctx).astype(bool)


def _check_grid(grid: pd.DatetimeIndex, start) -> None:
    from fearsignal.trading import calendar
    want = pd.bdate_range(start, grid[-1])
    want = want[calendar.scheduled(want)]
    have = grid[grid >= pd.Timestamp(start)]
    if not have.equals(want):
        raise ValueError(f"v3's grid is not every NYSE session from {pd.Timestamp(start).date()}: "
                         f"missing {list(want.difference(have).date)[:5]}, extra {list(have.difference(want).date)[:5]}")


def tail_pairs(v: dict) -> pd.DataFrame:
    """(q_next made at the close of t-1, hit on t) for every stock with both, as forecast.history()."""
    q = v["q_next"].shift(1)
    x = v["x"]
    y = (x >= 3).astype(float).where(x.notna())
    ok = q.notna() & y.notna()
    t, n = np.nonzero(ok.to_numpy())
    return pd.DataFrame({"date": v["grid"][t], "ticker": np.asarray(v["tickers"])[n],
                         "q": q.to_numpy()[t, n], "y": y.to_numpy()[t, n], "t": t, "n": n})


def _ll(p, y):
    p = np.clip(p, CLIP, 1 - CLIP)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def fit_f2(v: dict, E: pd.DataFrame) -> dict:
    _check_grid(v["grid"], F2_FROM)
    P = tail_pairs(v)
    P = P[(P.date >= F2_FROM) & (P.date <= END)].copy()
    P["E"] = E.to_numpy()[P.t, P.n]
    e = P.E.to_numpy()
    pE = float(P.y[e].mean())
    qn, yn = P.q.to_numpy()[~e], P.y.to_numpy()[~e]
    dN = float(minimize_scalar(lambda d: -_ll(expit(logit(np.clip(qn, CLIP, 1 - CLIP)) + d), yn).sum(),
                               bounds=(-3, 3), method="bounded", options={"xatol": 1e-10}).x)
    qq = np.where(e, pE, expit(logit(np.clip(P.q.to_numpy(), CLIP, 1 - CLIP)) + dN))
    return {"p_E": pE, "d_N": dN,
            "fit": {"targets": [str(P.date.min().date()), str(P.date.max().date())], "stock_days": int(len(P)),
                    "reaction_stock_days": int(e.sum()), "reaction_hits": int(P.y[e].sum()),
                    "hit_rate_other": float(yn.mean()), "mean_q_other": float(qn.mean()),
                    "share_of_hits_on_reaction_days": float(P.y[e].sum() / P.y.sum()),
                    "in_sample_log_loss_gain_per_obs": float(np.mean(_ll(qq, P.y) - _ll(P.q, P.y)))}}


def fit_h(v: dict) -> dict:
    """c: the ML drawdown scale on v3's in-sample half-days, relative to each state's full-day scale."""
    spec = v["spec"]
    A = np.asarray(spec["stock_model"]["A"], float)
    A = A / A.sum(axis=1, keepdims=True)
    s = np.asarray(spec["stock_model"]["s"], float)
    days = [d for d in HALF_DAYS if v["grid"][0] < d <= END and d in v["grid"]]
    xs, preds = [], []
    for d in days:
        i = v["grid"].get_loc(d)
        a = np.column_stack([v["P_calm"].iloc[i - 1], v["P_stressed"].iloc[i - 1], v["P_panic"].iloc[i - 1]])
        x = v["x"].iloc[i].to_numpy(float)
        ok = np.all(np.isfinite(a), axis=1) & np.isfinite(x) & (x > features.ZERO_EPS)
        xs.append(x[ok])
        preds.append(a[ok] @ A)
    if not days or not any(len(z) for z in xs):
        raise ValueError("no in-sample half-day with drawdowns")
    X, PR = np.concatenate(xs), np.vstack(preds)
    cens = X >= features.X_CLIP

    def nll(c):
        sc = c * s[None, :]
        dens = np.where(cens[:, None], 2 * norm.sf(features.X_CLIP / sc), 2 * norm.pdf(X[:, None] / sc) / sc)
        return -np.log((PR * dens).sum(axis=1)).sum()

    c = float(minimize_scalar(nll, bounds=(0.05, 2.0), method="bounded", options={"xatol": 1e-10}).x)
    per_day = {}
    for d, x, pr in zip(days, xs, preds):
        if len(x) == 0:
            continue
        def nll_d(cc, x=x, pr=pr):
            sc = cc * s[None, :]
            cz = x >= features.X_CLIP
            dens = np.where(cz[:, None], 2 * norm.sf(features.X_CLIP / sc), 2 * norm.pdf(x[:, None] / sc) / sc)
            return -np.log((pr * dens).sum(axis=1)).sum()
        per_day[str(d.date())] = round(float(minimize_scalar(nll_d, bounds=(0.05, 2.0), method="bounded").x), 4)
    return {"c": c, "fit": {"half_days": [str(d.date()) for d in days], "drawdown_obs": int(len(X)),
                            "per_day_ml_c": per_day}}


def v1_inputs(v: dict, E: pd.DataFrame) -> dict:
    """Model 1's sigma and returns on the v3 estimation panel, v3's in-sample state probabilities,
    and the unscaled yardstick at h = 5 and 20 with frozen v3's A and s."""
    panel = data.load_v3_estimation_panel()
    feat = features.compute(panel)
    tick = list(panel.tickers)
    if tick != v["tickers"]:
        raise ValueError("the estimation panel's names differ from v3's universe")
    idx = pd.DatetimeIndex(panel.dates)
    el = pd.DataFrame(feat.obs.eligible, index=idx, columns=tick)
    sigma = pd.DataFrame(feat.sigma, index=idx, columns=tick).where(el)
    r = pd.DataFrame(feat.r, index=idx, columns=tick)
    P = {k: v[k].reindex(index=idx) for k in ("P_calm", "P_stressed", "P_panic")}
    sm = v["spec"]["stock_model"]
    st = {h: sizing.unscaled_sigma_tilde(sigma, P["P_calm"], P["P_stressed"], P["P_panic"], [], h, sm["A"], sm["s"])
          for h in (5, 20)}
    kap = json.loads(KAPPA.read_text())["kappa"]
    E5 = E.reindex(index=idx, columns=tick).fillna(False).astype(float)
    E5 = (E5[::-1].rolling(5, min_periods=1).max()[::-1].shift(-1).fillna(0.0) > 0)
    return {"idx": idx, "el": el, "r": r, "st": st, "kappa": {h: float(kap[str(h)]) for h in (5, 20)}, "E5": E5}


def v1_sample(I: dict, h: int, start=V1_FROM, end=END) -> pd.DataFrame:
    idx = I["idx"]
    rv = sizing.realized_var(I["r"], h)
    ends_ok = (pd.Series(idx, index=idx).shift(-h) <= pd.Timestamp(end)).fillna(False).to_numpy()
    rows = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end)) & ends_ok
    F = (I["kappa"][h] * I["st"][h]) ** 2
    m = F.notna() & rv.notna() & (rv > 0) & I["el"]
    m.loc[~rows] = False
    t, n = np.nonzero(m.to_numpy())
    return pd.DataFrame({"date": idx[t], "lF": np.log(F.to_numpy()[t, n]), "y": rv.to_numpy()[t, n],
                         "E5": I["E5"].to_numpy()[t, n].astype(float)})


def qlike_mean(lf: np.ndarray, y: np.ndarray) -> float:
    z = y * np.exp(-lf)
    return float(np.mean(z - np.log(z) - 1.0))


def fit_v1(I: dict) -> dict:
    out = {}
    for h in (5, 20):
        S = v1_sample(I, h)
        lF, y = S.lF.to_numpy(), S.y.to_numpy()
        X = np.column_stack([np.ones(len(S)), lF] + ([S.E5.to_numpy()] if h == 5 else []))
        th = np.r_[0.0, 1.0, 0.0] if h == 5 else np.r_[0.0, 1.0]
        converged = False
        for _ in range(100):                     # Newton on the convex mean QLIKE
            z = y * np.exp(-(X @ th))
            grad = X.T @ (1.0 - z) / len(y)
            hess = (X * z[:, None]).T @ X / len(y)
            step = np.linalg.solve(hess, grad)
            th = th - step
            if np.max(np.abs(step)) < 1e-12:
                converged = True
                break
        out[str(h)] = {"c": float(th[0]), "b": float(th[1]), "g_E5": float(th[2]) if h == 5 else 0.0,
                       "fit": {"origins": [str(S.date.min().date()), str(S.date.max().date())],
                               "stock_days": int(len(S)), "days": int(S.date.nunique()),
                               "earnings_window_share": float(S.E5.mean()) if h == 5 else None,
                               "qlike_yardstick": qlike_mean(lF, y), "qlike_layer": qlike_mean(X @ th, y),
                               "converged": converged}}
    return out


def main(write: bool) -> dict:
    v = v3_tables()
    E = reaction_sessions(v["grid"], v["tickers"])
    f2, hh = fit_f2(v, E), fit_h(v)
    I = v1_inputs(v, E)
    v1 = fit_v1(I)
    me = Path(__file__).resolve()
    inputs = {"outputs/v3/stock_fear_v3_insample.csv.gz": sha(ST), "config/frozen_v3.json": sha(frozen.FROZEN_V3_PATH),
              "data/raw/earnings_calendar.json": sha(CAL), "outputs/trading/sizing_calibration.json": sha(KAPPA)}
    common = {"fitted_on_data_through": str(END.date()), "fit_script": "research/live/fit_layers.py",
              "fit_script_sha256": sha(me), "inputs_sha256": inputs}
    test = {"statistic_se": "EWC long-run s.e. with nu = 8 cosine terms (Lazarus, Lewis, Stock & Watson 2018)",
            "reference": "Student t with 8 degrees of freedom, one-sided",
            "live_sessions": "NYSE's schedule minus the closures declared in config/live_closures.json "
                        "(research/live/livecal.py); a declared closure is never a target or an origin, and the "
                        "sample runs on past it",
            "what_counts": "a layers file written before its target session opens (09:30 New York), from a "
                           "snapshot fetched before that open; specs equal to config/layers_lock.json's; every "
                           "layers, score and guarded score file written from committed code whose version took "
                           "effect before the file was written: declared in config/layers_lock.json, and that "
                           "lock committed (research/live/livecal.py, lock_view)"}
    docs = {
        "F2": {"layer": "F2", "what": "earnings layer on v3's q_next", **common,
               "params": {"p_E": f2["p_E"], "d_N": f2["d_N"]},
               "rule": {"reaction_session": "the report date for 'am' timing; the next session for 'pm' timing when "
                                            "the report date is a session; otherwise the first session on or after "
                                            "the report date. A missing timing takes the name's habitual timing in "
                                            "the stored calendar, else the report date",
                        "q_layer": "p_E on a reaction session (verified date); sigmoid(logit q + d_N) elsewhere; "
                                   "raw q where an unverified date's reaction session is within one session of "
                                   "the target",
                        "calendar": "a point-in-time snapshot (research/live/earnings_pit.py); without one the layer "
                                    "is not computed (never E = 0)"},
               "fit": f2["fit"],
               "prospective": {"first_target": "2026-12-02", "sessions": 252, **test,
                               "sample": "the first 252 live full sessions from 2026-12-02 as targets: NYSE "
                                         "early-close sessions (H's domain; no reaction session fell on one in F2's "
                                         "fit) and declared closures are not targets, and the sample runs on past "
                                         "them",
                               "alpha": 0.05,
                               "statistic": "per target session, the mean over the guarded score's stocks of "
                                            "log-loss(q_v3) - log-loss(q_F2); positive favours F2",
                               "max_missing_share": 0.05,
                               "missing": "a sample session with no tail score; with F2 not computed (no snapshot); "
                                          "with an unscoreable guarded score; or whose files do not count "
                                          "(what_counts)",
                               "promotion": "q_F2 becomes the headline q, as a new version, if the test passes, the "
                                            "mean daily Brier gain is above 0 and at most 5% of sessions are missing",
                               "harm_stop": {"after_sessions": 126, "t_below": -2.0,
                                             "rule": "evaluated in every layers file once at least 126 sample "
                                                     "sessions with a target on or before its origin count (as the "
                                                     "read counts them): if the statistic's EWC t is below -2, F2 is "
                                                     "not displayed for the rest of the sample; q_F2 is still "
                                                     "computed, written and scored"},
                               "drift_monitor": {"window_sessions": 252, "rate_below": 0.20,
                                                 "rule": "label F2 'outside validated range' while the reaction-row "
                                                         "hit rate over the 252 sessions ending at the origin is "
                                                         "below 0.20. Sessions through 2026-11-23 use the fit's own "
                                                         "reaction rows (stored calendar, trading/explore.py's "
                                                         "rule); sample sessions use their tail scores; "
                                                         "2026-11-24..12-01 and sessions that do not count add no "
                                                         "rows. No refit inside the sample"},
                               "reported_not_gated": ["daily Brier gain",
                                                      "reaction-row hit rate against p_E, with a session-clustered "
                                                      "s.e.",
                                                      "share of the F2 flags committed in the layers files that a "
                                                      "calendar fetched after the sample contradicts (layers.py "
                                                      "contradictions)"]}},
        "H": {"layer": "H", "what": "half-day layer on v3's q_next", **common,
              "params": {"c": hh["c"]}, "fit": hh["fit"],
              "rule": {"q_half": "sum_k pred_k (1 - z0) 2 Phi(-3 / (c s_k)) on NYSE early-close targets",
                       "count": "the similar days' realized counts thinned by r = sum q_half / sum q_v3 (a mixture "
                                "of binomials); the q_half mean is never passed to the count range",
                       "validated_domain": "M_pct at the forecast's close below 1.5 (every fitting day had <= 1.30)"},
              "prospective": {"first_target": "2026-12-24",
                              "test": "none: 3 half-days fall in 2026-12..2028-07. Each is tallied: Brier of q_half, "
                                      "q_v3 and climatology, and the realized count against sum q_half",
                              "note": "q_half keeps v3's full-day zero rate z0 = 0.200; on the 7 fitting half-days "
                                      "28% of stock-days had no drawdown (19.9% on full days), so q_half is about "
                                      "12% above the same model with a half-day zero share. Not refitted here"}},
        "V1": {"layer": "V1", "what": "volatility layer on the sizing yardstick sigma-tilde (frozen v3 A and s)", **common,
               "params": {h: {k: v1[h][k] for k in ("c", "b", "g_E5")} for h in ("5", "20")},
               "kappa": {str(h): I["kappa"][h] for h in (5, 20)},
               "fit": {h: v1[h]["fit"] for h in ("5", "20")},
               "rule": {"forecast": "log F'_h = c_h + b_h log((kappa_h sigma-tilde_h)^2) + g_E5 E5 (h = 5 only)",
                        "E5": "1 if a reaction session (verified date) falls in t+1..t+5, from the point-in-time "
                              "snapshot; a name with an unverified date there, or every name without a snapshot, "
                              "gets no h = 5 layer"},
               "prospective": {"first_origin": "2026-12-02", "origins": 252, **test,
                               "sample": "the first 252 live sessions from 2026-12-02 as origins; each window is "
                                         "the next h live sessions",
                               "alpha": 0.05,
                               "statistic": "per origin, the mean over stocks of QLIKE(layer) - QLIKE(yardstick) on "
                                            "the realized variance of t+1..t+h; negative favours V1",
                               "multiplicity": "Holm over h = 5 and h = 20 at family-wise alpha 0.05",
                               "max_missing_share": 0.05,
                               "missing": "an origin with no vol score at that h, or whose files do not count "
                                          "(what_counts)",
                               "promotion": "a horizon that passes may size trades only in a later, separately "
                                            "declared version of model 2; until then V1 is display only"}},
    }
    if write:
        used = sorted((ROOT / "outputs" / "live").glob("layers_*.json"))
        if used:
            raise SystemExit(f"the specs are in use ({used[0].name} ...); they never change inside the samples")
        for k, doc in docs.items():
            SPECS[k].write_text(json.dumps(doc, indent=1) + "\n")
    return docs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    out = main(a.write)
    print(json.dumps({k: {"params": d["params"], "fit": d["fit"]} for k, d in out.items()}, indent=1, default=str))
    sys.exit(0)
