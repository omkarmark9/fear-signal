"""Addendum A3 (2026-12), completeness gap 1 (decision timing). Reported only, in sample.

Why. q_next, the count and the at-risk list score a drop measured from the previous close
(docs/LIVE.md:23). The forecast is written before the session opens, so every action it can
inform happens at the open or later. On sessions through 2026-11-23 only, this file measures
(a) how much of each such drop had already happened when the session opened, and (b) q's skill
on two events that were still ahead at the open. It supports one A3 scope line: a pass shows
that q forecasts drops measured from the previous close; it does not show that acting at the
open avoids them. It also evaluates the audit's trigger for gap 1 (below) and writes the outcome.

Data (pre-sample only; the script refuses, exit 2, if a row dated after 2026-11-23 reaches it):
- model 1's x, d and sigma, recomputed exactly as features.compute defines them, on v3's
  estimation panel (data/raw/dev.parquet and holdout.parquet, aligned and joined as
  data.load_holdout_panel does, 2023-01-03..2026-11-23);
- opens, lows and closes from data/raw/trade_ohlcv.parquet, put on one basis with the same
  day's adj_close / close, as trading.market_data.load does, after the universe's trade_start
  rule;
- for (b): the committed in-sample q_next (outputs/v3/stock_fear_v3_insample.csv.gz, 4 dp),
  lagged one session as validate.tail_forecast aligns it; the frozen climatology and zero rate
  (config/frozen_v3.json: dev_tail_climatology, dev_zero_rate); the |x| EWMA forecast
  (evaluate.ewma_tail_forecast, power 1). Alignment check: on P-H2's scored stock-days (finite q,
  y and both EWMA baselines) the registered event's BSS against the climatology must reproduce
  outputs/v3/estimation_reference.json (tail_forecast: n exactly, bss_vs_climatology within 1e-4).

Definitions, for stock i on session t:
- C = the previous session's adjusted close, O = t's adjusted open, L = t's adjusted low, all
  from the trade file (one pull, so its adjustment basis cancels); sigma = model 1's robust
  scale for (i, t).
- gap g = ln(O / C) / sigma, as trading.signals.gap_sigma defines it.
- (a), on stock-days with model 1's event (x >= 3: the low at least 3 own sigma below the
  previous close; censored days included; model.tail_event):
  - "already at least 3 own sigma below the previous close at the open": g <= -3; also g <= -1.5
    (the audit's second threshold) and the share that opened at or above C;
  - overnight share s = min(max(ln(C / O), 0) / ln(C / L), 1): the part of the close-to-low drop
    that had happened before the open (0 when the stock opened at or above C), and the pooled
    share sum max(ln(C / O), 0) / sum ln(C / L). Both are measured to the session's low, which
    no order realizes: they describe price paths, not what an order at the open would save.
- (b), on P-H2's scored stock-days with a usable trade bar, two events still ahead at the open:
  - E1 "x >= 3 and not already 3 sigma down at the open": x >= 3 and g > -3;
  - E2 "open-to-low >= 3 sigma": ln(O / L) / sigma >= 3;
  - and the registered event x >= 3 on the same stock-days, as a reference.
  For each: q's Brier skill against the frozen climatology c, 1 - sum (q - E)^2 / sum (c - E)^2
  (the audit's reference, whatever the event's own rate), and the AUC (Mann-Whitney, ties one
  half) of q and of the |x| EWMA, with their difference.
- Data check: the trade file's max(ln(C / L), 0) / sigma must equal model 1's d within 0.01
  sigma; stock-days that fail it, or lack a usable trade bar on t or t-1, are counted and left
  out.

Composition: n_hit(t) = the number of eligible names with x >= 3 on t. Days with >= 10 names hit,
3-9 and 1-2 (audit gap 1's split, by count). This is not the shock-day rule A3 declares for P-H2
(rules_h2.py in this folder).

Windows: the audit's window 2024-01-02..2025-12-31 (gap 1's counts; the primary window); the
whole in-sample window (first eligible session .. 2026-11-23); for (a) also its dev part
(.. 2025-12-31); and 2026-01-02..2026-11-23 (tier C).

Trigger (audit gap 1, quoted): "If (a) is above about one half, or (b)'s BSS interval covers 0,
add three things: an A3 sentence that a P-H2 pass certifies only the close-anchored event; a
fixed pre-open line giving the in-sample gap share; and a post-read companion line that takes
opens from the trade archive." Read here mechanically on the primary window: arm (a) fires if a
share with g <= -3 or g <= -1.5, in any composition group, is at or above 0.5; arm (b) fires if
the 95% interval of E1's or E2's BSS covers 0. The output records each arm, the trigger, the
text of the pre-open line (from the in-sample shares) and what is left to A3.

Uncertainty: 95% percentile intervals from 2000 circular stationary-bootstrap resamples of the
window's days (mean block 20; every stock-day of a resampled day comes with it), with fixed
seeds. Each endpoint carries its Monte Carlo s.e.: half the distance between the quantiles at
p -+ sqrt(p (1 - p) / 2000) (the rule of read_companions.interval). The JSON is written with
sorted keys, indent 1 and a trailing newline, and records this script's own SHA-256.

Usage: python research/v3/operating-characteristics/addendum_2026-12/timing_g1.py
Output: timing_g1.json next to this file. Runtime: about a minute on one core.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                     # addendum_2026-12 -> operating-characteristics -> v3 -> research -> repo
sys.path.insert(0, str(ROOT / "src"))

from fearsignal import config, data, evaluate, features, universe  # noqa: E402
from fearsignal import model as mdl  # noqa: E402

CUTOFF = pd.Timestamp("2026-11-23")
OUT = HERE / "timing_g1.json"
SEED = 20261205
N_BOOT = 2000
BLOCK = 20.0
LEVEL = 0.95
GAP_DOWN = -3.0
GAP_DOWN_2 = -1.5
O2L_EVENT = 3.0                             # sigma, open-to-low
D_TOL = 0.01                                # sigma
GE10_MIN, ONE_TWO_MAX = 10, 2
ONE_HALF = 0.5
ALIGN_TOL = 1e-4
PRIMARY = "audit_window_2024_2025"
REL = {"dev": "data/raw/dev.parquet", "holdout": "data/raw/holdout.parquet",
       "trade": "data/raw/trade_ohlcv.parquet", "stock": "outputs/v3/stock_fear_v3_insample.csv.gz",
       "frozen_v3": "config/frozen_v3.json", "estimation_reference": "outputs/v3/estimation_reference.json"}
GROUPS = (("all", None), ("days_ge_10_names_hit", "ge10"), ("days_1_2_names_hit", "1to2"),
          ("days_3_9_names_hit", "3to9"))
EVENTS = ("x_ge_3_registered_reference", "x_ge_3_and_open_not_already_3sigma_down", "open_to_low_ge_3sigma")
THRESHOLDS = (("g <= -3", "share_open_already_3sigma_down"), ("g <= -1.5", "share_open_already_1p5sigma_down"))


def refuse(msg: str):
    sys.stderr.write(f"timing_g1: refused: {msg}\n")
    raise SystemExit(2)


def guard_dates(dates, name: str) -> None:
    """Refuse if any row is dated after 2026-11-23."""
    d = pd.to_datetime(pd.Series(dates))
    late = d[d > CUTOFF]
    if len(late):
        refuse(f"{name} has {len(late)} row(s) dated after {CUTOFF.date()} (first {late.min().date()})")


def read_rows(path: Path, name: str) -> pd.DataFrame:
    """A row-level input (parquet, csv or csv.gz), refused if any row is after the cutoff."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "date" not in df.columns:
        refuse(f"{name} has no date column")
    guard_dates(df["date"], name)
    df["date"] = pd.to_datetime(df["date"])
    return df


def estimation_panel(root: Path = ROOT):
    """v3's estimation panel, built as data.load_holdout_panel builds it, from guarded files."""
    dev = read_rows(root / REL["dev"], REL["dev"])
    hold = read_rows(root / REL["holdout"], REL["holdout"])
    dev = dev[dev["date"] <= config.DEV_END]
    dev = data.align_adjustment_basis(dev, hold)
    hold = hold[hold["date"] >= config.HOLDOUT_START]
    panel = data.to_panel(pd.concat([dev, hold], ignore_index=True)).slice(end=CUTOFF)
    if panel.dates.max() != CUTOFF:
        refuse(f"the estimation panel ends {panel.dates.max().date()}, expected {CUTOFF.date()}")
    return panel


def trade_frames(root: Path, dates: pd.DatetimeIndex, tickers: list[str]) -> dict:
    """Adjusted open, low and close on the panel's calendar (NaN where the bar is not usable)."""
    tr = read_rows(root / REL["trade"], REL["trade"])
    for t, d in universe.table()["trade_start"].dropna().items():
        tr = tr[~((tr["ticker"] == t) & (tr["date"] < pd.Timestamp(d)))]
    missing = sorted(set(dates) - set(tr["date"]))
    w = {c: tr.pivot(index="date", columns="ticker", values=c).reindex(index=dates, columns=tickers)
         .to_numpy(float) for c in ("open", "low", "close", "adj_close")}
    with np.errstate(invalid="ignore", divide="ignore"):
        f = w["adj_close"] / w["close"]
    ok = np.all([np.isfinite(a) & (a > 0) for a in (w["open"], w["low"], w["close"], w["adj_close"])], axis=0)
    O = np.where(ok, w["open"] * f, np.nan)
    L = np.where(ok, w["low"] * f, np.nan)
    C = np.where(ok, w["adj_close"], np.nan)
    Cp = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
    return {"O": O, "L": L, "C_prev": Cp, "panel_sessions_missing_from_trade_file": [str(d.date()) for d in missing]}


def committed_q(root: Path, dates: pd.DatetimeIndex, tickers: list[str]) -> np.ndarray:
    """The committed in-sample q_next on the panel's calendar, lagged one session: row t holds the
    forecast for session t, written after session t-1's close (validate.tail_forecast's alignment)."""
    st = read_rows(root / REL["stock"], REL["stock"])
    qn = st.pivot(index="date", columns="ticker", values="q_next").reindex(index=dates, columns=tickers)
    qn = qn.to_numpy(float)
    return np.vstack([np.full((1, qn.shape[1]), np.nan), qn[:-1]])


def measures(prev_close, open_, low, sigma) -> dict:
    """The definitions above, element-wise, on adjusted prices of one basis."""
    prev_close, open_, low, sigma = (np.asarray(a, float) for a in (prev_close, open_, low, sigma))
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.log(open_ / prev_close) / sigma
        drop = np.log(prev_close / low)
        over = np.maximum(np.log(prev_close / open_), 0.0)
        share = np.minimum(over / drop, 1.0)
        o2l = np.log(open_ / low) / sigma
    return {"gap_sigma": gap, "open_already_3sigma_down": gap <= GAP_DOWN,
            "open_already_1p5sigma_down": gap <= GAP_DOWN_2, "overnight_share": share,
            "overnight_log_drop": over, "close_to_low_log_drop": drop, "drop_sigma": drop / sigma,
            "open_to_low_sigma": o2l}


def composition(n_hit: np.ndarray) -> np.ndarray:
    """Per-day group label by the number of names at x >= 3: 'ge10' (>= 10), '1to2', '3to9', '' (none)."""
    lab = np.full(len(n_hit), "", dtype=object)
    lab[n_hit >= GE10_MIN] = "ge10"
    lab[(n_hit >= 1) & (n_hit <= ONE_TWO_MAX)] = "1to2"
    lab[(n_hit > ONE_TWO_MAX) & (n_hit < GE10_MIN)] = "3to9"
    return lab


def sb_paths(m: int, length: int, block: float, rng, n_paths: int) -> np.ndarray:
    """Circular stationary-bootstrap index paths (the law of stats.stationary_bootstrap_indices)."""
    new = rng.random((n_paths, length)) < 1.0 / block
    new[:, 0] = True
    starts = rng.integers(0, m, (n_paths, length))
    t = np.arange(length)
    last = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + (t - last)) % m


def day_counts(paths: np.ndarray, m: int) -> np.ndarray:
    """(n_paths x m) number of times each day appears in each resample."""
    b = paths.shape[0]
    return np.bincount((np.arange(b)[:, None] * m + paths).ravel(), minlength=b * m).reshape(b, m)


def interval(draws, level: float = LEVEL) -> dict:
    """Percentile interval of bootstrap draws, with each endpoint's Monte Carlo s.e."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"lo": None, "hi": None, "mc_se_lo": None, "mc_se_hi": None, "resamples": 0}
    a = (1 - level) / 2
    out = {"lo": float(np.quantile(d, a)), "hi": float(np.quantile(d, 1 - a)), "resamples": int(len(d))}
    for name, p in (("lo", a), ("hi", 1 - a)):
        h = math.sqrt(p * (1 - p) / len(d))
        out[f"mc_se_{name}"] = float((np.quantile(d, min(p + h, 1.0)) - np.quantile(d, max(p - h, 0.0))) / 2)
    return out


def put_interval(rec: dict, key: str, iv: dict, nd: int) -> None:
    rec[key + "_ci95"] = [round(iv["lo"], nd), round(iv["hi"], nd)]
    rec[key + "_ci95_mc_se"] = [round(iv["mc_se_lo"], nd + 1), round(iv["mc_se_hi"], nd + 1)]


def group_stats(day: np.ndarray, vals: dict, weights: np.ndarray | None = None) -> dict:
    """Statistics of one group's stock-days; ``weights`` (per stock-day multiplicities) for a resample."""
    w = np.ones(len(day)) if weights is None else weights.astype(float)
    tot = w.sum()
    if tot == 0:
        return None
    s = vals["overnight_share"]
    rep = np.repeat(s, w.astype(int)) if weights is not None else s
    return {"share_open_already_3sigma_down": float((w * vals["open_already_3sigma_down"]).sum() / tot),
            "share_open_already_1p5sigma_down": float((w * vals["open_already_1p5sigma_down"]).sum() / tot),
            "share_opened_at_or_above_prev_close": float((w * (s == 0)).sum() / tot),
            "median_overnight_share": float(np.median(rep)),
            "mean_overnight_share": float((w * s).sum() / tot),
            "pooled_overnight_share": float((w * vals["overnight_log_drop"]).sum()
                                            / (w * vals["close_to_low_log_drop"]).sum())}


def window_table(dates: pd.DatetimeIndex, ev_day: np.ndarray, vals: dict, n_hit: np.ndarray,
                 lo: pd.Timestamp, hi: pd.Timestamp, rng) -> dict:
    """(a): point estimates and day-bootstrap intervals for one window, by composition group."""
    win = np.flatnonzero((dates >= lo) & (dates <= hi))
    D = len(win)
    pos = -np.ones(len(dates), int)
    pos[win] = np.arange(D)
    lab_all = composition(n_hit)
    sel = pos[ev_day] >= 0
    day_w = pos[ev_day[sel]]                                  # window-day index of each stock-day
    v = {k: a[sel] for k, a in vals.items()}
    lab_sd = lab_all[ev_day[sel]]
    groups = {g: (np.ones(len(day_w), bool) if code is None else lab_sd == code) for g, code in GROUPS}
    nh = n_hit[win]
    ge10, one2 = nh >= GE10_MIN, (nh >= 1) & (nh <= ONE_TWO_MAX)
    out = {"first_day": str(dates[win[0]].date()), "last_day": str(dates[win[-1]].date()), "sessions": int(D),
           "sessions_with_any_x_ge_3": int((nh > 0).sum()), "sessions_ge_10_names_hit": int(ge10.sum()),
           "sessions_1_2_names_hit": int(one2.sum()),
           "x_ge_3_stock_days_all_events": int(nh.sum()),
           "share_of_x_ge_3_stock_days_on_days_ge_10_names_hit": (round(float(nh[ge10].sum() / nh.sum()), 4)
                                                                  if nh.sum() else None),
           "x_ge_3_stock_days_on_days_1_2_names_hit": int(nh[one2].sum()),
           "groups": {}}
    paths = sb_paths(D, D, BLOCK, rng, N_BOOT)
    for g, m in groups.items():
        if not m.any():
            out["groups"][g] = None
            continue
        gv = {k: a[m] for k, a in v.items()}
        dd = day_w[m]
        point = group_stats(dd, gv)
        boots = {k: np.empty(N_BOOT) for k in point}
        for b in range(N_BOOT):
            mult = np.bincount(paths[b], minlength=D)[dd]
            st = group_stats(dd, gv, mult)
            for k in boots:
                boots[k][b] = np.nan if st is None else st[k]
        rec = {"n_stock_days": int(m.sum()), "n_sessions": int(len(np.unique(dd)))}
        for k, val in point.items():
            rec[k] = round(val, 4)
            put_interval(rec, k, interval(boots[k]), 4)
        rec["bootstrap_resamples_without_this_group"] = int(np.sum(~np.isfinite(boots["mean_overnight_share"])))
        out["groups"][g] = rec
    return out


# ----------------------------------------------------------------------------- (b)

def tie_groups(score: np.ndarray) -> tuple[np.ndarray, int]:
    """Index of each item's distinct value in ascending order (ties share an index), and the count."""
    _, g = np.unique(np.asarray(score, float), return_inverse=True)
    g = g.ravel()
    return g, int(g.max()) + 1 if len(g) else 0


def auc_grouped(g: np.ndarray, k: int, pos: np.ndarray, w: np.ndarray) -> float:
    """Weighted Mann-Whitney AUC from tie groups: P(positive scores above negative), ties one half."""
    P = np.bincount(g, weights=w * pos, minlength=k)
    N = np.bincount(g, weights=w * (1.0 - pos), minlength=k)
    tp, tn = P.sum(), N.sum()
    if tp == 0 or tn == 0:
        return float("nan")
    below = np.cumsum(N) - N
    return float(P @ (below + 0.5 * N) / (tp * tn))


def auc(score, pos, w=None) -> float:
    """AUC of ``score`` for the 0/1 ``pos`` (ties one half); ``w`` weights the items."""
    pos = np.asarray(pos, float)
    w = np.ones(len(pos)) if w is None else np.asarray(w, float)
    g, k = tie_groups(score)
    return auc_grouped(g, k, pos, w)


def bss(q, e, clim: float, w=None) -> float:
    """1 - sum w (q - e)^2 / sum w (clim - e)^2."""
    q, e = np.asarray(q, float), np.asarray(e, float)
    w = np.ones(len(e)) if w is None else np.asarray(w, float)
    return float(1 - (w * (q - e) ** 2).sum() / (w * (clim - e) ** 2).sum())


def arm_b_window(dates: pd.DatetimeIndex, day: np.ndarray, q: np.ndarray, ew: np.ndarray, events: dict,
                 clim: float, lo: pd.Timestamp, hi: pd.Timestamp, rng) -> dict:
    """(b) for one window: per event, q's BSS against the climatology and the AUCs of q and the |x|
    EWMA, with whole-day stationary-bootstrap intervals (one set of resamples for every event)."""
    sel = (dates[day] >= lo) & (dates[day] <= hi)
    days, dpos = np.unique(day[sel], return_inverse=True)
    D = len(days)
    W = day_counts(sb_paths(D, D, BLOCK, rng, N_BOOT), D)
    qv, ev_ = q[sel], ew[sel]
    gq, kq = tie_groups(qv)
    ge, ke = tie_groups(ev_)
    ones = np.ones(len(qv))
    evs = {name: E[sel].astype(float) for name, E in events.items()}
    aq_b = {name: np.empty(N_BOOT) for name in evs}
    ae_b = {name: np.empty(N_BOOT) for name in evs}
    for b in range(N_BOOT):
        w = W[b, dpos].astype(float)
        for name, e in evs.items():
            aq_b[name][b] = auc_grouped(gq, kq, e, w)
            ae_b[name][b] = auc_grouped(ge, ke, e, w)
    out = {"first_day": str(dates[days[0]].date()), "last_day": str(dates[days[-1]].date()), "sessions": int(D),
           "stock_days": int(sel.sum()), "events": {}}
    for name, e in evs.items():
        A = np.bincount(dpos, weights=(qv - e) ** 2, minlength=D)
        C = np.bincount(dpos, weights=(clim - e) ** 2, minlength=D)
        b_pt = float(1 - A.sum() / C.sum())
        b_iv = interval(1 - (W @ A) / (W @ C))
        aq, ae = auc_grouped(gq, kq, e, ones), auc_grouped(ge, ke, e, ones)
        rec = {"n_events": int(e.sum()), "event_rate": round(float(e.mean()), 5),
               "bss_vs_climatology": round(b_pt, 5), "auc_q": round(aq, 4), "auc_ewma_abs": round(ae, 4),
               "auc_q_minus_ewma_abs": round(aq - ae, 4),
               "bss_interval_covers_0": bool(b_iv["lo"] <= 0.0 <= b_iv["hi"])}
        put_interval(rec, "bss_vs_climatology", b_iv, 5)
        put_interval(rec, "auc_q", interval(aq_b[name]), 4)
        put_interval(rec, "auc_ewma_abs", interval(ae_b[name]), 4)
        put_interval(rec, "auc_q_minus_ewma_abs", interval(aq_b[name] - ae_b[name]), 4)
        out["events"][name] = rec
    return out


def alignment_check(q, y, qa, qs, clim: float, est_ref: dict) -> dict:
    """The registered event's BSS against the climatology on P-H2's scored stock-days must
    reproduce the committed estimation reference (q_next here is the committed 4-dp file)."""
    ok = np.isfinite(q) & np.isfinite(y) & np.isfinite(qa) & np.isfinite(qs)
    got = bss(q[ok], y[ok], clim)
    ref = est_ref["tail_forecast"]
    rec = {"n_stock_days": int(ok.sum()), "bss_vs_climatology": round(got, 8),
           "committed_n": int(ref["n"]), "committed_bss_vs_climatology": round(float(ref["bss_vs_climatology"]), 8),
           "abs_diff": round(abs(got - float(ref["bss_vs_climatology"])), 10),
           "committed_in": f"{REL['estimation_reference']} (tail_forecast)"}
    if rec["n_stock_days"] != rec["committed_n"] or rec["abs_diff"] > ALIGN_TOL:
        refuse(f"q's alignment does not reproduce the committed estimation reference: {rec}")
    return ok, rec


# ----------------------------------------------------------------------------- trigger and reading

def _cell(g: str, thr: str, rec: dict, key: str) -> dict:
    return {"group": g, "threshold": thr, "share": rec[key], "ci95": rec[key + "_ci95"]}


def trigger(shares: dict, arm_b: dict) -> dict:
    """The audit's gap-1 trigger, read mechanically on the primary window."""
    cells = [_cell(g, thr, rec, key) for g, rec in shares[PRIMARY]["groups"].items() if rec is not None
             for thr, key in THRESHOLDS]
    label = [f"{c['group']}, {c['threshold']}" for c in cells]
    at_or_above = [lab for lab, c in zip(label, cells) if c["share"] >= ONE_HALF]
    covers = [lab for lab, c in zip(label, cells) if c["ci95"][0] <= ONE_HALF <= c["ci95"][1]]
    top = max(cells, key=lambda c: c["share"])
    arm_a = {"fires_if": "a primary-window share (g <= -3 or g <= -1.5; any composition group) is >= 0.5",
             "fires": bool(at_or_above), "cells": cells, "cells_at_or_above_one_half": at_or_above,
             "cells_whose_interval_covers_one_half": covers, "largest_share": top}
    ev = arm_b[PRIMARY]["events"]
    b_ev = {k: {"bss_vs_climatology": ev[k]["bss_vs_climatology"], "ci95": ev[k]["bss_vs_climatology_ci95"],
                "interval_covers_0": ev[k]["bss_interval_covers_0"]} for k in EVENTS[1:]}
    ref = ev[EVENTS[0]]
    arm_b_ = {"fires_if": "the primary-window 95% interval of q's BSS against the climatology covers 0 for E1 or E2",
              "fires": any(v["interval_covers_0"] for v in b_ev.values()), "events": b_ev,
              "registered_event_on_the_same_stock_days": {
                  "bss_vs_climatology": ref["bss_vs_climatology"], "ci95": ref["bss_vs_climatology_ci95"],
                  "interval_covers_0": ref["bss_interval_covers_0"]}}
    return {"rule_quoted": ("audit gap 1: 'If (a) is above about one half, or (b)'s BSS interval covers 0, add three "
                            "things: an A3 sentence that a P-H2 pass certifies only the close-anchored event; a fixed "
                            "pre-open line giving the in-sample gap share; and a post-read companion line that takes "
                            "opens from the trade archive.'"),
            "primary_window": PRIMARY, "arm_a": arm_a, "arm_b": arm_b_,
            "fired": bool(arm_a["fires"] or arm_b_["fires"])}


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def reading(shares: dict, arm_b: dict, trig: dict, clim: float) -> dict:
    """Descriptive sentences, every number taken from this output."""
    ins = shares["in_sample"]
    a_all, a_12 = ins["groups"]["all"], ins["groups"]["days_1_2_names_hit"]
    p_12 = shares[PRIMARY]["groups"]["days_1_2_names_hit"]
    ev = arm_b[PRIMARY]["events"]
    e0, e1, e2 = (ev[k] for k in EVENTS)

    def iv(rec):
        lo, hi = rec["bss_vs_climatology_ci95"]
        return f"{rec['bss_vs_climatology']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

    descriptive = (f"In sample ({ins['first_day']}..{ins['last_day']}), {_pct(a_all['share_open_already_3sigma_down'])} "
                   f"of the {a_all['n_stock_days']:,} x >= 3 stock-days had opened at least 3 sigma below the previous "
                   f"close and {_pct(a_all['share_open_already_1p5sigma_down'])} at least 1.5 sigma "
                   f"({_pct(a_12['share_open_already_1p5sigma_down'])} on days with 1-2 names hit; "
                   f"{_pct(p_12['share_open_already_1p5sigma_down'])} on those days in 2024-2025). The median share "
                   f"of the close-to-low drop already in place at the open was {a_all['median_overnight_share']:.2f}.")
    both = e1["bss_interval_covers_0"] and e2["bss_interval_covers_0"]
    skill = (f"q's Brier skill against the frozen climatology ({clim:.4f}) in 2024-2025: E1 (x >= 3 and not already "
             f"3 sigma down at the open) {iv(e1)}; E2 (open-to-low >= 3 sigma) {iv(e2)}; the registered event on the "
             f"same stock-days {iv(e0)}. "
             + ("Both E1's and E2's intervals cover 0" if both else
                "E1's interval " + ("covers" if e1["bss_interval_covers_0"] else "does not cover") + " 0; E2's "
                + ("covers" if e2["bss_interval_covers_0"] else "does not cover") + " 0")
             + ("; so does the registered event's, so at this sample size an interval that covers 0 is not "
                "specific to the events still ahead at the open." if e0["bss_interval_covers_0"] else
                "; the registered event's does not."))
    med12, pool12 = p_12["median_overnight_share"], p_12["pooled_overnight_share"]
    share_word = "below" if max(med12, pool12) < ONE_HALF else "not below"
    audit_text = (f"The audit's gap 1 says 'Isolated drops look mostly overnight as well.' On days with 1-2 names hit "
                  f"in 2024-2025 ({p_12['n_stock_days']} stock-days), the median overnight share here is {med12:.2f} and "
                  f"the pooled share {pool12:.2f}, {share_word} one half; "
                  f"{_pct(p_12['share_open_already_3sigma_down'])} had opened at least 3 sigma down and "
                  f"{_pct(p_12['share_open_already_1p5sigma_down'])} at least 1.5 sigma down.")
    a, b = trig["arm_a"], trig["arm_b"]
    top = a["largest_share"]
    trig_text = (f"Trigger {'fired' if trig['fired'] else 'did not fire'}. Arm (b) "
                 f"{'fires' if b['fires'] else 'does not fire'} (see above). Arm (a) "
                 f"{'fires' if a['fires'] else 'does not fire'} as read here: the largest 2024-2025 share is "
                 f"{top['share']:.3f} [{top['ci95'][0]:.3f}, {top['ci95'][1]:.3f}] ({top['group']}, {top['threshold']}); "
                 f"{len(a['cells_whose_interval_covers_one_half'])} of {len(a['cells'])} cells have an interval "
                 f"that covers one half; every g <= -3 cell is at most "
                 f"{max(c['share'] for c in a['cells'] if c['threshold'] == 'g <= -3'):.3f}.")
    return {"descriptive": descriptive,
            "what_it_is_not": ("These shares describe price paths to the session's low, which no order realizes. They "
                               "are not what an order at the open would have saved, and they support no trading "
                               "inference."),
            "skill_on_events_still_ahead_at_the_open": skill,
            "audit_text_compared": audit_text,
            "trigger": trig_text}


def consequences(shares: dict, trig: dict) -> dict:
    """What the audit asks for when the trigger fires, and the pre-open line's text."""
    ins = shares["in_sample"]
    a_all = ins["groups"]["all"]
    line = (f"In sample ({ins['first_day']}..{ins['last_day']}), {_pct(a_all['share_open_already_3sigma_down'])} of "
            f"stock-days with a drop of at least 3 own sigma to the low had already opened at least 3 sigma below the "
            f"previous close ({_pct(a_all['share_open_already_1p5sigma_down'])} at least 1.5 sigma); the median share "
            f"of the drop already in place at the open was {a_all['median_overnight_share']:.2f}.")
    left = ("This file computes the trigger and the text of the pre-open line. The A3 sentence, the channel for the "
            "pre-open line and the post-read line are outside it. Under conflict C2, read_companions.py is committed "
            "with A3 and its SHA-256 is recorded there, so a post-read line left out of it can be added later only by "
            "a dated addendum. A3 should state that the trigger fired and where each item is handled."
            if trig["fired"] else "The trigger did not fire, so the audit asks for none of the three items.")
    return {"asked_by_the_audit_when_fired": [
                "an A3 sentence that a P-H2 pass certifies only the close-anchored event",
                "a fixed pre-open line giving the in-sample gap share",
                "a post-read companion line that takes opens from the trade archive"],
            "applies": trig["fired"],
            "fixed_pre_open_line_text": line,
            "left_to_A3": left}


# ----------------------------------------------------------------------------- main

def main() -> dict:
    panel = estimation_panel(ROOT)
    feat = features.compute(panel)
    tf = trade_frames(ROOT, panel.dates, list(panel.tickers))
    if tf["panel_sessions_missing_from_trade_file"]:
        refuse(f"trade file lacks panel sessions: {tf['panel_sessions_missing_from_trade_file'][:5]}")
    y = mdl.tail_event(feat.obs, mdl.TAIL_THRESHOLD)
    ev = y == 1
    vals_full = measures(tf["C_prev"], tf["O"], tf["L"], feat.sigma)
    usable = np.isfinite(tf["O"]) & np.isfinite(tf["L"]) & np.isfinite(tf["C_prev"])
    with np.errstate(invalid="ignore"):
        agree = np.abs(np.maximum(vals_full["drop_sigma"], 0.0) - feat.d) <= D_TOL
    keep = ev & usable & agree

    # (a)
    n_hit = ev.sum(axis=1)                                     # composition counts every event
    ti, si = np.nonzero(keep)
    vals = {k: a[ti, si] for k, a in vals_full.items()}
    first = panel.dates[np.argmax(feat.obs.eligible.any(axis=1))]
    windows = (("in_sample", first, CUTOFF), ("dev_part", first, config.DEV_END),
               (PRIMARY, pd.Timestamp("2024-01-02"), config.DEV_END),
               ("tier_C_2026", pd.Timestamp("2026-01-02"), CUTOFF))
    shares = {}
    for k, (lab, lo, hi) in enumerate(windows):
        shares[lab] = window_table(panel.dates, ti, vals, n_hit, lo, hi, np.random.default_rng([SEED, k]))
        shares[lab]["seed"] = [SEED, k]

    # (b)
    spec = json.loads((ROOT / REL["frozen_v3"]).read_text())
    est_ref = json.loads((ROOT / REL["estimation_reference"]).read_text())
    clim, z0 = float(spec["dev_tail_climatology"]), float(spec["dev_zero_rate"])
    q = committed_q(ROOT, panel.dates, list(panel.tickers))
    qa = evaluate.ewma_tail_forecast(feat.obs, z0, power=1)
    qs = evaluate.ewma_tail_forecast(feat.obs, z0, power=2)
    scored, align = alignment_check(q, y, qa, qs, clim, est_ref)
    with np.errstate(invalid="ignore"):
        o2l = vals_full["open_to_low_sigma"]
        bset = scored & usable & agree & (tf["O"] >= tf["L"])
        E = {EVENTS[0]: ev, EVENTS[1]: ev & (vals_full["gap_sigma"] > GAP_DOWN), EVENTS[2]: o2l >= O2L_EVENT}
    bi, bs = np.nonzero(bset)
    events = {k: e[bi, bs] for k, e in E.items()}
    arm_b = {}
    for k, (lab, lo, hi) in enumerate(((PRIMARY, pd.Timestamp("2024-01-02"), config.DEV_END),
                                       ("in_sample", first, CUTOFF),
                                       ("tier_C_2026", pd.Timestamp("2026-01-02"), CUTOFF))):
        arm_b[lab] = arm_b_window(panel.dates, bi, q[bi, bs], qa[bi, bs], events, clim, lo, hi,
                                  np.random.default_rng([SEED, 10 + k]))
        arm_b[lab]["seed"] = [SEED, 10 + k]

    trig = trigger(shares, arm_b)
    inputs = {}
    for key in ("dev", "holdout", "trade", "stock"):
        rel = REL[key]
        df = read_rows(ROOT / rel, rel)
        inputs[rel] = {"sha256": hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), "rows": int(len(df)),
                       "first_date": str(df["date"].min().date()), "last_date": str(df["date"].max().date())}
    for key in ("frozen_v3", "estimation_reference"):
        inputs[REL[key]] = {"sha256": hashlib.sha256((ROOT / REL[key]).read_bytes()).hexdigest()}
    out = {
        "about": {
            "what": ("completeness gap 1 (decision timing), reported only: (a) how much of each x >= 3 drop was "
                     "already in place at the next session's open; (b) q's skill on two events still ahead at the "
                     "open; and the audit's trigger, all in sample"),
            "supports": ("A3 scope line: a pass shows that q forecasts drops measured from the previous close; it "
                         "does not show that acting at the open avoids them"),
            "cutoff": str(CUTOFF.date()),
            "script": "research/v3/operating-characteristics/addendum_2026-12/timing_g1.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "definitions": {
            "event": "model 1's x >= 3 (model.tail_event): the low at least 3 own sigma below the previous close",
            "prices": ("C = previous session's adjusted close, O = adjusted open, L = adjusted low, all from "
                       "data/raw/trade_ohlcv.parquet, adjusted with the same day's adj_close / close"),
            "sigma": "model 1's robust scale (features.compute)",
            "gap": "g = ln(O / C) / sigma (trading.signals.gap_sigma)",
            "open_already_3sigma_down": "g <= -3",
            "open_already_1p5sigma_down": "g <= -1.5 (the audit's second threshold)",
            "overnight_share": ("s = min(max(ln(C / O), 0) / ln(C / L), 1); 0 if the open was at or above C; "
                                "measured to the session's low, which no order realizes"),
            "pooled_overnight_share": "sum max(ln(C / O), 0) / sum ln(C / L) over the group's stock-days",
            "composition": ("n_hit = names with x >= 3 that session; groups: >= 10 names hit, 3-9, 1-2 (audit gap 1's "
                            "split, by count). Not the shock-day rule A3 declares for P-H2 (rules_h2.py)"),
            "arm_b_scored_stock_days": ("P-H2's scored stock-days (finite q, y and both EWMA baselines) with a usable "
                                        "trade bar on t and t-1 that passes the data check and has O >= L"),
            "E1": "x >= 3 and g > -3 (the event, not already 3 sigma down at the open)",
            "E2": "open-to-low ln(O / L) / sigma >= 3",
            "q": f"the committed in-sample q_next ({REL['stock']}, 4 dp), lagged one session",
            "climatology": f"{clim!r} (config/frozen_v3.json dev_tail_climatology)",
            "ewma_abs": "evaluate.ewma_tail_forecast(power=1) with config/frozen_v3.json's dev_zero_rate",
            "bss_vs_climatology": "1 - sum (q - E)^2 / sum (climatology - E)^2 over the window's stock-days",
            "auc": "Mann-Whitney, ties one half, pooled over the window's stock-days",
            "intervals": (f"95% percentile, {N_BOOT} circular stationary-bootstrap resamples of the window's days, "
                          f"mean block {BLOCK:g}; *_ci95_mc_se: each endpoint's Monte Carlo s.e. (quantiles at "
                          "p -+ sqrt(p (1 - p) / resamples))"),
            "data_check": f"|max(ln(C / L), 0) / sigma - model 1's d| <= {D_TOL} sigma"},
        "data_check": {
            "x_ge_3_stock_days": int(ev.sum()),
            "without_usable_trade_bar_on_t_or_t_minus_1": int((ev & ~usable).sum()),
            "failing_the_drop_agreement_check": int((ev & usable & ~agree).sum()),
            "kept": int(keep.sum()),
            "max_abs_drop_difference_sigma": round(float(np.max(np.abs(vals_full["drop_sigma"] - feat.d)[ev & usable])), 6),
            "open_below_low_rows": int((tf["O"] < tf["L"])[keep].sum()),
            "arm_b": {"p_h2_scored_stock_days": int(scored.sum()),
                      "without_usable_trade_bar": int((scored & ~usable).sum()),
                      "failing_the_drop_agreement_check": int((scored & usable & ~agree).sum()),
                      "open_below_low": int((scored & usable & agree & (tf["O"] < tf["L"])).sum()),
                      "kept": int(bset.sum())}},
        "alignment_check": align,
        "inputs": inputs,
        "windows": shares,
        "arm_b_skill_on_events_still_ahead_at_the_open": arm_b,
        "trigger": trig,
        "consequences": consequences(shares, trig),
        "reading": reading(shares, arm_b, trig, clim),
    }
    OUT.write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    print(f"wrote {OUT}")
    return out


if __name__ == "__main__":
    main()
