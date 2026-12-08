"""A3 (eval audit F1, fix (1)(a)): P-H2's operating characteristic by dependence, at N = 400 sessions.

What it computes
----------------
P(pass) for P-H2's registered rule -- Brier skill vs the frozen climatology > 0 AND pooled logistic calibration
slope in [0.8, 1.25] (docs/PREREGISTRATION_v3.md:49; src/fearsignal/report.py:50) -- when q's true calibration
slope is b, for b in {1.25, 1.0, 0.9, 0.8, 0.7}. Samples of N = 400 target sessions are drawn whole-day from v3's
committed in-sample stock-day panel by a circular stationary bootstrap (mean block 20 sessions; 60 as a
sensitivity), in four worlds that differ only in their dependence (which days, and so which episodes, they hold):

* ``w2026`` (2026-like): the target sessions of 2026 (2026-01-02..2026-11-23).
* ``one_episode``: the span of the declared episode that holds the in-sample session with the largest share of
  names at x >= 3 (rules_h2.py; April 2025, L = 11 sessions) enters every draw once, unchanged, beside 400 - L
  sessions drawn as in ``w2026``. The order of days does not change the pooled slope or the BSS. Holding the
  span fixed conditions on that episode's realized outcomes and leaves out its sampling variability. So this
  world's P(pass) at b = 1.0 and its likelihood ratios are upper bounds, and its P(pass) at b = 0.7 a lower
  bound, for a sample that holds one such episode. It is not the OC "with one episode the size of April 2025".
* ``one_episode_resampled``: as ``one_episode``, but in every draw the episode's L sessions are drawn whole-day
  with replacement from its span (iid within the span). Each span session's expected count stays 1, so the
  population, b0 and the rescaling are those of ``one_episode``. This adds the episode's own day-to-day
  variability; it still reuses the span's L days and leaves out their mutual dependence.
* ``insample``: all in-sample target sessions (2023-07-10..2026-11-23); the audit's episodic world.

For each world a table is conditioned on one declared composition count: the number of distinct severe days
(rules_h2.py: sessions with at least half of the scored names at x >= 3) among the 400 drawn sessions. A session
the bootstrap draws twice counts once: a real sample cannot repeat a day, a draw can. Each cell gives the share of
its draws that hold a repeated severe session, and a ``no_repeat`` sub-cell with only the draws that hold none.
A world's table has a cell for each count from 0 to its own number of severe days. The audit
(f1-fixskeptic/e_conditional_oc.py) counted copies; its bins are kept on that convention (``audit_bins_copies``)
only to compare with it.

How
---
* Alignment exactly as the read: q on target session t is q_next of session t-1 on the full session calendar,
  y = 1 if x >= 3, and a stock-day counts when both are finite (rules_h2.load_insample_pairs).
* Rescaling: in each world, logit q_b = m + (logit q - m) * b0 / b, where b0 is the world's population slope (the
  pooled slope on its sessions, each weighted by its expected count in a draw) and m the weighted mean of logit q.
  The world's population slope of q_b is then exactly b, and the line pivots at m.
* Statistics: the read's own functions. In each draw the drawn days' stock-days are stacked (a day drawn k times
  enters k times, each copy its own day cluster) and the slope is ``fearsignal.stats.logistic_calibration``; the
  BSS is 1 - mean((q - y)^2) / mean((clim - y)^2) as in ``fearsignal.validate.tail_forecast``. Logistic regression
  is affine-equivariant in logit q, so the slope of q_b in a draw is (that draw's slope of q) * b / b0, exactly;
  the BSS of q_b is computed from q_b itself. For the first ``--check-draws`` draws of every world and block,
  ``validate.tail_forecast`` is run on the explicit 400-session panel for every b, and the script stops unless
  both statistics agree with the fast path within 1e-8.
* The audit's method (slope recentred, ``slope - b0 + b``, BSS of the raw q) is computed on the same draws to show
  how much of each disagreement with the audit comes from the method.
* Monte Carlo: ``--draws`` draws per world and block (default 20000), seed ``--seed`` (default 20261205) via
  numpy's default_rng([seed, world, block]); the s.e. of a P(pass) is sqrt(p (1 - p) / draws), at most
  0.5 / sqrt(draws) (0.0035 at 20000). A cell of the conditional table uses only its own draws, and its s.e. is
  reported beside it. The eight world-and-block runs are independent streams, so ``--jobs`` (parallel
  processes) changes the run time and not the output.

Inputs (read only): outputs/v3/stock_fear_v3_insample.csv.gz, outputs/v3/market_fear_v3_insample.csv,
config/frozen_v3.json (tail climatology), outputs/v3/estimation_reference.json (reproduction check). Any input row
dated after 2026-11-23 stops the script (exit status 1, nothing written). Output: oc_h2_episodes.json next to this
file (sorted keys, indent 1, trailing newline; a rerun with the same arguments is byte-identical).

Run from the repository root (at the default 20000 draws, about 7 minutes with 4 processes)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python \
        research/v3/operating-characteristics/addendum_2026-12/oc_h2_episodes.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for _p in (str(HERE), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rules_h2  # noqa: E402
from fearsignal import features, stats, validate  # noqa: E402

N_SESSIONS = 400                       # PROSPECTIVE_SESSIONS: P-H2 scores 400 target sessions
BAND = (0.8, 1.25)                     # P-H2's slope band
SLOPES = (1.25, 1.0, 0.9, 0.8, 0.7)    # true slopes b
BLOCKS = (20, 60)
WORLDS = ("w2026", "one_episode", "one_episode_resampled", "insample")
WORLD_CODE = {"w2026": 1, "one_episode": 2, "insample": 3, "one_episode_resampled": 4}
EPISODE_WORLDS = ("one_episode", "one_episode_resampled")
AUDIT_BINS = {"0": (0, 0), "1-2": (1, 2), "3+": (3, 10 ** 6)}     # the audit's bins (e_conditional_oc.py)
CHECK_TOL = 1e-8

# The audit's numbers (eval audit, 2026-12-05; scratch scripts under evalaudit/), quoted for comparison only.
AUDIT = {
    "source": "audit estimate (2026-12-05)",
    "w2026": {"what": "v2 frozen q on 2026 (out of sample for v2), slope recentred; f1-fixskeptic/b_oc_dgp.py",
              "sd_slope": {"20": 0.094, "60": 0.089},
              "p_pass": {"20": {"1.0": 0.97, "0.8": 0.52, "0.7": 0.14},
                         "60": {"1.0": 0.98, "0.8": 0.46, "0.7": 0.12}},
              "fix_text": "sd 0.09; P(pass) about 0.97/0.5/0.13 at b = 1.0/0.8/0.7",
              "rescaled": {"what": "same world, q rescaled; skeptic-f1/check2.py G, 400 draws",
                           "p_pass": {"20": {"1.0": 0.91, "0.8": 0.51, "0.7": 0.12}}}},
    "insample": {"what": "v3 in-sample q, all in-sample days, slope recentred; f1-fixskeptic/b_oc_dgp.py",
                 "sd_slope": {"20": 0.215, "60": 0.197},
                 "p_pass": {"20": {"1.0": 0.68, "0.8": 0.42, "0.7": 0.30},
                            "60": {"1.0": 0.68, "0.8": 0.41, "0.7": 0.26}},
                 "fix_text": "with an episode the size of April 2025: sd 0.20-0.22; P(pass) about 0.68/0.41/0.26-0.30",
                 "rescaled": {"what": "same world, q rescaled; skeptic-f1/check2.py G, 400 draws",
                              "p_pass": {"20": {"1.0": 0.65, "0.8": 0.36, "0.7": 0.17}}}},
    "conditional": {"what": ("v3 in-sample, SB(20), slope recentred, by days with >= 50% of names at x >= 3; "
                             "f1-fixskeptic/e_conditional_oc.py, 800 draws"),
                    "p_pass": {"1.0": {"0": 0.38, "1-2": 0.56, "3+": 0.75},
                               "0.7": {"0": 0.00, "1-2": 0.02, "3+": 0.46}},
                    "draws_in_cell": {"0": 79, "1-2": 257, "3+": 464}},
    "rescaled_population_bss": {"what": "BSS of q_b on the whole in-sample world, printed by skeptic-f1/check2.py G",
                                "1.0": 0.0141, "0.8": 0.0127, "0.7": 0.0078},
    "v2_population_slope_2026": {"what": "v2 frozen q on 2026, full-window slope; f1-fixskeptic/b_oc_dgp.py",
                                 "value": 0.802},
    "likelihood_ratios": {"what": "F1 problem text",
                          "text": ("a pass multiplies the odds of calibration by about 3 (8-14 in rebound samples), "
                                   "a fail divides them by only about 2.2")},
}


# ---------------------------------------------------------------------------------------------- helpers

def registered_pass(bss, slope):
    """P-H2's registered rule, as src/fearsignal/report.py:50 writes it (vectorised)."""
    bss = np.asarray(bss, float)
    slope = np.asarray(slope, float)
    return (bss > 0) & (BAND[0] <= slope) & (slope <= BAND[1])


def sb_indices(n, length, block, rng):
    """Circular stationary bootstrap of range(n), ``length`` indices, mean block ``block``.

    The algorithm of fearsignal.stats.stationary_bootstrap_indices (identical draws when length == n).
    """
    idx = np.empty(length, dtype=np.int64)
    p = 1.0 / block
    i = rng.integers(n)
    for t in range(length):
        if t > 0 and rng.random() < p:
            i = rng.integers(n)
        idx[t] = i
        i = (i + 1) % n
    return idx


def weighted_calibration(q, y, w, iters=50):
    """Weighted y ~ Bernoulli(sigmoid(a + b logit q)), Newton's method as in fearsignal.stats.logistic_calibration.

    With integer weights it equals stats.logistic_calibration on the rows repeated w times.
    """
    q = np.clip(np.asarray(q, float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    X = np.column_stack([np.ones_like(q), np.log(q / (1 - q))])
    beta = np.array([0.0, 1.0])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        H = X.T @ (X * (w * mu * (1 - mu))[:, None])
        step = np.linalg.solve(H, X.T @ (w * (y - mu)))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"intercept": float(beta[0]), "slope": float(beta[1])}


def p_se(ind):
    p = float(np.mean(ind))
    return p, float(np.sqrt(p * (1 - p) / len(ind)))


def ratio_se(a, b):
    """mean(a) / mean(b) for two indicator arrays on the same draws, with a delta-method s.e."""
    pa, pb = float(np.mean(a)), float(np.mean(b))
    if pa == 0 or pb == 0:
        return {"ratio": None, "se": None}
    n = len(a)
    cov = (np.mean(a * b) - pa * pb) / n
    var_log = (pa * (1 - pa) / n) / pa ** 2 + (pb * (1 - pb) / n) / pb ** 2 - 2 * cov / (pa * pb)
    r = pa / pb
    return {"ratio": r, "se": float(r * np.sqrt(max(var_log, 0.0)))}


def bkey(b):
    return f"b_{b:.2f}"


def count_in_draw(cnt, flags):
    """(copies, distinct) of the flagged sessions in one draw (cnt: times each session was drawn).

    A session drawn k times is k copies and one distinct session."""
    c = np.asarray(cnt)[np.asarray(flags, bool)]
    return int(round(float(c.sum()))), int(np.count_nonzero(c))


# ------------------------------------------------------------------------------------------------ panel

class Panel:
    """The in-sample scored stock-days, grouped by target session (day id 0..nd-1, calendar order)."""

    def __init__(self, pairs: rules_h2.Pairs, clim: float):
        self.pairs = pairs
        self.clim = clim
        cs = rules_h2.classify_sample(pairs.pos, pairs.y, last_pos=len(pairs.calendar) - 1)
        self.cs = cs
        self.day_pos = cs["pos"]                              # calendar position of each scored session
        self.dates = pairs.calendar[self.day_pos]
        self.nd = len(self.day_pos)
        self.day = np.searchsorted(self.day_pos, pairs.pos)   # day id of each stock-day (rows sorted by day)
        self.nsc = cs["n_scored"]
        self.start = np.concatenate([[0], np.cumsum(self.nsc)[:-1]])
        if not np.array_equal(self.day, np.repeat(np.arange(self.nd), self.nsc)):
            raise RuntimeError("stock-days are not grouped by target session")
        self.q, self.y = pairs.q, pairs.y
        self.lq = np.log(self.q / (1 - self.q))
        self.Lc = np.bincount(self.day, (clim - self.y) ** 2, self.nd)
        self.Lm = np.bincount(self.day, (self.q - self.y) ** 2, self.nd)
        self.severe = cs["severe"].astype(np.int64)
        self.shock = cs["shock"].astype(np.int64)

    def rows(self, ids):
        """Stock-day rows of the drawn days, in draw order (a day drawn k times appears k times)."""
        lens = self.nsc[ids]
        tot = int(lens.sum())
        offs = np.repeat(np.cumsum(lens) - lens, lens)
        return np.repeat(self.start[ids], lens) + (np.arange(tot) - offs), lens

    def explicit_stats(self, ids, transform):
        """P-H2's BSS and slope from fearsignal.validate.tail_forecast on the explicit resampled panel.

        Row k + 1 of the panel is target session ids[k] (its x); row k of q_next is that session's origin (its
        q_next, transformed). tail_forecast aligns q to the next row, exactly as in the read.
        """
        p = self.pairs
        tp = self.day_pos[ids]
        x = np.vstack([np.full((1, p.x.shape[1]), np.nan), p.x[tp]])
        qn = np.vstack([transform(p.q_next[tp - 1]), np.full((1, p.x.shape[1]), np.nan)])
        kind = np.full(x.shape, features.MISSING, dtype=np.int8)
        f = np.isfinite(x)
        kind[f & (x <= 0.001)] = features.ZERO
        kind[f & (x > 0.001) & (x < 10)] = features.EXACT
        kind[f & (x >= 10)] = features.CENSORED
        dates = np.arange(len(x)).astype("datetime64[D]")
        obs = features.Obs(x, kind, dates, list(p.tickers))
        tf = validate.tail_forecast(SimpleNamespace(q_next=qn), SimpleNamespace(obs=obs),
                                    np.ones(len(x), bool), self.clim)
        return tf["bss_vs_climatology"], tf["calibration"]["slope"], tf["n"]


def reproduce(panel: Panel, reference_path):
    """The in-sample P-H2 statistics from the CSV with the read's own function, beside the committed reference."""
    p = panel.pairs
    x = p.x
    kind = np.full(x.shape, features.MISSING, dtype=np.int8)
    f = np.isfinite(x)
    kind[f & (x <= 0.001)] = features.ZERO
    kind[f & (x > 0.001) & (x < 10)] = features.EXACT
    kind[f & (x >= 10)] = features.CENSORED
    obs = features.Obs(x, kind, p.calendar, list(p.tickers))
    tf = validate.tail_forecast(SimpleNamespace(q_next=p.q_next), SimpleNamespace(obs=obs),
                                obs.eligible.any(axis=1), panel.clim)
    out = {"n": tf["n"], "bss": tf["bss_vs_climatology"], "slope": tf["calibration"]["slope"],
           "se_slope_day_clustered": tf["calibration"]["se_slope"], "event_rate": tf["event_rate"],
           "note": "from the CSV (q_next and x at 4 dp) with fearsignal.validate.tail_forecast"}
    if reference_path is not None:
        import json
        ref = json.loads(Path(reference_path).read_text())["tail_forecast"]
        r = {"n": ref["n"], "bss": ref["bss_vs_climatology"], "slope": ref["calibration"]["slope"],
             "se_slope_day_clustered": ref["calibration"]["se_slope"], "event_rate": ref["event_rate"]}
        out["reference"] = r
        out["reference_file"] = rules_h2.rel(reference_path)
        out["abs_diff"] = {k: abs(out[k] - r[k]) for k in ("bss", "slope", "se_slope_day_clustered", "event_rate")}
        if out["n"] != r["n"] or out["abs_diff"]["bss"] > 1e-5 or out["abs_diff"]["slope"] > 1e-4 \
                or out["abs_diff"]["event_rate"] > 1e-12:
            raise SystemExit(f"refusing: the CSV does not reproduce the committed reference: {out}")
    return out


# ----------------------------------------------------------------------------------------------- worlds

def build_worlds(panel: Panel):
    """Pools, fixed days and population weights of the three worlds."""
    d = panel.dates
    pool26 = np.flatnonzero((d >= np.datetime64("2026-01-01")) & (d <= np.datetime64(rules_h2.CUTOFF)))
    if len(pool26) < 2:
        raise SystemExit("refusing: fewer than 2 target sessions in 2026; no 2026-like world")
    eps = panel.cs["episodes"]
    if not eps:
        raise SystemExit("refusing: no declared episode in sample; no one-episode world")
    shock = np.flatnonzero(panel.cs["shock"])
    top = int(panel.day_pos[shock[np.argmax(panel.cs["share"][shock])]])
    ep = next(e for e in eps if e["first"] <= top <= e["end"])
    span = rules_h2.episode_sessions(ep)
    fixed = np.flatnonzero(np.isin(panel.day_pos, span))
    if len(fixed) >= N_SESSIONS:
        raise SystemExit("refusing: the episode span is longer than the sample")
    worlds = {}
    for name in WORLDS:
        w = np.zeros(panel.nd)
        if name == "w2026":
            pool, fx = pool26, np.array([], dtype=np.int64)
            w[pool] = N_SESSIONS / len(pool)
        elif name in EPISODE_WORLDS:     # the span's sessions: expected count 1 each in both episode worlds
            pool, fx = pool26, fixed
            w[pool] = (N_SESSIONS - len(fixed)) / len(pool)
            w[fixed] += 1.0
        else:
            pool, fx = np.arange(panel.nd), np.array([], dtype=np.int64)
            w[:] = N_SESSIONS / panel.nd
        worlds[name] = {"pool": pool, "fixed": fx, "weight": w,
                        "episode_draw": "iid" if name == "one_episode_resampled" else "fixed"}
    episode = {"first_shock_day": str(panel.pairs.calendar[ep["first"]].date()),
               "last_shock_day": str(panel.pairs.calendar[ep["last"]].date()),
               "span_end": str(panel.pairs.calendar[ep["end"]].date()),
               "span_sessions": int(len(fixed)),
               "shock_days": [str(panel.pairs.calendar[p].date()) for p in ep["shock_sessions"]],
               "severe_days_in_span": int(panel.severe[fixed].sum()),
               "chosen_as": ("the declared episode (rules_h2.py) holding the in-sample shock day with the largest "
                             "share of names at x >= 3")}
    return worlds, episode


def describe_world(panel: Panel, name, wd, episode):
    """Population quantities of a world, and the per-b rescaling."""
    w = wd["weight"]
    rw = w[panel.day]                                       # stock-day weights
    keep = rw > 0
    if name in EPISODE_WORLDS:
        cal = weighted_calibration(panel.q[keep], panel.y[keep], rw[keep])
    else:   # equal weights: the read's own function
        cal = stats.logistic_calibration(panel.q[keep], panel.y[keep])
    b0, a0 = cal["slope"], cal["intercept"]
    m = float(np.sum(rw * panel.lq) / np.sum(rw))
    days = np.flatnonzero(w > 0)
    desc = {"sessions": int(len(days)), "first": str(panel.dates[days[0]].date()),
            "last": str(panel.dates[days[-1]].date()),
            "population_slope_b0": b0, "population_intercept": a0, "pivot_mean_logit_q": m,
            "event_rate": float(np.sum(rw * panel.y) / np.sum(rw)),
            "mean_q": float(np.sum(rw * panel.q) / np.sum(rw)),
            "bss_raw_q": float(1 - np.sum(w * panel.Lm) / np.sum(w * panel.Lc)),
            "shock_days_in_population": int(panel.shock[days].sum()),
            "severe_days_in_population": int(panel.severe[days].sum()),
            "expected_severe_copies_per_draw": float(np.sum(w * panel.severe)),
            "expected_shock_copies_per_draw": float(np.sum(w * panel.shock)),
            "expected_copies_note": ("expected number of drawn copies of severe (shock) sessions per draw: a session "
                                     "drawn twice counts twice; the distinct counts per draw are in "
                                     "oc.<world>.<block>.severe_days_per_draw and shock_days_per_draw")}
    if name == "one_episode":
        desc["note"] = ("the episode's sessions enter every draw unchanged, so this world conditions on that episode's "
                        "realized outcomes and leaves out its sampling variability. Its slope spread is a lower "
                        "bound (compare sd_over_median_printed_se); its P(pass) at b = 1.0 and its likelihood ratios "
                        "are upper bounds, and its P(pass) at b = 0.7 a lower bound, for a sample holding one such "
                        "episode. It is not the OC with one episode the size of April 2025; compare "
                        "one_episode_resampled and the in-sample world (audit_comparison, row (ii))")
    elif name == "one_episode_resampled":
        desc["note"] = ("as one_episode, but in every draw the episode's sessions are drawn whole-day with replacement "
                        "from its span (iid within the span), so the episode's own day-to-day variability enters. "
                        "Each span session's expected count stays 1, so the population, b0, the pivot and the "
                        "rescaling are one_episode's. It still reuses the same days and leaves out their mutual "
                        "dependence, so it is not a full model of a new episode either")
    if name in EPISODE_WORLDS:
        desc["episode"] = episode
        desc["weights"] = (f"each 2026 session {(N_SESSIONS - len(wd['fixed'])) / len(wd['pool']):.4f} "
                           f"(its expected count), each episode session 1 (its expected count)")
    else:   # a contiguous stretch: its own day-clustered s.e. scaled to 400 sessions, and its dependence
        c = stats.logistic_calibration(panel.q[keep], panel.y[keep], groups=panel.day[keep])
        desc["day_clustered_se"] = c["se_slope"]
        desc["day_clustered_se_scaled_to_400"] = float(c["se_slope"] * np.sqrt(len(days) / N_SESSIONS))
        _, inf = rules_h2.slope_influence(panel.q[keep], panel.y[keep],
                                           np.searchsorted(days, panel.day[keep]), len(days))
        desc["slope_influence_lag1_autocorrelation"] = float(np.corrcoef(inf[1:], inf[:-1])[0, 1])
    per_b, transforms, Lmb = {}, {}, {}
    for b in SLOPES:
        c_ = b0 / b

        def tr(qq, c_=c_):
            with np.errstate(invalid="ignore", divide="ignore"):
                lq = np.log(qq / (1 - qq))
            return 1 / (1 + np.exp(-(m + (lq - m) * c_)))

        qb = tr(panel.q)
        if np.any(qb <= 1e-9) or np.any(qb >= 1 - 1e-9):
            raise RuntimeError("rescaled q reaches the clip of stats.logistic_calibration")
        Lmb[b] = np.bincount(panel.day, (qb - panel.y) ** 2, panel.nd)
        transforms[b] = tr
        cb = (weighted_calibration(qb[keep], panel.y[keep], rw[keep]) if name in EPISODE_WORLDS
              else stats.logistic_calibration(qb[keep], panel.y[keep]))
        per_b[bkey(b)] = {"population_slope": cb["slope"], "population_intercept": cb["intercept"],
                          "population_bss": float(1 - np.sum(w * Lmb[b]) / np.sum(w * panel.Lc)),
                          "mean_q": float(np.sum(rw * qb) / np.sum(rw))}
        if abs(cb["slope"] - b) > 1e-8:
            raise RuntimeError(f"rescaling failed in {name}: population slope {cb['slope']} != {b}")
    desc["per_b"] = per_b
    return desc, b0, transforms, Lmb


def draw_ids(wd, block, rng):
    """The 400 drawn day ids: the world's fixed span (once, or iid within the span) and N - L from its pool."""
    pool, fixed = wd["pool"], wd["fixed"]
    k = N_SESSIONS - len(fixed)
    drawn = pool[sb_indices(len(pool), k, block, rng)]
    if wd.get("episode_draw") == "iid" and len(fixed):
        fixed = fixed[rng.integers(0, len(fixed), len(fixed))]
    return np.concatenate([fixed, drawn])


# ------------------------------------------------------------------------------------------- simulation

def simulate(panel: Panel, name, wd, b0, transforms, Lmb, block, draws, seed, check_draws):
    rng = np.random.default_rng([seed, WORLD_CODE[name], block])
    S = np.empty(draws)
    SE = np.empty(draws)
    BSS = {b: np.empty(draws) for b in SLOPES}
    BRAW = np.empty(draws)
    SEV = np.empty(draws, dtype=np.int64)       # severe sessions in the draw, copies counted
    SEVD = np.empty(draws, dtype=np.int64)      # distinct severe sessions in the draw
    SHK = np.empty(draws, dtype=np.int64)
    SHKD = np.empty(draws, dtype=np.int64)
    grp_all = np.arange(N_SESSIONS)
    maxdiff = {"bss": 0.0, "slope": 0.0}
    for r in range(draws):
        ids = draw_ids(wd, block, rng)
        rows, lens = panel.rows(ids)
        c = stats.logistic_calibration(panel.q[rows], panel.y[rows], groups=np.repeat(grp_all, lens))
        S[r], SE[r] = c["slope"], c["se_slope"]
        cnt = np.bincount(ids, minlength=panel.nd).astype(float)
        den = cnt @ panel.Lc
        BRAW[r] = 1 - (cnt @ panel.Lm) / den
        for b in SLOPES:
            BSS[b][r] = 1 - (cnt @ Lmb[b]) / den
        SEV[r], SEVD[r] = count_in_draw(cnt, panel.severe)
        SHK[r], SHKD[r] = count_in_draw(cnt, panel.shock)
        if r < check_draws:
            for b in SLOPES:
                bss_e, slope_e, n_e = panel.explicit_stats(ids, transforms[b])
                if n_e != len(rows):
                    raise RuntimeError("explicit panel scores a different number of stock-days")
                db, ds = abs(bss_e - BSS[b][r]), abs(slope_e - S[r] * b / b0)
                maxdiff["bss"], maxdiff["slope"] = max(maxdiff["bss"], db), max(maxdiff["slope"], ds)
                if db > CHECK_TOL or ds > CHECK_TOL:
                    raise RuntimeError(f"fast path disagrees with validate.tail_forecast ({name}, block {block}, "
                                       f"b {b}): bss {db:.3g}, slope {ds:.3g}")
    return {"slope_raw": S, "se_raw": SE, "bss": BSS, "bss_raw": BRAW, "severe": SEV, "severe_distinct": SEVD,
            "shock": SHK, "shock_distinct": SHKD,
            "check": {"draws_checked": int(min(check_draws, draws)), "max_abs_diff": maxdiff}}


_JOB = {}   # filled by main() before any worker starts; forked workers inherit it


def _simulate_config(config):
    """One world and block (its own random stream), from the state main() put in _JOB."""
    name, block = config
    j = _JOB
    b0, transforms, Lmb = j["described"][name]
    return simulate(j["panel"], name, j["worlds"][name], b0, transforms, Lmb, block, j["draws"], j["seed"],
                    j["check_draws"])


def summarize(sim, b0, draws, k_max):
    S, SE = sim["slope_raw"], sim["se_raw"]
    sev, sevd = sim["severe"], sim["severe_distinct"]
    shk, shkd = sim["shock"], sim["shock_distinct"]
    out = {"slope_of_raw_q": {"population": b0, "mean": float(S.mean()), "median": float(np.median(S)),
                              "sd": float(S.std(ddof=1))},
           "printed_se_median_raw_q": float(np.median(SE)),
           "sd_over_median_printed_se": float(S.std(ddof=1) / np.median(SE)),
           "severe_days_per_draw": {
               "distinct_mean": float(sevd.mean()), "copies_mean": float(sev.mean()),
               "share_by_distinct_count": {str(k): float(np.mean(sevd == k)) for k in range(k_max + 1)},
               "share_of_draws_with_a_repeated_severe_session": float(np.mean(sev > sevd))},
           "shock_days_per_draw": {
               "distinct_mean": float(shkd.mean()), "copies_mean": float(shk.mean()),
               "share_of_draws_with_a_repeated_shock_session": float(np.mean(shk > shkd))},
           "verification": sim["check"], "by_b": {}}
    ind = {}
    for b in SLOPES:
        sl = S * b / b0
        se = SE * b / b0
        bss = sim["bss"][b]
        band = (sl >= BAND[0]) & (sl <= BAND[1])
        pas = registered_pass(bss, sl)
        ind[b] = pas
        p, pse = p_se(pas)
        rec = S - b0 + b                                   # the audit's recentring, same draws
        rpas = registered_pass(sim["bss_raw"], rec)
        rp, rpse = p_se(rpas)
        out["by_b"][bkey(b)] = {
            "p_pass": p, "p_pass_mc_se": pse, "p_fail": 1 - p,
            "p_slope_in_band": float(band.mean()), "p_bss_positive": float((bss > 0).mean()),
            "p_slope_below_0.8": float((sl < BAND[0]).mean()), "p_slope_above_1.25": float((sl > BAND[1]).mean()),
            "p_fail_on_bss_only": float((band & ~(bss > 0)).mean()),
            "slope_mean": float(sl.mean()), "slope_median": float(np.median(sl)), "slope_sd": float(sl.std(ddof=1)),
            "printed_se_median": float(np.median(se)),
            "corr_bss_slope": float(np.corrcoef(bss, sl)[0, 1]),
            "audit_method_recentred": {"p_pass": rp, "p_pass_mc_se": rpse,
                                       "slope_sd": float(rec.std(ddof=1))}}
    lr = {}
    for alt in (0.9, 0.8, 0.7):
        lp = ratio_se(ind[1.0].astype(float), ind[alt].astype(float))
        lf = ratio_se((~ind[1.0]).astype(float), (~ind[alt]).astype(float))
        lr[f"b_1.00_vs_{bkey(alt)}"] = {
            "pass_multiplies_odds_by": lp["ratio"], "pass_mc_se": lp["se"],
            "fail_divides_odds_by": (None if lf["ratio"] in (None, 0) else 1 / lf["ratio"]),
            "fail_mc_se": (None if lf["ratio"] in (None, 0) else lf["se"] / lf["ratio"] ** 2)}
    out["likelihood_ratios"] = lr
    return out


def conditional(sim, b0, k_max):
    """P(pass | b, number of distinct severe days among the 400 drawn sessions), and the audit's coarse bins.

    A session drawn twice counts once. Each cell gives the share of its draws holding a repeated severe session
    and a no_repeat sub-cell (only draws holding none, the closest analog of a real sample, which cannot repeat a
    day). Cells run from 0 to the world's own number of severe sessions (k_max); more cannot occur. The audit's
    bins are also given on copies (its convention, e_conditional_oc.py), only to compare with it."""
    S, sev, sevd = sim["slope_raw"], sim["severe"], sim["severe_distinct"]
    if sevd.max(initial=0) > k_max:
        raise RuntimeError("a draw holds more distinct severe sessions than its world")
    rep = sev > sevd

    def by_b(m, recentred=False):
        out = {}
        for b in SLOPES:
            sl = S[m] * b / b0
            p, pse = p_se(registered_pass(sim["bss"][b][m], sl))
            out[bkey(b)] = {"p_pass": p, "p_pass_mc_se": pse, "slope_median": float(np.median(sl))}
            if recentred:
                out[bkey(b)]["audit_method_recentred_p_pass"] = p_se(
                    registered_pass(sim["bss_raw"][m], S[m] - b0 + b))[0]
        return out

    def cell(m, recentred=False, no_repeat=True):
        n = int(m.sum())
        c = {"draws": n, "share_of_draws": float(m.mean())}
        if n:
            c["share_with_a_repeated_severe_session"] = float(rep[m].mean())
            c["mean_severe_copies"] = float(sev[m].mean())
            c["by_b"] = by_b(m, recentred)
            if no_repeat:
                mm = m & ~rep
                nn = int(mm.sum())
                c["no_repeat"] = {"draws": nn, "share_of_cell": nn / n}
                if nn:
                    c["no_repeat"]["by_b"] = {k: {kk: v[kk] for kk in ("p_pass", "p_pass_mc_se")}
                                              for k, v in by_b(mm).items()}
        return c

    return {"by_distinct_count": {str(k): cell(sevd == k) for k in range(k_max + 1)},
            "audit_bins_distinct": {k: cell((sevd >= lo) & (sevd <= hi), no_repeat=False)
                                    for k, (lo, hi) in AUDIT_BINS.items()},
            "audit_bins_copies": {k: cell((sev >= lo) & (sev <= hi), recentred=True, no_repeat=False)
                                  for k, (lo, hi) in AUDIT_BINS.items()}}


def audit_comparison(res):
    rows = []
    for world, label in (("w2026", "(i) 2026-like"), ("insample", "(ii) episodic, the audit's in-sample world")):
        a = AUDIT[world]
        for blk in ("20", "60"):
            o = res["oc"][world][f"block_{blk}"]
            sd_raw = o["slope_of_raw_q"]["sd"]
            rows.append({"item": f"{label}, block {blk}: sd of the slope estimate (raw q)",
                         "audit": a["sd_slope"][blk], "this_script": sd_raw,
                         "this_script_at_b_1.00": o["by_b"]["b_1.00"]["slope_sd"],
                         "cause": (a["what"] + " vs " + ("v3 in-sample q on 2026" if world == "w2026" else
                                                          "the same world here") +
                                   "; the slope's sd scales with b / b0 under rescaling")})
            for b in ("1.0", "0.8", "0.7"):
                bb = o["by_b"][bkey(float(b))]
                here, rec = bb["p_pass"], bb["audit_method_recentred"]["p_pass"]
                aud = a["p_pass"][blk][b]
                rows.append({"item": f"{label}, block {blk}: P(pass) at b = {b}",
                             "audit": aud, "this_script": here, "this_script_mc_se": bb["p_pass_mc_se"],
                             "this_script_with_the_audit_method": rec,
                             "difference_from_method": here - rec, "remaining_difference": rec - aud,
                             "cause": ("method: the audit recentred the slope (constant sd); here q is rescaled, so "
                                       "the slope's sd scales with b / b0" +
                                       ("; remaining: v2 frozen q (audit) vs v3 in-sample q on 2026 (here), and "
                                        "the audit's Monte Carlo error" if world == "w2026" else
                                        "; remaining: the audit's Monte Carlo error") +
                                       " (b_oc_dgp.py draws 400 samples unless given another count: s.e. up to "
                                       "0.025)")})
    cc = res["conditional_on_severe_days"]["insample"]["block_20"]
    for b in ("1.0", "0.7"):
        for k in AUDIT_BINS:
            c, cd = cc["audit_bins_copies"][k], cc["audit_bins_distinct"][k]
            if not c["draws"]:
                continue
            bb = c["by_b"][bkey(float(b))]
            aud, here, rec = AUDIT["conditional"]["p_pass"][b][k], bb["p_pass"], bb["audit_method_recentred_p_pass"]
            n_aud = AUDIT["conditional"]["draws_in_cell"][k]
            rows.append({"item": (f"(iii) in-sample world, block 20, severe days {k}, counted as copies as the audit "
                                  f"counted them: P(pass) at b = {b}"),
                         "audit": aud, "this_script": here,
                         "this_script_mc_se": bb["p_pass_mc_se"], "draws_in_cell": c["draws"],
                         "share_of_cell_with_a_repeated_severe_session": c["share_with_a_repeated_severe_session"],
                         "this_script_with_the_audit_method": rec,
                         "difference_from_method": here - rec, "remaining_difference": rec - aud,
                         "audit_mc_se_at_this_p": float(np.sqrt(rec * (1 - rec) / n_aud)),
                         "this_script_counting_distinct_severe_days": (cd["by_b"][bkey(float(b))]["p_pass"]
                                                                       if cd["draws"] else None),
                         "this_script_counting_distinct_severe_days_mc_se": (cd["by_b"][bkey(float(b))]["p_pass_mc_se"]
                                                                             if cd["draws"] else None),
                         "draws_in_cell_counting_distinct": cd["draws"],
                         "cause": (f"method (rescaled here, recentred in the audit) and the audit's Monte Carlo error "
                                   f"({n_aud} of its 800 draws in this cell). Both count a session drawn twice as two "
                                   "severe days (e_conditional_oc.py sums the draw counts of severe sessions); a real "
                                   "sample cannot repeat a day, so the value counting distinct severe days, the "
                                   "convention of by_distinct_count, is beside it")})
    for world, label in (("w2026", "(i) 2026-like"), ("insample", "(ii) episodic, the audit's in-sample world")):
        o = res["oc"][world]["block_20"]["by_b"]
        pb = res["worlds"][world]["per_b"]
        b0 = res["worlds"][world]["population_slope_b0"]
        for b in ("1.0", "0.8", "0.7"):
            aud, here = AUDIT[world]["rescaled"]["p_pass"]["20"][b], o[bkey(float(b))]["p_pass"]
            se_aud = float(np.sqrt(here * (1 - here) / 400))
            if world == "w2026":
                cause = (f"the same method; remaining: the q source (the audit: v2's frozen q on 2026, population "
                         f"slope {AUDIT['v2_population_slope_2026']['value']}; here v3's in-sample q, population "
                         f"slope {b0:.3f}), which moves the slope's sd at each b (it scales with b / b0), and the "
                         "audit's Monte Carlo error (400 draws for each b, drawn separately)")
            else:
                cause = (f"the same world and method: population BSS of q_b {pb[bkey(float(b))]['population_bss']:.4f} "
                         f"here, {AUDIT['rescaled_population_bss'][b]} in the audit's printout; the difference is the "
                         "audit's Monte Carlo error (400 draws for each b, drawn separately)")
            rows.append({"item": f"{label}, block 20, q rescaled in both: P(pass) at b = {b}",
                         "audit": aud, "this_script": here, "this_script_mc_se": o[bkey(float(b))]["p_pass_mc_se"],
                         "difference": here - aud, "audit_mc_se_at_this_p": se_aud,
                         "difference_in_audit_mc_se": (here - aud) / se_aud if se_aud > 0 else None,
                         "cause": cause})
    for world, aud in (("insample", "about 3 (pass) and about 2.2 (fail)"),
                       ("w2026", "8-14 for a pass ('rebound samples')")):
        lr = res["oc"][world]["block_20"]["likelihood_ratios"]["b_1.00_vs_b_0.70"]
        rows.append({"item": f"{world}, block 20: odds of b = 1.0 against b = 0.7 after a pass / a fail",
                     "audit": aud, "this_script_pass_multiplies_odds_by": lr["pass_multiplies_odds_by"],
                     "this_script_pass_mc_se": lr["pass_mc_se"],
                     "this_script_fail_divides_odds_by": lr["fail_divides_odds_by"],
                     "this_script_fail_mc_se": lr["fail_mc_se"],
                     "cause": "the same comparison; differences are method and Monte Carlo error"})
    bs = (1.0, 0.8, 0.7)
    oe = res["oc"]["one_episode"]["block_20"]
    oer = res["oc"]["one_episode_resampled"]["block_20"]
    ins = res["oc"]["insample"]["block_20"]["by_b"]
    w26 = res["oc"]["w2026"]["block_20"]["by_b"]
    ep = res["worlds"]["one_episode"]["episode"]
    n_ep = ep["severe_days_in_span"]
    kc = res["conditional_on_severe_days"]["insample"]["block_20"]["by_distinct_count"].get(str(n_ep))
    kn = kc.get("no_repeat") if kc and kc["draws"] else None

    def lr07(o):
        x = o["likelihood_ratios"]["b_1.00_vs_b_0.70"]
        return {k: x[k] for k in ("pass_multiplies_odds_by", "pass_mc_se", "fail_divides_odds_by", "fail_mc_se")}

    rows.append({"item": ("(ii) 'one episode the size of April 2025 in the 400 sessions': the audit's numbers and "
                          "four readings of it, block 20"),
                 "audit": AUDIT["insample"]["fix_text"],
                 "episode": (f"{ep['first_shock_day']}..{ep['span_end']} ({ep['span_sessions']} sessions, "
                             f"{n_ep} severe days)"),
                 "this_script_insample_world_p_pass_b_1.0_0.8_0.7": [ins[bkey(b)]["p_pass"] for b in bs],
                 f"this_script_insample_world_given_{n_ep}_distinct_severe_days_p_pass_b_1.0_0.8_0.7":
                     ([kc["by_b"][bkey(b)]["p_pass"] for b in bs] if kc and kc["draws"] else None),
                 f"this_script_insample_world_given_{n_ep}_distinct_severe_days_none_repeated_p_pass_b_1.0_0.8_0.7":
                     ([kn["by_b"][bkey(b)]["p_pass"] for b in bs] if kn and kn["draws"] else None),
                 f"this_script_insample_world_given_{n_ep}_distinct_severe_days_draws_and_none_repeated_draws":
                     ([kc["draws"], kn["draws"]] if kn else None),
                 "this_script_one_episode_world_span_fixed_p_pass_b_1.0_0.8_0.7":
                     [oe["by_b"][bkey(b)]["p_pass"] for b in bs],
                 "this_script_one_episode_resampled_world_p_pass_b_1.0_0.8_0.7":
                     [oer["by_b"][bkey(b)]["p_pass"] for b in bs],
                 "this_script_likelihood_ratios_b_1.0_vs_0.7_one_episode_span_fixed": lr07(oe),
                 "this_script_likelihood_ratios_b_1.0_vs_0.7_one_episode_resampled": lr07(oer),
                 "this_script_slope_sd_at_b_1.00_w2026_one_episode_one_episode_resampled_insample":
                     [w26["b_1.00"]["slope_sd"], oe["by_b"]["b_1.00"]["slope_sd"],
                      oer["by_b"]["b_1.00"]["slope_sd"], ins["b_1.00"]["slope_sd"]],
                 "this_script_sd_over_median_printed_se_one_episode_one_episode_resampled":
                     [oe["sd_over_median_printed_se"], oer["sd_over_median_printed_se"]],
                 "reading": ("one_episode holds the episode's sessions fixed in every draw: it conditions on that "
                             "episode's realized outcomes and leaves out its sampling variability. Its P(pass) at "
                             "b = 1.0 and its likelihood ratios are therefore upper bounds, and its P(pass) at b = 0.7 "
                             "a lower bound, for a sample holding one such episode. It is not the OC with an episode "
                             "the size of April 2025, and it does not show that such a sample gives an OC as sharp as "
                             "the 2026-like world. one_episode_resampled also draws the episode's sessions (iid within "
                             "its span); it is still conditional on the same days. The in-sample world, and its cell "
                             "for the episode's count of distinct severe days, remain the episodic reference"),
                 "cause": ("the audit's numbers come from the in-sample world (all in-sample sessions), in which the "
                           "number of severe days among the 400 sessions varies from draw to draw "
                           "(severe_days_per_draw); the conditional table gives that world's OC at each count of "
                           "distinct severe days, the episode's own count included")})
    return rows


# ------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stock", default=str(REPO / "outputs/v3/stock_fear_v3_insample.csv.gz"))
    ap.add_argument("--market", default=str(REPO / "outputs/v3/market_fear_v3_insample.csv"))
    ap.add_argument("--frozen", default=str(REPO / "config/frozen_v3.json"))
    ap.add_argument("--reference", default=str(REPO / "outputs/v3/estimation_reference.json"),
                    help="estimation_reference.json for the reproduction check, or 'none'")
    ap.add_argument("--registered", default=str(HERE.parent / "oc_h2.json"),
                    help="the registered normal-approximation table (research/v3/operating-characteristics/oc_h2.json), "
                         "or 'none'")
    ap.add_argument("--out", default=str(HERE / "oc_h2_episodes.json"))
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--check-draws", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=min(len(WORLDS) * len(BLOCKS), os.cpu_count() or 1),
                    help="parallel processes for the eight world-and-block runs (the output does not depend on it)")
    a = ap.parse_args(argv)
    if a.draws < 2:
        raise SystemExit("--draws must be at least 2")
    pairs = rules_h2.load_insample_pairs(a.stock, a.market)
    clim = rules_h2.climatology(a.frozen)
    panel = Panel(pairs, clim)
    ref = None if a.reference.lower() == "none" else a.reference
    repro = reproduce(panel, ref)
    worlds, episode = build_worlds(panel)
    res = {"worlds": {}, "oc": {}, "conditional_on_severe_days": {}}
    described = {}
    for name in WORLDS:
        desc, b0, transforms, Lmb = describe_world(panel, name, worlds[name], episode)
        res["worlds"][name] = desc
        res["oc"][name], res["conditional_on_severe_days"][name] = {}, {}
        described[name] = (b0, transforms, Lmb)
    _JOB.update(panel=panel, worlds=worlds, described=described, draws=a.draws, seed=a.seed,
                check_draws=a.check_draws)
    configs = [(name, block) for name in WORLDS for block in BLOCKS]
    jobs = max(1, min(a.jobs, len(configs)))
    import multiprocessing
    if jobs > 1 and "fork" in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            sims = pool.map(_simulate_config, configs, chunksize=1)
    else:
        sims = [_simulate_config(c) for c in configs]
    for (name, block), sim in zip(configs, sims):
        b0 = described[name][0]
        k_max = res["worlds"][name]["severe_days_in_population"]
        res["oc"][name][f"block_{block}"] = summarize(sim, b0, a.draws, k_max)
        res["conditional_on_severe_days"][name][f"block_{block}"] = conditional(sim, b0, k_max)
        print(f"{name} block {block}: P(pass) " + " ".join(
            f"{b}:{res['oc'][name][f'block_{block}']['by_b'][bkey(b)]['p_pass']:.3f}" for b in SLOPES), flush=True)
    inputs = {k: {"path": rules_h2.rel(p), "sha256": rules_h2.sha256(p)} for k, p in
              (("stock", a.stock), ("market", a.market), ("frozen", a.frozen))}
    if ref is not None:
        inputs["reference"] = {"path": rules_h2.rel(ref), "sha256": rules_h2.sha256(ref)}
    registered = None
    if a.registered.lower() != "none":
        import json
        reg = json.loads(Path(a.registered).read_text())["table"]
        registered = {"source": rules_h2.rel(a.registered) + " (docs/PREREGISTRATION_v3.md:96-99)",
                      "what": "P(slope in band) under a normal approximation with a day-clustered s.e. scaled to N = 400",
                      **{k: {"se": reg[k]["se"], **{bkey(float(b)): reg[k][f"P_band|b={b}"]
                                                    for b in ("1.0", "0.9", "0.8", "0.7")}}
                         for k in ("2026:N=400", "dev:N=400")}}
        inputs["registered"] = {"path": rules_h2.rel(a.registered), "sha256": rules_h2.sha256(a.registered)}
    doc = {
        "about": ("P-H2's operating characteristic by dependence at N = 400 sessions, for addendum A3 (eval audit "
                  "F1, fix (1)(a)). In-sample data only; it changes no hypothesis, statistic, threshold, N or "
                  "verdict mapping."),
        "design": {
            "n_sessions": N_SESSIONS, "draws_per_world_and_block": a.draws, "seed": a.seed,
            "rng": "numpy default_rng([seed, world code, block]); world codes " + str(WORLD_CODE),
            "blocks": list(BLOCKS), "true_slopes_b": list(SLOPES),
            "rule": ("pass iff BSS vs the frozen climatology > 0 and 0.8 <= pooled slope <= 1.25 "
                     "(docs/PREREGISTRATION_v3.md:49; src/fearsignal/report.py:50)"),
            "bootstrap": ("whole target sessions, circular stationary bootstrap (the algorithm of "
                          "fearsignal.stats.stationary_bootstrap_indices) of the world's pool; one_episode adds the "
                          "episode's span once, unchanged; one_episode_resampled adds as many sessions drawn with "
                          "replacement from the span (iid within the span)"),
            "rescaling": ("logit q_b = m + (logit q - m) * b0 / b with b0 the world's population slope and m its "
                          "mean logit q (both weighted by the expected count of each session in a draw)"),
            "statistics": ("slope: fearsignal.stats.logistic_calibration on the stacked stock-days (each drawn copy "
                           "of a session its own cluster); BSS as fearsignal.validate.tail_forecast; checked against "
                           "validate.tail_forecast on explicit 400-session panels"),
            "composition_count": ("distinct severe days among the 400 drawn sessions: sessions with at least half "
                                  "of the scored names at x >= 3 (rules_h2.py), each counted once however many times "
                                  "the bootstrap drew it (a real sample cannot repeat a day; a draw can). Each cell of "
                                  "by_distinct_count gives the share of its draws holding a repeated severe session "
                                  "and a no_repeat sub-cell with only the draws holding none. A world's cells run "
                                  "from 0 to its own number of severe days (worlds.<world>.severe_days_in_population: "
                                  + ", ".join(f"{n} {res['worlds'][n]['severe_days_in_population']}" for n in WORLDS)
                                  + "); more cannot occur. audit_bins_copies counts copies, the audit's convention "
                                  "(e_conditional_oc.py), and serves only the comparison with the audit"),
            "mc_se": ("sqrt(p (1 - p) / draws) for each P(pass), with a conditional cell's own draws for its cells; "
                      "likelihood ratios by the delta method on the same draws"),
            "mc_se_max_p_pass": float(0.5 / np.sqrt(a.draws)),
            "scope": ("the worlds borrow the dependence of in-sample days; the prospective sample's composition is "
                      "unknown, hence a range by dependence and a table by the realized count of distinct severe "
                      "days"),
            "tail_climatology": clim,
        },
        "inputs": inputs,
        "code_sha256": {"oc_h2_episodes.py": rules_h2.sha256(Path(__file__)),
                        "rules_h2.py": rules_h2.sha256(HERE / "rules_h2.py"),
                        "src/fearsignal/stats.py": rules_h2.sha256(REPO / "src/fearsignal/stats.py"),
                        "src/fearsignal/validate.py": rules_h2.sha256(REPO / "src/fearsignal/validate.py")},
        "reproduction": repro,
        "registered_normal_approximation": registered,
        **res,
        "audit": AUDIT,
    }
    doc["design"]["largest_p_pass_mc_se"] = {
        "oc": max(bb["p_pass_mc_se"] for w in res["oc"].values() for blk in w.values()
                  for bb in blk["by_b"].values()),
        "conditional_by_distinct_count": {name: max((bb["p_pass_mc_se"] for blk in w.values()
                                                     for c in blk["by_distinct_count"].values() if c["draws"]
                                                     for bb in c["by_b"].values()), default=None)
                                          for name, w in res["conditional_on_severe_days"].items()},
        "conditional_no_repeat": {name: max((bb["p_pass_mc_se"] for blk in w.values()
                                             for c in blk["by_distinct_count"].values()
                                             if c["draws"] and c["no_repeat"]["draws"]
                                             for bb in c["no_repeat"]["by_b"].values()), default=None)
                                  for name, w in res["conditional_on_severe_days"].items()},
    }
    doc["audit_comparison"] = audit_comparison(doc)
    rules_h2.write_json(doc, a.out)
    print(f"wrote {a.out}")
    return doc


if __name__ == "__main__":
    main()
