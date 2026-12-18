"""Scoring, outcomes, episodes and the promotion test of the daily leveraged-fund runs (LIVE_LETF sections 6.8, 11).

Pure: no file, network or clock. Part A of letf-live-1.0 (research/fy/docs/LIVE_LETF.md 18.3); part B's runner
(fyl_resolve, fyl_score) and the DEV calibration study (fy_calib) call these functions.

- floor_renorm, informative, row_scores, run_score: the three-way log score (floor 1e-4) and the Brier score of the
  exit category (TP, STOP, TIME), model minus comparator, equal weight per pair (11.1, 11.2).
- resolve_path: the exit of one position on one price basis, in the order of 6.8 (= letf_engine._find_exit).
- selloff_days, clusters: the selloff episodes of 11.3 (= research/edge/scoreedge.selloff_days) and their 30-session
  clusters.
- promotion_stat, look_decision, false_promotion_sim: the test of 11.4.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

SCORER_VERSION = "fy-score-1.0"
FLOOR = 1e-4
INFORMATIVE_MAX = 0.98
CATEGORIES = ("TP", "STOP", "TIME")
LOOKS = (12, 18, 24, 36, 48)
C_PROMOTE = 2.5
C_HARM = -2.5
SELLOFF_RATIO, SELLOFF_BASE, SELLOFF_GAP = 1.25, 50, 5
MERGE_WINDOW = 30
_TOL = 1e-9                     # relative tolerance for touching a level (letf_engine._TOL)


# ----------------------------------------------------------------------------------------------------- row scores

def floor_renorm(P: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
    """P (n, 3) in CATEGORIES order -> active entries floored at FLOOR and renormalized over the active ones;
    inactive entries are 0 (a category the exit cannot produce, e.g. TP without a take-profit). A row with a
    non-finite active entry comes back all NaN."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    if P.shape[1] != 3:
        raise ValueError("P must have 3 columns (TP, STOP, TIME)")
    A = np.ones(P.shape, dtype=bool) if active is None else np.broadcast_to(np.asarray(active, dtype=bool), P.shape)
    bad = (A & ~np.isfinite(P)).any(axis=1)
    Q = np.where(A, np.maximum(np.nan_to_num(P, nan=0.0), FLOOR), 0.0)
    s = Q.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        Q = Q / s
    Q[bad] = np.nan
    return Q


def informative(Pm: np.ndarray, Pc: np.ndarray, thresh: float = INFORMATIVE_MAX) -> np.ndarray:
    """True where the mean of the two logged vectors puts at most `thresh` on every category (11.1, 9.4). Uses
    forecasts only. A row with a missing probability is not informative."""
    Pm = np.atleast_2d(np.asarray(Pm, dtype=float))
    Pc = np.atleast_2d(np.asarray(Pc, dtype=float))
    M = 0.5 * (Pm + Pc)
    ok = np.isfinite(M).all(axis=1)
    with np.errstate(invalid="ignore"):
        return ok & (np.nanmax(np.where(np.isfinite(M), M, -np.inf), axis=1) <= thresh + 1e-12)


def row_scores(Pm: np.ndarray, Pc: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Per-row scores on the logged (floored, renormalized) vectors: ls_e = log p_e(category), d = ls_m - ls_c
    (positive: the model was better), brier_e = Sum over the 3 categories of (p - 1{category})^2."""
    Pm = np.atleast_2d(np.asarray(Pm, dtype=float))
    Pc = np.atleast_2d(np.asarray(Pc, dtype=float))
    y = np.asarray(y, dtype=int).reshape(-1)
    if not (len(Pm) == len(Pc) == len(y)):
        raise ValueError("Pm, Pc and y must have the same length")
    if len(y) and (y.min() < 0 or y.max() > 2):
        raise ValueError("y must index CATEGORIES (0, 1, 2)")
    i = np.arange(len(y))
    with np.errstate(divide="ignore", invalid="ignore"):
        ls_m = np.log(Pm[i, y])
        ls_c = np.log(Pc[i, y])
    Y = np.zeros_like(Pm)
    Y[i, y] = 1.0
    return pd.DataFrame({"ls_m": ls_m, "ls_c": ls_c, "d": ls_m - ls_c,
                         "brier_m": ((Pm - Y) ** 2).sum(axis=1), "brier_c": ((Pc - Y) ** 2).sum(axis=1)})


def run_score(rows: pd.DataFrame) -> dict:
    """One run's scores from its per-row scores (columns pair_id, informative, ls_m, ls_c, d, brier_m, brier_c):
    the mean over pairs of each pair's mean over its informative rows (equal weight per pair). Brier: the scores and
    their difference model minus comparator, sign as is (negative: the model was better)."""
    need = ("pair_id", "informative", "ls_m", "ls_c", "d", "brier_m", "brier_c")
    miss = [c for c in need if c not in rows.columns]
    if miss:
        raise ValueError(f"run_score: missing columns {miss}")
    r = rows[rows["informative"].astype(bool)].copy()
    r = r[np.isfinite(r["d"].to_numpy(dtype=float))]
    out = {"d_run": float("nan"), "model_mean": float("nan"), "comp_mean": float("nan"),
           "brier_d_run": float("nan"), "brier_model_mean": float("nan"), "brier_comp_mean": float("nan"),
           "n_informative": int(len(r)), "n_pairs": int(r["pair_id"].nunique()) if len(r) else 0}
    if not len(r):
        return out
    r["bd"] = r["brier_m"].astype(float) - r["brier_c"].astype(float)
    g = r.groupby("pair_id", sort=True)[["d", "ls_m", "ls_c", "bd", "brier_m", "brier_c"]].mean()
    out.update({"d_run": float(g["d"].mean()), "model_mean": float(g["ls_m"].mean()),
                "comp_mean": float(g["ls_c"].mean()), "brier_d_run": float(g["bd"].mean()),
                "brier_model_mean": float(g["brier_m"].mean()), "brier_comp_mean": float(g["brier_c"].mean())})
    return out


# ------------------------------------------------------------------------------------------------------ outcomes

def _level(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def resolve_path(fund_open, fund_high, fund_low, fund_close, entry_close: float, tp: float | None,
                 stop: float | None, hold_eff: int) -> dict:
    """The exit of a position bought at `entry_close`, from the fund's bars of sessions 1..n (one price basis).

    Order within a session (6.8, = letf_engine._find_exit with stop_fill 'close' and no signal exit):
    1. open at or above the take-profit level: TP at the open (tp_gap);
    2. ruin (a close at or below 0): exit at 0; STOP when a stop is set, else TIME; ambiguous if the high reached the
       limit that session;
    3. close at or below the stop level: STOP at that close; ambiguous if the high reached the limit;
    4. high at or above the limit: TP at the limit;
    5. session hold_eff: TIME at its close (a session without a close: held to the next session with one).
    Levels are relative to the entry close with the engine's tolerance 1e-9. NaN tp/stop = none. Bars are taken as
    the engine repairs them (Market._finalize): on a session with a positive close a missing open is the close and
    the high is at least the open and the close.
    Returns {"category": TP|STOP|TIME|PENDING, "exit_k": int|None, "ambiguous", "tp_gap", "ruin"}; PENDING while
    the bars end before hold_eff (or before a close is known after it) and no exit occurred."""
    O = np.asarray(fund_open, dtype=float).reshape(-1)
    H = np.asarray(fund_high, dtype=float).reshape(-1)
    Lw = np.asarray(fund_low, dtype=float).reshape(-1)
    C = np.asarray(fund_close, dtype=float).reshape(-1)
    n = len(C)
    if not (len(O) == len(H) == len(Lw) == n):
        raise ValueError("resolve_path: open, high, low and close must have the same length")
    E = float(entry_close)
    if not (math.isfinite(E) and E > 0):
        raise ValueError("resolve_path: entry_close must be positive")
    hold_eff = int(hold_eff)
    if hold_eff < 1:
        raise ValueError("resolve_path: hold_eff must be >= 1")
    tpv, stv = _level(tp), _level(stop)
    tpl = E * (1.0 + tpv) if tpv is not None else math.inf
    stl = E * (1.0 - stv) if stv is not None else -math.inf
    for j in range(n):
        k = j + 1
        o, h, c = O[j], H[j], C[j]
        valid = math.isfinite(c) and c > 0
        if valid and not (math.isfinite(o) and o > 0):
            o = c                               # the engine's bar repair (Market._finalize): a missing open is the close
        if math.isfinite(o) and o > 0 and o >= tpl * (1 - _TOL):
            return {"category": "TP", "exit_k": k, "ambiguous": False, "tp_gap": True, "ruin": False}
        if math.isfinite(c) and c <= 0:
            hit = bool(math.isfinite(h) and h >= tpl * (1 - _TOL))
            return {"category": "STOP" if stv is not None else "TIME", "exit_k": k, "ambiguous": hit,
                    "tp_gap": False, "ruin": True}
        if valid:
            hh = max(h if math.isfinite(h) else -math.inf, o, c)     # the repaired high brackets open and close
            tph = hh >= tpl * (1 - _TOL)
            if c <= stl * (1 + _TOL):
                return {"category": "STOP", "exit_k": k, "ambiguous": bool(tph), "tp_gap": False, "ruin": False}
            if tph:
                return {"category": "TP", "exit_k": k, "ambiguous": False, "tp_gap": False, "ruin": False}
            if k >= hold_eff:
                return {"category": "TIME", "exit_k": k, "ambiguous": False, "tp_gap": False, "ruin": False}
    return {"category": "PENDING", "exit_k": None, "ambiguous": False, "tp_gap": False, "ruin": False}


# ------------------------------------------------------------------------------------------- episodes and clusters

def selloff_days(vix: pd.Series, ratio: float = SELLOFF_RATIO, base: int = SELLOFF_BASE,
                 gap: int = SELLOFF_GAP) -> tuple[list, list]:
    """(selloff days, episode first days) on a session-indexed VIX close series: a selloff day's close is at least
    `ratio` x the mean of the prior `base` closes; a selloff day starts an episode when the previous selloff day is
    more than `gap` sessions earlier (= research/edge/scoreedge.selloff_days)."""
    v = pd.Series(vix).dropna()
    b = v.rolling(int(base)).mean().shift(1)
    days = list(v.index[(v >= ratio * b).to_numpy()])
    pos = {d: i for i, d in enumerate(v.index)}
    eps, last = [], None
    for d in days:
        if last is None or pos[d] - pos[last] > gap:
            eps.append(d)
        last = d
    return days, eps


def clusters(episode_starts: Sequence, sessions: Sequence, window: int = MERGE_WINDOW) -> pd.DataFrame:
    """Clusters of episodes (11.3): an episode whose first day is more than `window` sessions after the first day of
    the current cluster starts a new cluster; otherwise it joins it. Columns cluster_id (1, 2, ...), first_day,
    episode_starts (';'-joined). Session positions come from `sessions` (every episode start must be one)."""
    ss = [pd.Timestamp(s) for s in sessions]
    pos = {s: i for i, s in enumerate(ss)}
    starts = sorted(pd.Timestamp(e) for e in episode_starts)
    rows, cur, cur_first = [], None, None
    for e in starts:
        if e not in pos:
            raise ValueError(f"clusters: episode start {e.date()} is not a session")
        if cur is None or pos[e] - pos[cur_first] > window:
            cur = {"cluster_id": len(rows) + 1, "first_day": str(e.date()), "episode_starts": [str(e.date())]}
            cur_first = e
            rows.append(cur)
        else:
            cur["episode_starts"].append(str(e.date()))
    out = pd.DataFrame([{**r, "episode_starts": ";".join(r["episode_starts"])} for r in rows],
                       columns=["cluster_id", "first_day", "episode_starts"])
    out["cluster_id"] = out["cluster_id"].astype(int)
    return out


# ------------------------------------------------------------------------------------------------ the promotion test

def _t(d: np.ndarray) -> tuple[float, float, float]:
    n = len(d)
    if n < 2:
        return float(np.mean(d)) if n else float("nan"), float("nan"), float("nan")
    m, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    t = m / (sd / math.sqrt(n)) if sd > 0 else (math.copysign(math.inf, m) if m != 0 else float("nan"))
    return m, sd, t


def promotion_stat(d: np.ndarray) -> dict:
    """{"n", "mean", "sd", "t", "i_star", "t_loo"} of complete-cluster scores d_1..d_n (11.4): t = mean / (sd /
    sqrt(n)) (sd with ddof 1); i_star = argmax |d_i - mean| (first on ties); t_loo = t without i_star."""
    d = np.asarray(d, dtype=float).reshape(-1)
    if not np.all(np.isfinite(d)):
        raise ValueError("promotion_stat: every cluster score must be finite (void clusters are left out)")
    m, sd, t = _t(d)
    if len(d):
        i_star = int(np.argmax(np.abs(d - np.mean(d))))
        t_loo = _t(np.delete(d, i_star))[2]
    else:
        i_star, t_loo = -1, float("nan")
    return {"n": int(len(d)), "mean": m, "sd": sd, "t": t, "i_star": i_star, "t_loo": t_loo}


def look_decision(stat: dict, looks: Sequence[int] = LOOKS, c: float = C_PROMOTE, harm: float = C_HARM) -> str:
    """Decision at n = stat['n'] complete clusters: 'not_a_look' unless n is a look; 'promote' if mean > 0, t >= c
    and t_loo >= c; 'harm_stop' if t <= harm; at the last look without either: 'ended'; else 'continue'. After the
    last look ('n' beyond it): 'ended'."""
    n = int(stat["n"])
    looks = tuple(int(x) for x in looks)
    if n > max(looks):
        return "ended"
    if n not in looks:
        return "not_a_look"
    m, t, tl = float(stat["mean"]), float(stat["t"]), float(stat["t_loo"])
    if m > 0 and t >= c and tl >= c:
        return "promote"
    if t <= harm:
        return "harm_stop"
    return "ended" if n == max(looks) else "continue"


def false_promotion_sim(n_rep: int, seed: int = 20261218, looks: Sequence[int] = LOOKS, c: float = C_PROMOTE,
                        harm: float = C_HARM) -> float:
    """Share of null worlds (d iid N(0, 1)) promoted at some look, with the harm stop ending a world first (11.4,
    D1 8.4: about 2.7% over the five looks)."""
    rng = np.random.default_rng(int(seed))
    looks = tuple(int(x) for x in looks)
    nmax = max(looks)
    promoted = 0
    done = 0
    block = 20000
    while done < n_rep:
        b = min(block, n_rep - done)
        D = rng.standard_normal((b, nmax))
        alive = np.ones(b, dtype=bool)
        prom = np.zeros(b, dtype=bool)
        for n in looks:
            x = D[:, :n]
            m = x.mean(axis=1)
            sd = x.std(axis=1, ddof=1)
            t = m / (sd / math.sqrt(n))
            dev = np.abs(x - m[:, None])
            i_star = np.argmax(dev, axis=1)
            mask = np.ones_like(x, dtype=bool)
            mask[np.arange(b), i_star] = False
            xl = x[mask].reshape(b, n - 1)
            ml = xl.mean(axis=1)
            sdl = xl.std(axis=1, ddof=1)
            tl = ml / (sdl / math.sqrt(n - 1))
            p = alive & (m > 0) & (t >= c) & (tl >= c)
            prom |= p
            alive &= ~p
            alive &= ~(t <= harm)
        promoted += int(prom.sum())
        done += b
    return promoted / float(n_rep)
