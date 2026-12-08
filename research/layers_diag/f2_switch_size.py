"""How large F2's promotion switch would be, measured on pre-sample days only (eval audit of
2026-12-05, completeness gap 5; docs/LAYERS.md, "Declared 2026-12-05: what F2's promotion switches").

Reported only. Nothing here changes F2's spec, sample, threshold, test, harm stop, drift label, its
read or the read's promote flag (research/live/layers.py:749), config/layers_lock.json or any pinned
code. The script reads no live file and starts no part of any read.

docs/LAYERS.md:205-207 says only that, if F2's read passes, q_F2 "becomes the headline q as a new
version". This script measures, on v3's in-sample target sessions, what that switch would change, so
the declaration can be designed on pre-sample days, before any F2 read statistic exists.

The replay
----------
q_F2 on every target session 2023-11-01..2026-11-23, as layers._insample_f2 forms it on pre-sample days
with the stored calendar (research/live/layers.py; it feeds F2's count line ``f2_history`` and its drift
monitor):
* pairs as research/live/fit_layers.py's ``tail_pairs``: q = v3's q_next made at the close before the
  target, y = 1 if x >= 3 on the target, for every name with both;
* reaction sessions by the repo's rule (``fit_layers.reaction_sessions``, i.e. trading/explore.py's
  ``earnings_sessions``) on data/raw/earnings_calendar.json, the stored calendar (fetched 2026-11-28).
  That rule also keeps an unverified date whose fiscal quarter has no verified row, where the live layer
  keeps raw q (docs/LAYERS.md:176-179): ``replay.reaction_stock_days_from_unverified_rows_only`` lists the
  replay's reaction stock-days that only such a row flags;
* q_F2 = p_E on a reaction session, sigmoid(logit q + d_N) on every other stock-day (q clipped to
  [1e-6, 1 - 1e-6]), with p_E and d_N read from config/layer_earnings_f2.json.
The replay must reproduce the spec's fit block (stock-days, reaction stock-days, reaction hits, and the
in-sample log-loss gain per stock-day within 1e-12), and v3's pool below must equal
``fearsignal.forecast.history()``'s, or the script stops and writes nothing.

What it measures (the replay's full-day targets)
------------------------------------------------
On a half-day target the declared version keeps v3's raw q and range (docs/LAYERS.md:141-143 and the
declaration), so nothing switches there. The half-days among the replay's targets
(``fearsignal.forecast.HALF_DAYS``; ``replay.half_day_targets``) stay in the replay, its fit block and
both pools, as the layer has them, but every figure below is measured on the other targets
(``replay.evaluated_sessions``).
1. ``switch``: the count's model mean moves by D = sum q_F2 - sum q_v3 over the day's scored names. Its
   distribution on all days, on report days (at least one reaction name), on days without a report, on
   the heavy report days (reaction names at or above the 90th percentile of report days), and the 10
   heaviest report days with their dates and counts.
2. ``at_risk_top5``: the 5 highest q, by q_v3 and by q_F2 (ties at p_E ordered by q_v3, then by name).
   Every non-reaction q moves by the same increasing map, so only reaction names can change the list.
3. ``analog_window``: the count range's similar days as research/live/guard.py builds them
   (``guard.analog_counts``: the days whose model mean is within +-25% of today's, or, with fewer than
   40 such days, the 40 nearest by |log model mean| with their counts scaled and capped), in four forms:
   - ``v3``: keyed on sum q_v3 in v3's pool, ``forecast.history()`` (v3's in-sample days,
     2023-07-11..2026-11-23): the range published now;
   - ``naive``: keyed on sum q_F2 in v3's pool (only the model mean switched);
   - ``replay``: keyed on sum q_F2 in the pool of q_F2 replayed on pre-sample days (per day, the sum of
     q_F2 and the realized count, 2023-11-01..2026-11-23), as ``layers.f2_history``: the
     ``count_range_F2`` every layers file already carries (research/live/layers.py:355, :366);
   - ``rescaled``: v3's own window, its realized counts multiplied by r = sum q_F2 / sum q_v3 and capped
     at the number of names: linear scaling, as guard.py's fallback scales counts (guard.py:356). H's
     binomial thinning (research/live/layers.py:151) cannot raise counts, and r is above 1 on more than
     half of report days (``switch.report_days.ratio_F2_over_v3``).
   For each form against ``v3``: how often the set of similar days differs, their overlap (Jaccard), how
   often and by how much the 90% range's upper end moves (q95: the count flag fires in practice only
   above it, docs/LIVE.md:38-42), how often the 40-day fallback is used, and the share of similar days
   whose origin closed in fear (M_pct >= 1.5 at the close before the similar day's target).
4. ``count_range``: each form's count flag on the evaluated days, the realized count outside the 90%
   range (above q95 or below q05) as ``forecast.score`` defines it; the share of days whose q05 is above
   0 (a range that could flag too few drops); and the mean continuous ranked probability score (CRPS)
   of the realized count under the similar days' counts, a proper score of the whole range (lower is
   better); for pairs of forms, the daily CRPS difference, with the EWC(8) t of research/live/layers.py's
   ``ewc`` over all evaluated days in time order (``paired_crps``). These are in-sample replays, not null
   rates: v3's q and F2's parameters were fitted on the same days.

Every figure in 3 and 4 is computed with the target's +-20 sessions left out of the pool, as the
audit's replays did (docs/LIVE.md:433-434), so that a target is never among its own similar days, as
in live use (``leave_out_20``, the primary figures), and again with the whole pool (``full_pool``).
Nothing is drawn at random: there is no seed and no Monte Carlo error.

Inputs (read only): outputs/v3/stock_fear_v3_insample.csv.gz, outputs/v3/market_fear_v3_insample.csv,
config/layer_earnings_f2.json, config/frozen_v3.json (the universe's order) and
data/raw/earnings_calendar.json. The calendar was fetched on 2026-11-28 and holds report dates through
2026-11-24: rows dated after 2026-11-23 are dropped as it is read, before any rule sees them (its
``calendar`` block counts them). Any other input row dated after 2026-11-23, and any target after it,
stops the script (exit status 1, nothing written).

Output: outputs/layers_diag/f2_switch_size.json (sorted keys, indent 1, trailing newline; floats rounded
to 6 decimals; a rerun on the same inputs is byte-identical). Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python research/layers_diag/f2_switch_size.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "research" / "live"), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit, logit  # noqa: E402

import fit_layers as FL  # noqa: E402
import guard  # noqa: E402
import layers as LY  # noqa: E402
from fearsignal import forecast  # noqa: E402

CUT = pd.Timestamp("2026-11-23")          # v3's estimation end; nothing later is read
FROM = FL.F2_FROM                         # 2023-11-01: F2's fit window and pool start
CLIP = FL.CLIP                            # 1e-6, as layers.CLIP
LEAVE = 20                                # sessions left out on each side of a target (docs/LIVE.md:433-434)
FEAR = 1.5                                # a fear close: M_pct >= 1.5 (docs/LAYERS.md:346-347)
TOP = 5                                   # the at-risk list's length (docs/DAILY_MESSAGE.md:267)
HEAVY_Q = 0.90                            # heavy report days: reaction names at or above this quantile
N_HEAVIEST = 10
FORMS = ("v3", "naive", "replay", "rescaled")
GROUPS = ("all_days", "report_days", "non_report_days", "heavy_report_days")

DEFAULTS = {
    "stock": ROOT / "outputs/v3/stock_fear_v3_insample.csv.gz",
    "market": ROOT / "outputs/v3/market_fear_v3_insample.csv",
    "spec": ROOT / "config/layer_earnings_f2.json",
    "frozen": ROOT / "config/frozen_v3.json",
    "calendar": ROOT / "data/raw/earnings_calendar.json",
}
OUT = ROOT / "outputs" / "layers_diag" / "f2_switch_size.json"
CODE = ("research/layers_diag/f2_switch_size.py", "research/live/fit_layers.py", "research/live/guard.py",
        "research/live/layers.py", "src/fearsignal/forecast.py", "src/fearsignal/trading/explore.py")
PAIRS = (("replay", "rescaled"), ("replay", "v3"), ("rescaled", "v3"), ("naive", "v3"), ("replay", "naive"))


class Refused(SystemExit):
    """A row or a target after 2026-11-23 reached the script: nothing is computed or written (exit 1)."""

    def __init__(self, why: str):
        super().__init__(f"f2_switch_size refused, nothing written: {why}")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _r(v) -> float | None:
    v = float(v)
    return round(v, 6) if np.isfinite(v) else None


def _no_row_after_cut(dates, what: str) -> None:
    d = pd.DatetimeIndex(pd.to_datetime(pd.Index(dates))).dropna()
    if len(d) and d.max() > CUT:
        raise Refused(f"{what} has a row dated {d.max().date()}, after {CUT.date()}")


# --------------------------------------------------------------------------- inputs, cut at 2026-11-23

def load_stock(path: Path) -> pd.DataFrame:
    """v3's in-sample stock outputs (date, ticker, x, q_next); refuses a row after the cut."""
    st = pd.read_csv(path, usecols=["date", "ticker", "x", "q_next"], parse_dates=["date"])
    _no_row_after_cut(st["date"], Path(path).name)
    return st


def load_mpct(path: Path) -> pd.Series:
    mk = pd.read_csv(path, index_col=0, parse_dates=True)
    _no_row_after_cut(mk.index, Path(path).name)
    return mk["M_pct"]


def load_calendar(path: Path) -> tuple[list[dict], dict]:
    """The stored calendar's rows dated on or before the cut (rows after it are dropped here, before any
    rule sees them; a row without a report date names no session and is dropped too)."""
    rows = json.loads(Path(path).read_text())["rows"]
    keep, after, undated = [], 0, 0
    for r in rows:
        d = (r.get("report") or {}).get("date")
        if not d:
            undated += 1
        elif pd.Timestamp(d) > CUT:
            after += 1
        else:
            keep.append(r)
    return keep, {"rows_read": len(rows), "rows_kept": len(keep), "dropped_dated_after_cut": after,
                  "dropped_without_date": undated}


def v3_wide(st: pd.DataFrame, tickers: list[str]) -> dict:
    """(T x N) frames on v3's own session grid, as fit_layers.v3_tables builds them."""
    grid = pd.DatetimeIndex(sorted(st["date"].unique()))
    _no_row_after_cut(grid, "the v3 panel")
    wide = {k: st.pivot(index="date", columns="ticker", values=k).reindex(index=grid, columns=tickers)
            for k in ("x", "q_next")}
    return {"grid": grid, "tickers": list(tickers), **wide}


class _Rows:
    """The cut calendar in place of its file: fit_layers.reaction_sessions reads it with read_text()."""

    def __init__(self, rows: list[dict]):
        self._text = json.dumps({"rows": rows})

    def read_text(self) -> str:
        return self._text


def reaction_sessions(grid: pd.DatetimeIndex, tickers: list[str], rows: list[dict]) -> pd.DataFrame:
    """The repo's reaction-session rule (fit_layers.reaction_sessions) on the cut calendar."""
    for r in rows:
        if pd.Timestamp(r["report"]["date"]) > CUT:
            raise Refused(f"a calendar row dated {r['report']['date']} reached the reaction rule")
    E = FL.reaction_sessions(grid, tickers, _Rows(rows))
    _no_row_after_cut(E.index[E.to_numpy().any(axis=1)], "the reaction sessions")
    return E


def unverified_only(v: dict, rows: list[dict], P: pd.DataFrame) -> list[list[str]]:
    """The replay's reaction stock-days [date, ticker] that only an unverified row flags: the repo's rule
    keeps an unverified date whose fiscal quarter has no verified row, where the live layer keeps raw q
    (docs/LAYERS.md:176-179). The same rule is run on the verified rows alone, and the two are compared."""
    Ev = reaction_sessions(v["grid"], v["tickers"], [r for r in rows if r["report"].get("verified")])
    ev = Ev.reindex(index=v["grid"], columns=v["tickers"]).fillna(False).to_numpy(bool)[P.t, P.n]
    m = P.e.to_numpy(bool) & ~ev
    return sorted([str(pd.Timestamp(d).date()), str(tk)] for d, tk in zip(P.date[m], P.ticker[m]))


# --------------------------------------------------------------------------- the replay

def replay(v: dict, E: pd.DataFrame, p_E: float, d_N: float, start=FROM, end=CUT) -> pd.DataFrame:
    """Stock-day pairs (date, ticker, q = q_v3, y, e = reaction session, q2 = q_F2) for the targets in
    [start, end], exactly as layers._insample_f2 forms them. Refuses any target after 2026-11-23."""
    if pd.Timestamp(end) > CUT:
        raise Refused(f"targets through {pd.Timestamp(end).date()} were asked; the replay ends at {CUT.date()}")
    _no_row_after_cut(v["grid"], "the v3 panel")
    P = FL.tail_pairs(v)
    P = P[(P.date >= pd.Timestamp(start)) & (P.date <= pd.Timestamp(end))].copy()
    P["e"] = E.reindex(index=v["grid"], columns=v["tickers"]).fillna(False).to_numpy(bool)[P.t, P.n]
    P["q2"] = np.where(P.e, p_E, expit(logit(np.clip(P.q, CLIP, 1 - CLIP)) + d_N))
    return P


def v3_pool(st: pd.DataFrame) -> pd.DataFrame:
    """Daily (model mean, realized count) exactly as fearsignal.forecast.history() builds v3's pool."""
    q = st.pivot(index="date", columns="ticker", values="q_next")
    x = st.pivot(index="date", columns="ticker", values="x")
    pred = q.shift(1).where(x.notna()).sum(axis=1, min_count=1)
    real = (x >= 3).sum(axis=1).where(x.notna().any(axis=1))
    counts = pd.DataFrame({"pred": pred, "real": real}).dropna()
    return counts[counts.index > counts.index.min()]


def f2_pool(P: pd.DataFrame) -> pd.DataFrame:
    """Daily (sum of q_F2, realized count), as layers.f2_history builds it."""
    g = P.groupby("date")
    return pd.DataFrame({"pred": g.q2.sum(), "real": g.y.sum()})


def daily(P: pd.DataFrame) -> pd.DataFrame:
    g = P.groupby("date")
    d = pd.DataFrame({"names": g.size(), "reaction_names": g.e.sum().astype(int), "sum_q_v3": g.q.sum(),
                      "sum_q_F2": g.q2.sum(), "realized": g.y.sum().astype(int)})
    d["diff"] = d.sum_q_F2 - d.sum_q_v3
    return d


def fit_block(P: pd.DataFrame) -> dict:
    """The spec's fit block, recomputed from the replay (fit_layers.fit_f2's definitions)."""
    e = P.e.to_numpy(bool)
    gain = np.mean(FL._ll(P.q2.to_numpy(), P.y.to_numpy()) - FL._ll(P.q.to_numpy(), P.y.to_numpy()))
    return {"targets": [str(P.date.min().date()), str(P.date.max().date())], "stock_days": int(len(P)),
            "reaction_stock_days": int(e.sum()), "reaction_hits": int(P.y[e].sum()),
            "in_sample_log_loss_gain_per_obs": float(gain)}


# --------------------------------------------------------------------------- the count's analog window

def analog(model_mean: float, pool: pd.DataFrame, n_names: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """(similar days, their counts, fallback used) as guard.analog_counts selects them. The counts are
    guard.analog_counts' own; the days are selected by the same rule and checked against them."""
    real, info = guard.analog_counts(model_mean, pool, n_names)
    lo, hi = model_mean * (1 - forecast.WINDOW), model_mean * (1 + forecast.WINDOW)
    win = ((pool.pred >= lo) & (pool.pred <= hi)).to_numpy()
    if int(win.sum()) >= guard.K_MIN:
        days = pool.index[win]
        same = np.array_equal(pool.real.to_numpy(float)[win], real)
    else:
        near = np.argsort(np.abs(np.log(pool.pred.to_numpy() / model_mean)), kind="stable")[:guard.K_MIN]
        days = pool.index[near]
        same = np.allclose(np.minimum(pool.real.to_numpy(float)[near] * model_mean / pool.pred.to_numpy()[near],
                                      n_names), real, rtol=0, atol=1e-12)
    if bool(info["fallback"]) != (int(win.sum()) < guard.K_MIN) or not same:
        raise RuntimeError("the similar days do not match guard.analog_counts")
    return pd.DatetimeIndex(days).as_unit("ns").asi8, real, bool(info["fallback"])


def _without(pool: pd.DataFrame, grid: pd.DatetimeIndex, t, leave: int | None) -> pd.DataFrame:
    if leave is None:
        return pool
    i = grid.get_loc(t)
    return pool[~pool.index.isin(grid[max(0, i - leave):i + leave + 1])]


def crps(counts, y: float) -> float:
    """The continuous ranked probability score of the realized count y under the similar days' counts
    (their empirical distribution): E|X - y| - E|X - X'| / 2. Lower is better."""
    x = np.sort(np.asarray(counts, float))
    n = x.size
    i = np.arange(1, n + 1)
    return float(np.mean(np.abs(x - y)) - np.sum((2 * i - n - 1) * x) / (n * n))


def windows(day: pd.DataFrame, pv3: pd.DataFrame, pf2: pd.DataFrame, grid: pd.DatetimeIndex,
            fear_origin: pd.Series, leave: int | None) -> dict:
    """Per target and form: the similar days, the 90% range (q05, q95), the fallback flag, the share of
    similar days with a fear origin, the count flag and the CRPS of the realized count."""
    out = {f: [] for f in FORMS}
    for t, r in day.iterrows():
        n = int(r.names)
        a = _without(pv3, grid, t, leave)
        b = _without(pf2, grid, t, leave)
        key_v3 = float(pv3.pred.loc[t])                  # forecast.history()'s own model mean for t
        ratio = float(r.sum_q_F2) / key_v3
        res = {"v3": analog(key_v3, a, n), "naive": analog(float(r.sum_q_F2), a, n),
               "replay": analog(float(r.sum_q_F2), b, n)}
        d3, c3, f3 = res["v3"]
        res["rescaled"] = (d3, np.minimum(c3 * ratio, n), f3)
        for f in FORMS:
            days, counts, fb = res[f]
            qq = forecast._q(counts)
            real = int(r.realized)
            out[f].append({"date": t, "days": days, "q05": qq["q05"], "q95": qq["q95"], "fallback": fb,
                           "fear_share": float(fear_origin.reindex(pd.to_datetime(days, unit="ns")).ge(FEAR).mean()),
                           "above": real > qq["q95"], "below": real < qq["q05"], "crps": crps(counts, real)})
    return out


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.intersect1d(a, b).size
    return inter / (np.union1d(a, b).size or 1)


def _qs(v, ps=(0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)) -> dict:
    v = np.asarray(v, float)
    if v.size == 0:
        return {"days": 0}
    names = {0.0: "min", 1.0: "max"}
    out = {names.get(p, f"p{int(round(p * 100)):02d}"): _r(np.quantile(v, p)) for p in ps}
    return {"days": int(v.size), "mean": _r(v.mean()), **out}


def _groups(day: pd.DataFrame, heavy_min: float) -> dict[str, np.ndarray]:
    rn = day.reaction_names.to_numpy()
    return {"all_days": np.ones(len(day), bool), "report_days": rn >= 1, "non_report_days": rn == 0,
            "heavy_report_days": rn >= heavy_min}


def window_metrics(w: dict, masks: dict) -> dict:
    """Each form against v3, per group of days."""
    out = {}
    ref = w["v3"]
    for f in FORMS:
        rows = w[f]
        per = {}
        for g, m in masks.items():
            idx = np.flatnonzero(m)
            if idx.size == 0:
                per[g] = {"days": 0}
                continue
            jac = np.array([_jaccard(rows[i]["days"], ref[i]["days"]) for i in idx])
            changed = np.array([not np.array_equal(np.sort(rows[i]["days"]), np.sort(ref[i]["days"])) for i in idx])
            dq95 = np.array([rows[i]["q95"] - ref[i]["q95"] for i in idx])
            per[g] = {"days": int(idx.size),
                      "share_similar_days_changed": _r(changed.mean()),
                      "jaccard_with_v3": _qs(jac, (0.10, 0.50, 0.90)),
                      "share_q95_changed": _r((np.abs(dq95) > 1e-9).mean()),
                      "q95_minus_v3_q95": _qs(dq95, (0.0, 0.10, 0.50, 0.90, 1.0)),
                      "q95": _qs([rows[i]["q95"] for i in idx], (0.10, 0.50, 0.90)),
                      "share_fallback": _r(np.mean([rows[i]["fallback"] for i in idx])),
                      "mean_share_of_similar_days_with_fear_origin": _r(np.mean([rows[i]["fear_share"] for i in idx]))}
        out[f] = per
    return out


def range_metrics(w: dict, masks: dict) -> dict:
    """Each form's count flag (above q95 or below q05), the share of days whose q05 is above 0 (a range
    that can flag too few drops), and the mean CRPS of the realized count, per group of days."""
    out = {}
    for f in FORMS:
        per = {}
        for g, m in masks.items():
            idx = np.flatnonzero(m)
            if idx.size == 0:
                per[g] = {"days": 0}
                continue
            ab = int(sum(w[f][i]["above"] for i in idx))
            be = int(sum(w[f][i]["below"] for i in idx))
            per[g] = {"days": int(idx.size), "flagged": ab + be, "above_q95": ab, "below_q05": be,
                      "rate": _r((ab + be) / idx.size), "rate_above_q95": _r(ab / idx.size),
                      "share_days_q05_above_0": _r(np.mean([w[f][i]["q05"] > 0 for i in idx])),
                      "mean_crps": _r(np.mean([w[f][i]["crps"] for i in idx]))}
        out[f] = per
    return out


def paired_crps(w: dict, masks: dict) -> dict:
    """Daily CRPS of one form minus another's: the mean per group of days, the share of days the first
    is lower, and over all evaluated days (in time order; the half-days are left out) the EWC(8) t of
    research/live/layers.py's ewc. Negative favours the first form. In sample, descriptive."""
    out = {}
    for a, b in PAIRS:
        d = np.array([x["crps"] - y["crps"] for x, y in zip(w[a], w[b])])
        e = LY.ewc(d)
        out[f"{a}_minus_{b}"] = {"ewc8_t_all_days": _r(e["t"]), "share_days_first_lower": _r((d < 0).mean()),
                                 **{f"mean_{g}": _r(d[m].mean()) if m.any() else None for g, m in masks.items()}}
    return out


# --------------------------------------------------------------------------- the at-risk list

def at_risk(P: pd.DataFrame, masks: dict) -> dict:
    changed, react_in = [], []
    for _, g in P.groupby("date", sort=True):
        g = g.assign(tk=g.ticker.astype(str))
        a = set(g.sort_values(["q", "tk"], ascending=[False, True]).tk.head(TOP))
        top2 = g.sort_values(["q2", "q", "tk"], ascending=[False, False, True]).head(TOP)
        changed.append(a != set(top2.tk))
        react_in.append(int(top2.e.sum()))
    changed, react_in = np.array(changed), np.array(react_in)
    out = {"rule": f"the {TOP} highest q among the day's scored names; by q_F2, ties (every reaction name has "
                   f"q_F2 = p_E) ordered by q_v3, then by name"}
    for g, m in masks.items():
        out[g] = {"days": int(m.sum()), "share_days_list_changed": _r(changed[m].mean()) if m.any() else None,
                  "mean_reaction_names_in_F2_list": _r(react_in[m].mean()) if m.any() else None,
                  "share_days_F2_list_all_reaction_names": _r((react_in[m] == TOP).mean()) if m.any() else None}
    return out


# --------------------------------------------------------------------------- main

def main(paths: dict | None = None, out: Path | None = OUT, require_fit: bool = True) -> dict:
    """Compute everything; write ``out`` (None: write nothing). ``require_fit``: stop unless the replay
    reproduces the spec's fit block (always on for the committed run; tests on synthetic inputs give a
    synthetic spec)."""
    p = {**DEFAULTS, **(paths or {})}
    spec = json.loads(Path(p["spec"]).read_text())
    p_E, d_N = float(spec["params"]["p_E"]), float(spec["params"]["d_N"])
    tickers = list(json.loads(Path(p["frozen"]).read_text())["universe"])
    st = load_stock(p["stock"])
    mp = load_mpct(p["market"])
    rows, cal_info = load_calendar(p["calendar"])
    v = v3_wide(st, tickers)
    E = reaction_sessions(v["grid"], v["tickers"], rows)
    P = replay(v, E, p_E, d_N)
    _no_row_after_cut(P.date, "the replay's targets")

    fit = fit_block(P)
    want = spec.get("fit", {})
    diff_gain = abs(fit["in_sample_log_loss_gain_per_obs"] - float(want.get("in_sample_log_loss_gain_per_obs", np.nan)))
    reproduces = (all(fit[k] == want.get(k) for k in ("targets", "stock_days", "reaction_stock_days", "reaction_hits"))
                  and diff_gain <= 1e-12)
    if require_fit and not reproduces:
        raise SystemExit(f"the replay does not reproduce the spec's fit block: {fit} against {want}")

    pv3 = v3_pool(st)
    if Path(p["stock"]).resolve() == DEFAULTS["stock"].resolve():
        hist = forecast.history()[0]
        if not (hist.index.equals(pv3.index) and np.array_equal(hist.to_numpy(), pv3.to_numpy())):
            raise SystemExit("v3's pool here differs from fearsignal.forecast.history()'s")
    pf2 = f2_pool(P)
    day_all = daily(P)
    gap = float(np.max(np.abs(day_all.sum_q_v3.to_numpy() - pv3.pred.reindex(day_all.index).to_numpy())))
    if not gap < 1e-9:
        raise SystemExit(f"the replay's daily sum of q_v3 differs from v3's pool by {gap}")
    # the declared version keeps v3's raw q and range on a half-day target: nothing switches there, so the
    # half-days stay in the replay and both pools but are not evaluated
    half = day_all.index.isin(forecast.HALF_DAYS)
    day = day_all[~half]
    P_ev = P[P.date.isin(day.index)]
    unv = unverified_only(v, rows, P)

    grid = v["grid"]
    fear_origin = mp.reindex(grid).shift(1)              # M_pct at the close before each target
    rep = day.reaction_names[day.reaction_names >= 1]
    heavy_min = float(np.quantile(rep, HEAVY_Q)) if len(rep) else np.inf
    masks = _groups(day, heavy_min)

    switch = {g: {"diff": _qs(day["diff"][m]), "ratio_F2_over_v3": _qs((day.sum_q_F2 / day.sum_q_v3)[m]),
                  "sum_q_v3": _qs(day.sum_q_v3[m], (0.10, 0.50, 0.90)),
                  "reaction_names": _qs(day.reaction_names[m], (0.0, 0.50, 0.90, 1.0))}
              for g, m in masks.items()}

    res = {}
    for name, leave in (("leave_out_20", LEAVE), ("full_pool", None)):
        w = windows(day, pv3, pf2, grid, fear_origin, leave)
        res[name] = {"w": w, "window": window_metrics(w, masks),
                     "range": {**range_metrics(w, masks), "paired_crps": paired_crps(w, masks)}}

    order = day.assign(neg_r=-day.reaction_names, neg_d=-day["diff"]).sort_values(["neg_r", "neg_d"], kind="stable")
    pos = {t: i for i, t in enumerate(day.index)}
    heaviest = []
    for t, r in order.head(N_HEAVIEST).iterrows():
        i = pos[t]
        wl = res["leave_out_20"]["w"]
        heaviest.append({"target": str(t.date()), "reaction_names": int(r.reaction_names), "names": int(r.names),
                         "sum_q_v3": _r(r.sum_q_v3), "sum_q_F2": _r(r.sum_q_F2), "diff": _r(r["diff"]),
                         "realized_count": int(r.realized), "origin_m_pct": _r(fear_origin.loc[t]),
                         "q95_leave_out_20": {f: _r(wl[f][i]["q95"]) for f in FORMS},
                         "flag_leave_out_20": {f: ("above" if wl[f][i]["above"] else "below" if wl[f][i]["below"]
                                                   else "none") for f in FORMS}})

    doc = {
        "what": "F2's promotion switch measured on pre-sample days (eval audit 2026-12-05, completeness gap 5); "
                "reported only: it changes no spec, sample, threshold, test, read, promote flag or pinned code",
        "cut": str(CUT.date()),
        "inputs_sha256": {str(Path(p[k]).resolve().relative_to(ROOT)) if Path(p[k]).resolve().is_relative_to(ROOT)
                          else Path(p[k]).name: _sha(p[k]) for k in sorted(p)},
        "code_sha256": {c: _sha(ROOT / c) for c in CODE},
        "calendar": {**cal_info, "rule": "rows dated after the cut are dropped as the calendar is read; the kept "
                                         "rows go to fit_layers.reaction_sessions (trading/explore.py's rule)"},
        "params": {"p_E": p_E, "d_N": d_N},
        "replay": {"fit_block": {**fit, "in_sample_log_loss_gain_per_obs": _r(fit["in_sample_log_loss_gain_per_obs"])},
                   "reproduces_spec_fit": bool(reproduces), "abs_diff_log_loss_gain_vs_spec": float(diff_gain),
                   "sessions": int(len(day_all)), "v3_pool_days": int(len(pv3)),
                   "v3_pool": [str(pv3.index.min().date()), str(pv3.index.max().date())],
                   "f2_pool_days": int(len(pf2)),
                   "half_day_targets": [str(d.date()) for d in day_all.index[half]],
                   "evaluated_sessions": int(len(day)),
                   "evaluated": "the full-day targets: on a half-day the declared version keeps v3's raw q and "
                                "range, so nothing switches; the half-days stay in the replay, its fit block and "
                                "both pools",
                   "reaction_stock_days_from_unverified_rows_only": {
                       "count": len(unv), "stock_days": unv,
                       "rule": "flagged only by an unverified row that the repo's rule keeps (no verified row for "
                               "its fiscal quarter); the live layer keeps raw q for such a date"},
                   "rule": "q_F2 = p_E on a reaction session, sigmoid(logit q_v3 + d_N) elsewhere (q clipped to "
                           "[1e-6, 1 - 1e-6]); pairs and reaction sessions as research/live/fit_layers.py, as "
                           "layers._insample_f2 forms them on pre-sample days with the stored calendar"},
        "groups": {"all_days": "every full-day target of the replay (replay.evaluated)",
                   "report_days": "at least one reaction name",
                   "non_report_days": "no reaction name",
                   "heavy_report_days": f"reaction names >= {heavy_min:g}, the {HEAVY_Q:.0%} quantile of report days",
                   "heavy_min_reaction_names": _r(heavy_min), "days": {g: int(m.sum()) for g, m in masks.items()}},
        "switch": {"definition": "per target, the sum over the day's scored names of q_F2 minus the same sum of q_v3 "
                                 "(the count's model mean after minus before the switch)",
                   **switch, "heaviest_10_report_days": heaviest,
                   "heaviest_rule": "most reaction names, then the largest diff"},
        "at_risk_top5": at_risk(P_ev, masks),
        "analog_window": {
            "rule": "guard.analog_counts: days whose model mean is within +-25% of the key, or the 40 nearest by "
                    "|log model mean| (counts scaled by the ratio of model means, capped at the names) when fewer "
                    "than 40; q05 and q95 by forecast._q",
            "forms": {"v3": "key sum q_v3, v3's pool (forecast.history()): the range published now",
                      "naive": "key sum q_F2, v3's pool",
                      "replay": "key sum q_F2, pool of q_F2 replayed on 2023-11-01..2026-11-23 (layers.f2_history; "
                                "count_range_F2 in every layers file)",
                      "rescaled": "v3's window, counts times sum q_F2 / sum q_v3, capped at the names: linear "
                                  "scaling, as guard.py:356 (H's binomial thinning, layers.py:151, cannot raise "
                                  "counts)"},
            "fear_origin": f"M_pct >= {FEAR} at the close before the similar day's target",
            **{k: res[k]["window"] for k in res}},
        "count_range": {
            "rule": "the count flag: the realized count above q95 or below q05 of the form's similar days "
                    "(forecast.score); share_days_q05_above_0: days on which the range could flag too few drops; "
                    "mean_crps: the CRPS of the realized count under the similar days' counts (lower is better). "
                    "In-sample replays, not null rates: v3's q and F2's parameters were fitted on these days",
            **{k: res[k]["range"] for k in res}},
        "pool_variants": {"leave_out_20": "the target's +-20 sessions left out of the pool (docs/LIVE.md:433-434); "
                                          "primary", "full_pool": "the whole pool, the target included"},
    }
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    d = main(out=a.out)
    s, lo = d["switch"], d["count_range"]["leave_out_20"]
    print(f"wrote {a.out}")
    print("diff median all / report / heavy:", s["all_days"]["diff"]["p50"], s["report_days"]["diff"]["p50"],
          s["heavy_report_days"]["diff"]["p50"])
    print("count flag rate all / heavy:", {f: (lo[f]["all_days"]["rate"], lo[f]["heavy_report_days"]["rate"])
                                           for f in FORMS})
    sys.exit(0)
