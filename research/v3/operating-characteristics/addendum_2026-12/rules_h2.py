"""P-H2's shock-day and episode rules for addendum A3 (eval audit F1, fix (1)(c)), chosen on in-sample data only.

The rules
---------
* A **P-H2 shock day** is a target session of P-H2's scored sample on which at least 1/4 of the stock-days
  that P-H2 scores that session have the event (x >= 3, P-H2's y = 1). A **P-H2 severe day** is the same with
  1/2. A session with fewer than 67 scored stock-days (half of the frozen universe of config/frozen_v3.json,
  whose size rules_h2.json records) is "thin" and is never a shock or severe day. The code and the JSON keys
  say "shock" and "severe"; A3 says "P-H2 shock day" because the daily caveat's "shock day" (audit conflict C3;
  outputs/reports/caveats.json at_risk.after_shock_days) is a different, separate stratum: an origin day with
  at least K = 5, 10 or 20 names at x >= 3.
* **Episodes**: shock days at most 5 positions apart belong to one episode. An episode's span runs from its
  first shock day through the 5th position after its last shock day (the positions at which a further shock
  day would have extended it), cut at the sample's last position. Spans of different episodes never overlap.
* **Positions** are rows of the read's own panel: the dates on which at least one name has a usable bar
  (fearsignal.data.to_panel); consecutive rows differ by 1. They follow the NYSE schedule except in two cases.
  A NYSE session the vendor dropped for every name is no row (A1's ``--held``). A row on a date that is no NYSE
  session (a stray row) is a row like any other.

What the rules read
-------------------
The stock-days that P-H2's primary statistics score, with A1's mask not applied: the ``ok`` mask of
``fearsignal.validate.tail_forecast`` as the read calls it (``pipeline._metrics``). That is a finite q (q_next
of the previous row), a finite y (``model.tail_event`` on the unrounded x), both EWMA baselines finite, on a day
of the read's mask.
* After the read: those stock-days on the read's own panel (target sessions after 2026-11-23), as
  ``research/v3/read_companions.py`` computes them in post mode from the read's pull. It imports the rule
  functions from this file. The read's CSV ``outputs/prospective/stock_fear_v3.csv.gz`` stores every numeric
  column at 4 dp (pipeline.py:501-502), so it is a cross-check only: a stored x of exactly 3.0000 can come from
  an unrounded x in [2.99995, 3), which y does not count.
* In sample (this script): ``outputs/v3/stock_fear_v3_insample.csv.gz`` (columns x and q_next, at 4 dp) on the
  calendar of ``outputs/v3/market_fear_v3_insample.csv``. The script refuses unless these give the read's
  number of scored stock-days and events (``outputs/v3/estimation_reference.json``, tail_forecast). It also
  compares the calendar with the NYSE schedule (rules_h2.json ``insample.calendar_check``).
* A1's mask is not applied, so the rules classify every stock-day that P-H2's primaries score. q is finite only
  for a stock with an observation on the previous row (``model.compute_signal`` sets q_next to NaN where a stock
  is not eligible). So a stock's own missing bars never make a scored x span more than one row. But a row is
  not always one NYSE session. After a NYSE session the vendor dropped for every name, the next row's x spans
  two NYSE sessions; and a stray row is scored like any other. P-H2 scores these stock-days and the rules
  classify them. A1's masked lines (research/trading/read_sensitivity.py) mask the first and drop the second
  before the mask.

The functions ``session_table``, ``classify``, ``group_episodes``, ``classify_sample`` and ``episode_sessions``
are pure and import nothing from the read; research/v3/read_companions.py imports them from this file.

Run from the repository root (writes rules_h2.json next to this file)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python \
        research/v3/operating-characteristics/addendum_2026-12/rules_h2.py

It reads only the two in-sample files above, ``config/frozen_v3.json`` (the frozen tail climatology and
universe) and ``outputs/v3/estimation_reference.json`` (``--reference none`` skips that check). It refuses
(exit status 1, nothing written) if any input row is dated after 2026-11-23.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]

CUTOFF = "2026-11-23"          # v3's estimation end: no row after it may reach this code
EVENT_X = 3.0                  # P-H2's event: x >= 3 (fearsignal.model.TAIL_THRESHOLD)
SHOCK = (1, 4)                 # shock day: n_event / n_scored >= 1/4 (exact integer comparison)
SEVERE = (1, 2)                # severe day: >= 1/2
MIN_SCORED = 67                # a session with fewer scored stock-days is thin (half of the frozen universe)
EPISODE_GAP = 5                # shock days at most this many sessions apart form one episode
# The daily caveat's shock-day tiers (audit conflict C3): origin days with at least K names at x >= 3
# (outputs/reports/caveats.json at_risk.after_shock_days: after_ge_5_names, after_ge_10_names,
# after_ge_20_names; docs/DAILY_MESSAGE.md, R-shock). Used only to compare them with the rule here.
CAVEAT_TIERS = (5, 10, 20)

SHOCK_SHARE = SHOCK[0] / SHOCK[1]
SEVERE_SHARE = SEVERE[0] / SEVERE[1]

RULE_TEXT = {
    "shock_day": ("a P-H2 shock day: a target session of P-H2's scored sample on which at least 1/4 of the "
                  "stock-days P-H2 scores that session have x >= 3 (y = 1); sessions with fewer than 67 scored "
                  "stock-days are thin and never shock days"),
    "severe_day": "a P-H2 severe day: the same with at least 1/2 (every severe day is a shock day)",
    "episode": ("shock days at most 5 positions apart form one episode; its span runs from its first shock day "
                "through the 5th position after its last shock day, cut at the sample's last position"),
    "positions": ("a session's position is its row on the read's own panel, the dates on which at least one name "
                  "has a usable bar (fearsignal.data.to_panel); consecutive rows differ by 1. Rows follow the "
                  "NYSE schedule except that a NYSE session the vendor dropped for every name is no row (A1's "
                  "--held: the next row's x spans two NYSE sessions) and a row on a date that is no NYSE "
                  "session (a stray row) is a row like any other"),
    "input": ("the stock-days P-H2's primary statistics score, with A1's mask not applied: the ok mask of "
              "fearsignal.validate.tail_forecast as the read calls it (pipeline._metrics), i.e. a finite q "
              "(q_next of the previous row), a finite y (model.tail_event on the unrounded x) and both EWMA "
              "baselines finite, on a day of the read's mask; after the read, as research/v3/read_companions.py "
              "computes them from the read's own pull (the read's 4-dp CSV is a cross-check only)"),
    "distinct_from": ("not the daily caveat's shock day (audit conflict C3; outputs/reports/caveats.json "
                      "at_risk.after_shock_days): an origin day with at least K = 5, 10 or 20 names at x >= 3, a "
                      "separate caveat stratum; A3 calls the days here P-H2 shock days and P-H2 severe days"),
}


# ----------------------------------------------------------------------------------------------- pure rules

def session_table(target_pos, y):
    """Per target session: (positions, n_scored, n_event).

    target_pos: one integer per scored stock-day, the position of its target session (its row on the panel;
    consecutive rows differ by 1). y: that stock-day's event, 0 or 1.
    """
    target_pos = np.asarray(target_pos)
    y = np.asarray(y, dtype=float)
    if target_pos.ndim != 1 or target_pos.shape != y.shape:
        raise ValueError("target_pos and y must be 1-d arrays of equal length")
    if target_pos.size == 0:
        raise ValueError("no scored stock-days")
    if not np.issubdtype(target_pos.dtype, np.integer):
        raise ValueError("target_pos must hold integer session positions")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y must be 0 or 1")
    pos, inv = np.unique(target_pos.astype(np.int64), return_inverse=True)
    n_scored = np.bincount(inv, minlength=len(pos)).astype(np.int64)
    n_event = np.bincount(inv, weights=y, minlength=len(pos)).round().astype(np.int64)
    return pos, n_scored, n_event


def classify(n_scored, n_event):
    """share, thin, shock and severe flags per session (exact integer comparisons at the boundaries)."""
    n_scored = np.asarray(n_scored, dtype=np.int64)
    n_event = np.asarray(n_event, dtype=np.int64)
    if np.any(n_scored <= 0) or np.any(n_event < 0) or np.any(n_event > n_scored):
        raise ValueError("need 0 <= n_event <= n_scored and n_scored > 0")
    thin = n_scored < MIN_SCORED
    shock = ~thin & (n_event * SHOCK[1] >= SHOCK[0] * n_scored)
    severe = ~thin & (n_event * SEVERE[1] >= SEVERE[0] * n_scored)
    return {"share": n_event / n_scored, "thin": thin, "shock": shock, "severe": severe}


def group_episodes(shock_pos, last_pos, gap=EPISODE_GAP):
    """Episodes from shock-day positions: list of {first, last, end, shock_sessions} (positions).

    Shock days at most ``gap`` sessions apart are one episode; ``end`` = min(last + gap, last_pos).
    """
    shock_pos = np.sort(np.asarray(shock_pos, dtype=np.int64))
    if shock_pos.size and last_pos < shock_pos[-1]:
        raise ValueError("last_pos precedes a shock day")
    out = []
    for p in shock_pos.tolist():
        if out and p - out[-1]["last"] <= gap:
            out[-1]["last"] = p
            out[-1]["shock_sessions"].append(p)
        else:
            out.append({"first": p, "last": p, "shock_sessions": [p]})
    for e in out:
        e["end"] = int(min(e["last"] + gap, last_pos))
    return out


def classify_sample(target_pos, y, last_pos=None):
    """Everything at once for one P-H2 sample.

    Returns {"pos", "n_scored", "n_event", "share", "thin", "shock", "severe"} (arrays over the sessions with at
    least one scored stock-day, sorted by position) and "episodes" (``group_episodes``). ``last_pos`` is the
    position of the sample's last session (default: the last session with a scored stock-day).
    """
    pos, n_scored, n_event = session_table(target_pos, y)
    flags = classify(n_scored, n_event)
    last = int(pos[-1]) if last_pos is None else int(last_pos)
    out = {"pos": pos, "n_scored": n_scored, "n_event": n_event, **flags}
    out["episodes"] = group_episodes(pos[flags["shock"]], last)
    return out


def episode_sessions(episode):
    """The positions an episode's span covers (first .. end, inclusive)."""
    return np.arange(episode["first"], episode["end"] + 1)


# ----------------------------------------------------------------------------------------- in-sample input

@dataclass
class Pairs:
    """P-H2's scored stock-days of the in-sample panel, aligned exactly as the read aligns them."""

    calendar: pd.DatetimeIndex     # the panel's rows (rows of the market file)
    tickers: list
    x: np.ndarray                  # T x N, NaN where the stock-day is not in the stock file
    q_next: np.ndarray             # T x N
    pos: np.ndarray                # per scored stock-day: target session position (row-major order)
    col: np.ndarray                # per scored stock-day: ticker column
    q: np.ndarray                  # the previous row's q_next
    y: np.ndarray                  # 1.0 if x >= 3 on the target session


def refuse_after(dates, label, cutoff=CUTOFF):
    """Exit (status 1) if any date is missing or after ``cutoff``."""
    d = pd.to_datetime(pd.Series(dates), errors="coerce")
    if d.isna().any():
        raise SystemExit(f"refusing: {label} has {int(d.isna().sum())} row(s) without a date; nothing written")
    late = d[d > pd.Timestamp(cutoff)]
    if len(late):
        raise SystemExit(f"refusing: {label} has {len(late)} row(s) dated after {cutoff} "
                         f"(first {late.min().date()}); nothing written")
    return pd.DatetimeIndex(d)


def load_insample_pairs(stock_path, market_path) -> Pairs:
    """Read the in-sample files (refusing any row after 2026-11-23) and align q with x as the read does.

    As in fearsignal.validate.tail_forecast: q on target row t is q_next of row t-1 of the market file's
    calendar, y = 1 if x >= 3 (a censored x is stored as 10), and a stock-day is scored when both are finite.
    """
    mk = pd.read_csv(market_path, usecols=["date"])
    st = pd.read_csv(stock_path, usecols=["date", "ticker", "x", "q_next"])
    cal = refuse_after(mk["date"], f"market file {Path(market_path).name}")
    sdates = refuse_after(st["date"], f"stock file {Path(stock_path).name}")
    if not (cal.is_unique and cal.is_monotonic_increasing):
        raise SystemExit("refusing: the market file's dates are not unique and increasing")
    ti = cal.get_indexer(sdates)
    if np.any(ti < 0):
        raise SystemExit("refusing: the stock file has dates that are not on the market file's calendar")
    tickers = sorted(st["ticker"].astype(str).unique())
    ni = pd.Index(tickers).get_indexer(st["ticker"].astype(str))
    if len(set(zip(ti.tolist(), ni.tolist()))) != len(st):
        raise SystemExit("refusing: duplicate (date, ticker) rows in the stock file")
    T, N = len(cal), len(tickers)
    x = np.full((T, N), np.nan)
    qn = np.full((T, N), np.nan)
    x[ti, ni] = st["x"].to_numpy(float)
    qn[ti, ni] = st["q_next"].to_numpy(float)
    q = np.vstack([np.full((1, N), np.nan), qn[:-1]])
    with np.errstate(invalid="ignore"):
        y = np.where(np.isfinite(x), (x >= EVENT_X).astype(float), np.nan)
    ok = np.isfinite(q) & np.isfinite(y)
    if not ok.any():
        raise SystemExit("refusing: no scored stock-days")
    tt, nn = np.nonzero(ok)
    return Pairs(cal, tickers, x, qn, tt.astype(np.int64), nn.astype(np.int64), q[ok], y[ok])


def reference_check(pairs: Pairs, reference_path) -> dict:
    """The in-sample scored stock-days and events against the read's own (estimation_reference.json).

    Exits (status 1) unless both counts are equal: the rules' in-sample evidence must be on P-H2's scored set.
    """
    tf = json.loads(Path(reference_path).read_text())["tail_forecast"]
    n_ref = int(tf["n"])
    ev_ref = int(round(float(tf["event_rate"]) * n_ref))
    n, ev = int(len(pairs.y)), int(pairs.y.sum())
    if n != n_ref or ev != ev_ref:
        raise SystemExit(f"refusing: the CSVs give {n} scored stock-days with {ev} events; the read's estimation "
                         f"reference has {n_ref} with {ev_ref}; nothing written")
    return {"file": rel(reference_path), "n": n_ref, "events": ev_ref, "equal_to_the_csv_counts": True}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path) -> str:
    """Repository-relative path when inside the repository, else the file name."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return p.name


def round_floats(obj, sig=7):
    """Floats to ``sig`` significant digits (keeps the JSON readable and small differences visible)."""
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}") if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: round_floats(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, sig) for v in obj]
    return obj


def write_json(doc, path):
    """Deterministic JSON: sorted keys, indent 1, trailing newline."""
    Path(path).write_text(json.dumps(round_floats(doc), sort_keys=True, indent=1) + "\n")


def climatology(frozen_path) -> float:
    return float(json.loads(Path(frozen_path).read_text())["dev_tail_climatology"])


def frozen_universe_size(frozen_path):
    """Number of names in the frozen spec's universe (None if it lists none)."""
    u = json.loads(Path(frozen_path).read_text()).get("universe")
    return len(u) if isinstance(u, list) else None


def inside_4dp(lo: Fraction, hi: Fraction):
    """The smallest and largest 4-dp numbers t with lo < t <= hi, or None if there are none.

    Rounded toward the inside of the interval, so every t in the stated range is in it."""
    a = Fraction(math.floor(lo * 10000) + 1, 10000)
    b = Fraction(math.floor(hi * 10000), 10000)
    return (a, b) if a <= b else None


def ceil_3dp(v: float) -> float:
    """The smallest 3-dp number at or above v (an upper bound written outward-safe)."""
    return math.ceil(Fraction(v) * 1000) / 1000


# ------------------------------------------------------------------------------------- in-sample evidence

def _src():
    """Put this repository's src on the path (the in-sample evidence imports the read's modules read-only)."""
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _stats():
    """The read's own fearsignal.stats."""
    _src()
    from fearsignal import stats
    return stats


def calendar_check(cal) -> dict:
    """The panel's rows against the NYSE schedule (fearsignal.trading.calendar.scheduled, as A1's gap_mask)."""
    _src()
    from fearsignal.trading import calendar as nyse
    cal = pd.DatetimeIndex(cal)
    days = pd.bdate_range(cal[0], cal[-1])
    sched = days[nyse.scheduled(days)]
    missing = sched.difference(cal)
    stray = cal.difference(sched)
    return {"rows": int(len(cal)), "first": str(cal[0].date()), "last": str(cal[-1].date()),
            "nyse_sessions_in_span": int(len(sched)),
            "nyse_sessions_with_no_row": [str(d.date()) for d in missing],
            "rows_on_no_nyse_session": [str(d.date()) for d in stray],
            "rows_equal_the_nyse_schedule": bool(len(missing) == 0 and len(stray) == 0),
            "schedule": "fearsignal.trading.calendar.scheduled (weekdays not in NYSE_HOLIDAYS), as guard.gap_mask"}


def slope_influence(q, y, day, nd):
    """Per-day influence of the pooled logistic calibration slope (H^-1 times the day's score)."""
    stats = _stats()
    c = stats.logistic_calibration(q, y, groups=day)
    lq = np.log(q / (1 - q))
    X = np.column_stack([np.ones_like(lq), lq])
    mu = 1 / (1 + np.exp(-(c["intercept"] + c["slope"] * lq)))
    H = X.T @ (X * (mu * (1 - mu))[:, None])
    G = np.zeros((nd, 2))
    np.add.at(G, day, X * (y - mu)[:, None])
    inf = (G @ np.linalg.inv(H).T)[:, 1]
    if not np.isclose(np.sqrt(np.sum(inf ** 2)), c["se_slope"], rtol=1e-6, atol=0):
        raise RuntimeError("influence check failed: sum of squared day influences != day-clustered variance")
    return c, inf


def threshold_gap(n_event, n_scored, thin, num, den) -> dict:
    """The gap of the daily shares (non-thin sessions) that the share threshold num/den sits in, exactly.

    Every threshold t with largest_below < t <= smallest_at_or_above gives the same days; the 4-dp range is
    rounded toward the inside."""
    keep = ~np.asarray(thin, bool)
    ne = np.asarray(n_event, np.int64)[keep]
    ns = np.asarray(n_scored, np.int64)[keep]
    at = ne * den >= num * ns
    share = ne / ns
    out = {"threshold": f"{num}/{den}", "days_at_or_above": int(at.sum()),
           "largest_share_below": None, "largest_share_below_as_count": None,
           "smallest_share_at_or_above": None, "smallest_share_at_or_above_as_count": None,
           "same_days_for_any_4dp_threshold_from_to": None}
    lo = hi = None
    if (~at).any():
        i = np.flatnonzero(~at)[np.argmax(share[~at])]
        lo = Fraction(int(ne[i]), int(ns[i]))
        out["largest_share_below"] = float(lo)
        out["largest_share_below_as_count"] = f"{int(ne[i])}/{int(ns[i])}"
    if at.any():
        i = np.flatnonzero(at)[np.argmin(share[at])]
        hi = Fraction(int(ne[i]), int(ns[i]))
        out["smallest_share_at_or_above"] = float(hi)
        out["smallest_share_at_or_above_as_count"] = f"{int(ne[i])}/{int(ns[i])}"
    if lo is not None and hi is not None:
        r = inside_4dp(lo, hi)
        if r is not None:
            out["same_days_for_any_4dp_threshold_from_to"] = [f"{float(r[0]):.4f}", f"{float(r[1]):.4f}"]
    return out


def insample_evidence(pairs: Pairs, clim: float) -> dict:
    stats = _stats()
    cs = classify_sample(pairs.pos, pairs.y, last_pos=len(pairs.calendar) - 1)
    pos = cs["pos"]
    dates = pairs.calendar[pos]
    nd = len(pos)
    day = np.searchsorted(pos, pairs.pos)
    q, y = pairs.q, pairs.y
    share = cs["share"]
    shock, severe = cs["shock"], cs["severe"]

    def drow(i):
        return {"date": str(dates[i].date()), "share": float(share[i]), "n_event": int(cs["n_event"][i]),
                "n_scored": int(cs["n_scored"][i])}

    def pdate(p):
        return str(pairs.calendar[p].date())

    eps = []
    for e in cs["episodes"]:
        span = episode_sessions(e)
        eps.append({"first_shock_day": pdate(e["first"]), "last_shock_day": pdate(e["last"]),
                    "span_end": pdate(e["end"]), "span_sessions": int(len(span)),
                    "shock_days": [pdate(p) for p in e["shock_sessions"]],
                    "severe_days": [pdate(p) for p in e["shock_sessions"] if severe[np.searchsorted(pos, p)]]})

    # thresholds: counts on a grid, and the in-sample gap each chosen threshold sits in
    grid = {f"{t:.2f}": int((share >= t).sum()) for t in np.round(np.arange(0.10, 0.651, 0.05), 2)}

    shock_pos = pos[shock]
    by_gap = {}
    for m in range(1, 21):
        by_gap[str(m)] = len(group_episodes(shock_pos, int(pos[-1]), gap=m))
    same = [m for m in range(1, 21) if by_gap[str(m)] == by_gap[str(EPISODE_GAP)]]
    lo_m, hi_m = EPISODE_GAP, EPISODE_GAP
    while lo_m - 1 in same:
        lo_m -= 1
    while hi_m + 1 in same:
        hi_m += 1
    gaps = np.diff(shock_pos)
    # the audit's exploratory threshold (20%), for comparison only
    p20 = pos[~cs["thin"] & (share >= 0.20)]
    audit20 = {"days_at_or_above": int(len(p20)),
               "days_in_0.19_to_0.20": int(np.sum((share >= 0.19) & (share < 0.20))),
               "episodes_by_gap_m": {str(m): len(group_episodes(p20, int(pos[-1]), gap=m)) for m in range(1, 21)}}
    # the daily caveat's count tiers (C3) counted on P-H2's scored target sessions, for comparison only
    tiers = {"what": ("target sessions of P-H2's scored sample with at least K scored stock-days at x >= 3 (the "
                      "daily caveat counts origin days on its own definition; this is for comparison only)"),
             "sessions_with_at_least_k_names": {str(k): int(np.sum(cs["n_event"] >= k)) for k in CAVEAT_TIERS},
             "names_needed_for_a_shock_day_at_the_fewest_and_most_scored":
                 [int(-(-int(cs["n_scored"].min()) * SHOCK[0] // SHOCK[1])),
                  int(-(-int(cs["n_scored"].max()) * SHOCK[0] // SHOCK[1]))]}

    # what the shock days carry in sample: the slope's day-clustered variance and the net Brier gain
    c, inf = slope_influence(q, y, day, nd)
    Lm = np.bincount(day, (q - y) ** 2, nd)
    Lc = np.bincount(day, (clim - y) ** 2, nd)
    gain = Lc - Lm
    nxt = np.zeros(nd, bool)
    nxt[1:] = shock[:-1] & (np.diff(pos) == 1)
    acf = {str(k): float(np.corrcoef(inf[k:], inf[:-k])[0, 1]) for k in range(1, 11)}
    top10 = np.argsort(-inf ** 2)[:10]

    # leave-one-episode-out reference values (in sample, not evidence)
    def fit_without(drop_pos):
        keep = ~np.isin(pos, drop_pos)
        k = keep[day]
        cc = stats.logistic_calibration(q[k], y[k], groups=day[k])
        return {"slope": cc["slope"], "se_slope_day_clustered": cc["se_slope"],
                "bss": float(1 - Lm[keep].sum() / Lc[keep].sum()), "sessions": int(keep.sum())}

    loeo = []
    for e, row in zip(cs["episodes"], eps):
        r = fit_without(episode_sessions(e))
        r["episode"] = f"{row['first_shock_day']}..{row['span_end']}"
        loeo.append(r)
    all_spans = np.concatenate([episode_sessions(e) for e in cs["episodes"]])
    return {
        "scored": {"stock_days": int(len(y)), "sessions": nd, "first": str(dates[0].date()),
                   "last": str(dates[-1].date()), "events": int(y.sum()),
                   "min_scored_per_session": int(cs["n_scored"].min()),
                   "max_scored_per_session": int(cs["n_scored"].max()),
                   "thin_sessions": int(cs["thin"].sum()),
                   "consecutive_sessions": bool(np.all(np.diff(pos) == 1)),
                   "stock_days_with_x_exactly_3": int(np.sum(pairs.x[pairs.pos, pairs.col] == EVENT_X))},
        "calendar_check": calendar_check(pairs.calendar),
        "counts": {"shock_days": int(shock.sum()), "severe_days": int(severe.sum()),
                   "episodes": len(cs["episodes"]),
                   "episode_span_sessions": int(sum(r["span_sessions"] for r in eps))},
        "shock_days": [drow(i) for i in np.flatnonzero(shock)],
        "severe_days": [drow(i) for i in np.flatnonzero(severe)],
        "episodes": eps,
        "sensitivity": {
            "days_at_or_above_share": grid,
            "shock_threshold_gap": threshold_gap(cs["n_event"], cs["n_scored"], cs["thin"], *SHOCK),
            "severe_threshold_gap": threshold_gap(cs["n_event"], cs["n_scored"], cs["thin"], *SEVERE),
            "episodes_by_gap_m": by_gap,
            "gap_m_range_with_same_episode_count": [lo_m, hi_m],
            "sessions_between_consecutive_shock_days": [int(g) for g in gaps],
            "audit_exploratory_threshold_0.20": audit20,
            "daily_caveat_tiers_C3": tiers,
        },
        "what_shock_days_carry": {
            "pooled_slope": c["slope"], "pooled_slope_se_day_clustered": c["se_slope"],
            "bss": float(1 - Lm.sum() / Lc.sum()),
            "share_of_slope_day_clustered_variance_on_shock_days": float(np.sum(inf[shock] ** 2) / np.sum(inf ** 2)),
            "same_incl_the_next_session": float(np.sum(inf[shock | nxt] ** 2) / np.sum(inf ** 2)),
            "share_of_slope_day_clustered_variance_on_severe_days": float(np.sum(inf[severe] ** 2) / np.sum(inf ** 2)),
            "share_of_net_brier_gain_on_shock_days": float(gain[shock].sum() / gain.sum()),
            "share_of_events_on_shock_days": float(cs["n_event"][shock].sum() / y.sum()),
            "top10_influence_days": [{"date": str(dates[i].date()), "share": float(share[i]),
                                      "is_shock_day": bool(shock[i]),
                                      "share_of_variance": float(inf[i] ** 2 / np.sum(inf ** 2))} for i in top10],
            "slope_influence_autocorrelation_by_lag": acf,
        },
        "insample_reference_lines": {
            "note": ("in-sample values on v3's estimation window, for reference only (not evidence): the pooled "
                     "slope and BSS without each declared episode's span, and without every span"),
            "full_sample": fit_without(np.array([], dtype=np.int64)),
            "leave_one_episode_out": loeo,
            "without_all_episode_spans": fit_without(all_spans),
        },
    }


def _gap_text(g: dict, label: str) -> str:
    """One threshold's gap, with exact bounds and a 4-dp range rounded toward the inside."""
    lo, hi = g["largest_share_below_as_count"], g["smallest_share_at_or_above_as_count"]
    if lo is None or hi is None:
        return f"the {label} threshold {g['threshold']} gives {g['days_at_or_above']} days"
    rng = g["same_days_for_any_4dp_threshold_from_to"]
    tail = f" (for example any t from {rng[0]} to {rng[1]})" if rng else ""
    return (f"the largest share below {g['threshold']} is {lo} and the smallest at or above it is {hi}, so any "
            f"{label} threshold t with {lo} < t <= {hi}{tail} gives the same {g['days_at_or_above']} days")


def why(ev: dict) -> list:
    s, c = ev["sensitivity"], ev["what_shock_days_carry"]
    lo_m, hi_m = s["gap_m_range_with_same_episode_count"]
    acf = c["slope_influence_autocorrelation_by_lag"]
    rest = max(abs(v) for k, v in acf.items() if k != "1")
    sc = ev["scored"]
    a20 = s["audit_exploratory_threshold_0.20"]
    e20 = a20["episodes_by_gap_m"]
    e20_vals = sorted({e20[str(m)] for m in range(lo_m, hi_m + 1)})
    t = s["daily_caveat_tiers_C3"]
    tk = t["sessions_with_at_least_k_names"]
    need = t["names_needed_for_a_shock_day_at_the_fewest_and_most_scored"]
    tiers_or = ", ".join(str(k) for k in CAVEAT_TIERS[:-1]) + f" or {CAVEAT_TIERS[-1]}"
    tiers_and = ", ".join(str(k) for k in CAVEAT_TIERS[:-1]) + f" and {CAVEAT_TIERS[-1]}"
    return [
        ("Inputs: v3's committed in-sample outputs only, target sessions "
         f"{sc['first']}..{sc['last']}; the script refuses any row dated after {CUTOFF}, so no outcome of the "
         "prospective sample is used."),
        ("Shock share 1/4 and severe share 1/2 are round fractions of the scored names, and each lies in a gap "
         "of the in-sample daily shares (non-thin sessions; a share is written as events/scored names): "
         + _gap_text(s["shock_threshold_gap"], "shock") + "; "
         + _gap_text(s["severe_threshold_gap"], "severe") + "."),
        (f"These are the sessions that decide P-H2 in sample: the {ev['counts']['shock_days']} shock days carry "
         f"{c['share_of_slope_day_clustered_variance_on_shock_days']:.1%} of the pooled slope's day-clustered "
         f"variance and {c['share_of_net_brier_gain_on_shock_days']:.1%} of the net Brier gain over climatology."),
        (f"Gap m = {EPISODE_GAP} sessions (one trading week): in sample every m from {lo_m} to {hi_m} gives the same "
         f"{ev['counts']['episodes']} episodes. The day-level slope influence has autocorrelation "
         f"{acf['1']:.2f} at lag 1 and at most {ceil_3dp(rest):.3f} in absolute value at lags 2-10."),
        (f"Thin sessions (< {MIN_SCORED} scored stock-days, half the frozen universe) are excluded so that a vendor "
         f"outage cannot make a shock day out of a handful of names; in sample every session has at least "
         f"{sc['min_scored_per_session']} scored stock-days, so the guard changes nothing there."),
        ("The audit's exploratory scripts (2026-12-04) used a 20% share. In sample it gives "
         f"{a20['days_at_or_above']} days with {a20['days_in_0.19_to_0.20']} more just below it (shares in "
         f"[0.19, 0.20)), and its episode count takes the values {e20_vals} over the same m range "
         f"{lo_m}..{hi_m}; 1/4 is stable on both counts, so it was preferred."),
        ("The daily caveat's shock day (audit conflict C3; outputs/reports/caveats.json at_risk.after_shock_days) "
         f"is an origin day with at least K = {tiers_or} names at x >= 3. It is a separate caveat stratum, so A3 says "
         "P-H2 shock day and P-H2 severe day for the days here. The rule takes a share of the names P-H2 scores on "
         f"the target session, because that number varies ({sc['min_scored_per_session']} to "
         f"{sc['max_scored_per_session']} per session in sample), so a fixed count would be a different part of the "
         f"cross-section on different sessions. At 1/4, a shock day in sample needs {need[0]} to {need[1]} names at "
         f"x >= 3 (1/4 of {sc['min_scored_per_session']} to {sc['max_scored_per_session']}, rounded up), more than any "
         f"caveat tier. On P-H2's scored target sessions in sample, at least {tiers_and} scored names at x >= 3 hold "
         "on " + ", ".join(str(tk[str(k)]) for k in CAVEAT_TIERS[:-1])
         + f" and {tk[str(CAVEAT_TIERS[-1])]} sessions, against {ev['counts']['shock_days']} P-H2 shock days. The "
         "caveat's tiers split the daily message's next-session ratio and need many origin days per tier; the "
         "rule here marks the few sessions that decide P-H2."),
    ]


def a1_note(cal_check: dict) -> str:
    """source.a1_mask_note: why A1's mask does not apply, and where a scored x is not one NYSE session."""
    if cal_check["rows_equal_the_nyse_schedule"]:
        here = ("In sample the calendar's rows equal the NYSE schedule over its span (insample.calendar_check), so "
                "neither case occurs there.")
    else:
        here = (f"In sample the calendar differs from the NYSE schedule: "
                f"{len(cal_check['nyse_sessions_with_no_row'])} NYSE session(s) with no row and "
                f"{len(cal_check['rows_on_no_nyse_session'])} row(s) on no NYSE session (insample.calendar_check).")
    return ("A1's mask does not apply: the rules read the stock-days that P-H2's primary statistics score, unmasked. "
            "Positions are rows of the read's own panel (dates with at least one usable bar, "
            "fearsignal.data.to_panel), not NYSE sessions. q is finite only for a stock with an observation on the "
            "previous row (model.compute_signal sets q_next to NaN where a stock is not eligible), so a stock's own "
            "missing bars never make a scored x span more than one row. A row is not always one NYSE session, "
            "though. A NYSE session the vendor dropped for every name (A1's --held) is no row, so the next row's x "
            "spans two NYSE sessions; and a row on a date that is no NYSE session (a stray row) is scored like any "
            "other. P-H2 scores these stock-days and the rules classify them. A1's masked lines "
            "(research/trading/read_sensitivity.py) mask the first and drop the second before the mask. " + here)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stock", default=str(REPO / "outputs/v3/stock_fear_v3_insample.csv.gz"))
    ap.add_argument("--market", default=str(REPO / "outputs/v3/market_fear_v3_insample.csv"))
    ap.add_argument("--frozen", default=str(REPO / "config/frozen_v3.json"))
    ap.add_argument("--reference", default=str(REPO / "outputs/v3/estimation_reference.json"),
                    help="estimation_reference.json for the scored-set check, or 'none'")
    ap.add_argument("--out", default=str(HERE / "rules_h2.json"))
    a = ap.parse_args(argv)
    pairs = load_insample_pairs(a.stock, a.market)
    ref = None if a.reference.lower() == "none" else a.reference
    ref_check = reference_check(pairs, ref) if ref is not None else None
    clim = climatology(a.frozen)
    n_universe = frozen_universe_size(a.frozen)
    ev = insample_evidence(pairs, clim)
    ev["scored"]["estimation_reference"] = ref_check
    inputs = {k: {"path": rel(p), "sha256": sha256(p)} for k, p in
              (("stock", a.stock), ("market", a.market), ("frozen", a.frozen))}
    if ref is not None:
        inputs["reference"] = {"path": rel(ref), "sha256": sha256(ref)}
    doc = {
        "about": ("P-H2's shock-day and episode rules for addendum A3 (eval audit F1, fix (1)(c)). Chosen on "
                  "in-sample data only; they change no hypothesis, statistic, threshold or verdict. "
                  "read_companions.py imports the rule functions from rules_h2.py."),
        "rule": {"text": RULE_TEXT, "event_x": EVENT_X, "shock_share": list(SHOCK), "severe_share": list(SEVERE),
                 "min_scored_stock_days": MIN_SCORED, "episode_gap_sessions": EPISODE_GAP,
                 "frozen_universe_names": n_universe,
                 "min_scored_is_half_the_frozen_universe": (None if n_universe is None
                                                            else MIN_SCORED == n_universe // 2),
                 "name_in_a3": ("P-H2 shock day, P-H2 severe day (not the daily caveat's shock day; "
                                "see text.distinct_from)"),
                 "functions": "rules_h2.classify_sample(target_pos, y, last_pos) -> sessions, flags, episodes"},
        "source": {
            "in_sample": ("outputs/v3/stock_fear_v3_insample.csv.gz (x, q_next; both at 4 dp) on the calendar of "
                          "outputs/v3/market_fear_v3_insample.csv; checked against the read's scored stock-days and "
                          "events in outputs/v3/estimation_reference.json (insample.scored.estimation_reference)"),
            "after_the_read": ("P-H2's own scored stock-days on the read's panel (target sessions after 2026-11-23): "
                               "fearsignal.validate.tail_forecast's ok mask as the read calls it (finite q, y and both "
                               "EWMA baselines, on a day of the read's mask), as research/v3/read_companions.py "
                               "computes them in post mode from the read's own pull"),
            "after_the_read_cross_check": ("outputs/prospective/stock_fear_v3.csv.gz on the calendar of "
                                           "outputs/prospective/market_fear_v3.csv may serve as a cross-check only: "
                                           "the read stores every numeric column at 4 dp (pipeline.py:501-502), so a "
                                           "stored x of exactly 3.0000 can come from an unrounded x in "
                                           "[2.99995, 3), which y does not count"),
            "a1_mask_applies": False,
            "a1_mask_note": a1_note(ev["calendar_check"]),
        },
        "inputs": inputs,
        "code_sha256": {"rules_h2.py": sha256(Path(__file__))},
        "tail_climatology": clim,
        "insample": ev,
        "why": why(ev),
    }
    write_json(doc, a.out)
    print(f"wrote {a.out}: {ev['counts']}")
    return doc


if __name__ == "__main__":
    main()
