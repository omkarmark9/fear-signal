"""Early stop of the exit and drop odds on ordinary days (research/edge/PREREG_P.md, Amendment A11).

The owner's rule (2026-12-11): if the exit and drop odds lose to the options over 6 months of ordinary days
(t <= -2), retire them instead of waiting for section 10's promotion test (about 2029). The rule can only retire;
nothing is adopted, promoted or sized early. Each section is decided separately:

  exit  ask 1: rows `exit` target/stop/time of names with numeric model and market for all three (A4, A10);
        d_row = categorical log score (model) - categorical log score (market), floor 1e-4 (scoreedge.cat_scores).
  drop  ask 5: rows `drop` x3_next_session with numeric model and market; d_row = binary log-score difference.

Units (chosen from the logged files only): drops, one run per ordinary session D (D_pm, else D_am); exits, one run
per ISO week (the week's first ordinary session with a run: its pm run, else its am run). An ordinary day is a
session that is not a section-10 selloff day (VIX close >= 1.25 x its prior 50-session mean; A10's series). A run
"holds" a section when it has >= 20 eligible rows (eligible forecasts, counted as A10's eligible_counts counts them:
names for exits). A unit counts once every eligible row is resolved or void (void: still unresolved 5 completed
sessions after its exit_day). d_u = mean of d_row over its resolved rows.

Statistic: Newey-West (Bartlett) t of the mean of d_u, lag 5 (drops) or ceil(P90 horizon / 5) weeks (exits);
retire iff mean < 0 and t <= -c(n, L), c = a quantile of the same t for n i.i.d. normal values: exits 97.725% (the
false-retire rate t <= -2 has for independent data, corrected for the small-sample bias of the Newey-West SE);
drops 99.5% (RULE_ERRATA E5, RULE.md B8's contingency: x3 events cluster across names on the same day, and with
97.725% the simulated false-retire rate of an equally good drop model reached 9%). No read below 2(L + 1) units.
Two reads: data through 2027-06-09 (taken by the first scorer run on or after 2027-06-10 whose completed sessions
and VIX closes reach 2027-06-09) and, for a section not
retired then, data through 2027-12-09 (on or after 2027-12-10). Then the early stop lapses.

Implementation choices the rule text does not fix (A11 integration; none reads an outcome):
  * calendar: the completed sessions are scoreedge.panel_sessions(bars) (A10's void rule counts the same sessions);
  * resolution date of a scored row (a row counts at a read only if it resolved on or before the read's data_through):
    the scorer's own `resolved_on` (scoreedge writes it on every resolved row: the official New York session date of
    the bar that resolved it; A11 D-T0(a)). Nothing is inferred from `days`, exit_day or a calendar: a scored row
    without resolved_on is pending (it never counts and never voids);
  * the block between reads (A11 point 5, D-T0(b)): until a read is made the `earlystop` block shows only counts
    (state, read dates, units complete, pending and all-void, void rows, L and the minimum 2(L + 1)); the mean, SE, t,
    c(n, L) and the information-only statistics appear only in a made read. Only this block is counts-only: A10's
    all-days model-versus-market comparison of exit:exit3 and drop:x3_next_session stays in summary.json and rows.csv
    (every forecast is scored against the market with proper scores), so the early stop is not blind; its protection
    is that the rule (thresholds, quantiles, L, read dates, minimums, ordinary days) is fixed in A11's text;
  * a read is made only when both the completed sessions and the VIX closes reach its data_through (a lagging VIX
    source waits; V-CODE-5), and a read whose data reached data_through is recorded whether or not it is made: a
    read below the minimum stands as not made and is never made later (V-RULES-3; point 5's "there is no other
    read");
  * offsets (A11 point 7, D-T0(c)): a made read also reports its units' model-minus-market probability offset per
    event beside the offsets of the simulation's templates (SIM_OFFSETS: S0 as logged, S3 doubled, S5 tripled, the
    last a verifier's scenario, not pre-registered, under which the drops' false-retire rate reached 0.061);
  * a read recorded as made stands as recorded: the scorer reads the recorded reads (earlystop_state.json, else the
    previous summary.json block) before it computes, so a recomputation is shown beside a made read and never re-decides
    it, and a recorded read that did not retire always leads on to read 2;
  * persistence: outputs/edge/scores/earlystop_state.json holds every recorded read (made or not) and, after a
    retirement, the section, read, statistics, the scorer run that made it (recorded_ny) and the first run affected
    (the first scheduled run after recorded_ny). The run builder (live.write_run) blanks a retired section's `model`
    and `gap` (flag retired_A11) on every run that starts after recorded_ny; scoreedge excludes a retired section from
    section 10. An unreadable state file never stops a run or the scorer (V-CODE-4, V-RULES-12): the previous
    summary.json block stands in for it (the scorer then leaves the state file as it is, for repair from git); when
    that is unreadable too, before 2027-06-10 (no read, so no retirement, can exist yet) both sections stay open, and
    on or after 2027-06-10 both are treated as retired (fail closed: a run writes `model` and `gap` blank with flag
    retired_A11:state_unreadable, the wide file keeps the values; the scorer leaves both out of section 10 and makes
    no read). The run manifest and the block name the error (earlystop_state_unreadable).

The scorer's one call (scoreedge.main, after A10's vix_closes):
      summ["earlystop"] = earlystop.scorer_block(files, df, bars, vix, scores_dir=SCORES)
and its section-10 call goes through unless_retired(summ["earlystop"], "exit", ...).

  python -m research.edge.earlystop [--rows outputs/edge/scores/rows.csv] [--now YYYY-MM-DD]   (prints the block;
  nothing is written)
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
SCORES = ROOT / "outputs" / "edge" / "scores"
STATE_NAME = "earlystop_state.json"
RUN_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(am|pm)\.csv$")     # the combined record files only (no dev tags)
SECTIONS = ("exit", "drop")
EXIT_EVENTS = ("target", "stop", "time")
X3 = "x3_next_session"
MIN_ROWS = 20              # a run with fewer eligible rows of a section is missing for this rule
DROP_LAG = 5               # sessions
Q_CRIT = 0.97725           # P(N(0, 1) <= 2): the owner's t <= -2 for independent data (exits)
Q_CRIT_DROP = 0.995        # drops: RULE.md B8's contingency quantile, applied by RULE_ERRATA E5
Q_BY_SECTION = {"exit": Q_CRIT, "drop": Q_CRIT_DROP}
N_DRAWS = 200_000
SEED = 20261211
VOID_AFTER = 5             # completed sessions after the latest resolution session (A10's void rule)
SELLOFF_RATIO, SELLOFF_BASE = 1.25, 50
FLOOR = 1e-4
PROB_EVENTS = {"exit": EXIT_EVENTS, "drop": (X3,)}     # the events whose model - market offset a read reports
# The simulation's model-minus-market probability offsets (A11 D-T0(c)), per section, template and scenario: the mean
# over the template's eligible rows of model - market (S0: as logged), and the same after T0's B3 construction with
# the cross-name mean log ratio mu added once (S3: offset doubled) or twice (S5: tripled; the verifier's scenario,
# not pre-registered), at each row's own base b = sqrt(model x market) (exits renormalised, drops clipped to
# [1e-4, 0.5]); mu_nats = the template's mean log(model / market) per event (floor 1e-4). Recomputed from the logged
# run files by template_offsets (tests_earlystop.test_sim_offsets_from_templates).
SIM_OFFSETS = {
    "exit": {"2026-12-10_am": {"n_rows": 112, "mu_nats": {"target": 0.143182, "stop": -0.001366, "time": -1.065522},
                               "S0": {"target": 0.048404, "stop": 0.014721, "time": -0.063125},
                               "S3": {"target": 0.138375, "stop": 0.058137, "time": -0.196512},
                               "S5": {"target": 0.227479, "stop": 0.105156, "time": -0.332635}},
             "2026-12-11_pm": {"n_rows": 116, "mu_nats": {"target": 0.166589, "stop": 0.010174, "time": -0.967773},
                               "S0": {"target": 0.051046, "stop": 0.016246, "time": -0.067292},
                               "S3": {"target": 0.140656, "stop": 0.054649, "time": -0.195305},
                               "S5": {"target": 0.229055, "stop": 0.096120, "time": -0.325174}}},
    "drop": {"2026-12-10_am": {"n_rows": 112, "mu_nats": {X3: 0.009810},
                               "S0": {X3: 0.000913}, "S3": {X3: 0.001196}, "S5": {X3: 0.001478}},
             "2026-12-11_pm": {"n_rows": 116, "mu_nats": {X3: 0.122806},
                               "S0": {X3: 0.003439}, "S3": {X3: 0.006510}, "S5": {X3: 0.009606}}},
}
SIM_NULL_RATES = {   # P(retire by read 2 | no true difference) of V2 in the simulation (RULE_ERRATA E5; verifier V-supply)
    "exit": {"q": Q_CRIT, "S0": 0.0320, "S2": 0.0285, "S3": 0.0285},
    "drop": {"q": Q_CRIT_DROP, "S0": 0.0140, "S2": 0.0000, "S3": 0.0465, "S5_not_preregistered": 0.061},
}
OFFSET_CAVEAT = ("the simulation controlled the false-retire rate at 5% with the cross-name model-minus-market offset at "
                 "its logged size (S0) or doubled (S3); with it tripled (S5, a verifier's scenario, not "
                 "pre-registered) the drops' rate at 99.5% was 0.061: compare `current` with SIM_OFFSETS; this "
                 "changes nothing under the rule")
READS = ({"read": 1, "data_through": pd.Timestamp("2027-06-09"), "on_or_after": pd.Timestamp("2027-06-10")},
         {"read": 2, "data_through": pd.Timestamp("2027-12-09"), "on_or_after": pd.Timestamp("2027-12-10")})
RETIRED_FLAG = "retired_A11"
UNREADABLE_FLAG = "retired_A11:state_unreadable"   # fail closed: the state file and summary.json both unreadable
STATE_UNREADABLE = "earlystop_state_unreadable"     # the manifest key / block key naming an unreadable state file
FIRST_READ = READS[0]["on_or_after"]                # no read, hence no retirement, can exist before this date
RULE_TEXT = ("A11: retire a section iff mean(d_u) < 0 and Newey-West t <= -c(n, L) at a read, c at the 97.725% "
             "(exits) or 99.5% (drops, E5) quantile; reads use data through 2027-06-09 and (if not retired) "
             "2027-12-09; ordinary days only; it never adopts, promotes or sizes")
AM_SLOT, PM_SLOT = (6, 35), (14, 53)    # the scheduled record runs (New York time), for first_run_affected


# ----------------------------------------------------------------- ordinary days

def selloff_flags(vix: pd.Series) -> pd.Series:
    """True on section 10's selloff days: VIX close >= 1.25 x the mean close of the 50 prior sessions of the series
    (the same days as scoreedge.selloff_days)."""
    v = pd.Series(vix, dtype=float).dropna().sort_index()
    v.index = pd.DatetimeIndex(v.index).normalize()
    base = v.rolling(SELLOFF_BASE).mean().shift(1)
    return ((v >= SELLOFF_RATIO * base) & base.notna()).rename("selloff")


def ordinary_status(day, flags: pd.Series):
    """True: ordinary; False: selloff day; None: no VIX close for that session (yet)."""
    d = pd.Timestamp(day).normalize()
    if d not in flags.index:
        return None
    return not bool(flags.loc[d])


# ----------------------------------------------------------------- the logged files

def eligible_rows(t: pd.DataFrame, section: str) -> pd.DataFrame:
    """One row per eligible forecast of a run file: key, exit_day, horizon_sessions, and the logged model (p_<event>)
    and market (q_<event>) probabilities of the section's events (PROB_EVENTS; for the offset a read reports, never
    for a decision). Exits: names with numeric model and market for all of target, stop and time (A4: a withheld
    market leaves the name outside P - Q). Drops: x3_next_session rows with numeric model and market."""
    if section not in PROB_EVENTS:
        raise ValueError(section)
    evs = PROB_EVENTS[section]
    base = ["key", "exit_day", "horizon_sessions"]
    cols = base + [f"{c}_{e}" for c in ("p", "q") for e in evs]
    if t.empty or "section" not in t:
        return pd.DataFrame(columns=cols)
    ok = pd.to_numeric(t["model"], errors="coerce").notna() & pd.to_numeric(t["market"], errors="coerce").notna()
    if section == "exit":
        ex = t.assign(ok=ok)[(t["section"] == "exit") & t["event"].isin(EXIT_EVENTS)]
        g = ex.groupby("key").agg(n_ok=("ok", "sum"), n=("ok", "size"))
        keys = g.index[(g["n_ok"] == 3) & (g["n"] == 3)]
        sub = ex[ex["key"].isin(keys)]
        rows = sub[sub["event"] == "target"]
    else:
        rows = sub = t[ok & (t["section"] == "drop") & (t["event"] == X3)]
    out = rows[base].copy()
    out["exit_day"] = pd.to_datetime(out["exit_day"], errors="coerce").dt.normalize()
    out["horizon_sessions"] = pd.to_numeric(out["horizon_sessions"], errors="coerce")
    out = out.drop_duplicates("key")
    first = sub.drop_duplicates(["key", "event"])
    for c, src in (("p", "model"), ("q", "market")):
        pv = first.assign(v=pd.to_numeric(first[src], errors="coerce")).pivot(index="key", columns="event", values="v")
        for e in evs:
            out[f"{c}_{e}"] = out["key"].map(pv[e]).astype(float) if e in pv.columns else np.nan
    return out[cols].sort_values("key").reset_index(drop=True)


def catalog_frames(frames: dict) -> dict:
    """{run_id: {'origin', 'kind', 'exit', 'drop'}} from {run_id: run DataFrame} (run_id '<YYYY-MM-DD>_<am|pm>')."""
    cat = {}
    for rid, t in frames.items():
        m = RUN_FILE.match(f"{rid}.csv")
        if not m:
            continue
        cat[rid] = {"origin": pd.Timestamp(m.group(1)), "kind": m.group(2),
                    "exit": eligible_rows(t, "exit"), "drop": eligible_rows(t, "drop")}
    return cat


def catalog(files=None) -> dict:
    """The record's combined run files (outputs/edge/runs/<D>_<am|pm>.csv), read once."""
    files = sorted(RUNS.glob("2*_*.csv")) if files is None else [Path(f) for f in files]
    frames = {}
    for fn in files:
        if RUN_FILE.match(fn.name):
            frames[fn.name[:-4]] = pd.read_csv(fn, low_memory=False)
    return catalog_frames(frames)


def holds(cat: dict, run_id: str, section: str) -> bool:
    e = cat.get(run_id)
    return e is not None and len(e[section]) >= MIN_ROWS


# ----------------------------------------------------------------- units

def choose_units(cat: dict, flags: pd.Series, section: str) -> pd.DataFrame:
    """The early-stop units of a section, from the logged files and the VIX series only (never outcomes).
    drop: one per ordinary session D: D_pm if it holds drops, else D_am (named for origin D), else none.
    exit: one per ISO week of the origin: the week's ordinary sessions in order; for each, its pm run if it holds
    exits, else its am run if it does; the first such run is the unit."""
    origins = sorted({e["origin"] for e in cat.values()})
    rows, seen = [], set()
    for d in origins:
        if ordinary_status(d, flags) is not True:
            continue
        iso = d.isocalendar()
        unit = f"{d:%Y-%m-%d}" if section == "drop" else f"{iso[0]}-W{iso[1]:02d}"
        if unit in seen:
            continue
        for kind in ("pm", "am"):
            rid = f"{d:%Y-%m-%d}_{kind}"
            if holds(cat, rid, section):
                rows.append({"unit": unit, "run": rid, "origin": d, "kind": kind})
                seen.add(unit)
                break
    return pd.DataFrame(rows, columns=["unit", "run", "origin", "kind"])


def scored_values(scored: pd.DataFrame, section: str, *_unused, **_ignored) -> pd.DataFrame:
    """The scorer's resolved rows of a section (scoreedge rows: exit/exit3, drop/x3_next_session) with
    d = ls_model - ls_market, the same for `other` and `owner` where present, and the scorer's own `resolved_on`
    (A11 D-T0(a): the official New York session date of the bar that resolved the row, written by scoreedge on every
    resolved row). Nothing is inferred from `days`, exit_day or a calendar: a row without resolved_on keeps it blank
    and stays pending (row_states). Extra positional or keyword arguments (A11's first draft took the sessions and
    the bars to infer dates) are accepted and ignored."""
    cols = ["run", "key", "d", "d_other", "d_owner", "resolved_on"]
    if scored is None or len(scored) == 0 or "section" not in scored:
        return pd.DataFrame(columns=cols)
    ev = "exit3" if section == "exit" else X3
    s = scored[(scored["section"] == section) & (scored["event"] == ev)].copy()
    if s.empty:
        return pd.DataFrame(columns=cols)
    num = lambda c: pd.to_numeric(s[c], errors="coerce") if c in s else pd.Series(np.nan, index=s.index)  # noqa: E731
    s["d"] = num("ls_model") - num("ls_market")
    s["d_other"] = num("ls_other") - num("ls_market")
    s["d_owner"] = num("ls_owner") - num("ls_market")
    if "resolved_on" in s:
        s["resolved_on"] = pd.to_datetime(s["resolved_on"], errors="coerce").dt.normalize()
    else:
        s["resolved_on"] = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    s = s[np.isfinite(s["d"])]
    return s[cols].drop_duplicates(["run", "key"], keep="last").reset_index(drop=True)


def row_states(elig: pd.DataFrame, run_id: str, sv: pd.DataFrame, sessions: pd.DatetimeIndex, cutoff,
               section: str = "exit") -> pd.DataFrame:
    """Each eligible row of a run at a data cutoff: 'resolved' (scored, with the scorer's resolved_on on or before the
    cutoff), 'void' (not scored and >= 5 completed sessions after its exit_day by the cutoff) or 'pending' (the rest;
    a scored row without resolved_on included: its resolution date is unknown, so it neither counts nor voids).
    Both sections follow the same rule (A11 D-T0(a)); `section` is kept for the callers."""
    cutoff = pd.Timestamp(cutoff).normalize()
    sess = pd.DatetimeIndex(sessions).normalize()
    sess = sess[sess <= cutoff]
    r = elig.merge(sv[sv["run"] == run_id].drop(columns="run"), on="key", how="left")
    for c in ("d", "d_other", "d_owner"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r["resolved_on"] = pd.to_datetime(r["resolved_on"], errors="coerce")
    scored = r["d"].notna()
    res = scored & r["resolved_on"].notna() & (r["resolved_on"] <= cutoff)
    ed = r["exit_day"].to_numpy(dtype="datetime64[ns]")
    after = np.where(pd.isna(ed), 0, len(sess) - sess.searchsorted(ed, side="right"))
    r["state"] = np.where(res, "resolved", np.where(~scored & (after >= VOID_AFTER), "void", "pending"))
    for c in ("d", "d_other", "d_owner"):
        r.loc[~res, c] = np.nan
    return r


def unit_values(units: pd.DataFrame, cat: dict, sv: pd.DataFrame, sessions: pd.DatetimeIndex, cutoff,
                section: str) -> pd.DataFrame:
    """Per unit at a cutoff: counts of eligible / resolved / void / pending rows; d (mean over resolved rows) only
    when nothing is pending and something resolved; the mean `other` and `owner` differences (information); the
    eligible rows' horizons (for the exits' lag); and, for a complete unit, the mean over its resolved rows of the
    logged model - market probability per event (`offset`) and of log(model / market), floor 1e-4 (`offset_lr`)."""
    out = []
    evs = PROB_EVENTS[section]
    for u in units.itertuples():
        st = row_states(cat[u.run][section], u.run, sv, sessions, cutoff, section)
        n_res, n_void = int((st["state"] == "resolved").sum()), int((st["state"] == "void").sum())
        n_pend = int((st["state"] == "pending").sum())
        complete = n_pend == 0 and n_res > 0
        all_void = n_pend == 0 and n_res == 0            # dropped for good (A11 3c)
        off = off_lr = None
        if complete:
            rs = st[st["state"] == "resolved"]
            off, off_lr = {}, {}
            for e in evs:
                if f"p_{e}" in rs and f"q_{e}" in rs:
                    p = pd.to_numeric(rs[f"p_{e}"], errors="coerce").to_numpy(float)
                    q = pd.to_numeric(rs[f"q_{e}"], errors="coerce").to_numpy(float)
                    ok = np.isfinite(p) & np.isfinite(q)
                    off[e] = float(np.mean(p[ok] - q[ok])) if ok.any() else np.nan
                    off_lr[e] = (float(np.mean(np.log(np.clip(p[ok], FLOOR, 1)) - np.log(np.clip(q[ok], FLOOR, 1))))
                                 if ok.any() else np.nan)
        out.append({"unit": u.unit, "run": u.run, "origin": u.origin, "n_eligible": int(len(st)), "n_resolved": n_res,
                    "n_void": n_void, "n_pending": n_pend, "complete": complete, "all_void": all_void,
                    "d": float(st["d"].mean()) if complete else np.nan,
                    "d_other": float(st["d_other"].mean()) if complete and st["d_other"].notna().any() else np.nan,
                    "d_owner": float(st["d_owner"].mean()) if complete and st["d_owner"].notna().any() else np.nan,
                    "horizons": st["horizon_sessions"].dropna().to_numpy(float), "offset": off, "offset_lr": off_lr})
    return pd.DataFrame(out, columns=["unit", "run", "origin", "n_eligible", "n_resolved", "n_void", "n_pending",
                                      "complete", "all_void", "d", "d_other", "d_owner", "horizons", "offset",
                                      "offset_lr"])


# ----------------------------------------------------------------- the statistic

def nw_t(d, lag: int) -> tuple[float, float, float]:
    """(mean, Newey-West SE with Bartlett weights 1 - j/(lag + 1) and divisor n, t). NaN SE for n < 2."""
    x = np.asarray(d, float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else np.nan), np.nan, np.nan
    m = float(x.mean())
    e = x - m
    s = float(e @ e) / n
    for j in range(1, min(int(lag), n - 1) + 1):
        s += 2.0 * (1.0 - j / (lag + 1.0)) * float(e[j:] @ e[:-j]) / n
    se = math.sqrt(s / n) if s > 0 else np.nan
    return m, se, (m / se if se and np.isfinite(se) else np.nan)


def nw_t_matrix(x: np.ndarray, lag: int) -> np.ndarray:
    """Row-wise Newey-West t for a [reps, n] array (same definition as nw_t)."""
    x = np.asarray(x, float)
    n = x.shape[1]
    m = x.mean(axis=1)
    e = x - m[:, None]
    s = np.einsum("ij,ij->i", e, e) / n
    for j in range(1, min(int(lag), n - 1) + 1):
        s += 2.0 * (1.0 - j / (lag + 1.0)) * np.einsum("ij,ij->i", e[:, j:], e[:, :-j]) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return m / np.sqrt(s / n)


@functools.lru_cache(maxsize=16)
def _null_t(n: int, lag: int, draws: int, chunk: int) -> np.ndarray:
    rng = np.random.default_rng([SEED, int(n), int(lag)])
    ts = []
    left = draws
    while left > 0:
        k = min(chunk, left)
        ts.append(nw_t_matrix(rng.standard_normal((k, int(n))), lag))
        left -= k
    return np.concatenate(ts)


def critical_value(n: int, lag: int, q: float = Q_CRIT, draws: int = N_DRAWS, chunk: int = 20_000) -> float:
    """The q quantile of the Newey-West t (lag) for n independent N(0, 1) values: Monte Carlo with the fixed seed
    default_rng([20261211, n, lag]), so the threshold is reproducible (the draws do not depend on q). Tends to the
    normal quantile (2.0 at 97.725%, 2.576 at 99.5%) as n grows."""
    return float(np.quantile(_null_t(int(n), int(lag), int(draws), int(chunk)), q))


def mbb_t(d, block: int, reps: int = 499, seed: int = SEED) -> float:
    """Information only: t with a moving-block bootstrap SE of the mean (blocks of `block` consecutive units; 499
    resamples, T0 RULE.md B6's V3)."""
    x = np.asarray(d, float)
    n = len(x)
    if n < 2 or block < 1:
        return np.nan
    b = min(block, n)
    k = int(math.ceil(n / b))
    rng = np.random.default_rng([seed, n, b])
    starts = rng.integers(0, n - b + 1, size=(reps, k))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(reps, -1)[:, :n]
    se = float(x[idx].mean(axis=1).std(ddof=1))
    return float(x.mean() / se) if se > 0 else np.nan


def exit_lag(horizons) -> int:
    """Exits' lag in weekly units: ceil(P90 of the eligible rows' horizons in sessions / 5)."""
    h = np.asarray(horizons, float)
    h = h[np.isfinite(h)]
    return int(math.ceil(np.percentile(h, 90) / 5.0)) if len(h) else 1


def unit_counts(uv: pd.DataFrame, section: str) -> tuple[pd.DataFrame, dict]:
    """(the complete units in origin order, the counts a block may always show): complete units (n_units), pending
    and all-void units, void rows of the complete units, L, q and the minimum 2(L + 1) (exits: L from the horizons of
    the complete units' eligible rows, so None before any unit is complete). No score enters (A11 point 5)."""
    u = uv[uv["complete"].astype(bool)].sort_values("origin") if len(uv) else uv
    n = int(len(u))
    av = uv["all_void"].astype(bool) if len(uv) and "all_void" in uv else pd.Series(False, index=uv.index)
    out = {"n_units": n, "n_units_pending": int((~uv["complete"].astype(bool) & ~av).sum()) if len(uv) else 0,
           "n_units_all_void": int(av.sum()) if len(uv) else 0,
           "n_void_rows": int(u["n_void"].sum()) if n else 0, "q": Q_BY_SECTION[section]}
    if section == "drop":
        lag = DROP_LAG
    else:
        lag = exit_lag(np.concatenate(list(u["horizons"]))) if n else None
    out["lag"] = lag
    out["min_units"] = 2 * (lag + 1) if lag is not None else None
    return u, out


def read_offsets(u: pd.DataFrame, section: str) -> dict:
    """A made read's offset report (A11 point 7, D-T0(c)): per event of the section, the mean over the read's units of
    the mean over each unit's resolved rows of the logged model - market probability (`current`; log(model / market)
    as `current_log_ratio`), beside the simulation's offsets (SIM_OFFSETS) and its null rates (SIM_NULL_RATES)."""
    def mean_of(col):
        if col not in u or not len(u):
            return {e: None for e in PROB_EVENTS[section]}
        res = {}
        for e in PROB_EVENTS[section]:
            x = np.array([d.get(e, np.nan) if isinstance(d, dict) else np.nan for d in u[col]], float)
            res[e] = float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else None
        return res
    sim_lr = {tpl: {sc: {e: float(m) * k for e, m in v["mu_nats"].items()}
                    for sc, k in (("S0", 1), ("S3", 2), ("S5", 3))} for tpl, v in SIM_OFFSETS[section].items()}
    return {"definition": "mean over the read's units of the mean over each unit's resolved rows of model - market "
                          "probability, per event (current_log_ratio: the same for log(model / market), floor 1e-4)",
            "current": mean_of("offset"), "current_log_ratio": mean_of("offset_lr"),
            "simulation": SIM_OFFSETS[section], "simulation_log_ratio": sim_lr,
            "simulation_note": "the probability offsets of the templates are evaluated at each row's logged base "
                               "sqrt(model x market), so they approximate the simulated scenarios; the exact "
                               "counterpart is current_log_ratio against simulation_log_ratio (mu_nats x 1, 2, 3)",
            "simulation_null_rates": SIM_NULL_RATES[section], "caveat": OFFSET_CAVEAT}


def template_offsets(t: pd.DataFrame, section: str, mult: int) -> dict:
    """The simulation's offset for one template run frame (the SIM_OFFSETS entries): T0's B3 shift (D = log model /
    market per row, floor 1e-4; mu = its cross-name mean per event; D + mult x mu), evaluated around each row's own
    LOGGED base sqrt(model x market) (B3 centres each simulated world on a world-dependent base b, so these
    probability offsets only approximate the simulated scenarios; exits renormalised, drops clipped to [1e-4, 0.5]),
    and the mean of model - market over the eligible rows. mult 0: S0 (the logged offset), 1: S3 (doubled), 2: S5
    (tripled). The exact counterpart is on the log scale: a read's current_log_ratio against mu_nats x (1, 2, 3)."""
    el = eligible_rows(t, section)
    evs = list(PROB_EVENTS[section])
    p = np.clip(el[[f"p_{e}" for e in evs]].to_numpy(float), FLOOR, 1)
    q = np.clip(el[[f"q_{e}" for e in evs]].to_numpy(float), FLOOR, 1)
    D = np.log(p) - np.log(q)
    b = np.sqrt(p * q)
    mu = D.mean(axis=0)
    Dv = D + mult * mu
    pp, qq = b * np.exp(Dv / 2), b * np.exp(-Dv / 2)
    if section == "exit":
        pp, qq = pp / pp.sum(1, keepdims=True), qq / qq.sum(1, keepdims=True)
        pp, qq = np.clip(pp, FLOOR, 1), np.clip(qq, FLOOR, 1)
        pp, qq = pp / pp.sum(1, keepdims=True), qq / qq.sum(1, keepdims=True)
    else:
        pp, qq = np.clip(pp, FLOOR, 0.5), np.clip(qq, FLOOR, 0.5)
    return {"n_rows": int(len(el)), "mu_nats": {e: float(m) for e, m in zip(evs, mu)},
            "offset": {e: float(v) for e, v in zip(evs, (pp - qq).mean(axis=0))}}


def read_section(uv: pd.DataFrame, section: str, crit=critical_value) -> dict:
    """The read of one section from its complete units (origin order). Always: the counts of unit_counts. Only when
    the read is made (n >= 2(L + 1)): resolved rows, first and last origin, mean, SE, t, c(n, L) at the section's
    quantile q (Q_BY_SECTION), the decision (retire iff mean < 0 and t <= -c), and beside it, never decisive: the plain
    verdict t <= -2, a moving-block bootstrap t, the same statistic for `other` and `owner`, and the offsets
    (read_offsets). A read that is not made shows no statistic (A11 point 5: the block is counts-only until a read
    is made).
    crit(n, lag, q) gives the threshold (default critical_value)."""
    u, out = unit_counts(uv, section)
    n, lag = out["n_units"], out["lag"]
    if not n:
        out.update(made=False, reason="no complete unit", retire=False)
        return out
    if n < out["min_units"]:
        out.update(made=False, reason=f"too few units ({n} < {out['min_units']})", retire=False)
        return out
    m, se, t = nw_t(u["d"].to_numpy(), lag)
    c = float(crit(n, lag, out["q"]))
    out.update(made=True, n_rows=int(u["n_resolved"].sum()), mean=m, se=se, t=t, c=c,
               retire=bool(np.isfinite(t) and m < 0 and t <= -c),
               first_origin=str(pd.Timestamp(u["origin"].iloc[0]).date()),
               last_origin=str(pd.Timestamp(u["origin"].iloc[-1]).date()))
    out["info"] = {"plain_t_le_minus2": bool(np.isfinite(t) and m < 0 and t <= -2.0),
                   "mbb_t": mbb_t(u["d"].to_numpy(), lag + 1)}
    for col in ("d_other", "d_owner"):
        x = u[col].dropna().to_numpy()
        if len(x) >= 2:
            mm, ss, tt = nw_t(x, lag)
            out["info"][col.replace("d_", "") + "_vs_market"] = {"n_units": int(len(x)), "mean": mm, "se": ss, "t": tt}
    out["offset"] = read_offsets(u, section)
    return out


# ----------------------------------------------------------------- reads and the summary

def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


def is_waiting(r: dict) -> bool:
    """A read entry that only says its data have not reached data_through yet (no read happened: never recorded)."""
    return bool(r.get("waiting")) or "do not reach data_through" in str(r.get("reason", ""))


def section_status(cat: dict, flags: pd.Series, sv: pd.DataFrame, sessions: pd.DatetimeIndex, now, section: str,
                   crit=critical_value, recorded: list | None = None) -> dict:
    """The progress counts (A11 point 5: counts only between reads) and the reads due by `now` (the New York date of
    the scorer run). A read happens only when the completed sessions AND the VIX closes reach its data_through date
    (a lagging VIX source would otherwise leave out, at the read, runs whose VIX close is only late; V-CODE-5), so it
    is reproducible from the files; until then the entry waits (waiting: True, never recorded).
    recorded: the reads already recorded for this section (earlystop_state.json), made or not; a recorded read
    stands as recorded (A11 point 5): it is not recomputed into the decision, a recomputation that differs is listed
    under recomputed_differs, a recorded read that did not retire (or was not made: below the minimum) leads on to
    the next read, and a read recorded as not made is never made later (V-RULES-3)."""
    now = pd.Timestamp(now).normalize()
    sess = pd.DatetimeIndex(sessions).normalize()
    last = sess.max() if len(sess) else pd.NaT
    vix_last = flags.index.max() if len(flags) else pd.NaT
    units = choose_units(cat, flags, section)
    rec_by = {r.get("read"): r for r in (recorded or []) if not is_waiting(r)}
    out = {"n_units_chosen": int(len(units)), "retired": False, "retired_at": None, "reads": []}
    if len(units) and pd.notna(last):
        _, cnt = unit_counts(unit_values(units, cat, sv, sess, last, section), section)
    else:
        _, cnt = unit_counts(pd.DataFrame(columns=["complete", "all_void", "n_void", "horizons", "origin"]), section)
    out["progress"] = {"data_through": str(last.date()) if pd.notna(last) else None, **cnt,
                       "note": "counts only: this block shows no statistic before a read is made (A11 point 5; A10's all-days comparison stays in summary.json)"}
    diffs = []
    for spec in READS:
        if now < spec["on_or_after"]:
            break
        base = {"read": spec["read"], "data_through": str(spec["data_through"].date()),
                "read_date": str(spec["on_or_after"].date())}
        bars_reach = not (pd.isna(last) or last < spec["data_through"])
        vix_reach = not (pd.isna(vix_last) or vix_last < spec["data_through"])
        reaches = bars_reach and vix_reach
        fresh = None
        if reaches:
            uv = unit_values(units, cat, sv, sess, spec["data_through"], section) if len(units) else pd.DataFrame(
                columns=["complete"])
            fresh = dict(base, **(read_section(uv, section, crit=crit) if len(uv) else
                                  {"made": False, "reason": "no unit", "retire": False}))
        if spec["read"] in rec_by:                               # stands as recorded
            rec = _jsonable(rec_by[spec["read"]])
            if fresh is not None and (fresh.get("retire") != rec.get("retire")
                                      or fresh.get("n_units") != rec.get("n_units")
                                      or fresh.get("made") != rec.get("made")):
                # a read recorded as not made shows no statistic, its recomputation included (A11 point 5)
                keys = ("made", "n_units", "t", "retire") if rec.get("made") else ("made", "n_units")
                diffs.append({"read": spec["read"],
                              "recorded": {k: rec.get(k) for k in keys},
                              "recomputed": {k: fresh.get(k) for k in keys}})
        elif fresh is None:
            why = ("bars do not reach data_through yet" if not bars_reach else
                   f"the VIX closes do not reach data_through yet (last {vix_last:%Y-%m-%d})" if pd.notna(vix_last)
                   else "no VIX close; the VIX closes do not reach data_through yet")
            rec = dict(base, made=False, waiting=True, reason=f"{why}; the next scorer run reads")
            out["reads"].append(rec)
            break
        else:
            rec = fresh
        out["reads"].append(rec)
        if rec.get("made") and rec.get("retire"):
            out.update(retired=True, retired_at=f"read{spec['read']}")
            break
    if diffs:
        out["recomputed_differs"] = diffs
    waiting_bars = any(is_waiting(r) for r in out["reads"])
    out["lapsed"] = bool(not out["retired"] and len(out["reads"]) == len(READS) and not waiting_bars)
    if out["retired"]:
        out["state"] = "retired"
    elif out["lapsed"]:
        out["state"] = "lapsed"
    elif waiting_bars:
        out["state"] = "read_due"
    elif out["reads"]:
        out["state"] = "read"            # a read date has passed (made, or below the minimum); read 2 remains
    else:
        out["state"] = "waiting"
    return out


HEADLINE_STATS = ("mean", "se", "t", "c", "retire", "info", "offset")


def _headline(sec: dict, section: str) -> dict:
    """The top-level fields of a section's block: state, read dates and the current counts (progress); the statistic,
    its threshold, the information-only statistics and the offsets only from the latest read made (none before a read
    is made: A11 point 5, D-T0(b))."""
    made = [r for r in sec.get("reads", []) if r.get("made")]
    prog = sec.get("progress") or {}
    out = {"state": sec.get("state"), "read_dates": [str(s["on_or_after"].date()) for s in READS],
           "data_through_by_read": [str(s["data_through"].date()) for s in READS],
           "basis": (f"read{made[-1]['read']}" if made else "no read made: counts only (A11 point 5)"),
           "n_units": int(prog.get("n_units", 0) or 0), "n_units_pending": int(prog.get("n_units_pending", 0) or 0),
           "n_units_all_void": int(prog.get("n_units_all_void", 0) or 0),
           "n_void_rows": int(prog.get("n_void_rows", 0) or 0), "lag": prog.get("lag"), "q": Q_BY_SECTION[section],
           "min_units": prog.get("min_units")}
    if made:
        r = made[-1]
        out["read"] = {k: r.get(k) for k in ("read", "read_date", "data_through", "n_units", "n_rows", "lag",
                                             "min_units", "first_origin", "last_origin")}
        out.update({k: r.get(k) for k in HEADLINE_STATS})
    return out


def earlystop_summary(cat: dict, scored: pd.DataFrame, sessions: pd.DatetimeIndex, vix: pd.Series, now,
                      crit=critical_value, recorded: dict | None = None, bars: pd.DataFrame | None = None) -> dict:
    """summary.json's `earlystop` block: per section, the state, the progress counts and any read due by `now`.
    recorded: {section: [made reads]} already recorded (they stand as recorded). bars is accepted and unused (the
    resolution dates are the scorer's resolved_on, A11 D-T0(a))."""
    flags = selloff_flags(vix)
    out = {"rule": RULE_TEXT, "vix_last": str(flags.index.max().date()) if len(flags) else None,
           "now": str(pd.Timestamp(now).date())}
    for sec in SECTIONS:
        sv = scored_values(scored, sec)
        st = section_status(cat, flags, sv, sessions, now, sec, crit=crit, recorded=(recorded or {}).get(sec))
        out[sec] = {**_headline(st, sec), **st}
    return _jsonable(out)


def retired(summary_or_block: dict, section: str) -> bool:
    """True once A11 retired the section. Accepts a summary.json dict or its `earlystop` block."""
    b = summary_or_block or {}
    b = b.get("earlystop", b) if isinstance(b, dict) else {}
    return bool(((b or {}).get(section) or {}).get("retired"))


def retired_sections(summary_or_block: dict) -> list:
    """The sections A11 has retired, from a summary.json or its `earlystop` block."""
    return [s for s in SECTIONS if retired(summary_or_block, s)]


# ----------------------------------------------------------------- persistence (earlystop_state.json)

def load_state(path: Path | None = None) -> dict | None:
    """The recorded early-stop state, or None when no read ever happened (the file is written at the first one).
    Raises when the file exists but is not a readable JSON object (callers that must not fail use read_state)."""
    p = Path(path) if path is not None else SCORES / STATE_NAME
    if not p.exists():
        return None
    with open(p) as f:
        st = json.load(f)
    if not isinstance(st, dict) or any(not isinstance(st.get(s, {}), dict) for s in SECTIONS):
        raise ValueError(f"{p.name} is not an early-stop state object")
    return st


def read_state(path: Path | None = None) -> tuple[dict | None, str | None]:
    """(state, None), or (None, error text) when the state file exists but cannot be read (V-CODE-4, V-RULES-12)."""
    try:
        return load_state(path), None
    except Exception as ex:
        return None, f"{type(ex).__name__}: {str(ex)[:200]}"


def _summary_block(scores_dir: Path | None) -> dict | None:
    """The `earlystop` block of the summary.json in scores_dir (the previous scorer run's), or None if unreadable,
    absent, or itself a fail-closed or error block (it then carries no recorded read to stand in with)."""
    try:
        with open(Path(scores_dir if scores_dir is not None else SCORES) / "summary.json") as f:
            b = json.load(f).get("earlystop")
        ok = (isinstance(b, dict) and all(isinstance(b.get(s), dict) for s in SECTIONS)
              and not b.get("fail_closed") and not b.get("error"))
        return b if ok else None
    except Exception:
        return None


def unreadable_fallback(now, scores_dir: Path | None, err: str) -> tuple[dict | None, dict]:
    """When earlystop_state.json exists but cannot be read (V-CODE-4, V-RULES-12; A11 fixes after verification, D-V3):
    (the previous summary.json `earlystop` block, or None) and the note to show: the error, the basis used and whether
    the sections fail closed. Basis: the previous block when readable; else, before 2027-06-10 (no read, so no
    retirement, can exist yet) both sections stay open; on or after it both are treated as retired (fail closed)."""
    t = pd.Timestamp(now)
    if t.tzinfo is not None:
        t = t.tz_convert("America/New_York").tz_localize(None)
    fb = _summary_block(scores_dir)
    note = {"error": err, "fail_closed": False}
    if fb is not None:
        note["basis"] = "the previous summary.json earlystop block (the state file is left as it is, for repair)"
    elif t < FIRST_READ:
        note["basis"] = (f"state file and summary.json unreadable; before {FIRST_READ:%Y-%m-%d} no retirement can "
                         "exist: both sections open")
    else:
        note.update(fail_closed=True, basis="state file and summary.json unreadable: every section treated as retired "
                                            "(fail closed)", flag=UNREADABLE_FLAG)
    return fb, note


def next_run_id(t_ny) -> str:
    """The first scheduled record run after New York time t_ny: the am run at 06:35 of a session S (named for the
    previous session, its origin) or the pm run at 14:53 (named for S)."""
    from . import livedata
    t = pd.Timestamp(t_ny)
    days = livedata.sessions_after(t.normalize() - pd.Timedelta(days=10), 30)
    for i, s in enumerate(days):
        if i == 0:
            continue
        for kind, (h, mi) in (("am", AM_SLOT), ("pm", PM_SLOT)):
            slot = s + pd.Timedelta(hours=h, minutes=mi)
            if slot > t:
                origin = days[i - 1] if kind == "am" else s
                return f"{origin:%Y-%m-%d}_{kind}"
    return ""


def state_from_block(block: dict, prev_state: dict | None, recorded_ny: str) -> dict | None:
    """The state file's content after a scorer run: every read that happened (made, or not made below the minimum:
    its data reached data_through; V-RULES-3), and per retired section its retirement record. None when no read ever
    happened (no file is written)."""
    st = _jsonable(prev_state) if prev_state else {"rule": RULE_TEXT}
    changed = False
    for sec in SECTIONS:
        b = (block or {}).get(sec) or {}
        final = [r for r in b.get("reads", []) if not is_waiting(r)]
        old = (st.get(sec) or {}).get("reads", [])
        if final and [r.get("read") for r in final] != [r.get("read") for r in old]:
            s = st.setdefault(sec, {})
            have = {r.get("read") for r in old}
            s["reads"] = old + [dict(r, recorded_ny=recorded_ny) for r in final if r.get("read") not in have]
            changed = True
        s = st.get(sec)
        if s and b.get("retired") and not s.get("retirement"):
            r = [x for x in s["reads"] if x.get("made") and x.get("retire")][0]
            s["retirement"] = {"section": sec, "read": r["read"], "read_date": r.get("read_date"),
                               "data_through": r["data_through"], "statistics": {
                                   k: r.get(k) for k in ("n_units", "n_rows", "n_void_rows", "n_units_pending",
                                                         "n_units_all_void", "mean", "se", "t", "lag", "q", "c",
                                                         "min_units", "first_origin", "last_origin")},
                               "recorded_ny": r.get("recorded_ny", recorded_ny),
                               "first_run_affected": next_run_id(r.get("recorded_ny", recorded_ny)),
                               "effect": (f"from the first run after recorded_ny: `model` and `gap` blank with flag "
                                          f"{RETIRED_FLAG} on every {'event of section exit and every SMH call row (section call)' if sec == 'exit' else 'drop event (x3_next_session, front_close_le_level)'}; "
                                          "out of section 10 (no promotion test, no P sizing)"),
                               "flag": RETIRED_FLAG}
            changed = True
    if not changed:
        return None
    st["updated_ny"] = recorded_ny
    return st


def write_state(state: dict, path: Path) -> None:
    """Atomic write (a run builder never reads a half-written file)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, default=str)
    os.replace(tmp, p)


def recorded_reads(state: dict | None, prev_block: dict | None) -> dict:
    """{section: [recorded reads, made or not]} from the state file, else from the previous summary.json block (its
    reads that happened; a waiting entry is not a read)."""
    out = {}
    for sec in SECTIONS:
        src = ((state or {}).get(sec) or {}).get("reads")
        if not src:
            src = [r for r in (((prev_block or {}).get(sec) or {}).get("reads") or []) if not is_waiting(r)]
        if src:
            out[sec] = src
    return out


def fail_closed_block(note: dict) -> dict:
    """The `earlystop` block when the state file and the previous summary.json are both unreadable on or after
    2027-06-10: both sections treated as retired (out of section 10), no read computed or recorded, the error named."""
    out = {"rule": RULE_TEXT, "fail_closed": True, STATE_UNREADABLE: note}
    for sec in SECTIONS:
        out[sec] = {"retired": True, "retirement": None, "state": "retired_fail_closed",
                    "retired_at": "state_unreadable", "reads": []}
    return out


def scorer_block(files, rows: pd.DataFrame, bars: pd.DataFrame, vix: pd.Series, prev: dict | None = None,
                 now=None, crit=critical_value, scores_dir: Path | None = None) -> dict:
    """The one call scoreedge.main makes (A11): summary.json's `earlystop` block from the scorer's own inputs, and the
    state file when a read is made. files: the combined record run files the scorer scored; rows: its per-row scores
    (the rows.csv frame); bars: the official bars it scored from (latest_bars, cut at the last completed session);
    vix: A10's VIX closes (scoreedge.vix_closes); prev: the previous summary's `earlystop` block (read from
    scores_dir/summary.json when not given); now: the scorer run's New York time (default: now); crit(n, lag, q): the
    threshold; scores_dir: where earlystop_state.json lives (None: no file is read or written)."""
    from .scoreedge import panel_sessions
    if now is None:
        now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    now = pd.Timestamp(now)
    state, err, note = None, None, None
    if scores_dir is not None:
        state, err = read_state(Path(scores_dir) / STATE_NAME)
        if err is not None:                      # never stops the scorer (D-V3): the previous block stands in
            fb, note = unreadable_fallback(now, scores_dir, err)
            prev = fb if prev is None else prev
            if note["fail_closed"]:
                return fail_closed_block(note)
        elif prev is None:
            prev = _summary_block(scores_dir)
    sessions = panel_sessions(bars)
    block = earlystop_summary(catalog(files), rows, sessions, vix, now, crit=crit,
                              recorded=recorded_reads(state, prev))
    if note is not None:
        block[STATE_UNREADABLE] = note
    if scores_dir is not None and err is None:   # an unreadable state file is never overwritten
        new = state_from_block(block, state, f"{now:%Y-%m-%d %H:%M:%S}")
        if new is not None:
            write_state(new, Path(scores_dir) / STATE_NAME)
            state = new
    for sec in SECTIONS:                         # the state file's retirement is authoritative once recorded
        ret = ((state or {}).get(sec) or {}).get("retirement")
        if ret:
            block[sec].update(retirement=ret, retired=True, state="retired",
                              retired_at=block[sec].get("retired_at") or f"read{ret.get('read')}")
    return block


# ----------------------------------------------------------------- after a retirement

RETIRE_EVENTS = {"exit": None, "drop": ("x3_next_session", "front_close_le_level")}   # None: every event of the section
# the run-file sections a retirement blanks, with their events (None: every event): an exit retirement also blanks the
# informational SMH call rows (section `call`), which come from the same engine B1 and carry P Kelly sizes (A11 point 6;
# fixes after verification, D-V4)
RETIRE_SCOPE = {"exit": (("exit", None), ("call", None)), "drop": (("drop", RETIRE_EVENTS["drop"]),)}


def apply_retirement(frame: pd.DataFrame, retired_secs, flag: str = RETIRED_FLAG) -> pd.DataFrame:
    """For the run builder after a retirement (A11 point 6): in each retired section the `model` and `gap` values are
    left blank (exits: every event of the section, the P Kelly rows included, and every SMH call row, same engine B1,
    its Kelly sizes included; drops: both drop events, which share the engine) and the flag (`retired_A11`; the
    fail-closed flag retired_A11:state_unreadable when the state could not be read) is added; `market`, `owner`,
    `other` and every other section are untouched. Returns a copy (equal to the input when nothing is retired)."""
    t = frame.copy()
    secs = [s for s in retired_secs if s in RETIRE_SCOPE]
    if not secs or t.empty or "section" not in t:
        return t
    m = pd.Series(False, index=t.index)
    for s in secs:
        for sec, evs in RETIRE_SCOPE[s]:
            m |= (t["section"] == sec) & (True if evs is None else t["event"].isin(evs))
    for c in ("model", "gap"):
        if c in t:
            t.loc[m, c] = np.nan
    if "flags" not in t:
        t["flags"] = ""
    t["flags"] = t["flags"].astype(object)      # an all-blank flags column reads as float: text must fit
    f = t.loc[m, "flags"].fillna("").astype(str)
    t.loc[m, "flags"] = np.where(f.str.len() > 0, f + ";" + flag, flag)
    return t


def retired_for_run(run_now, path: Path | None = None, info: dict | None = None) -> list:
    """The sections a run starting at New York time run_now must write retired: those whose retirement the scorer
    recorded (earlystop_state.json) before run_now. [] when nothing is retired (the usual case).
    Never raises (V-CODE-4, V-RULES-12; fixes after verification, D-V3): when the state file exists but cannot be
    read, the previous summary.json's `earlystop` block (in the same folder) stands in for it; when that cannot be
    read either, before 2027-06-10 both sections stay open (no retirement can exist yet) and on or after it every
    section is treated as retired for this run (fail closed: no P value of a possibly retired model is written; the
    wide file keeps the values). info (a dict) receives 'error', 'basis', 'fail_closed' (and 'flag') in those cases."""
    p = Path(path) if path is not None else SCORES / STATE_NAME
    st, err = read_state(p)
    t = pd.Timestamp(run_now)
    if t.tzinfo is not None:                     # the run builders pass New York wall time; an aware time converts
        t = t.tz_convert("America/New_York").tz_localize(None)

    def recorded_before(ret) -> bool:
        try:
            return bool(ret) and pd.Timestamp(ret["recorded_ny"]) < t
        except Exception:                        # a retirement without a readable time counts (fail closed)
            return bool(ret)
    if err is None:
        return [sec for sec in SECTIONS if recorded_before(((st or {}).get(sec) or {}).get("retirement"))]
    fb, note = unreadable_fallback(t, p.parent, err)
    if info is not None:
        info.update(note)
    if fb is not None:
        return [sec for sec in SECTIONS if fb[sec].get("retired") and
                (fb[sec].get("retirement") is None or recorded_before(fb[sec].get("retirement")))]
    return list(SECTIONS) if note["fail_closed"] else []


def block_on_error(ex: Exception, scores_dir: Path | None = None, now=None) -> dict:
    """The `earlystop` block when the computation failed: the error, and every retirement already recorded in the
    state file (so section 10 and the run builder still see it). The state file is left as it was. Never raises:
    an unreadable state file falls back as in retired_for_run (D-V3)."""
    st, err = read_state(Path(scores_dir) / STATE_NAME) if scores_dir is not None else (None, None)
    out = {"rule": RULE_TEXT, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    if err is not None:
        t = pd.Timestamp.now(tz="America/New_York").tz_localize(None) if now is None else now
        fb, note = unreadable_fallback(t, scores_dir, err)
        out[STATE_UNREADABLE] = note
        for sec in SECTIONS:
            b = (fb or {}).get(sec) or {}
            ret = bool(b.get("retired")) or bool(note["fail_closed"])
            out[sec] = {"retired": ret, "retirement": b.get("retirement"), "state": "retired" if ret else "error"}
        if note["fail_closed"]:
            out["fail_closed"] = True
        return out
    for sec in SECTIONS:
        ret = ((st or {}).get(sec) or {}).get("retirement")
        out[sec] = {"retired": bool(ret), "retirement": ret, "state": "retired" if ret else "error"}
    return out


def unless_retired(block: dict, section: str, fn):
    """Section 10 for one section: fn() (the promotion tracker) unless A11 retired the section; then no promotion test
    and no P sizing (A11 point 6), with the retirement named."""
    if not retired(block, section):
        return fn()
    b = (block or {}).get(section) or {}
    return {"n_resolved": 0, "promoted": False, "episodes": [], "pending": [], "no_forecast": [],
            "excluded_A11": {"section": section, "retired_at": b.get("retired_at"),
                             "retirement": b.get("retirement"),
                             "rule": "retired by A11's early stop: the section left section 10 (no promotion test, "
                                     "no P sizing) unless a later amendment brings it back"}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(SCORES / "rows.csv"))
    ap.add_argument("--now", default=None)
    a = ap.parse_args(argv)
    from . import scoreedge
    bars = scoreedge.latest_bars()
    vix, _ = scoreedge.vix_closes(refresh=False)
    p = Path(a.rows)
    scored = pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()
    files = sorted(f for f in RUNS.glob("2*_*.csv") if RUN_FILE.match(f.name))
    prev = _summary_block(SCORES)
    st, err = read_state(SCORES / STATE_NAME)
    if err is not None:
        print(f"{STATE_UNREADABLE}: {err} (the previous summary.json block stands in)")
    from .scoreedge import panel_sessions
    blk = earlystop_summary(catalog(files), scored, panel_sessions(bars), vix,
                            a.now or pd.Timestamp.now(tz="America/New_York").tz_localize(None),
                            recorded=recorded_reads(st, prev))
    print(json.dumps(blk, indent=1, default=str))      # nothing is written


if __name__ == "__main__":
    main()
