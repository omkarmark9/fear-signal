"""Reported-only sensitivity lines of the two prospective reads, computed after each read
(research/trading/PROSPECTIVE.md, Amendments 1 and 2; docs/PREREGISTRATION_v3.md, A1).

The locked reads compute none of these lines: they run at commits that predate them, and model 2's
result is hash-recorded in its marker, so nothing may be added to it. This script computes them after
the read, from the branch checkout, on the read's own inputs, into separate files. It decides nothing.

The gap mask. gap_mask, drop_non_sessions and masked below are the live path's rule as committed in
509f702 (research/live/guard.py), copied verbatim so that they are pinned with this file: a later
change to the live path does not move them. A stock-day after 2026-11-23 whose previous valid bar is
not the previous session is MISSING for the frozen filter (x, kind, d, r). Sessions are the scheduled
NYSE sessions less the declared closures. Rows after 2026-11-23 on a date that is no session (a
weekend, a scheduled holiday, a declared closure) are dropped before the mask and listed: a bar there
is no session's bar, so no span is counted across it (gap_mask would mask it anyway).

model2 --read TIME [--rerun-reason TEXT] [--repin-reason TEXT]
  Model 2's read_TIME.json (TIME as in the file's name, e.g. 20280705T213000Z).
  1. The result is the file the marker's completion record names: read_TIME.json, or its git-ignored
     copy, with the recorded SHA-256 (prospective.completed_reads).
  2. The inputs are the read's. Either data/raw's live inputs hash to the read's live_inputs_sha256,
     or the byte copies in data/raw/prospective_reads/TIME/ do: they are then placed where the read
     loaded them, in a temporary clone of HEAD beside the hash-locked raw inputs, and the computation
     runs there (model2-here). Otherwise it refuses.
  3. The read's own state is rebuilt (live.state with the read's closures). P2-1 and P2-2 recomputed
     on the read's window, and Amendment 1's declared line (p22_companions.companions, which itself
     checks it against prospective.p22), must equal the read's numbers within 1e-12. The companions'
     dev levels are re-fitted (p22_companions.fit_levels, dev data only) and must equal
     config/p22_companions.json. The companions are reported from this state.
  4. Amendment 2: model 1's panel (data.live_panel, yahoo, the read's closures) less its rows after
     2026-11-23 on dates that are no NYSE session (calendar.scheduled) or that the read declared
     closed; then gap_mask(panel, closed=the read's closures) and masked before the frozen filter.
     The price cache is the read's. P2-1 and P2-2 on the read's window.
  5. Writes outputs/trading/prospective/sensitivity_TIME.json, never read.json.

v3 [--closed DATE]... [--held DATE]... [--reason TEXT] [--rerun-reason TEXT] [--repin-reason TEXT]
  v3's read (docs/PREREGISTRATION_v3.md, A1). Only after that read, and only on its pull.
  1. data/raw/dev.parquet, holdout.parquet and prospective.parquet match their manifests, which are
     the ones the read recorded (data_manifest_sha256), and the three specs are the pre-registered ones.
  2. The read is reproduced: every statistic of pipeline.prospective, recomputed on the unmasked pull
     with data/raw/vxn_prospective.csv, must equal prospective_results.json after the same JSON round
     trip (numbers within 1e-12, relative above 1). This also checks the VXN file and the code.
  3. The prospective panel less its rows after 2026-11-23 on dates that are no NYSE session or are
     declared closed: they are dropped and listed, never refused.
  4. gap_mask on it. It refuses while a scheduled session after 2026-11-23 has no bar at all, until
     that date is declared from the exchange's record: --closed DATE (the exchange was closed: no
     session, so nothing is masked across it) or --held DATE (it was open and the vendor dropped it:
     the next bars span two sessions and are masked). One --reason TEXT gives the exchange's record
     and names every declared date (YYYY-MM-DD).
  5. Every statistic of pipeline.prospective, recomputed on ONE masked Features object that v3, frozen
     v2, v1 as published and the F5 challenger all read.
  6. Writes outputs/prospective/sensitivity_gap.json.

pin
  Writes config/read_sensitivity_pins.json: the SHA-256 of research/trading/read_sensitivity.py (the
  rule included), research/trading/p22_companions.py and config/p22_companions.json. model2 and v3
  refuse unless:
  - the files match it, and config/p22_companions.json was written by the pinned p22_companions.py
    (its fit_script_sha256);
  - src/fearsignal is the locked tree (config/trading_prospective.json) and no tracked file under
    research/trading, research/live or config has an uncommitted change;
  - no pinned file, and not the pins file, was last committed after the read started (model 2: its
    completion record's when_utc; v3: the read's start row in outputs/prospective/RUNLOG.md), unless
    --repin-reason TEXT is given. The output records those commits and the reason.

Run from the repository root with PYTHONPATH=src. The first output stands: a second run needs
--rerun-reason TEXT and writes a new file (sensitivity_TIME_r2.json, sensitivity_gap_r2.json, ...),
which records the earlier files' SHA-256, their declarations and its reason.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fearsignal import data, features
from fearsignal.config import HoldoutLocked, V3_ESTIMATION_END
from fearsignal.trading import calendar

ROOT = Path(__file__).resolve().parents[2]
COMPANIONS = ROOT / "research" / "trading" / "p22_companions.py"
PINS = ROOT / "config" / "read_sensitivity_pins.json"
V3_OUT = ROOT / "outputs" / "prospective"
V3_RESULTS = V3_OUT / "prospective_results.json"
V3_RUNLOG = V3_OUT / "RUNLOG.md"
V3_SENSITIVITY = V3_OUT / "sensitivity_gap.json"
V3_MANIFESTS = {n: ROOT / "data" / f"manifest_{n}.json" for n in ("dev", "holdout", "prospective")}
V3_VXN = ROOT / "data" / "raw" / "vxn_prospective.csv"            # pipeline.prospective's VXN file
AFTER = V3_ESTIMATION_END                 # the mask's start; stray rows are dropped after it
TOL = 1e-12                               # a recomputation must equal the read's numbers within this
PINNED_FILES = ("research/trading/read_sensitivity.py", "research/trading/p22_companions.py",
                "config/p22_companions.json")
LEVELS_FILE = "config/p22_companions.json"
CLEAN_PATHS = ("research/trading", "research/live", "config")   # tracked files: no uncommitted change
# every statistic pipeline.prospective writes (the hashes it also writes are bookkeeping)
V3_STATISTICS = ("v3", "v2_frozen", "H1b_v3_minus_v2", "P_H1", "P_H1b_v3_minus_v1", "P_H2_detail",
                 "H4_recursive", "P_F5_challenger")
TIME = re.compile(r"\d{8}T\d{6}Z")
# research/live/guard.py's constants as committed in 509f702 (gap_mask reports thin sessions with them)
MIN_COVERAGE = 0.90           # a live session with usable bars for fewer of the names listed is broken
LISTED_LOOKBACK = 5           # a name counts as listed on a session if it has a bar on it or on the 5 before


class Refused(RuntimeError):
    """The sensitivity lines cannot be computed as declared."""


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args: str, cwd: Path = ROOT) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:                       # a failed query must never read as a clean answer
        raise Refused(f"git {' '.join(args)} failed: {r.stderr.strip()[:300]}")
    return r.stdout


def _module(name: str, path: Path):
    """p22_companions.py is a script, not a package module: loaded by path, once."""
    have = sys.modules.get(name)
    if have is not None and Path(getattr(have, "__file__", "") or "").resolve() == path.resolve():
        return have
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def companions_module():
    return _module("p22_companions", COMPANIONS)


def _days(xs, what: str) -> pd.DatetimeIndex:
    out = []
    for x in xs or ():
        if not isinstance(x, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", x):
            raise Refused(f"{what} takes dates written YYYY-MM-DD (got {x!r})")
        out.append(pd.Timestamp(x))
    return pd.DatetimeIndex(sorted(set(out)))


def _ds(idx) -> list[str]:
    return [str(pd.Timestamp(d).date()) for d in idx]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


# ----------------------------------------------------------------------------- pins

def pin_values() -> dict:
    return {rel: _sha(ROOT / rel) for rel in PINNED_FILES}


def write_pins() -> dict:
    doc = {"sha256": pin_values(),
           "what": "the code and levels research/trading/read_sensitivity.py runs for the reported-only "
                   "sensitivity lines: this script (the gap mask included), p22_companions.py and its frozen "
                   "dev levels",
           "rewrite": "python research/trading/read_sensitivity.py pin, committed with the code it pins, before "
                      "the read (a pinned file committed after the read needs --repin-reason, which the output "
                      "records)"}
    PINS.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def check_pins() -> dict:
    if not PINS.exists():
        raise Refused(f"{_rel(PINS)} is missing: run `read_sensitivity.py pin` and commit it with the code")
    want = json.loads(PINS.read_text()).get("sha256", {})
    now = pin_values()
    bad = sorted(k for k in set(want) | set(now) if want.get(k) != now.get(k))
    if bad:
        raise Refused(f"the code differs from {_rel(PINS)}: {bad}")
    fit = json.loads((ROOT / LEVELS_FILE).read_text()).get("fit_script_sha256")
    if fit != now["research/trading/p22_companions.py"]:
        raise Refused(f"{LEVELS_FILE} was not written by the pinned p22_companions.py (fit_script_sha256 "
                      f"{str(fit)[:12]}): run `p22_companions.py fit-levels --write`, then re-pin")
    return now


def check_code() -> dict:
    """The state is built by the locked package, and the pinned files are HEAD's."""
    from fearsignal.trading import prospective
    if Path(prospective.ROOT).resolve() != ROOT:
        raise Refused(f"the package is not this checkout's ({prospective.ROOT}): run with PYTHONPATH=src")
    decl = json.loads(prospective.DECL.read_text())
    tree = _git("rev-parse", "HEAD:src/fearsignal").strip()
    if tree != decl["src_tree"]:
        raise Refused(f"src/fearsignal at HEAD ({tree[:12]}) is not the locked tree {decl['src_tree'][:12]} "
                      f"(config/trading_prospective.json)")
    prospective.tree_on_disk_is_head()
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", *CLEAN_PATHS).strip()
    if dirty:
        raise Refused(f"uncommitted changes under {', '.join(CLEAN_PATHS)}; commit them first:\n{dirty}")
    return {"head": _git("rev-parse", "HEAD").strip(), "src_tree": tree}


def last_commits() -> dict:
    """The commit that last changed each pinned file and the pins file, with its committer time (UTC)."""
    out = {}
    for rel in (*PINNED_FILES, _rel(PINS)):
        line = _git("log", "-1", "--format=%H %cI", "--", rel).strip()
        if not line:
            raise Refused(f"{rel} has never been committed")
        h, when = line.split(" ", 1)
        out[rel] = {"commit": h, "committed_utc": _utc(when).isoformat()}
    return out


def check_repins(read_started, repin_reason: str | None = None) -> dict:
    """The pins and the pinned files are the ones committed before the read started. A file committed
    after it refuses, unless ``repin_reason`` is given; the output then records it."""
    try:
        start = _utc(read_started)
    except (TypeError, ValueError):
        start = pd.NaT
    if pd.isna(start):                                    # NaT compares false: it must never pass
        raise Refused(f"the read's start time is not readable ({read_started!r})")
    commits = last_commits()
    late = sorted(rel for rel, c in commits.items() if pd.Timestamp(c["committed_utc"]) > start)
    if late and not (repin_reason or "").strip():
        raise Refused(f"committed after the read started ({start.isoformat()}): {late}. The code and levels are "
                      f"pinned before the read; to run on later ones, give --repin-reason TEXT, which the output "
                      f"records")
    return {"read_started_utc": start.isoformat(), "last_commits": commits, "committed_after_the_read": late,
            "repin_reason": repin_reason if late else None}


def check_levels(C=None) -> dict:
    """The companions' dev levels re-fitted now (p22_companions.fit_levels: dev data only) must equal
    config/p22_companions.json. Returns them."""
    C = C or companions_module()
    committed = json.loads(C.LEVELS.read_text())
    fitted = C.fit_levels()
    if fitted != committed:
        diff = sorted(k for k in set(fitted) | set(committed) if fitted.get(k) != committed.get(k))
        raise Refused(f"the dev levels re-fitted now differ from {_rel(C.LEVELS)}: {diff}")
    return committed


# ----------------------------------------------------------------------------- outputs

def _outputs(first: Path) -> list[Path]:
    """The first output and its reruns, in order."""
    rx = re.compile(re.escape(first.stem) + r"_r(\d+)\.json")
    reruns = sorted((int(m.group(1)), p) for p in first.parent.glob(f"{first.stem}_r*.json")
                    if (m := rx.fullmatch(p.name)))
    return ([first] if first.exists() else []) + [p for _, p in reruns]


def next_output(first: Path, rerun_reason: str | None) -> tuple[Path, list[dict]]:
    """The file this run writes: ``first`` the first time, then first_r2.json, first_r3.json, ... An
    earlier output is never overwritten, and a rerun needs a reason. Returns (path, the earlier files
    with their SHA-256, declarations and reasons)."""
    have = _outputs(first)
    if not have:
        return first, []
    if not first.exists():
        raise Refused(f"{_rel(first)} is missing, but its reruns exist: restore it (the first output stands)")
    if not (rerun_reason or "").strip():
        raise Refused(f"{_rel(first)} exists; a second run needs --rerun-reason TEXT (it writes a new file)")
    m = re.fullmatch(re.escape(first.stem) + r"_r(\d+)\.json", have[-1].name)
    out = first.parent / f"{first.stem}_r{int(m.group(1)) + 1 if m else 2}.json"
    earlier = []
    for p in have:
        rec = {"file": _rel(p), "sha256": _sha(p)}
        try:
            doc = json.loads(p.read_text())
            rec.update({k: doc[k] for k in ("declared", "rerun_reason", "computed_utc") if k in doc})
        except (ValueError, OSError):
            rec["unreadable"] = True
        earlier.append(rec)
    return out, earlier


def _write_new(path: Path, doc: dict) -> Path:
    from fearsignal.trading import protocol
    if path.exists():
        raise Refused(f"{_rel(path)} appeared while this ran; nothing was written")
    protocol.write_json(path, doc)
    return path


# ----------------------------------------------------------------------------- the gap mask
# gap_mask, drop_non_sessions and masked: research/live/guard.py as committed in 509f702, verbatim.

def gap_mask(panel: data.Panel, closed=(), after=V3_ESTIMATION_END) -> tuple[np.ndarray, dict]:
    """Stock-days whose previous valid bar is not the previous live session (T x N bool).

    Only stock-days after ``after`` are masked. ``closed``: declared closures, which are not sessions.
    Spans are counted over live sessions only, so a bar on a date that is no session (which the live
    path drops before this runs) neither counts as a session nor reaches the filter: its stock-days
    are masked too."""
    dates = pd.DatetimeIndex(panel.dates)
    tickers = list(panel.tickers)
    valid = np.isfinite(panel.adj_close) & np.isfinite(panel.adj_low)
    after = pd.Timestamp(after)
    cl = pd.DatetimeIndex(pd.to_datetime(list(closed)))
    days = pd.bdate_range(dates[0], dates[-1])
    sched = days[calendar.scheduled(days)].difference(cl)
    stray = dates.difference(sched)                       # panel dates that are not live sessions
    live_stray = stray[stray > after]
    sess = sched.union(stray[stray <= after])             # v3's window has none; treated as before
    pos = sess.get_indexer(dates)                         # -1 on a live stray date (never used below)
    on_stray = np.asarray(dates.isin(live_stray), bool)
    mask = np.zeros(valid.shape, bool)
    mask[on_stray] = valid[on_stray]
    masked, in_sample = [], []
    for j, tk in enumerate(tickers):
        rows = np.flatnonzero(valid[:, j] & ~on_stray)
        if len(rows) < 2:
            continue
        span = pos[rows[1:]] - pos[rows[:-1]]
        for r, k, p in zip(rows[1:][span > 1], span[span > 1], rows[:-1][span > 1]):
            rec = {"ticker": tk, "date": str(dates[r].date()), "sessions_spanned": int(k),
                   "previous_valid_bar": str(dates[p].date())}
            if dates[r] > after:
                mask[r, j] = True
                masked.append(rec)
            else:
                in_sample.append(rec)
    live = sched[sched > after]
    no_rows = live.difference(dates)
    no_rows = no_rows[no_rows < dates[-1]]                # sessions inside the panel with no bar at all
    thin = []
    for d in live.intersection(dates):
        i = dates.get_loc(d)
        have = int(valid[i].sum())
        listed = int(valid[max(0, i - LISTED_LOOKBACK):i + 1].any(axis=0).sum())
        if have == 0:                                      # a row with no usable bar is no bar at all
            no_rows = no_rows.append(pd.DatetimeIndex([d])).sort_values()
        elif listed and have < MIN_COVERAGE * listed:
            thin.append({"date": str(d.date()), "names_with_bar": have, "names_listed": listed})
    last = dates[-1]
    latest_missing = [tickers[j] for j in range(len(tickers)) if not valid[-1, j]]
    return mask, {"masked": masked, "in_sample_gaps": in_sample,
                  "sessions_without_any_bar": [str(d.date()) for d in no_rows],
                  "thin_sessions": thin,
                  "unscheduled_panel_dates": [str(d.date()) for d in live_stray],
                  "closures": [str(d.date()) for d in cl],
                  "latest_session": str(last.date()), "no_bar_on_latest_session": latest_missing,
                  "rule": "a stock-day after 2026-11-23 whose previous valid bar is not the previous NYSE "
                          "session is MISSING for the frozen filter (x, kind, d, r); sessions are the scheduled "
                          "NYSE sessions minus declared closures"}


def drop_non_sessions(panel: data.Panel, closed=(), after=V3_ESTIMATION_END) -> tuple[data.Panel, list[dict]]:
    """The panel without its rows after ``after`` on dates that are no live session, and the list of
    the rows dropped (date, names with a usable bar)."""
    dates = pd.DatetimeIndex(panel.dates)
    cl = pd.DatetimeIndex(pd.to_datetime(list(closed)))
    live = calendar.scheduled(dates) & ~np.asarray(dates.isin(cl), bool)
    bad = np.asarray(dates > pd.Timestamp(after), bool) & ~live
    if not bad.any():
        return panel, []
    valid = np.isfinite(panel.adj_close) & np.isfinite(panel.adj_low)
    tk = np.asarray(panel.tickers)
    dropped = [{"date": str(dates[i].date()), "names_with_bar": int(valid[i].sum()), "names": tk[valid[i]].tolist()}
               for i in np.flatnonzero(bad)]
    keep = ~bad
    return data.Panel(dates[keep], list(panel.tickers), panel.adj_close[keep], panel.close[keep],
                      panel.low[keep]), dropped


def masked(feat: features.Features, mask: np.ndarray) -> features.Features:
    """A copy of ``feat`` with the masked stock-days set to MISSING."""
    obs = feat.obs
    x, kind, d, r = obs.x.copy(), obs.kind.copy(), feat.d.copy(), feat.r.copy()
    x[mask] = np.nan
    kind[mask] = features.MISSING
    d[mask] = np.nan
    r[mask] = np.nan
    o = features.Obs(x, kind, obs.dates, list(obs.tickers))
    o.regime = features.shock_regime(o)
    return features.Features(o, feat.sigma, r, d)


# ----------------------------------------------------------------------------- the gap mask's panel

def drop_rows(panel, closed=(), after=AFTER):
    """drop_non_sessions, each dropped row with why it went: "declared closed", or "not an NYSE
    session" (a weekend or a scheduled holiday). Returns (panel, dropped rows)."""
    shut = set(pd.DatetimeIndex(pd.to_datetime(list(closed))))
    panel, rows = drop_non_sessions(panel, closed, after)
    return panel, [{**r, "why": "declared closed" if pd.Timestamp(r["date"]) in shut else "not an NYSE session"}
                   for r in rows]


def gap_masked_features(panel, closed=()):
    """Amendment 2's rule on ``panel``: rows on non-session dates after 2026-11-23 dropped, then
    gap_mask (closures declared) and masked. Returns (masked Features, mask, gap_mask's report,
    dropped rows)."""
    closed = _ds(pd.to_datetime(list(closed)))
    panel, dropped = drop_rows(panel, closed)
    mask, info = gap_mask(panel, closed=closed, after=AFTER)
    if info["unscheduled_panel_dates"]:                   # dropped above, so never reached
        raise Refused(f"non-session panel dates reached the mask: {info['unscheduled_panel_dates']}")
    return masked(features.compute(panel), mask), mask, info, dropped


def _mask_report(info: dict, mask, dropped: list, closed) -> dict:
    return {"masked_stock_days": info["masked"], "n_masked": int(np.asarray(mask).sum()),
            "dropped_rows": dropped, "closed": _ds(pd.to_datetime(list(closed))),
            "sessions_without_any_bar": info["sessions_without_any_bar"], "thin_sessions": info["thin_sessions"],
            "in_sample_gaps": info["in_sample_gaps"], "rule": info["rule"]}


# ----------------------------------------------------------------------------- model 2

def _time(t: str) -> str:
    t = str(t).removeprefix("read_").removesuffix(".json")
    if not TIME.fullmatch(t):
        raise Refused(f"--read takes the read's time as in its file name, e.g. 20280705T213000Z (got {t!r})")
    return t


def verified_read(time: str) -> tuple[dict, dict]:
    """Model 2's result read_TIME.json as the marker's completion record names it: the output file if
    it has the recorded SHA-256, else its git-ignored copy. Otherwise it refuses."""
    from fearsignal.trading import prospective as P
    name = f"read_{time}.json"
    recs = [r for r in P.completed_reads() if r.get("file") == name]
    if not recs:
        raise Refused(f"{P._rel(P.MARKER)} has no completion record for {name}")
    rec = recs[-1]
    for path in (P.OUT / name, P.ROOT / str(rec.get("copy") or "")):
        if path.is_file() and _sha(path) == rec.get("sha256"):
            return json.loads(path.read_text()), {"file": P._rel(path), "sha256": rec["sha256"], "record": rec}
    raise Refused(f"neither {P._rel(P.OUT / name)} nor its copy {rec.get('copy')} has the SHA-256 its completion "
                  f"record names ({str(rec.get('sha256'))[:16]}); restore the read's file first")


def read_started(read: dict, prov: dict) -> str:
    """When model 2's read started: its completion record's when_utc (the read's own stamp)."""
    when = (prov.get("record") or {}).get("when_utc") or (read.get("stamp") or {}).get("when_utc")
    if not when:
        raise Refused("the read's completion record names no start time (when_utc)")
    return when


def inputs_in_place(read: dict) -> bool:
    """data/raw's live inputs are the read's, byte for byte (each hash, and the same set of files)."""
    from fearsignal.trading import prospective as P
    return P.live_inputs_sha256() == read["live_inputs_sha256"]


def _fixed_inputs() -> dict:
    from fearsignal.trading import prospective as P
    return {k: f for k, f in P.live_inputs().items() if not k.startswith("archive/")}


def _raw_rel(key: str, fixed: dict | None = None) -> Path:
    """Where the read loaded the live input ``key`` from, relative to data/raw."""
    from fearsignal import archive
    from fearsignal.trading import protocol
    p = Path(key)
    if p.is_absolute() or ".." in p.parts:
        raise Refused(f"live input {key!r} is not a relative path")
    fixed = _fixed_inputs() if fixed is None else fixed
    if key in fixed:
        return fixed[key].relative_to(protocol.RAW)
    if p.parts[0] == "archive" and len(p.parts) == 3 and p.parts[1] in archive.KINDS:
        return archive.ARCHIVE.relative_to(protocol.RAW) / p.parts[1] / p.parts[2]
    raise Refused(f"live input {key!r} is not one the read loads")


def copy_problems(read: dict, copies: Path) -> list[str]:
    """Why the byte copies in ``copies`` are not the read's live inputs (empty when they are)."""
    if not copies.is_dir():
        return [f"{_rel(copies)} does not exist"]
    out = []
    for k, h in sorted(read["live_inputs_sha256"].items()):
        if h is None:
            continue                          # absent at the read: no copy, and nothing is placed
        f = copies / k
        if not f.is_file():
            out.append(f"{k}: no copy")
        elif _sha(f) != h:
            out.append(f"{k}: the copy's SHA-256 is not the read's")
    return out


def _place(src: Path, dest: Path, sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    if _sha(dest) != sha:
        raise Refused(f"{_rel(src)} does not have the SHA-256 it must have")


def stage_inputs(read: dict, copies: Path, raw: Path, locked: dict, locked_from: Path) -> list[str]:
    """Fill a scratch checkout's data/raw folder ``raw``: the hash-locked raw inputs (``locked``:
    name -> SHA-256, from ``locked_from``) and the read's byte copies, each where the read loaded it.
    Nothing else: the archive holds exactly the read's files."""
    for name, h in sorted(locked.items()):
        _place(locked_from / name, raw / name, h)
    placed, fixed = [], _fixed_inputs()
    for k, h in sorted(read["live_inputs_sha256"].items()):
        if h is not None:
            _place(copies / k, raw / _raw_rel(k, fixed), h)
            placed.append(k)
    return placed


def scratch_checkout(read: dict, time: str, base: Path) -> Path:
    """A clone of HEAD in ``base`` whose data/raw holds the read's inputs (stage_inputs)."""
    from fearsignal.trading import prospective as P, protocol
    co = base / "checkout"
    head = _git("rev-parse", "HEAD").strip()
    _git("clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(co))
    _git("checkout", "--quiet", "--detach", head, cwd=co)
    stage_inputs(read, P.READ_INPUTS / time, co / "data" / "raw", protocol.check_inputs(), protocol.RAW)
    return co


def run_in(co: Path, args: list[str]) -> None:
    """This script, in the checkout ``co``, with its own package (PYTHONPATH=co/src only)."""
    env = {**os.environ, "PYTHONPATH": str(co / "src")}
    r = subprocess.run([sys.executable, str(co / "research" / "trading" / "read_sensitivity.py"), *args],
                       cwd=co, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise Refused(f"the computation in the scratch checkout failed:\n{(r.stderr or r.stdout)[-3000:]}")


def _gap(a, b) -> float:
    a = np.nan if a is None else float(a)
    b = np.nan if b is None else float(b)
    return 0.0 if np.isnan(a) and np.isnan(b) else abs(a - b)      # one NaN: NaN, which fails the check


def reproduces(read: dict, r1: dict, r2: dict, declared: dict) -> dict:
    """The rebuilt state is the read's: P2-1 and P2-2 recomputed, and the companions' declared line,
    equal the read's own numbers within TOL, on the same number of days. Refuses otherwise."""
    g1, w1, w2 = r1["gate_series"], read["P2_1_ND1"]["gate_series"], read["P2_2_risk"]
    pairs = {"P2_1 mean_daily": (g1["mean_daily"], w1["mean_daily"]), "P2_1 se_daily": (g1["se_daily"], w1["se_daily"]),
             "P2_1 t": (g1["t"], w1["t"]),
             "P2_2 diff_mean": (r2["diff_mean"], w2["diff_mean"]), "P2_2 diff_se": (r2["diff_se"], w2["diff_se"]),
             "P2_2 t": (r2["t"], w2["t"]),
             "declared line diff_mean": (declared["mean"], w2["diff_mean"]),
             "declared line diff_se": (declared["se_sb20"], w2["diff_se"]),
             "declared line t": (declared["t_sb20"], w2["t"])}
    days = {"P2_1": (g1["n_days"], w1["n_days"]), "P2_2": (r2["n_days"], w2["n_days"]),
            "declared line": (declared["n_days"], w2["n_days"])}
    gaps = {k: _gap(a, b) for k, (a, b) in pairs.items()}
    bad = [k for k, g in gaps.items() if not g <= TOL] + [f"{k} n_days" for k, (a, b) in days.items() if a != b]
    if bad:
        raise Refused(f"the rebuilt state does not reproduce the read: {bad} (absolute gaps {gaps}, days {days})")
    return {"abs_gap": gaps, "tolerance": TOL, "n_days": {k: a for k, (a, b) in days.items()}}


def model2_lines(read: dict) -> dict:
    """Amendments 1 and 2 on the read's state; data/raw must hold the read's live inputs."""
    from fearsignal import frozen, pipeline
    from fearsignal.trading import live, prospective as P, signals
    C = companions_module()
    closed = P._closures(read["closed"])                  # the object prospective.read passes
    start, end = (pd.Timestamp(x) for x in read["window"])
    spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
    A, s = spec3["stock_model"]["A"], spec3["stock_model"]["s"]
    kappa, kappa_ewma = C.committed_kappas()
    levels = check_levels(C)                              # re-fitted on dev: the committed file, or it refuses
    # the read's own state, exactly as prospective.read builds it
    mk, st, rf, prices, report, feat = live.state(full=True, closed=closed)
    r1 = P.p21(rf, prices, start, end)
    r2 = P.p22(rf, A, s, kappa, kappa_ewma, start, end)
    comp = C.companions(rf, A, s, kappa, kappa_ewma, start, end, levels=levels)
    same = reproduces(read, r1, r2, comp["declared_P2_2"])
    # Amendment 2: the same state with the gap mask between model 1's features and the frozen filter
    panel, _ = data.live_panel("yahoo", closed=closed)
    if list(panel.tickers) != list(spec3["universe"]):
        raise Refused("model 1's live panel is not the frozen v3 universe")
    featm, mask, info, dropped = gap_masked_features(panel, closed)
    ap = pipeline.apply(spec3, featm)
    mkm, stm = pipeline.signal_frames(ap.sig, ap.M_band, ap.Z_band, featm.obs, spec3["state_names"], ap.Mpct_band)
    rfm = signals.rule_features(signals.from_live(mkm, stm, featm, prices), featm)
    return {"reproduces_the_read": same,
            "companions_P2_2": comp,
            "levels_refit_on_dev": "equal to config/p22_companions.json",
            "gap_masked": {"P2_1_ND1": P.p21(rfm, prices, start, end),
                           "P2_2_risk": P.p22(rfm, A, s, kappa, kappa_ewma, start, end),
                           **_mask_report(info, mask, dropped, closed)}}


def model2_here(result: Path, sha: str, out: Path) -> Path:
    """The computation alone, in a checkout whose data/raw holds the read's inputs."""
    from fearsignal.trading import protocol
    check_pins()
    check_code()
    if _sha(result) != sha:
        raise Refused(f"{result} is not the verified result")
    read = json.loads(Path(result).read_text())
    if not inputs_in_place(read):
        raise Refused("data/raw here does not hold the read's live inputs")
    lines = model2_lines(read)
    if not inputs_in_place(read):
        raise Refused("the live inputs changed while they were loaded")
    protocol.write_json(Path(out), lines)
    return Path(out)


def model2(time: str, rerun_reason: str | None = None, keep_scratch: bool = False,
           repin_reason: str | None = None) -> Path:
    from fearsignal.trading import prospective as P
    time = _time(time)
    pins, code = check_pins(), check_code()
    out, earlier = next_output(P.OUT / f"sensitivity_{time}.json", rerun_reason)
    read, prov = verified_read(time)
    repins = check_repins(read_started(read, prov), repin_reason)
    if inputs_in_place(read):
        lines = model2_lines(read)
        if not inputs_in_place(read):
            raise Refused("the live inputs changed while they were loaded; run it when no refresh is running")
        where = "data/raw, whose live inputs hash to the read's live_inputs_sha256"
    else:
        copies = P.READ_INPUTS / time
        bad = copy_problems(read, copies)
        if bad:
            raise Refused(f"data/raw's live inputs are not the read's, and neither are the byte copies in "
                          f"{_rel(copies)}: {bad[:10]}")
        base = Path(tempfile.mkdtemp(prefix=f"read_sensitivity_{time}_"))
        try:
            co = scratch_checkout(read, time, base)
            run_in(co, ["model2-here", "--result", str(ROOT / prov["file"]), "--sha256", prov["sha256"],
                        "--out", str(base / "lines.json")])
            lines = json.loads((base / "lines.json").read_text())
        finally:
            if not keep_scratch:
                shutil.rmtree(base, ignore_errors=True)
        where = (f"the byte copies in {_rel(copies)}, placed where the read loaded them in a scratch clone of HEAD "
                 f"{code['head'][:12]}, beside the hash-locked raw inputs")
    doc = {"what": "reported-only sensitivity lines of model 2's prospective read (research/trading/PROSPECTIVE.md, "
                   "Amendments 1 and 2); they decide nothing",
           "read": {"file": prov["file"], "sha256": prov["sha256"], "window": read["window"],
                    "closed": read["closed"], "held": read.get("held", [])},
           **lines, "inputs": where, "pins_sha256": pins, "code": code, "pins_committed": repins,
           "computed_utc": _now(), "rerun_reason": rerun_reason, "earlier_outputs": earlier}
    return _write_new(out, doc)


# ----------------------------------------------------------------------------- v3

def v3_gap(panel, closed=(), held=(), reason: str | None = None):
    """The prospective panel's gap mask, with the calendar declarations checked.
    Returns (masked Features, mask, gap_mask's report, dropped rows)."""
    closed, held = _days(closed, "--closed"), _days(held, "--held")
    declared = closed.union(held)
    if len(declared):
        text = (reason or "").strip()
        if not text:
            raise Refused("--closed and --held are declarations from the exchange's record: they need --reason TEXT")
        unnamed = [d for d in _ds(declared) if d not in text]
        if unnamed:
            raise Refused(f"--reason TEXT gives the exchange's record for every declared date and names each "
                          f"(YYYY-MM-DD); it does not name {unnamed}")
    if len(closed.intersection(held)):
        raise Refused(f"declared both closed and held: {_ds(closed.intersection(held))}")
    last = pd.DatetimeIndex(panel.dates)[-1]
    out_of_span = declared[(declared <= AFTER) | (declared > last)]
    if len(out_of_span):
        raise Refused(f"declared dates must fall after {AFTER.date()} and by the panel's last date "
                      f"{last.date()}: {_ds(out_of_span)}")
    if len(closed[~calendar.scheduled(closed)]):
        raise Refused(f"--closed dates must be scheduled NYSE sessions the exchange did not hold: "
                      f"{_ds(closed[~calendar.scheduled(closed)])}")
    feat, mask, info, dropped = gap_masked_features(panel, _ds(closed))
    nobar, held_s = set(info["sessions_without_any_bar"]), set(_ds(held))
    if held_s - nobar:
        raise Refused(f"--held dates must be sessions without any bar in the pull: {sorted(held_s - nobar)}")
    undeclared = sorted(nobar - held_s)
    if undeclared:
        raise Refused(f"scheduled sessions with no bar at all: {undeclared}. Declare each from the exchange's "
                      f"record: --closed DATE if the exchange was closed, --held DATE if it was open and the vendor "
                      f"dropped it, with one --reason TEXT that names every declared date")
    return feat, mask, info, dropped


def v3_statistics(feat, vxn: pd.Series, spec3: dict, spec2: dict, chal: dict) -> dict:
    """Every statistic of pipeline.prospective on ``feat``, which v3, frozen v2, v1 as published (inside
    pipeline._metrics) and the F5 challenger all read. This mirrors pipeline.prospective's body, which
    also writes the read's files and so is not called here."""
    from fearsignal import pipeline, stats, validate
    from fearsignal.config import PROSPECTIVE_START
    a3 = pipeline.apply(spec3, feat)
    res = {"v3": pipeline._metrics(spec3, feat, mask_from=PROSPECTIVE_START, vxn=vxn, applied=a3)}
    a2 = pipeline.apply(spec2, feat)
    res["v2_frozen"] = pipeline._metrics(spec2, feat, mask_from=PROSPECTIVE_START, vxn=vxn, applied=a2)
    mask = feat.obs.eligible.any(axis=1) & (feat.obs.dates >= PROSPECTIVE_START)
    v = vxn.reindex(feat.obs.dates).to_numpy()
    a = validate._d5(a3.sig.M, v, feat.obs.dates, mask)
    b = validate._d5(a2.sig.M, v, feat.obs.dates, mask)
    j = a.index.intersection(b.index)
    res["H1b_v3_minus_v2"] = stats.corr_diff_ci(a.loc[j, "s"], b.loc[j, "s"], a.loc[j, "v"])
    ci975 = stats.corr_ci(a["s"], a["v"], "spearman", n_boot=2000, level=0.975)
    res["P_H1"] = {"d5_spearman_ci975": ci975, "pass": bool(ci975["lo"] > 0.30)}
    res["P_H1b_v3_minus_v1"] = res["v3"]["vxn"]["H1b_d5_spearman_v2M_minus_v1legacy"]
    res["P_H2_detail"] = validate.tail_calibration_detail(a3.sig, feat, mask)
    res["H4_recursive"] = validate.har_recursive(a3.sig, validate.basket_returns(feat), mask)
    res["P_F5_challenger"] = pipeline.challenger_comparison(spec3, chal, feat, mask, vxn)
    if tuple(res) != V3_STATISTICS:
        raise Refused(f"the statistics {tuple(res)} are not V3_STATISTICS")
    return res


def _as_written(x):
    """``x`` as pipeline.prospective writes and a reader loads it (json.dumps with default=float)."""
    return json.loads(json.dumps(x, default=float))


def _differences(a, b, path: str = "") -> list[str]:
    """Where two JSON values differ: a number by more than TOL (relative above 1), anything else unequal."""
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if num(a) and num(b):
        if a == b or (math.isnan(a) and math.isnan(b)):
            return []
        return [] if abs(a - b) <= TOL * max(1.0, abs(a), abs(b)) else [path or "."]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path or '.'} (keys)"]
        return [d for k in a for d in _differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path or '.'} (length)"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    return [] if type(a) is type(b) and a == b else [path or "."]


def v3_reproduces(read: dict, stats_: dict) -> dict:
    """Every statistic recomputed on the unmasked pull equals the read's (prospective_results.json)."""
    bad = _differences(_as_written({k: stats_[k] for k in V3_STATISTICS}), {k: read.get(k) for k in V3_STATISTICS})
    if bad:
        raise Refused(f"the statistics recomputed on the unmasked pull are not the read's: {bad[:12]}"
                      f"{' ...' if len(bad) > 12 else ''}")
    return {"statistics": list(V3_STATISTICS), "tolerance": TOL, "relative_above": 1.0}


def v3_read_started() -> pd.Timestamp:
    """When the read behind prospective_results.json started: the last 'started' row of
    outputs/prospective/RUNLOG.md before its last 'completed' row."""
    if not V3_RUNLOG.exists():
        raise Refused(f"{_rel(V3_RUNLOG)} is missing: the read's start is not recorded")
    rows = []
    for line in V3_RUNLOG.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) >= 2 and cells[1] in ("started", "completed"):
            rows.append((cells[1], cells[0]))
    done = [i for i, (e, _) in enumerate(rows) if e == "completed"]
    began = [i for i, (e, _) in enumerate(rows[:done[-1]]) if e == "started"] if done else []
    if not began:
        raise Refused(f"{_rel(V3_RUNLOG)} records no started and completed read")
    return _utc(rows[began[-1]][1].removesuffix("UTC").strip())


def v3(closed=(), held=(), reason: str | None = None, rerun_reason: str | None = None,
       repin_reason: str | None = None) -> Path:
    from fearsignal import evaluate, frozen, pipeline
    from fearsignal.config import PREREGISTERED_SHA256 as PRE
    pins, code = check_pins(), check_code()
    out, earlier = next_output(V3_SENSITIVITY, rerun_reason)
    if not V3_RESULTS.exists():
        raise Refused(f"v3's read has not been made ({_rel(V3_RESULTS)}): its sensitivity lines are computed after it")
    read = json.loads(V3_RESULTS.read_text())
    repins = check_repins(v3_read_started(), repin_reason)
    specs = {"frozen_v3.json": frozen.committed_spec_hash(frozen.FROZEN_V3_PATH),
             "frozen.json": frozen.committed_spec_hash(),
             "frozen_v3_challenger_F5.json": frozen.committed_spec_hash(pipeline.CHALLENGER_F5_PATH)}
    bad = sorted(k for k, h in specs.items() if h != PRE[k])
    if bad or read.get("frozen_v3_sha256") != specs["frozen_v3.json"]:
        raise Refused(f"the specs are not the pre-registered ones the read used: {bad or ['frozen_v3.json']}")
    for name in V3_MANIFESTS:                               # the read's pull: every cache it loaded
        if not data.verify(name):
            raise Refused(f"data/raw/{name}.parquet does not match data/manifest_{name}.json")
    mans = {n: json.loads(p.read_text())["sha256_csv_6dp"] for n, p in V3_MANIFESTS.items()}
    if read.get("data_manifest_sha256") != mans:
        raise Refused("the data manifests are not the ones the read recorded (data_manifest_sha256): not the "
                      "read's pull")
    panel = data.load_prospective_panel(specs["frozen_v3.json"])
    spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
    if list(panel.tickers) != list(spec3["universe"]):
        raise Refused("the prospective universe is not the frozen v3 universe")
    vxn = evaluate.load_vxn(V3_VXN, dev_only=False)
    spec2, chal = frozen.load(), json.loads(pipeline.CHALLENGER_F5_PATH.read_text())
    same = v3_reproduces(read, v3_statistics(features.compute(panel), vxn, spec3, spec2, chal))
    feat, mask, info, dropped = v3_gap(panel, closed, held, reason)
    stats_ = v3_statistics(feat, vxn, spec3, spec2, chal)
    rep = _mask_report(info, mask, dropped, _days(closed, "--closed"))
    doc = {"what": "reported-only gap-masked statistics of v3's prospective read (docs/PREREGISTRATION_v3.md, A1); "
                   "the verdicts use the primaries as registered",
           "read": {"file": _rel(V3_RESULTS), "sha256": _sha(V3_RESULTS), "frozen_v3_sha256": read["frozen_v3_sha256"],
                    "data_manifest_sha256": read.get("data_manifest_sha256")},
           "reproduces_the_read": same,
           "gap_masked": stats_,
           **{k: v for k, v in rep.items() if k != "closed"},
           "declared": {"closed": _ds(_days(closed, "--closed")), "held": _ds(_days(held, "--held")), "reason": reason},
           "vxn_prospective_sha256": _sha(V3_VXN), "pins_sha256": pins, "code": code, "pins_committed": repins,
           "computed_utc": _now(), "rerun_reason": rerun_reason, "earlier_outputs": earlier}
    return _write_new(out, doc)


# ----------------------------------------------------------------------------- command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model2", help="model 2's read: Amendment 1's companions and Amendment 2's masked lines")
    m.add_argument("--read", required=True, help="the read's time, as in read_<time>.json")
    m.add_argument("--rerun-reason", default=None)
    m.add_argument("--repin-reason", default=None, help="run on pins or pinned files committed after the read")
    m.add_argument("--keep-scratch", action="store_true", help="keep the scratch checkout (for inspection)")
    h = sub.add_parser("model2-here", help="the computation alone, in a checkout whose data/raw holds the inputs")
    h.add_argument("--result", required=True)
    h.add_argument("--sha256", required=True)
    h.add_argument("--out", required=True)
    v = sub.add_parser("v3", help="v3's read: every statistic gap-masked (PREREGISTRATION_v3 A1)")
    v.add_argument("--closed", action="append", default=[], help="a scheduled session the exchange did not hold")
    v.add_argument("--held", action="append", default=[], help="a session the vendor dropped for every name")
    v.add_argument("--reason", action="append", default=[],
                   help="once: the exchange's record behind every --closed and --held date, naming each date")
    v.add_argument("--rerun-reason", default=None)
    v.add_argument("--repin-reason", default=None, help="run on pins or pinned files committed after the read")
    sub.add_parser("pin", help="write config/read_sensitivity_pins.json from the current code")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pin":
            print(json.dumps(write_pins(), indent=1))
        elif a.cmd == "model2":
            print("wrote", model2(a.read, a.rerun_reason, a.keep_scratch, a.repin_reason))
        elif a.cmd == "model2-here":
            print("wrote", model2_here(Path(a.result), a.sha256, Path(a.out)))
        else:
            if len(a.reason) > 1:
                raise Refused("give --reason once: one TEXT with the exchange's record for every declared date, "
                              "naming each (a repeated --reason would keep only one)")
            print("wrote", v3(a.closed, a.held, a.reason[0] if a.reason else None, a.rerun_reason, a.repin_reason))
    except (Refused, HoldoutLocked) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
