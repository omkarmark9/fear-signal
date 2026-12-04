"""CW's prospective read, P-CW (research/trading/long/CW.md 6.2-6.4 and 6.7). Once.

    python research/trading/long/cw_read.py [--closed DATE ... --calendar-reason TEXT]
        [--exited TICKER=YYYY-MM-DD ... --exit-reason TEXT] [--rerun-reason TEXT] [--env-reason TEXT]

The sample is the sessions the NYSE holds from the first countable cohort's entry (t1+1) to the 21st
countable cohort's exit (t21+64): 484 sessions without an unscheduled closure. The countable cohorts are
the first 21 CW1 schedule days whose 09:30 New York open is later than the declaration commit and the
first lock commit (cw_lock.countable_after; LOG.md: a later re-lock never moves them).

It refuses, computing and writing nothing:
- unless the modules loaded are the locked ones (cw_lock.check_modules, first, also when a caller skips the lock
  verification: each from its locked path, and no bytecode cache Python would run in place of a locked or fearsignal
  source unless it holds that source's code, review finding V4-1);
- before the bars of the sample's last session are final (its close + 30 minutes);
- unless the locked files, src/fearsignal's content hash (src_fearsignal_sha256) and git tree, the place
  fearsignal is imported from, the static files the inputs depend on (the lock's config_files: the two config
  files and outputs/trading/long/CW/dev/events_CW1.csv, the dev events the pooled IR_post uses, review finding
  V4-3) and the environment match the lock (the environment: unless --env-reason is
  logged), and with any uncommitted change under research/trading/long, config, src/fearsignal,
  research/live/livecal.py or the test; unless both lists of the committed exits file
  (config/trading_long_cw_exits.json), its "exits" and its "retractions", and both lists of the committed
  splits file (config/trading_long_cw_splits.json), its "splits" and its "retractions", only ever grew;
- if a trace of an earlier read exists (outputs/trading/long/CW/prospective/, its run log, the git-ignored
  marker data/raw/cw_read_marker.jsonl, or a commit touching the prospective directory), unless
  --rerun-reason is logged;
- unless the tracker's pinned closes exist and are the file its first session file records
  (cw_paper.load_pin), and the recorded closes (pin and session files) cover every session from the anchor
  through the sample's last (check_record: an empty or incomplete record names the first missing dates);
- if any session file from the first countable schedule day through the sample's last recorded a cw.py hash
  other than the lock's at read time, or a src/fearsignal content hash other than the lock's that is not an
  operational re-lock (tracker_code, review finding V3-1: the hash must be recorded by a committed revision of the
  lock on HEAD's history whose src_fearsignal_tree hashes to it, and that code must differ from src/fearsignal at
  read time in the exchange's calendar tables alone, cw_lock.table_changes; practice sessions before the first
  countable day and sessions after the sample may differ). The result lists every distinct lock_sha256,
  cw_paper.py, cw_lock.py, livecal.py, src/fearsignal and environment value the session files recorded, with the
  sessions of each, and each operational re-lock (the hashes, the sessions, the tables changed);
- after the tracker's interim harm stop (there is no read);
- unless the data hold exactly the sessions the exchange held from the 2024-01-02 anchor through the
  sample's last session (the rule's schedule counts the data's own dates from the anchor), no bar on a
  declared closure, usable bars for >= 90% of the universe less declared exits (never < 75%) in both
  caches on every one of those sessions, and every declared exit at the name's last usable bar. The data
  are loaded and checked before the start record, so a gap that can be fixed spends nothing; the live data load
  (cw_paper.live_data) first checks model 1's fear panel, data/raw/dev.parquet and holdout.parquet, against
  config/trading_inputs.json (review finding V4-2), and the start record's input SHA-256s include both.
Declared exits are the committed file's (its exits less its retractions, cw_paper.load_exits) plus the
read's --exited (the same ticker must carry the same date). Its start (window, last cohort, input SHA-256s,
coverage, the pinned closes' record) is then written to the marker and the run log before any outcome is
computed. Every time it records (start, completion, the run log's lines) comes from one clock: the wall
clock, or the ``now`` a caller injects (the tests), so no result depends on the date it is run.

P-CW: CW1 is claimed iff the gate series' (ct_excess_net, 10 bps) SB(20) t >= 1.645 (one-sided p < 0.05,
so its mean > 0), the per-event mean e > 0, and the gate mean at 25 bps per side > 0. The $5 floor of every
session the tracker recorded uses the raw closes it recorded (cw_paper.recorded_closes: the closes pinned by
its first run, from the 2024-01-02 anchor through the session before its start, and each session file's
closes since), because a later split re-scales the vendor's close and the floor enters the CW set on schedule
days and ND1's block on every day; every name-day where they disagree with the read's data is listed as a
correction of fact. IR_post, which sets the tier with the claim and sizes Tier 1, is sizing.ir_post over the
sample's CW1 events only; the pooled dev-and-sample version is reported (LOG.md: F4, accepted on 2026-12-03
before the countable start and before any sample data existed, governs in place of CW.md 6.7's wording), with
the SHA-256 of the dev events' bytes it read (dev_events_sha256, beside IR_post_pooled_dev_and_sample; the file is
in the lock's config_files: review finding V4-3).
Also reported: C3 as declared and like for like (the base net of the same round trip), and how the gate
depends on the book's ramp (the gate over sessions with all three countable cohorts open, the
cohort-equal-weight series, the share of the gate's sum from the first and last 42 sessions). Also reported: the tracker's crash repairs (crash_repairs.jsonl: each cut of an incomplete session's rows and
moved file, with its session, file, offset, bytes and SHA-256, and whether the saved bytes still hash to it). The
read counts the tracker's final rows only (an incomplete session's provisional rows are not part of the record).

The result goes to outputs/trading/long/CW/prospective/read_<time>.json and a git-ignored copy in
data/raw/cw_reads/, each written whole (cw_paper.write_new: temporary file, fsync, exclusive link; review finding
V3C-1), and a completion record in the marker. The marker and the run log are appended one fsynced line at a
time; a torn last line (bytes after the last newline: a kill mid-append) is never read as a line, and the next
append replaces it and records it (replaces_torn_line); the run log's header is written with its first line, and
what a kill inside that first write left of it is completed by the next line (a torn line at byte 0: the whole
header again; review finding V4C-4). A kill while
a result was written leaves at most a temporary (.tmp-read_*) in the result directory or the copies' directory;
the next read, under the run lock and after its refusals, names every such temporary (name, bytes, SHA-256) in its
start record and the run log and then removes it, before any outcome is computed (review finding V4C-3; named
first, so a kill in between leaves the files named and present for the next read; .gitignore also ignores .tmp-*
under outputs/trading/long/CW/, so the commit step cannot pick one up). The read holds the run lock (cw_lock.run_lock)
for its whole run: it refuses, writing nothing, while a tracker run, a correction or another read holds it.

Round 6 (LOG.md, "sixth review's fixes"). The read reads the tracker's tickets and divergences as written: correction
rows (cw_paper.correct) are left out of the comparison (``tracker_differences``, every field read with .get), and every
correction row of the five files is listed in the result (``corrections``: file, id, corrects, fields, reason,
written_utc; reported.tracker_corrections), none applied (review finding VC5-1: a tickets or divergences correction
crashed the read after its start record). The crash repairs' report checks the pin's replacement records as a chain
(``pin_chain_report``: each effective record's sha256 is the previous one's sha256_new, the last is the pin the first
session file records; chain_ok and every mismatch; review finding VC5-2) and lists correction rows of
crash_repairs.jsonl apart. ``tracker_code`` also reports, per session file, whether the code hashes it recorded are the
blobs at the git_head it recorded (``code_at_git_head``, review finding A-1: a report, never a refusal). The prior-read
search refuses in a shallow clone (review finding VD5-1).

Round 7 (LOG.md, "seventh review's fixes"). ``corrections`` reports applied_by_tracker truthfully: a fills correction
row the tracker applies (it cites an original fill and its fields pass cw_paper.correction_problems), with the
problems of any row it skips (review findings VC6-1, VC6-2, VD6-1). ``torn_tails`` reports a torn last line of the five
files and crash_repairs.jsonl (file, offset, bytes, sha256; reported.tracker_torn_tails), never a refusal: no reader
parses one, and the tracker's next session run records and cuts it (review finding VC6-3). The preflight, with
``verify``, runs cw_lock.check_committed after cw_lock.verify_lock, which now requires the locked files on disk to be
HEAD's by content, whatever git's index flags say (review finding B6-1). ``code_at_git_head`` hashes the code at a
session's git_head as a checkout writes it (cw_lock.checkout_bytes: git's filters applied, review finding VD6-2).

Round 8 (LOG.md, "eighth review's fixes"). The result (and the marker's records) pass through cw_paper.bounded before
protocol.jsonable and json.dumps write them by recursion: a subtree nested cw_paper.GUARD_NEST levels down (record
content written by hand) is written as its JSON text, and with nothing that deep the result is byte for byte what it
was (review findings VC7-1, V7-4). A correction's values are listed as written, or, nested deeper than
cw_paper.MAX_NEST levels, as their JSON text cut to 4,000 characters (``_listed``). crash_repairs.jsonl's corrections
are listed with original_found, applied_by_tracker (false) and problems (review finding R7A-2). The read parses every
line of the tracker's files first (cw_paper.check_rows: a damaged line refuses before the start record; review
findings V7-3, VC7-2), and ``code_at_git_head`` accepts a session's code as its git_head's blobs or a checkout of them
(cw_lock.checkout_pairs; a filter beyond end-of-line conversion refuses; review findings R7D-1, R7D-2, V7-1).

Round 9 (LOG.md, "ninth review's fixes"). ``code_at_git_head`` accepts a session's recorded hashes as its git_head's
blobs before it looks at their checkout form, so an ident attribute no longer refuses code that is the blob; it
refuses only where git cannot write a checkout form or one differs from the blob beyond line endings, for a file whose
recorded hashes are not its blob's (review finding R8V-2; this corrects round 6's "a report, never a refusal" above,
which rounds 7 and 8 had already made untrue: git missing, and a filter git cannot apply, refuse). ``check_rows`` now
also checks every field of the tracker's rows, session files and pin that a reader uses, for the kind and form the
writers write (cw_paper.FIELD_RULES, session_damage, pin_damage; review findings R8V-3 and R8V-1 of the crash lens):
one of the wrong kind, or a missing one, refuses before the start record. ``_listed`` asks cw_paper.holds_more before
cw_paper.nests_deeper, as correction_problems does (review finding R8V-1 of the diff lens). Every git call is
cw_lock._git_run's, with --no-replace-objects and no redirecting variables; a grafts file refuses (review finding
R8V-1 of the fixes lens).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

# research/trading/long ahead of research/live (review finding V3-4; cw_lock.check_modules checks what is loaded)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "live"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw  # noqa: E402
import cw_lock  # noqa: E402
import cw_paper  # noqa: E402
import livecal  # noqa: E402

from fearsignal import universe  # noqa: E402
from fearsignal.data import RAW  # noqa: E402
from fearsignal.trading import backtest, engine, families as F, gates, protocol, signals, sizing  # noqa: E402

ROOT = cw.ROOT
OUT = ROOT / "outputs" / "trading" / "long" / "CW" / "prospective"
RUNLOG = OUT / "RUNLOG.md"
MARKER = RAW / "cw_read_marker.jsonl"
COPIES = RAW / "cw_reads"
DEV_EVENTS = ROOT / "outputs" / "trading" / "long" / "CW" / "dev" / "events_CW1.csv"
T_CRIT = 1.645
MIN_SHARE, EXIT_FLOOR = cw_paper.MIN_SHARE, cw_paper.EXIT_FLOOR
N_PLACEBO, PLACEBO_SEED = 1000, 20261202
N_END = 42                       # F1: the first and last 42 sample sessions (one and two cohorts open)


# ------------------------------------------------------------------------------------------ the sample

def calendar_sessions(closed=()) -> pd.DatetimeIndex:
    """Sessions from the anchor on the exchange's calendar, less declared closures (config/live_closures.json
    and the read's --closed)."""
    cal = livecal.sessions_between(cw.ANCHOR, cw_paper.COVER_END)
    return cal.difference(pd.DatetimeIndex(pd.to_datetime(list(closed)))) if len(closed) else cal


def sample(closed=(), countable_after="git") -> dict:
    """The countable cohorts and the sample's sessions, from the calendar alone (no data)."""
    cal = calendar_sessions(closed)
    ca = cw_lock.countable_after() if countable_after == "git" else livecal.utc(countable_after)
    if ca is None:
        raise cw_lock.Refused("no lock is committed, so there is no countable cohort")
    sched = cal[np.arange(len(cal)) % cw.STEP == 0]
    days = [d for d in sched if cw_lock.open_utc(d) > ca][:cw_paper.N_COUNTABLE["CW1"]]
    if len(days) < cw_paper.N_COUNTABLE["CW1"] or int(cal.get_loc(days[-1])) + cw_paper.SAMPLE_EXIT >= len(cal):
        raise cw_lock.Refused("the NYSE tables do not cover the sample yet; extend them (operational)")
    p1, p21 = int(cal.get_loc(days[0])), int(cal.get_loc(days[-1]))
    sess = cal[p1 + 1: p21 + cw_paper.SAMPLE_EXIT + 1]
    return {"countable_after": ca, "cohorts": days, "cw2_cohorts": days[:cw_paper.N_COUNTABLE["CW2"]],
            "sessions": sess, "first": sess[0], "last": sess[-1], "n_sessions": int(len(sess))}


def parse_exits(exited) -> dict:
    out = {}
    for x in exited or ():
        t, _, d = str(x).partition("=")
        if t not in universe.tickers() or t in out:
            raise cw_lock.Refused(f"declared exit {x!r}: unknown or repeated ticker")
        try:
            out[t] = pd.Timestamp(d)
        except ValueError:
            raise cw_lock.Refused(f"declared exit {x!r}: {d!r} is not a date") from None
    return out


def all_exits(exited=(), path: Path | None = None) -> dict:
    """The committed exits file's (config/trading_long_cw_exits.json) plus the read's --exited; a ticker in
    both must carry the same date."""
    f, x = cw_paper.load_exits(path), parse_exits(exited)
    clash = {t: (str(f[t].date()), str(d.date())) for t, d in x.items() if t in f and f[t] != d}
    if clash:
        raise cw_lock.Refused(f"--exited disagrees with the committed exits file (file, --exited): {clash}")
    return {**f, **x}


def check_exits_history(path: Path | None = None, root: Path | None = None) -> None:
    """Every committed revision of the exits file extends the one before it: its "exits" and its "retractions"
    each keep every earlier entry, unchanged and in order (append-only). ``root``: the git repository (this one
    by default)."""
    cw_paper.check_history(cw_paper.EXITS if path is None else Path(path), ("exits", "retractions"), root)


def check_splits_history(path: Path | None = None, root: Path | None = None) -> None:
    """The same for the declared re-scales (config/trading_long_cw_splits.json): "splits" and "retractions"."""
    cw_paper.check_history(cw_paper.SPLITS if path is None else Path(path), ("splits", "retractions"), root)


def floor(sess: pd.DatetimeIndex, exits: dict) -> pd.Series:
    return pd.Series([cw_paper.floor_names(s, exits) for s in sess], index=sess)


def check_data(data: cw_paper.Data, smp: dict, closed, exits: dict) -> dict:
    """Refuse unless the data hold exactly the sessions held from the anchor through the sample's last one
    (no extra, none missing, no bar on a declared closure), every declared exit (on or before the sample's
    end) is the name's last usable bar, and every one of those sessions has usable bars for the floor in both
    caches. Nothing is written; no outcome is computed."""
    dates = data.prices.dates
    sess = smp["sessions"]
    if dates[-1] < sess[-1]:
        raise cw_lock.Refused(f"the data end {dates[-1].date()}, before the sample's last session {sess[-1].date()}")
    cal = calendar_sessions(closed)
    want = cal[cal <= sess[-1]]
    have = dates[(dates >= cw.ANCHOR) & (dates <= sess[-1])]
    if not have.equals(want):
        raise cw_lock.Refused(f"price dates from the anchor ({cw.ANCHOR.date()}) through the sample's last session "
                              f"disagree with the sessions held: extra {[str(d.date()) for d in have.difference(want)][:5]}, "
                              f"missing {[str(d.date()) for d in want.difference(have)][:5]} (a scheduled session the "
                              f"exchange did not hold is declared with --closed DATE --calendar-reason TEXT)")
    opened = pd.DatetimeIndex(pd.to_datetime(list(closed))).intersection(dates)
    if len(opened):
        raise cw_lock.Refused(f"declared closures have bars: {[str(d.date()) for d in opened]}")
    used = {t: d for t, d in exits.items() if d <= sess[-1]}
    cw_paper.check_exits_data(data, used)
    fl = floor(want, used)
    px = (data.prices.adj_close.notna() & data.prices.adj_open.notna()).reindex(
        index=want, columns=universe.tickers(), fill_value=False).sum(axis=1)
    pn = data.rf.r.notna().reindex(index=want, columns=universe.tickers(), fill_value=False).sum(axis=1)
    thin = {"price cache": [str(d.date()) for d in want[px < fl]][:10],
            "model-1 panel": [str(d.date()) for d in want[pn < fl]][:10]}
    if thin["price cache"] or thin["model-1 panel"]:
        raise cw_lock.Refused(f"sessions with too few names (90% of the universe less declared exits, never < 75%; "
                              f"from the anchor through the sample's end): {thin}")
    pre = want < sess[0]
    return {"names_per_session_min": {"price cache": int(px[~pre].min()), "model-1 panel": int(pn[~pre].min())},
            "names_per_session_min_before_sample": {"price cache": int(px[pre].min()), "model-1 panel": int(pn[pre].min())},
            "sessions_checked_from_anchor": int(len(want)), "exits": {t: str(d.date()) for t, d in sorted(used.items())}}


# ------------------------------------------------------------------------------------------ records

def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def prior_reads() -> list[str]:
    """Traces of an earlier read: result files, the run log, the marker, and (when the read writes into this
    repository) commits touching its directory. A read pointed elsewhere (the tests) checks that directory only."""
    found = [_rel(p) for p in sorted(OUT.glob("read_*.json"))] if OUT.exists() else []
    found += [str(p) for p in (RUNLOG, MARKER) if p.exists()]
    try:
        rel = str(OUT.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return found
    cw_lock.check_not_shallow()                   # VD5-1: a shallow clone hides earlier commits
    log = cw_lock.git("log", "--all", "--format=%H", "--", rel + "/").split()
    if log:
        found.append(f"commits touching {rel}/: {log[:3]}")
    return found


def _torn(path: Path) -> dict | None:
    """The torn last line of ``path`` (bytes after its last newline: a kill mid-append), or None."""
    if not path.exists():
        return None
    body, tail = cw_paper._split_tail(path.read_bytes())
    if not tail:
        return None
    return {"offset": len(body), "bytes": len(tail), "sha256": hashlib.sha256(tail).hexdigest(),
            "text": tail[:240].decode("utf-8", "replace")}


def _put_line(path: Path, text: str, torn: dict | None, header: str = "") -> None:
    """One line at the end of ``path``, in place of its torn last line if it has one (the torn-tail rule: those bytes
    were never a line), written, flushed and fsynced; ``header`` starts a new file, and what a kill inside the file's
    first write left of it is completed (review finding V4C-4): when the bytes kept (those before the torn line, or
    the whole file) are a proper prefix of the header, as after a tear at byte 0 (the whole header written again) or
    between the header's two newlines, the rest of the header is written before the line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    hb = header.encode()
    with open(path, "xb" if new else "r+b") as fh:
        off = torn["offset"] if torn else fh.seek(0, 2)
        kept = b""
        if not new and 0 < off < len(hb):                   # what an earlier first write left of the header
            fh.seek(0)
            kept = fh.read(off)
        lead = hb[len(kept):] if off < len(hb) and hb.startswith(kept) else b""
        fh.seek(off)
        fh.write(lead + (text + "\n").encode())
        fh.truncate()
        fh.flush()
        os.fsync(fh.fileno())
    if new:
        cw_paper._fsync_dir(path.parent)


def leftover_temporaries() -> list[dict]:
    """The temporaries a kill while the read wrote a result can leave (cw_paper.write_new's .tmp-read_*), in the
    result directory and the copies' directory: each one's path, bytes and SHA-256 (review finding V4C-3)."""
    found = []
    for d in (OUT, COPIES):
        for p in sorted(d.glob(cw_paper.TMP_PREFIX + "read_*")) if d.exists() else []:
            if p.is_file():
                b = p.read_bytes()
                found.append({"file": _rel(p), "path": p, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
    return found


def remove_temporaries(found: list[dict]) -> None:
    """Remove the temporaries ``leftover_temporaries`` found (after the start record names them)."""
    for x in found:
        Path(x["path"]).unlink(missing_ok=True)
    for d in {Path(x["path"]).parent for x in found}:
        cw_paper._fsync_dir(d)


def _marker(rec: dict) -> None:
    torn = _torn(MARKER)
    if torn:
        rec = {**rec, "replaces_torn_line": torn}
    _put_line(MARKER, json.dumps(cw_paper.bounded(rec), default=str), torn)    # record content: never stops it (A)


def _runlog(line: str, when) -> None:
    torn = _torn(RUNLOG)
    text = f"- {livecal.utc(when).strftime('%Y-%m-%d %H:%M:%S')} UTC: {line}"
    if torn:
        text += (f" (this line replaces a torn line: {torn['bytes']} bytes at byte {torn['offset']}, SHA-256 "
                 f"{torn['sha256']}, a kill mid-append)")
    _put_line(RUNLOG, text, torn, header="# CW prospective read log (research/trading/long/CW.md 6.3)\n\n")


def input_sha256() -> dict:
    return cw_paper.input_sha256()


def harm_stop(paper: Path | None = None) -> str | None:
    paper = paper or cw_paper.PAPER
    for s in cw_paper.session_records(paper):
        if _obj(s.get("interim")).get("decision") == "stop for harm":
            return s["date"]
    return None


TRACKED_CODE = ("cw_paper.py", "cw_lock.py", "livecal.py", "src_fearsignal")
# the files behind each recorded code hash (code_sha256 of a session file); src_fearsignal is the tree's content hash
CODE_PATHS = {"cw.py": "research/trading/long/cw.py", "cw_paper.py": "research/trading/long/cw_paper.py",
              "cw_lock.py": "research/trading/long/cw_lock.py", "livecal.py": "research/live/livecal.py",
              "src_fearsignal": "src/fearsignal"}


def _obj(x) -> dict:
    """``x`` when it is a dict, else {} (a session file's field of another kind is read as absent; round 8, A)."""
    return x if isinstance(x, dict) else {}


def _key(x):
    """A recorded value as a dict key or a set member: itself when it is None or a string, else its bounded JSON text
    marked as such (round 8, A: a list or an object recorded by hand stopped the read with a TypeError)."""
    return x if x is None or isinstance(x, str) else f"(not a string) {cw_paper._json_text(x)[:200]}"


def _str(x) -> str:
    """str(x), or a fallback where str() cannot write it (never raises)."""
    try:
        return str(x)
    except Exception:                               # noqa: BLE001 - nested deeper than str() writes
        return "(a value str() cannot write)"


_COMMIT = re.compile(r"[0-9a-f]{7,64}")


def code_at_git_head(recs: list[dict], root: Path | None = None) -> dict:
    """Whether each session file's recorded code hashes (code_sha256: cw.py, cw_paper.py, cw_lock.py, livecal.py and
    src/fearsignal's content hash) are those of the blobs at the git_head the session recorded (review finding A-1, 4:
    a mismatch is reported, never refused: the sessions be06ba4's tracker wrote predate cw_lock.check_committed's
    committed-files check, and a refusal at the read could never be repaired). A session without a git_head (the
    rehearsal, the tests) is counted, not checked; a git_head this repository does not hold is listed. ``root``: the git
    repository (this one by default). Round 9 (B; review finding R8V-2; this corrects "never a refusal"): it does
    refuse when git is missing (cw_lock.GitMissing), and when a file whose recorded hashes are not its blob's has a
    checkout form git cannot write, or one that differs from the blob beyond line endings (cw_lock.checkout_pairs,
    _EOL_ONLY, naming the file and the step); a file every session at that git_head recorded as its blob is its blob,
    before any checkout form is looked at (``accept``: the recorded hashes)."""
    root = cw_lock.ROOT if root is None else Path(root)
    at: dict = {}
    out = {"sessions_checked": 0, "sessions_without_git_head": 0, "heads": 0, "heads_not_found": [], "mismatches": [],
           "ok": True}
    recorded: dict = {}                                 # git_head -> {file: the hashes its sessions recorded} (B)
    for r in recs:
        h = _obj(r.get("code")).get("git_head")
        if isinstance(h, str) and _COMMIT.fullmatch(h):
            code = _obj(r.get("code_sha256"))
            for k in CODE_PATHS:
                if k in code:
                    recorded.setdefault(h, {}).setdefault(k, set()).add(_key(code.get(k)))
    for r in recs:
        h = _obj(r.get("code")).get("git_head")
        code = _obj(r.get("code_sha256"))
        if not h:
            out["sessions_without_git_head"] += 1
            continue
        if not (isinstance(h, str) and _COMMIT.fullmatch(h)):        # never handed to git (round 8, A)
            h = _key(h)
            if h not in at:
                at[h] = None
                out["heads_not_found"].append({"git_head": h, "first_session": r.get("date"),
                                               "error": "not a commit id (7 to 64 hexadecimal digits)"})
            continue
        if h not in at:
            try:
                ids = cw_lock.git("rev-parse", *[f"{h}:{p}" for p in CODE_PATHS.values()], cwd=root).split()
            except cw_lock.GitMissing:
                raise
            except cw_lock.Refused as exc:
                at[h] = None
                out["heads_not_found"].append({"git_head": h, "first_session": r.get("date"), "error": str(exc)[:200]})
            else:                       # as a checkout writes them (round 7, D), or the blobs (R7D-1); a filter git
                obj = dict(zip(CODE_PATHS, ids))    # cannot apply, or one beyond end-of-line conversion, refuses
                acc = recorded.get(h, {})           # a file recorded as its blob is its blob (round 9, B)
                pairs = cw_lock.checkout_pairs([(p, obj[k]) for k, p in CODE_PATHS.items() if k != "src_fearsignal"],
                                               root, {p: acc.get(k) for k, p in CODE_PATHS.items()})
                at[h] = {k: (list(cw_lock.tree_sha256s(obj[k], root, p, accept=acc.get(k))) if k == "src_fearsignal"
                             else list(dict.fromkeys(hashlib.sha256(b).hexdigest() for b in pairs[p][::-1])))
                         for k, p in CODE_PATHS.items()}            # a checkout's hash first
        if at[h] is None:
            continue
        out["sessions_checked"] += 1
        for k in CODE_PATHS:
            if k in code and code.get(k) not in at[h][k]:
                out["mismatches"].append({"date": r.get("date"), "git_head": h, "file": k, "recorded": code.get(k),
                                          "at_git_head": at[h][k][0]})
    out["heads"] = len(at)
    out["ok"] = not out["mismatches"] and not out["heads_not_found"]
    return out
OPERATIONAL = ("an operational re-lock (CW.md's first builder's record, item 1: the exchange's calendar tables, "
               "NYSE_HOLIDAYS in src/fearsignal/trading/calendar.py and HALF_DAYS and HALF_DAYS_COVER_THROUGH in "
               "src/fearsignal/forecast.py, each a literal table, every other statement unchanged; or a livecal.py "
               "change that alters no session, closure, finality or session count for a date already covered) is not "
               "an amendment; any other change, src/fearsignal included, is an amendment under section 9, which states "
               "its own handling")


def _json_sorted(x) -> str:
    try:
        return json.dumps(x, sort_keys=True)
    except Exception:                               # noqa: BLE001 - keys of mixed kinds, or nested past json's limit
        return cw_paper._json_text(x)


def tracker_code(paper: Path, smp: dict, lock: dict, root: Path | None = None) -> dict:
    """The code the tracker's session files record (review findings F2/V2-1, V3-1). The sessions from the first
    countable schedule day through the sample's last must have recorded the lock's cw.py hash, and src/fearsignal
    code that is the lock's or an operational re-lock's: a recorded src hash other than the lock's passes only if a
    committed revision of config/trading_long_cw_lock.json on HEAD's history records it and that revision's
    src_fearsignal_tree hashes to it (cw_lock.committed_src, keyed on the src hash; ``root``: the git repository)
    and that code differs from src/fearsignal at read time (which must be the lock's) in the exchange's calendar
    tables alone (cw_lock.table_changes). Otherwise it refuses, naming each hash, its sessions and the files beyond
    the tables. Sessions before the first countable day (practice) and after the sample's last are not checked.
    Returns, for the lock's SHA-256, cw_paper.py, cw_lock.py, livecal.py, src/fearsignal and the environment, each
    distinct value with its session range, and each operational re-lock (the earlier and the current src hash, its
    sessions, the tables changed per file); and, per session file, whether the code hashes it recorded are the blobs
    at the git_head it recorded (``code_at_git_head``, review finding A-1: a mismatch is reported, not refused; since
    round 9 a missing git or a checkout form beyond line endings refuses there, review finding R8V-2)."""
    want_cw, want_src = (lock.get("files") or {}).get("research/trading/long/cw.py"), lock.get("src_fearsignal_sha256")
    recs = cw_paper.session_records(paper)
    first, last = smp["cohorts"][0], smp["last"]
    bad_cw, other = [], {}
    for r in recs:
        d = pd.Timestamp(r["date"])
        if d < first or d > last:
            continue
        code = _obj(r.get("code_sha256"))
        if code.get("cw.py") != want_cw:
            bad_cw.append(r["date"])
        if code.get("src_fearsignal") != want_src:
            other.setdefault(_key(code.get("src_fearsignal")), []).append(r["date"])
    relocks, refused = [], {}
    if other:
        now_files = cw_lock.src_contents()
        if cw_lock.contents_sha256(now_files) != want_src:
            raise cw_lock.Refused(f"src/fearsignal on disk is not the lock's ({str(want_src)[:12]}...): run the read on "
                                  f"the locked code")
        for h, days in other.items():
            files = cw_lock.committed_src(h, root) if h and not h.startswith("(not a string)") else None
            span = (days[0], days[-1], len(days))
            if files is None:
                refused[str(h)] = {"sessions": span, "files": "no committed revision of the lock records this hash "
                                                              "(with a src_fearsignal_tree that hashes to it)"}
                continue
            beyond, changed = cw_lock.table_changes(files, now_files)
            if beyond:
                refused[str(h)] = {"sessions": span, "files": beyond}
            else:
                relocks.append({"src_fearsignal": h, "to": want_src, "first": days[0], "last": days[-1],
                                "n_sessions": len(days), "changed": changed})
    if bad_cw or refused:
        cw_part = (f"a cw.py hash other than the lock's on {len(bad_cw)} session(s) ({bad_cw[0]}..{bad_cw[-1]}); "
                   if bad_cw else "")
        raise cw_lock.Refused(f"session files from the first countable schedule day ({first.date()}) through the "
                              f"sample's last ({last.date()}) recorded code other than the lock's that is not an "
                              f"operational re-lock: {cw_part}src/fearsignal hashes {refused} (sessions: first, last, "
                              f"count; files: those that differ from src/fearsignal at read time beyond the calendar "
                              f"tables). {OPERATIONAL}")

    def ranges(get) -> list:
        out = []
        for r in recs:
            v = get(r)
            if out and out[-1]["value"] == v:
                out[-1].update(last=r["date"], n_sessions=out[-1]["n_sessions"] + 1)
            else:
                out.append({"value": v, "first": r["date"], "last": r["date"], "n_sessions": 1})
        return out
    res = {"lock_sha256": ranges(lambda r: r.get("lock_sha256"))}
    for k in TRACKED_CODE:
        res[k] = ranges(lambda r, k=k: _obj(r.get("code_sha256")).get(k))
    res["environment"] = ranges(lambda r: _json_sorted(_obj(r.get("code")).get("environment")))
    res["operational_relocks"] = relocks
    res["code_at_git_head"] = code_at_git_head(recs, root)
    return res


def pin_chain_report(paper: Path, rows: list[dict]) -> dict:
    """The pin's replacement records checked as a chain (review finding VC5-2, cw_paper.pin_chain): each effective
    pin_replaced record's sha256 must be the previous effective record's sha256_new, the last effective sha256_new
    must be the first session file's pinned_closes SHA-256, and the records must belong to the first session file's
    session. Reported (chain_ok and every mismatch); records in round 5's id format are read the same way."""
    recs = cw_paper.session_records(paper)
    first = recs[0] if recs else None
    want = _obj(_obj(first).get("pinned_closes")).get("sha256")
    ch = cw_paper.pin_chain(rows)
    mism = list(ch["mismatches"])
    for r in ch["records"]:
        if first is None or r.get("session") != first.get("date"):
            mism.append({"id": r.get("id"), "session": r.get("session"),
                         "note": f"a pin record for a session that is not the first session file's "
                                 f"({(first or {}).get('date')})"})
    if ch["effective"] and ch["current"] != want:
        mism.append({"id": ch["effective"][-1].get("id"), "sha256_new": ch["current"], "first_session_pin_sha256": want,
                     "note": "the last effective replacement's sha256_new is not the pin the first session file records"})
    return {"chain_ok": not mism, "n_records": len(ch["records"]),
            "effective": [r.get("id") for r in ch["effective"]], "cancelled": ch["cancelled"],
            "last_sha256_new": ch["current"], "first_session_pin_sha256": want, "mismatches": mism}


def crash_repairs(paper: Path) -> dict:
    """The tracker's crash repairs (crash_repairs.jsonl, review findings V3-2, V3C-2, V3C-3, V4C-1, VC5-2), reported:
    each record's kind, session, file, offset, bytes, SHA-256 (and, for a replaced pin, the new pin's; for a
    replacement never made, the record it cites) and ids cut, whether its saved bytes (crash_repairs/) still hash to
    the recorded SHA-256, and the pin's records checked as a chain (``pin_chain_report``). A correction row (cites a
    record, cw_paper.correct) is not a repair: it is listed apart and changes nothing here; each is listed as the five
    files' corrections are (``corrections``): file, id, corrects, fields, reason, written_utc, original_found (it cites
    a record's id), applied_by_tracker (always false: the tracker applies no crash_repairs correction) and problems
    (cw_paper.correction_problems for crash_repairs; round 8, F, review finding R7A-2). A record's field of the wrong
    kind (written by hand) is reported as found, never a traceback (round 8, A)."""
    rows = cw_paper.read_rows(paper, cw_paper.REPAIRS)
    out = []
    for r in rows:
        if "corrects" in r:
            continue
        x = {k: r.get(k) for k in ("id", "kind", "session", "file", "offset", "bytes", "sha256", "sha256_new", "cites",
                                   "moved_to") if r.get(k) is not None}
        ids = r.get("ids") or []
        x["n_ids_cut"] = len(ids) if isinstance(ids, (list, dict, str)) else None     # a hand edit: not a list (A)
        if r.get("saved"):
            f = paper / r["saved"] if isinstance(r["saved"], str) else None
            try:
                x["saved_sha256_ok"] = bool(f is not None and f.is_file()
                                            and hashlib.sha256(f.read_bytes()).hexdigest() == r.get("sha256"))
            except OSError:
                x["saved_sha256_ok"] = False
        if r.get("replaces_torn_record"):
            x["replaces_torn_record"] = r["replaces_torn_record"]
        out.append(x)
    kinds = sorted({_str(x.get("kind")) for x in out})
    ids = {r["id"] for r in rows if "corrects" not in r and isinstance(r.get("id"), str)}
    corr = []
    for r in rows:                      # listed as the five files' corrections are (round 8, F; review finding R7A-2)
        if "corrects" in r:
            c = r.get("corrects")
            corr.append({**_correction(cw_paper.REPAIRS, r), "original_found": isinstance(c, str) and c in ids,
                         "applied_by_tracker": False,
                         "problems": cw_paper.correction_problems(cw_paper.REPAIRS, r.get("fields"))})
    return {"n": len(out), "by_kind": {k: sum(1 for x in out if _str(x.get("kind")) == k) for k in kinds},
            "records": out, "pin_chain": pin_chain_report(paper, rows), "corrections": corr}


def _listed(x):
    """A correction row's value as the read lists it: the value itself; or, when it nests objects and lists deeper than
    cw_paper.MAX_NEST levels (a row written by hand, or by be06ba4's or round 6's correct(), which did not check), its
    JSON text cut to 4,000 characters. The result is written by recursion (protocol.jsonable, json.dumps with indent),
    which Python's recursion limit stops about 1,000 levels down, after the start record (review finding VC7-1). Round 9
    (D; review finding R8V-1, lens diff): a value holding more than cw_paper.MAX_VALUES values (cw_paper.holds_more,
    bounded work, checked first, as correction_problems does) is listed as its JSON text too."""
    if not cw_paper.holds_more(x) and not cw_paper.nests_deeper(x):
        try:
            json.dumps(x, default=str)
            return x
        except Exception:                           # noqa: BLE001 - what json cannot write is listed as text
            pass
    return cw_paper._json_text(x)


def _correction(name: str, r: dict) -> dict:
    return {k: _listed(v) for k, v in
            {"file": f"{name}.jsonl", "id": r.get("id"), "corrects": r.get("corrects"), "fields": r.get("fields"),
             "reason": r.get("reason"), "written_utc": r.get("written_utc")}.items()}


def corrections(paper: Path) -> dict:
    """Every correction row (cw_paper.correct) of the tracker's five files, in file order: file, id, corrects, fields,
    reason, written_utc, whether the row it cites exists, whether the tracker applies it, and the problems
    (cw_paper.correction_problems) that make the tracker skip it (review finding VC5-1: a fills correction changes the
    tracker's state, its fill, from the run after it; every other correction annotates the record; round 7, review
    findings VC6-1, VC6-2, VD6-1: the tracker applies a fills correction only when it cites an original fill and its
    fields pass the check, cw_paper.corrected). The read applies none: it reads the tickets and divergences as written
    (``tracker_differences``) and uses no fill. Final rows only, as everywhere in the read."""
    done = cw_paper.done_sessions(paper)
    out = []
    for name in cw_paper.FILES:
        rows = cw_paper.final_rows(paper, name, done)
        ids = {r.get("id") for r in rows if "corrects" not in r and isinstance(r.get("id"), str)}
        for r in rows:
            if "corrects" in r:
                c = r.get("corrects")
                found = isinstance(c, str) and c in ids
                problems = cw_paper.correction_problems(name, r.get("fields"))
                out.append({**_correction(name, r), "original_found": found,
                            "applied_by_tracker": name == "fills" and found and not problems, "problems": problems})
    return {"n": len(out), "by_file": {f"{n}.jsonl": sum(1 for x in out if x["file"] == f"{n}.jsonl")
                                       for n in cw_paper.FILES}, "rows": out}


def torn_tails(paper: Path) -> dict:
    """A torn last line (bytes after the last newline: a kill while a row was written, e.g. inside a correction) of the
    tracker's five files and crash_repairs.jsonl, each as file, offset, bytes and sha256 (round 7, B; review finding
    VC6-3). A report, never a refusal: no reader parses one, and the tracker's next session run records and cuts it."""
    out = []
    for name in cw_paper.FILES + (cw_paper.REPAIRS,):
        t = cw_paper.torn_tail(paper, name)
        if t is not None:
            out.append({k: t[k] for k in ("file", "offset", "bytes", "sha256")})
    return {"n": len(out), "files": out}


def check_record(paper: Path, smp: dict, closed) -> tuple:
    """The tracker's record the read relies on (review finding RV2-1): its pinned closes must exist (cw_paper.load_pin
    also checks them against the first session file), and the recorded closes (the pin and every session file's)
    must cover every session from the anchor through the sample's last one. Returns (pin, pin record, recorded)."""
    pin, pin_info = cw_paper.load_pin(paper)              # refuses a pin changed after the tracker recorded it
    if pin_info is None:
        raise cw_lock.Refused(f"the tracker's record in {paper} has no pinned closes ({cw_paper.PIN}): the read's $5 floor "
                              f"needs the closes as they stood at each session; run the read on the tracker's record")
    recorded = cw_paper.recorded_closes(paper, pin)
    cal = calendar_sessions(closed)
    want = cal[cal <= smp["last"]]
    miss = want.difference(recorded.index)
    if len(miss):
        raise cw_lock.Refused(f"the tracker's recorded closes (its pin and session files) miss {len(miss)} session(s) from "
                              f"the anchor through the sample's last session, first {[str(d.date()) for d in miss[:5]]}: "
                              f"run the tracker through {smp['last'].date()} (it catches up a missed session), then the read")
    return pin, pin_info, recorded


def preflight(now, rerun_reason, env_reason, closed, calendar_reason, exits, exit_reason,
              countable_after="git", verify=True, paper: Path | None = None) -> dict:
    """Every refusal that needs no data (``exits``: the read's own --exited, which need a reason)."""
    if len(closed) and not calendar_reason:
        raise cw_lock.Refused("a declared closure needs a logged reason (--calendar-reason)")
    if exits and not exit_reason:
        raise cw_lock.Refused("declared exits need a logged reason (--exit-reason)")
    cw_lock.check_modules()                    # V4-1: the locked modules, and no cache in place of their code
    smp = sample(closed, countable_after)
    due = livecal.close_utc(smp["last"]) + pd.Timedelta(minutes=30)
    if livecal.utc(now) < due:
        raise cw_lock.Refused(f"the sample ends {smp['last'].date()}; the read runs once its bars are final "
                              f"(after {livecal.iso(due)}), not at {livecal.iso(now)}")
    lk = cw_lock.verify_lock(env_reason=env_reason) if verify else {}
    if verify:
        lk = {**lk, "committed": cw_lock.check_committed()}      # B6-1: the lock and the files HEAD's, by content
        check_exits_history()
        check_splits_history()
    prior = prior_reads()
    if prior and not rerun_reason:
        raise cw_lock.Refused(f"an earlier read exists ({prior}); a second read needs --rerun-reason")
    stop = harm_stop(paper)
    if stop:
        raise cw_lock.Refused(f"the tracker's interim look stopped the test for harm on {stop}: there is no read")
    return {"sample": smp, "lock": lk, "prior_reads": prior}


# ------------------------------------------------------------------------------------------ statistics

def decide(gate_t: float, gate_mean: float, event_mean: float, mean_25: float, ir_post: float) -> dict:
    claimed = bool(gate_t >= T_CRIT and gate_mean > 0 and event_mean > 0 and mean_25 > 0)
    if claimed and ir_post > 0:
        c = {"outcome": "claimed, IR_post > 0", "tier": 1, "tracker": "continues",
             "note": "Tier 1 for cohorts signalled after the read; earlier positions stay paper"}
    elif claimed:
        c = {"outcome": "claimed; not traded", "tier": 0, "tracker": "continues"}
    elif gate_mean > 0 and event_mean > 0:
        c = {"outcome": "inconclusive", "tier": 0, "tracker": "continues",
             "note": "a further test needs a new declaration that counts this read"}
    else:
        c = {"outcome": "not supported", "tier": 0, "tracker": "stops issuing tickets"}
    return {"claimed": claimed, **c}


def _gate(res, first, last) -> dict:
    x = gates.window(res.daily["ct_excess_net"], first, last)
    st = gates.variant_stats(x, first, last)
    return {k: st[k] for k in ("n_days", "mean_daily", "se_daily", "t", "days_invested")}


def _stats(x: pd.Series) -> dict:
    if not len(x):
        return {"n_days": 0}
    st = gates.variant_stats(x, x.index[0], x.index[-1])
    return {k: st[k] for k in ("n_days", "mean_daily", "se_daily", "t")}


def gate_structure(gate: pd.Series, trades: pd.DataFrame, prices: engine.Prices, beta, first, last,
                   H: int = 63, n_end: int = N_END, cost_bps: float = cw.BASE_BPS) -> dict:
    """How the calendar-time gate depends on the book's ramp (review finding F1; reported only).

    ``gate`` is the variant's ct_excess_net and ``trades`` its engine trades (the countable cohorts, entry at
    the open after the signal). A cohort is held at the close of s when its entry <= s < its exit open.
    Reported, over the sessions [first, last]:
    - the sessions by the number of cohorts held at the close, with the gate's mean and share of its sum on
      each (the full book holds H/21 cohorts);
    - the gate over the full-book sessions;
    - the cohort-equal-weight series: the gate's calendar-time construction with the cohort as the unit
      (each leg, the mean over the cohorts holding it of the cohort's mean position leg excess against beta
      x its own basket, net of costs; the legs compound; 0 with none);
    - the share of the gate's sum from the first and the last ``n_end`` sessions."""
    x = gates.window(gate, first, last).astype(float)
    sess = x.index
    full = H // cw.STEP
    dates = prices.dates
    ao, ac = prices.adj_open.to_numpy(float), prices.adj_close.to_numpy(float)
    ok_t = engine.tradable(prices)
    cols = prices.adj_close.columns
    tick = {c: j for j, c in enumerate(cols)}
    pos = {d: k for k, d in enumerate(dates)}
    B = beta.reindex(index=dates, columns=cols).to_numpy(float) if beta is not None else None
    c = cost_bps / 1e4
    T = len(dates)
    num_on, num_id, k_on, k_id = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    held = np.zeros(len(sess), int)
    npos = np.zeros(len(sess), int)
    for d, g in trades.groupby("signal_date"):
        ent, ex = pd.Timestamp(g["entry"].iloc[0]), pd.Timestamp(g["exit"].iloc[0])
        at_close = np.asarray((sess >= ent) & (sess < ex), int)
        held += at_close
        npos += at_close * len(g)
        e, xx = pos[ent], pos[ex]
        t = e - 1
        J = np.array([tick[tk] for tk in g["ticker"]])
        univ = np.flatnonzero(ok_t[t] & np.isfinite(ao[e]))
        vb = engine._half_paths(ao, ac, e, xx, univ).mean(axis=0)
        vp = engine._half_paths(ao, ac, e, xx, J)
        lp, lb = vp[:, 1:] / vp[:, :-1] - 1, vb[1:] / vb[:-1] - 1
        bj = np.ones(len(J)) if B is None else np.nan_to_num(B[t, J], nan=1.0)
        lex = lp - bj[:, None] * lb[None, :]
        lex[:, 0] -= c * (1 + lp[:, 0])
        lex[:, -1] -= c * (1 + lp[:, -1])
        L = xx - e
        num_id[e:e + L] += lex[:, 0::2].mean(axis=0)
        k_id[e:e + L] += 1
        num_on[e + 1:e + L + 1] += lex[:, 1::2].mean(axis=0)
        k_on[e + 1:e + L + 1] += 1
    on = np.where(k_on > 0, num_on / np.maximum(k_on, 1), 0.0)
    idl = np.where(k_id > 0, num_id / np.maximum(k_id, 1), 0.0)
    ceq = pd.Series((1 + on) * (1 + idl) - 1, index=dates).reindex(sess).fillna(0.0)
    tot = float(x.sum())
    share = (lambda v: float(v / tot) if tot else None)
    by = {}
    for k in sorted(set(held.tolist())):
        xs = x[held == k]
        by[int(k)] = {"n_sessions": int(len(xs)), "mean_daily": float(xs.mean()), "share_of_gate_sum": share(xs.sum()),
                      "mean_positions_held": float(npos[held == k].mean())}
    return {"by_cohorts_held_at_close": by,
            "gate_full_book": {**_stats(x[held == full]), "n_cohorts": full, "share_of_gate_sum": share(x[held == full].sum())},
            "cohort_equal_weight": _stats(ceq),
            "gate": _stats(x),
            "share_of_gate_sum": {f"first_{n_end}": share(x.iloc[:n_end].sum()), f"last_{n_end}": share(x.iloc[-n_end:].sum()),
                                  f"first_and_last_{n_end}": share(x.iloc[:n_end].sum() + x.iloc[-n_end:].sum())},
            "_cohort_equal_series": ceq, "_held": pd.Series(held, index=sess)}


def read_rule(data: cw_paper.Data, recorded: pd.DataFrame | None) -> tuple[cw.Rule, list]:
    """The rule the read recomputes on its data, with the $5 floor of every session the tracker recorded taken from
    the recorded raw closes (pinned and per session: review findings F2, N2, R2), and the corrections of fact (each
    name-day where they disagree with the data)."""
    rf, fix = cw_paper.price_ok_as_recorded(data.rf, recorded, data.prices.close)
    return cw.Rule(rf, data.prices), fix


def compute(data: cw_paper.Data, smp: dict, paper: Path | None = None, recorded: pd.DataFrame | None = None) -> dict:
    import cw_dev
    paper = paper or cw_paper.PAPER
    p = data.prices
    rule, closes_fix = read_rule(data, recorded)                    # F2: closes as they stood at t
    rf = rule.rf
    first, last = smp["first"], smp["last"]
    cache: dict = {}
    out, sigs, runs = {}, {}, {}
    for name, days in (("CW1", smp["cohorts"]), ("CW2", smp["cw2_cohorts"])):
        H = cw.VARIANTS[name]
        s = rule.entries(name)
        s = s[pd.to_datetime(s["date"]).isin(days)].reset_index(drop=True)
        sigs[name] = s

        def go(cost=cw.BASE_BPS, delay=cw.DELAY, beta=True):
            return engine.run_cohorts(s, p, H=H, cost_bps=cost, delay=delay, side="long", start=days[0], end=days[-1],
                                      cache=cache, beta=rf.beta if beta else None)
        base = go()
        runs[name] = base
        v = {"H": H, "n_cohorts": len(days), "n_signals": int(len(s)), "gate_10bps": _gate(base, first, last),
             "events": cw_dev.event_stats(base.trades)}
        for bps in (25.0, 50.0):
            r = go(cost=bps)
            v[f"gate_{int(bps)}bps"] = _gate(r, first, last)
        r2 = go(delay=cw.DELAY_CHECK)
        v["gate_delay2"] = {**_gate(r2, first, last), "n_cohorts_observable": int(len(r2.cohorts))}
        rp = go(beta=False)
        v["plain_basket"] = _gate(rp, first, last)
        x1 = gates.window(base.daily["excess_net"], first, last)
        v["one_over_H"] = {k: gates.variant_stats(x1, first, last)[k] for k in ("mean_daily", "se_daily", "t")}
        out[name] = v
    g = out["CW1"]["gate_10bps"]
    ev = out["CW1"]["events"]
    tr = runs["CW1"].trades.copy()
    # IR_post (F4, decided before the first countable day): the sample's events only; pooled reported
    irp = sizing.ir_post(tr["excess_net"].to_numpy(float), pd.to_datetime(tr["entry"]))
    irp.update(events="CW1 sample events at 10 bps", n_events=int(len(tr)))
    dev_bytes = DEV_EVENTS.read_bytes()                  # V4-3: hashed as read (the file is in the lock's config_files)
    dev = pd.read_csv(io.BytesIO(dev_bytes))
    allev = pd.concat([dev[["entry", "excess_net"]], tr[["entry", "excess_net"]]], ignore_index=True)
    pooled = sizing.ir_post(allev["excess_net"].to_numpy(float), pd.to_datetime(allev["entry"]))
    pooled.update(events="CW1 dev and sample events at 10 bps (CW.md 6.7 as first declared; reported only)",
                  n_dev_events=int(len(dev)), n_sample_events=int(len(tr)), dev_events=_rel(DEV_EVENTS))
    dev_sha = hashlib.sha256(dev_bytes).hexdigest()
    dec = decide(g["t"], g["mean_daily"], ev.get("mean", -1.0), out["CW1"]["gate_25bps"]["mean_daily"], irp["IR_post"])
    rep = {}
    c1 = F._ols_intercept(tr)
    ss = backtest.same_stock_baseline(rf, p, 63, smp["cohorts"][0], last)
    base_i = tr["ticker"].map(ss)
    rt = 1 - (1 - cw.BASE_BPS / 1e4) ** 2
    c3 = float((tr["excess_net"] - base_i).mean())
    c3_lfl = float((tr["excess_net"] - (base_i - rt)).mean())          # F3: the base net of the same round trip
    win = rule.all_winners(block=True)
    win = win[pd.to_datetime(win["date"]).isin(smp["cohorts"])]
    wr = engine.run_cohorts(win, p, H=63, cost_bps=cw.BASE_BPS, start=smp["cohorts"][0], end=smp["cohorts"][-1],
                            cache=cache, beta=rf.beta).trades
    wr["MOM"], wr["ID"] = cw_dev.at(rule.mom, wr), cw_dev.at(rule.ID, wr)
    z = []
    for _, gg in wr.groupby("signal_date"):
        if len(gg) >= 3:
            gg = gg.copy()
            for c in ("MOM", "ID"):
                sd = gg[c].std(ddof=1)
                gg["z" + c] = (gg[c] - gg[c].mean()) / sd if sd > 0 else 0.0
            z.append(gg)
    z = pd.concat(z)
    r2 = gates.ols_cluster(z["excess_net"].to_numpy(float),
                           np.column_stack([np.ones(len(z)), z["zMOM"], z["zID"]]).astype(float),
                           pd.to_datetime(z["signal_date"]).to_numpy())
    rep["signatures"] = {"C1_intercept": c1["a"], "C1_pass": bool(c1["a"] > 0), "C2_ID_slope": float(r2["b"][2]),
                         "C2_pass": bool(r2["b"][2] < 0),
                         "C3_mean_e_minus_base": c3, "C3_pass_as_declared": bool(c3 > 0),
                         "C3_like_for_like": c3_lfl, "C3_pass": bool(c3_lfl > 0),
                         "C3_note": "as declared, e (net of the round trip) minus a gross same-stock base; like for "
                                    "like, the base net of the same round trip (equivalently gross e minus the base)"}
    rng = np.random.default_rng(PLACEBO_SEED)
    pm = []
    for _ in range(N_PLACEBO):
        ps = cw_dev.placebo_names(sigs["CW1"], rule, rng)
        rr = engine.run_cohorts(ps, p, H=63, cost_bps=cw.BASE_BPS, start=smp["cohorts"][0], end=smp["cohorts"][-1],
                                cache=cache, beta=rf.beta)
        pm.append(float(gates.window(rr.daily["ct_excess_net"], first, last).mean()))
    rep["placebo_percentile"] = float(np.mean(np.asarray(pm) < g["mean_daily"]))
    seg = signals.segments(p.adj_close.columns)
    rep["by_segment"] = {s: {"n": int(len(x)), "mean_e": float(x["excess_net"].mean())}
                         for s, x in tr.groupby(tr["ticker"].map(seg))}
    mp = rf.M_pct.reindex(pd.to_datetime(tr["signal_date"])).to_numpy(float)
    e = tr["excess_net"].to_numpy(float)
    rep["M_pct_split_frozen_v3"] = {"ge_1": {"n": int((mp >= 1).sum()), "mean_e": float(e[mp >= 1].mean()) if (mp >= 1).any() else None},
                                    "lt_1": {"n": int((mp < 1).sum()), "mean_e": float(e[mp < 1].mean()) if (mp < 1).any() else None}}
    gs = gate_structure(runs["CW1"].daily["ct_excess_net"], tr, p, rf.beta, first, last, H=63)
    rep["gate_structure"] = {k: v for k, v in gs.items() if not k.startswith("_")}
    rep["recorded_closes"] = {"sessions_recorded": int(len(recorded)) if recorded is not None else 0,
                              "corrections_of_fact": closes_fix}
    rep["tracker_vs_read"] = tracker_differences(paper, sigs["CW1"], runs["CW1"].trades)
    rep["tracker_crash_repairs"] = crash_repairs(paper)
    rep["tracker_corrections"] = corrections(paper)                # VC5-1: listed, none applied
    rep["tracker_torn_tails"] = torn_tails(paper)                  # VC6-3: reported, never refused
    return {"variants": out, "P_CW": {"gate_t": g["t"], "p_one_sided": float(1 - norm.cdf(g["t"])),
                                      "gate_mean": g["mean_daily"], "event_mean": ev.get("mean"),
                                      "gate_mean_25bps": out["CW1"]["gate_25bps"]["mean_daily"]},
            "IR_post": irp, "IR_post_pooled_dev_and_sample": pooled, "dev_events_sha256": dev_sha, "decision": dec,
            "reported": rep}


def tracker_differences(paper: Path, sig: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """Countable CW1 buys and rolls the tracker issued against the read's event set (the read's data govern). The
    tracker's final rows only (an incomplete session's provisional rows are not part of its record), as written:
    correction rows (cw_paper.correct: no variant, action or kind) are left out and listed by ``corrections``, and
    every field is read with .get (review finding VC5-1: a tickets or divergences correction crashed the read after
    its start record)."""
    done = cw_paper.done_sessions(paper)
    t = [r for r in cw_paper.final_rows(paper, "tickets", done) if "corrects" not in r and r.get("variant") == "CW1"
         and r.get("action") in ("buy", "roll") and _str(r.get("sample", "")).startswith("countable")]
    issued = {(_str(r.get("signal_date")), _str(r.get("ticker"))) for r in t}
    read = {(str(pd.Timestamp(d).date()), tk) for d, tk in zip(sig["date"], sig["ticker"])}
    entered = {(str(pd.Timestamp(d).date()), tk) for d, tk in zip(trades["signal_date"], trades["ticker"])}
    div = [r for r in cw_paper.final_rows(paper, "divergences", done) if "corrects" not in r]
    kinds = sorted({_str(r.get("kind")) for r in div})
    return {"tracker_countable_tickets": len(issued), "read_signals": len(read), "read_entered": len(entered),
            "in_tracker_not_read": sorted(issued - read), "in_read_not_tracker": sorted(read - issued),
            "tracker_divergence_rows": {k: sum(1 for r in div if _str(r.get("kind")) == k) for k in kinds}}


def read(rerun_reason=None, env_reason=None, closed=(), calendar_reason=None, exited=(), exit_reason=None,
         now=None, data: cw_paper.Data | None = None, countable_after="git", verify=True,
         paper: Path | None = None, exits_path: Path | None = None) -> dict:
    """The read, holding the run lock (one CW run at a time). ``now``: an injected clock (every time the read records
    is then ``now``); by default the wall clock, read at the start and again at completion."""
    with cw_lock.run_lock("the read"):
        return _read(rerun_reason, env_reason, closed, calendar_reason, exited, exit_reason, now, data,
                     countable_after, verify, paper, exits_path)


def _read(rerun_reason, env_reason, closed, calendar_reason, exited, exit_reason, now, data, countable_after, verify,
          paper, exits_path) -> dict:
    clock = (lambda: livecal.utc(now)) if now is not None else livecal.now_utc
    now = clock()
    closed = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(closed))))) if len(closed) else pd.DatetimeIndex([])
    own = parse_exits(exited)
    pre = preflight(now, rerun_reason, env_reason, closed, calendar_reason, own, exit_reason,
                    countable_after=countable_after, verify=verify, paper=paper)
    exits = all_exits(exited, exits_path)
    smp = pre["sample"]
    paper = paper or cw_paper.PAPER
    # the data are loaded and checked before the start record: a refusal here writes nothing (VP-4, VP-5)
    sha = input_sha256() if data is None else {"data": data.source}
    if data is None:
        data = cw_paper.live_data(closed=livecal.closures().union(closed))
    cov = check_data(data, smp, closed, exits)
    pin, pin_info, recorded = check_record(paper, smp, closed)
    cw_paper.check_rows(paper)                     # round 8, C: a damaged line refuses before the start record
    code = tracker_code(paper, smp, cw_lock.load_lock())
    # V4C-3: leftover temporaries of a killed read's result, named in the start record and the run log, then removed
    # (after every refusal, before any outcome is computed; named first, so a kill in between leaves them named)
    tmps = leftover_temporaries()
    stamp = livecal.iso(now).replace(":", "").replace("-", "")
    start = {"kind": "start", "time_utc": livecal.iso(now), "window": [str(smp["first"].date()), str(smp["last"].date())],
             "first_cohort": str(smp["cohorts"][0].date()), "last_cohort": str(smp["cohorts"][-1].date()),
             "closed": [str(d.date()) for d in closed], "calendar_reason": calendar_reason,
             "exits": {k: str(v.date()) for k, v in sorted(exits.items())}, "exits_read_declared": sorted(own),
             "exit_reason": exit_reason, "rerun_reason": rerun_reason, "env_reason": env_reason,
             "inputs_sha256": sha, "coverage": cov, "recorded_close_sessions": int(len(recorded)),
             "pinned_closes": pin_info, "tracker_code": code,
             "removed_temporaries": [{k: v for k, v in x.items() if k != "path"} for x in tmps]}
    _marker(start)                                       # before any outcome is computed
    removed = (f"; removed leftover temporaries of a killed read: "
               f"{[(x['file'], x['bytes'], x['sha256']) for x in tmps]}" if tmps else "")
    _runlog(f"read started: window {start['window']}, cohorts {start['first_cohort']}..{start['last_cohort']}; "
            f"reason: {rerun_reason or 'first read'}{removed}", now)
    remove_temporaries(tmps)
    res = compute(data, smp, paper, recorded)
    doc = {"family": "CW", "claim": "P-CW", **res, "coverage": cov, "start": start,
           "sample": {"first": str(smp["first"].date()), "last": str(smp["last"].date()), "n_sessions": smp["n_sessions"],
                      "cohorts": [str(d.date()) for d in smp["cohorts"]],
                      "countable_after_utc": livecal.iso(smp["countable_after"])},
           "lock": pre["lock"], "tracker_code": code, "code_sha256": {"cw.py": cw.code_sha256(), "cw_read.py": cw_lock.sha256(Path(__file__)),
                                                "cw_paper.py": cw_lock.sha256(Path(cw_paper.__file__)),
                                                "livecal.py": cw_lock.sha256(Path(livecal.__file__)),
                                                "src_fearsignal": cw_lock.src_sha256()},
           "consequence": res["decision"], "data": {"source": data.source,
                                                    **{k: v for k, v in data.report.items() if k != "history_bars_filled"}},
           "completed_utc": livecal.iso(clock())}
    path = OUT / f"read_{stamp}.json"
    # round 8, A (review findings VC7-1, V7-4): any subtree nested GUARD_NEST levels down (record content: a row
    # written by hand) is written as its JSON text, never by protocol.jsonable's and json.dumps's recursion; with
    # nothing that deep the document is passed on as it is (cw_paper.bounded returns it), byte for byte as before
    text = json.dumps(protocol.jsonable(cw_paper.bounded(doc)), indent=1, default=str) + "\n"
    # whole files, as the tracker writes its session files (temporary file, fsync, exclusive link): a kill leaves no
    # result file or the whole one, never an empty or partial read_*.json for the tracker to read (V3C-1)
    cw_paper.write_new(path, text)
    cw_paper.write_new(COPIES / path.name, text)
    done = clock()
    _marker({"kind": "complete", "time_utc": livecal.iso(done), "result": _rel(path),
             "sha256": cw_lock.sha256(path), "claimed": res["decision"]["claimed"],
             "outcome": res["decision"]["outcome"]})
    _runlog(f"read complete: {res['decision']['outcome']} (t {res['P_CW']['gate_t']:+.2f}); {_rel(path)}", done)
    return doc


def main(argv=None, now=None) -> int:
    """The command line. ``now``: an injected clock (the wall clock by default)."""
    ap = argparse.ArgumentParser(description="CW's prospective read (P-CW), once")
    ap.add_argument("--closed", nargs="*", default=[])
    ap.add_argument("--calendar-reason")
    ap.add_argument("--exited", nargs="*", default=[])
    ap.add_argument("--exit-reason")
    ap.add_argument("--rerun-reason")
    ap.add_argument("--env-reason")
    a = ap.parse_args(argv)
    doc = read(a.rerun_reason, a.env_reason, a.closed, a.calendar_reason, a.exited, a.exit_reason, now=now)
    print(json.dumps(protocol.jsonable({"P_CW": doc["P_CW"], "decision": doc["decision"]}), indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except cw_lock.Refused as exc:
        print("refused:", exc)
        sys.exit(3)
