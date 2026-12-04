"""CW's daily paper tracker (research/trading/long/CW.md, section 8). Tier 0: paper tickets, no money.

    python research/trading/long/cw_paper.py              # once per session, after its bars are final
    python research/trading/long/cw_paper.py --dry-run    # print what would be written, write nothing
    python research/trading/long/cw_paper.py --rehearse-dev 2025-01-02 2025-12-31 --out DIR
                                                          # replay dev sessions (dev inputs only)

When: after the session's bars are final (16:30 New York; 13:30 on a half-day) and both live caches end
on it, before the next open. It pulls no data. Its inputs are built as trading-live builds them
(trading/live.state: engine.Prices.load(live=True) with archive restoration, model 1's live features
under frozen v3, signals.rule_features); ND1 is computed from the same data by cw.Rule; frozen v3's
M_pct is reported only. Declared closures come from config/live_closures.json (research/live/livecal.py).
Declared exits (names that left the market) come from config/trading_long_cw_exits.json: committed,
append-only, its "exits" (ticker, date = the name's last session, reason, source, declared_utc) and its
"retractions" (the same keys); the read takes the same file. Declared splits come from
config/trading_long_cw_splits.json: committed, append-only, its "splits" (ticker, effective = the first session
on the new basis, ratio = new shares per old share, kind "split" or "correction", source, declared_utc) and its
"retractions" (the same keys and a reason); see "Late sessions after a split" below. What stands is the replay of
both lists, per key (an exit's ticker and date; a re-scale's ticker, effective, ratio and kind), in declared_utc
order (review finding V3-3, ``replay``): a declaration of a key that stands is a no-op (reported in the session
file), a retraction of a key that does not stand refuses, a key may be declared again after its retraction, and a
declaration and a retraction of one key at one declared_utc (a tie: no order) refuse. On the live path (no
injected plan) the lock on disk must be HEAD's committed lock, whose src hash a committed revision records
(cw_lock.check_committed, review finding VD4-1: a session recorded on a lock written and not committed could carry
a src hash the read can never find; the command line checks it before the data load, and run() first thing), and
the git history of both files, the working copy included, is checked append-only before anything is read.

Every run (live, dry run and rehearsal) first checks each locked file's SHA-256 against
config/trading_long_cw_lock.json, the modules loaded (cw, cw_lock, cw_paper, cw_read, cw_dev and livecal each from
its locked path, every fearsignal module from a .py file under this checkout's src/fearsignal: review findings
V3-4, V3-5; and no bytecode cache that Python would run in place of one of those sources unless it holds the code
compiled from it: review finding V4-1), that src/fearsignal holds no file but .py sources outside __pycache__/,
the content hash of src/fearsignal against the lock's src_fearsignal_sha256 (cw_lock.src_sha256: git-free, every
file but bytecode caches in __pycache__/), that the fearsignal package is imported from this checkout's
src/fearsignal, and the static files the inputs depend on (config/frozen_v3.json, config/trading_inputs.json and
the dev run's outputs/trading/long/CW/dev/events_CW1.csv, which the read pools: review finding V4-3) against the
lock's config_files (cw_lock.check_files: not git, not the tree's cleanliness), and refuses, writing nothing, on a
mismatch: run the locked code, or replace the lock (free before the first countable schedule day; after it an
operational re-lock as CW.md's builder record defines it, or an amendment logged in LOG.md). Every live data load
(``live_data``: the tracker's and the read's) first checks model 1's fear panel, data/raw/dev.parquet and
data/raw/holdout.parquet, which the live rule features are computed from, against config/trading_inputs.json's
SHA-256 for each (review finding V4-2), and refuses, writing nothing, when either differs or is missing; both
hashes are among the input files' SHA-256 every session file and the read's start record carry. One CW run at a
time: the tracker (live, dry run, rehearsal), the read and a correction (``correct``) hold an exclusive lock
(cw_lock.run_lock, data/raw/cw_run.lock) for the whole run, and a second run refuses, writing nothing. A read
result in the reads directory that is empty
or not a complete JSON object refuses every run, naming the file and the operator's step (``read_doc``: review
finding V3C-1). It refuses a stale panel (a later session's bars are final but the caches
end earlier), a broken one (price dates that are not the sessions the exchange held from the anchor, or
usable bars in either cache for fewer than 90% of the universe less the names declared to have left the
market before the session, never fewer than 75%), a declared exit that is not the name's last usable bar,
a session whose bars are not final yet, and a session whose next session the NYSE tables do not cover
(extend them: operational, CW.md 10.8). It writes only under outputs/trading/long/CW/paper/ (or --out),
append-only:

- pinned_closes.json  written by the tracker's first real run (the one writing its first session file), whole and
                 exclusive (``write_new``): every name's raw close on every session from the 2024-01-02 anchor
                 through the last session before the tracker's start, as that run's data give them. It is part of
                 the record once the first session file records its SHA-256 (in every session file); from then on
                 a run refuses if it changed or is missing, and nothing rewrites it. Until then it follows the
                 rerun (review finding V4C-1): a pin left by a first run killed before its first session file is
                 recomputed from the rerun's data and, if its bytes differ, saved whole under crash_repairs/,
                 recorded (crash_repairs.jsonl, kind pin_replaced: the old and new SHA-256 and the saved file; the
                 first session file lists it) and replaced (temporary file, fsync, os.replace, directory fsync), so
                 the pin equals a clean first run's on the rerun's data. A dry run writes nothing (it reports a
                 planned replacement); the rehearsal pins from dev data;
- tickets.jsonl  at each schedule day's close: every buy, roll and sell for the next open, per variant; each
                 buy and roll records its schedule slot; a name the variant still holds is never bought again;
- fills.jsonl    at the next session's close: the open used, or "not entered" (no open, or untradable at
                 t); the position's exit open as planned at the fill (exit_planned) and the ticket's late flag;
- marks.jsonl    at every close: each open position's return since entry, beta x its cohort's basket
                 since the same open, and its excess since entry (entry cost only);
- exits.jsonl    at the exit session's close: exit open, H-session gross and net returns at 10 and 25 bps,
                 the basket return, beta and the excess (engine.run_cohorts' trades.excess_net), and the
                 fill's exit_planned;
- divergences.jsonl  where the record departs from the rule recomputed on today's data: a name the rule
                 selects that the variant still holds (held_not_rebought; not bought again); a calendar
                 correction (a closure declared or retracted after a ticket or a fill, a restored schedule day
                 whose slot already has its cohort, a slot issued late, a sell after its exit open passed); a
                 cohort whose exit open moved after its fill, before the sell (exit_moved, one per cohort; not
                 a correction: the position follows today's calendar); a recorded raw close that today's data
                 put on the other side of $5 (recorded_close, one row per name, a later split); and every
                 difference between the rule's selections recomputed on today's data on a past slot and the
                 buy and roll tickets issued for it (selection_revised, deduplicated across runs);
- crash_repairs.jsonl  every repair after a kill (see "Crash safety"), each recorded before the repair: a cut of
                 an incomplete session's rows and torn bytes (file, offset, byte count, SHA-256, the ids cut, the
                 cut bytes saved whole under crash_repairs/), a file moved aside, or a pin that no session file
                 recorded yet replaced by the rerun's (pin_replaced; the old pin saved whole);
- session_<date>.json, written once per session, whole and exclusive (``write_new``), last: counts, next
                 open's actions, the tier, the slot it processed (and any slot issued late), the inputs' SHA-256
                 (the input files; the declarations files: exits, splits and config/live_closures.json; the panel
                 through the session and through the previous session on the same data, audit fields only), the
                 pinned closes' and the lock's SHA-256, the code's SHA-256 (cw.py, the tracker's files and
                 src/fearsignal's content hash), the environment (Python and package versions) and, on the live path
                 only, git HEAD, the coverage floor and the declared exits, the declarations' no-ops, every name's
                 raw close at that close (raw_closes; schedule_closes repeats them on schedule days; a late session
                 after a declared split records the re-based close, listed in late_raw_closes), every crash repair
                 recorded for the session, by this run or an earlier partial one (crash_repair), and at the
                 sample's 242nd session the harm decision only ("continue", or the stop).

Schedule slots. Slot k is the schedule day at session 21k from the anchor on today's calendar (the sessions
held, every declared closure and retraction applied). Each variant has at most one cohort per slot:
- a schedule day processed late (a closure on it retracted after later sessions ran) whose slot already has
  a cohort, issued on the shifted day, issues nothing and writes a calendar_correction citing that cohort
  (keyed by the slot recorded on the tickets and the session files); positions entered after that day count
  as held, so no name a variant holds is bought again;
- a slot whose day was already processed as a non-schedule day (a closure retracted after that day ran but
  before the shifted day's run) gets its cohort at the next session: selections computed on the slot's day
  (the signal date), tickets flagged late, a calendar_correction, fills at the next open.

Exits. A position's exit open is the session 21k + 1 + H from the anchor on today's calendar, k its cohort's
slot: entry + H for an on-time fill; it follows a closure declared or retracted before the sell; a late fill
keeps the rule's exit and roll dates (held fewer than H sessions, flagged at the exit). The sell or roll
ticket is written at the close before that open; if that close has already passed when the calendar moves,
the sell goes at the next open with a calendar_correction. A closing ticket once written executes at the
first session after its write date in today's data. An exit beyond the NYSE tables stays open (exit_planned
null) until the tables are extended; the tracker refuses only when the next session is not covered.

On every run the rule is recomputed from the anchor on today's data, with the $5 floor of every recorded
session (the pinned closes and each session file's) taken from the recorded raw closes: a vendor's close is
re-scaled by every later split, and the floor enters the CW set on schedule days and ND1's block on every day.

Late sessions after a split (review finding RV2-2). A missed session caught up later records its raw closes
from today's data, which a vendor re-scales by every split since. Before it writes anything, a run with a
late session pending compares each name's close at the last recorded session (t_prev) with today's data's
close for that date: a difference over 1% is a re-scale. Unless every such name has standing declarations
(splits file) effective in the accepted window (after t_prev and on or before the data's last session) whose
ratios, multiplied, match the detected ratio within 1%, the run refuses, writing nothing, naming the name, the
detected ratio, the pending sessions, the window and the name's standing declarations outside it: declare the
split (or a data correction, kind "correction") in config/trading_long_cw_splits.json, commit it, and rerun. A
vendor correction of a bar at t_prev or earlier is declared with effective = the first session after t_prev (the
recorded and today's closes are compared at t_prev; a correction effective on or before t_prev is outside the
window). A late session before a split's effective date records today's close x the product of the declared
ratios effective after it (its close then); on or after it, today's close; a correction records today's close.
The $5 floor of the run and of the read uses the recorded values. When only the latest session is pending (an
on-time run), nothing changes: the re-scale is the recorded_close divergence's case.

Crash safety (review findings F1, V3-2, V3C-2, V3C-3). The write phase of a session appends divergences, then
tickets, fills, marks and exits (each one write of whole lines, flushed and fsynced), then writes the session file
whole (temporary file in the same directory, fsync, hard link to the final name, temporary removed). Rows are
provisional until their session's file exists: a row whose data_through is a date without a session file belongs
to an incomplete session (a kill before its session file), is never read as part of the record (``final_rows``:
held positions, fills, exits, tickets and divergences are final rows only) and is replaced. Before it appends
anything, a session's write phase cuts each file's provisional tail, the bytes from its first provisional row (or
from a torn last line: bytes after the last newline, which no reader parses) to the end of the file: it saves the
bytes whole (crash_repairs/<file>.<offset>.<sha256 prefix>.bytes, ``write_new``), records the cut in
crash_repairs.jsonl (file, offset, byte count, SHA-256, the ids cut; the id carries the bytes' SHA-256 prefix, so
a second tear at the same offset with other bytes is a second record), and only then cuts the file at the offset.
A kill anywhere in that sequence is repaired by the rerun: an identical saved file is kept, a recorded cut is not
recorded twice, and a torn record in crash_repairs.jsonl is saved whole and replaced, first thing in the next
write phase, by a record of kind torn_record that notes it (replaces_torn_record). A pin no session file records
yet follows the rerun's data the same way (``pinned``, kind pin_replaced, review finding V4C-1). So the rerun's rows
(and, on the tracker's first session, its pin) replace the partial run's whatever changed in between (the data, the
calendar, the clock: late flags), and the record equals a clean run's apart from the crash repairs, which the
session file lists (every record for the session, earlier partial reruns' included) and the read reports. A
provisional tail must be contiguous: a complete session's row or a correction row after the first provisional row
refuses, naming the file and the offsets (the file was changed after the kill): restore the file from a copy taken
before that change, then rerun. ``correct`` holds the run lock for its whole run (review finding V4C-2: it refuses,
writing nothing, while a tracker run, the read or another correction holds it) and refuses while any of the five
files has provisional rows or a torn tail (run the tracker first). A leftover temporary (.tmp-*) is ignored by
every reader and removed by the next real run or rehearsal. An empty or partial session file or pin (only an
earlier version, which wrote them in place, could leave one): the next real run moves it aside to
.partial-<name>.<sha256 prefix>, records it, and writes it again; a dry run refuses until then (the step: a real
run). A closing ticket that would execute at or before its position's entry open is inconsistent and refuses,
writing nothing, naming the position and the ticket; a rerun does not resolve it (the step: find how the ticket
came to cite the position, as the refusal says). Every other kill is resolved by rerunning the tracker.

A run with no pending session (before the next session's bars are final, or a second run the same
evening) writes nothing, the pin included, after checking an existing pin. Every row has an id, the code's
SHA-256, data_through and its write time; a row written at or after the next open is marked late (and a late
cohort's tickets), and a fill carries its ticket's late flag. A session already written is never written
again (rerunning writes nothing). A correction is a new row citing the original (``correct``); nothing is
rewritten or deleted. Positions are those the tracker issued: names the
rule still holds from cohorts before the tracker started are not tracked, and no return of any session
before the tracker's start is computed.

Tier: 0 until a completed read's consequence is Tier 1, then 1 for cohorts signalled after the read
(CW.md 6.7). Tier 1 sizing (CW.md section 7) is not computed here: research/trading/long/LOG.md declares
it an operational step outside the locked code that executes section 7's formula unchanged.

Round 6 (LOG.md, "sixth review's fixes"):
- Corrections (review finding VC5-1, ``correct``). A correction annotates the record. The tracker applies a fills
  correction to its fill (``corrected``, in ``positions`` and ``session``), as it always has; a tickets, marks, exits
  or divergences correction (or one of crash_repairs.jsonl) changes nothing the tracker does: every reader leaves
  correction rows out (``session`` reads tickets and exits as written). ``correct`` refuses to correct a correction row
  (cite the original's id); a second and a third correction of one row apply in file order.
- The pin's replacement records are a write-ahead log (review finding VC5-2, ``pinned``, ``pin_chain``): a record is
  skipped only on an immediate retry, a repeated replacement gets a sequence suffix, and a replacement recorded and
  never made is cancelled by a pin_replacement_not_made record, so the chain of effective records ends at the pin the
  first session file records.
- The declarations' history (``check_history``) refuses in a shallow clone (review finding VD5-1), and the live path's
  cw_lock.check_committed also requires HEAD to hold every locked file as the lock records it (review finding A-1).

Round 7 (LOG.md, "seventh review's fixes"):
- What a correction may say (review findings VC6-1, VC6-2, VD6-1; ``correction_problems``, one pure test used by
  ``correct`` before it writes and by ``corrected`` before the tracker applies a row). ``fields`` is a non-empty JSON
  object that names no key identifying the row or recording its provenance (IDENTITY_KEYS); a fills correction names
  only status (exactly "not entered": a drop, final), open_adj and open_raw (finite, > 0, or null), note and reason (a
  string, or null). ``correct`` also refuses a reason that is not a non-empty string, a file other than the five and
  crash_repairs.jsonl, a drop of a fill already not entered, and a drop of a fill whose exit is recorded (annotate it
  with a note instead). ``corrected`` never raises: it applies a correction row (all of its fields) only when it cites
  an original row by its id and its fields pass the test, and skips any other row (one written by hand, or by an
  earlier correct() that did not check), so no correction row can stop the tracker. A drop's effect is ``correct``'s
  docstring's; no other correction changes what the tracker writes. The tracker's id lookups read string ids only
  (``_str_ids``). (Round 8 corrects this item: an original row whose id is a list or an object, a hand edit, did stop
  a run, positions() and the read, and a correction row with such an id and an action did too; round 8, C, refuses
  the first as a damaged line and leaves every correction row out of every reader of original rows.)
- A correction refused for the state of the files names the step that works (review finding VC6-3): an incomplete
  session's rows: run the tracker first; a torn last line with no session's rows pending (a kill while a row was
  written, e.g. inside an earlier correction, which a tracker run with nothing to process leaves in place): the
  tracker's next session run (after the next close) records and cuts it; append the correction after that run.
- git missing: every git call (cw_lock._git_run) is a declared refusal, never a traceback (round 7, E).

Round 8 (LOG.md, "eighth review's fixes"):
- A correction's fields nest objects and lists at most MAX_NEST levels (``nests_deeper``, review finding VC7-1) and
  hold at most MAX_VALUES values (``holds_more``):
  ``correct`` refuses deeper fields, writing nothing, ``corrected`` skips a deeper row, and the read lists it with its
  problem. ``correction_problems`` never raises for any Python value (an argument whose own methods raise included),
  and ``correct`` raises only Refused, writing nothing then (review findings VC7-4, R7A-1).
- Damaged lines (round 8, C; review findings V7-3, VC7-2): every line of the five files and crash_repairs.jsonl is
  parsed in one place (``_row``, used by ``read_rows`` and ``provisional_tail``), and ``check_rows`` parses them all
  before a run, a dry run, the rehearsal, a correction or the read writes anything. A line json cannot parse
  (RecursionError included), a line that is not an object with an id, and an original row (one without corrects)
  whose id is not a string, or whose field a reader hashes (KEYED) is neither a string nor null, or a tickets row whose
  slot is neither an integer nor null, refuses as a damaged line, naming the file, the line, the field and the step.
  Correction rows are left out of every reader of original rows (positions, the session's tickets, exits,
  divergences and crash repairs, pin_chain, the crash-repair lookups, the read).
- ``correct`` refuses an original_id that is not a string before it takes the run lock, names its row C:<id>:<k> with
  the first k no row of the file uses, and refuses unless the row was written (review finding VC7-3).
- Record content copied into a session file (its crash_repair records) is written with any subtree nested GUARD_NEST
  levels down as JSON text and non-finite numbers as null (``bounded``): a hand-written record can no longer stop the
  session file's write after the session's rows were appended.

Round 9 (LOG.md, "ninth review's fixes"):
- Kinds and forms (C; review findings R8V-3 and R8V-1 of the crash lens; round 8's not-fixed items 1, 2 and 5). An
  original row's field that a reader uses (hashes, indexes, compares, sorts, converts or parses as a date) must be of
  the kind and form every tracker version writes there, and present where every version writes it (FIELD_RULES,
  ``row_damage``); otherwise the line is damaged, as in round 8. This replaces round 8's KEYED test, which took null
  where no writer writes one and left kinds and forms out ("Damaged lines" above): a null signal_date, ticker or
  variant, or a tier that is a list, stopped every run with a traceback. A field no reader uses is free. A complete
  session file whose field a reader uses is missing or of the wrong kind (``session_damage``), and a complete pin of
  the wrong kind (``pin_damage``), refuse the same way, naming the file and the field, in ``check_rows`` and wherever
  they are read. A blank line is skipped by ``read_rows`` and ``provisional_tail`` alike.
- Bounded work (D; review finding R8V-1 of the diff lens). ``nests_deeper`` and ``bounded`` walk each distinct
  container once (``_height``), so they end on a structure that contains itself or shares references; for a tree (any
  parsed JSON) they answer as round 8 did. (Round 8's walked every path: exponential in shared references, and without
  end in practice on a list that contains itself twice.)
- git (A; review finding R8V-1 of the fixes lens). Every git call goes through cw_lock._git_run, which now runs git
  with --no-replace-objects and without the variables that point git at another repository, work tree, index or
  object store (cw_lock.GIT_REDIRECT); importing cw_lock also removes those from os.environ and sets
  GIT_NO_REPLACE_OBJECTS=1, for livecal's and src/fearsignal's own git calls in this process. A grafts file refuses.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
import re
import reprlib
import sys
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

# research/trading/long ahead of research/live (review finding V3-4: a cw*.py in research/live never shadows the
# locked modules; cw_lock.check_modules refuses any module loaded from elsewhere)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "live"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw  # noqa: E402
import cw_lock  # noqa: E402
import livecal  # noqa: E402

from fearsignal import data as fs_data, universe  # noqa: E402
from fearsignal.trading import calendar, engine, gates, signals  # noqa: E402

ROOT = cw.ROOT
PAPER = ROOT / "outputs" / "trading" / "long" / "CW" / "paper"
READS = ROOT / "outputs" / "trading" / "long" / "CW" / "prospective"
EXITS = ROOT / "config" / "trading_long_cw_exits.json"
SPLITS = ROOT / "config" / "trading_long_cw_splits.json"
# model 1's fear panel, which trading/live.state computes the live rule features from (review finding V4-2): checked
# against config/trading_inputs.json before every live data load, and hashed with the other input files
RAW = fs_data.RAW
INPUTS_LOCK = ROOT / "config" / "trading_inputs.json"
FEAR_PANEL = ("dev.parquet", "holdout.parquet")
PIN = "pinned_closes.json"
TMP_PREFIX, PARTIAL_PREFIX = ".tmp-", ".partial-"   # never matched by session_*.json, *.jsonl or the pin's name
REPAIRS = "crash_repairs"          # crash_repairs.jsonl (the records) and crash_repairs/ (the bytes cut, whole)
RESCALE_TOL = 0.01                 # a recorded raw close and today's differing by more than 1%: a re-scale
FILES = ("tickets", "fills", "marks", "exits", "divergences")
# keys no correction may name (round 7, A; review findings VC6-1, VC6-2, VD6-1): a row's identity (its id and the keys
# the tracker's ids are made of), the rows it links, the correction row's own keys, and the provenance every writer
# stamps (code_sha256, written_utc, data_through, late), plus each file's own (found by reading its writers): a ticket's
# action, slot, closes_position and late_cohort; a fill's ticket_late; a divergence's kind and date (its id is
# V:<kind>:<key>); a crash repair's record keys
_IDENTITY = ("id", "corrects", "fields", "ticket_id", "variant", "ticker", "signal_date", "code_sha256", "written_utc",
             "data_through", "late")
IDENTITY_KEYS = {"tickets": _IDENTITY + ("action", "slot", "closes_position", "late_cohort"),
                 "fills": _IDENTITY + ("ticket_late",), "marks": _IDENTITY, "exits": _IDENTITY,
                 "divergences": _IDENTITY + ("kind", "date"),
                 "crash_repairs": _IDENTITY + ("kind", "session", "file", "offset", "bytes", "sha256", "torn_bytes",
                                               "ids", "sessions_cut", "saved", "sha256_new", "cites",
                                               "sha256_recorded_new", "moved_to", "replaces_torn_record")}
FILL_FIELDS = ("status", "note", "reason", "open_adj", "open_raw")    # what a fills correction may name
DROP = "not entered"                       # the one status a fills correction may give (a drop, final)
MAX_NEST = 32                              # how deep a correction's fields may nest objects and lists (VC7-1)
MAX_VALUES = 10_000                        # how many values a correction's fields may hold (round 8, E)
GUARD_NEST = 100                           # a written record's subtree this deep is written as its JSON text (A)
# The fields a reader of the original rows (rows without corrects) uses, by file, and by row kind where the writers
# differ by kind (round 9, C; review findings R8V-3, R8V-1; round 8's KEYED took null where no writer writes one and
# left kinds and forms out, so a null signal_date, ticker or variant, or a tier that is a list, stopped every run with
# a traceback). "Uses": hashes, indexes, compares or sorts it, passes it to int(), float() or arithmetic, or parses it
# as a date, in cw_paper.py or cw_read.py. Each entry is (field, form, required): the form every tracker version writes
# there (be06ba4, b89abc3, 3df9df0, 3203621, this round; a form ending in "|null" takes null where some writer writes
# null); a required field (one every writer writes) must be present; a field present where no entry names it, and
# every field no reader uses, is free. "inputs.beta": the key beta of the object inputs. Rows written by ``correct``
# (correction rows, with corrects) are judged by ``correction_problems`` instead.
_TICKET_OPENS = (("slot", "integer", True), ("entry_open", "day", True), ("sample", "string", True),
                 ("shares", "integer|null", True), ("inputs", "object", True), ("inputs.beta", "number", True))
FIELD_RULES = {
    "tickets": {None: (("id", "string", True), ("action", "action", True), ("variant", "variant", True),
                       ("ticker", "ticker", True), ("signal_date", "day", True), ("data_through", "day", True),
                       ("written_utc", "utc", True), ("tier", "integer", True),
                       ("closes_position", "string|null", False)),
                "buy": _TICKET_OPENS,
                "roll": _TICKET_OPENS + (("closes_position", "string", True),),
                "sell": (("closes_position", "string", True), ("exit_open", "day", True))},
    "fills": {None: (("id", "string", True), ("ticket_id", "string", True), ("status", "status", True),
                     ("date", "day", True), ("exit_planned", "day|null", True), ("data_through", "day", True))},
    "marks": {None: (("id", "string", True), ("data_through", "day", True))},
    "exits": {None: (("id", "string", True), ("ticket_id", "string", True), ("data_through", "day", True))},
    "divergences": {None: (("id", "string", True), ("kind", "string", True), ("date", "day", True),
                           ("data_through", "day", True), ("variant", "string|null", False),
                           ("signal_date", "string|null", False), ("ticker", "string|null", False)),
                    "held_not_rebought": (("variant", "variant", True), ("signal_date", "day", True),
                                          ("ticker", "ticker", True))},
    REPAIRS: {None: (("id", "string", True), ("kind", "string", True), ("session", "day", True),
                     ("data_through", "string|null", False), ("cites", "string|null", False),
                     ("sha256", "string", False)),
              "pin_replaced": (("sha256", "string", True), ("sha256_new", "string", True)),
              "pin_replacement_not_made": (("cites", "string", True),)},
}
RULE_KEY = {"tickets": "action", "divergences": "kind", REPAIRS: "kind"}   # the field that picks a row kind's rules
ACTIONS = ("buy", "roll", "sell")              # what the writers write in a ticket's action
STATUSES = ("entered", "not entered")          # and in a fill's status
PAPER_NOTIONAL = 10_000.0          # USD per position for the paper share count (Tier 0; no money)
N_COUNTABLE = {"CW1": 21, "CW2": 18}
SAMPLE_EXIT = 64                   # the sample ends at the 21st cohort's exit, t21 + 64 sessions
INTERIM_SESSION = 242
HARM_T = -2.0
MIN_SHARE, EXIT_FLOOR = 0.90, 0.75
PRICE_FLOOR = 5.0                  # families._names' raw close >= $5 (signals.rule_features' price_ok)
COVER_END = min(pd.Timestamp(livecal.HALF_DAYS_COVER_THROUGH),
                calendar.NYSE_HOLIDAYS.max() + pd.offsets.YearEnd(0))


def code_sha256() -> dict:
    return {"cw.py": cw.code_sha256(), "cw_paper.py": cw_lock.sha256(Path(__file__)),
            "cw_lock.py": cw_lock.sha256(Path(cw_lock.__file__)), "livecal.py": cw_lock.sha256(Path(livecal.__file__)),
            "src_fearsignal": cw_lock.src_sha256()}


def iso(t) -> str:
    return livecal.iso(t)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ data

@dataclass
class Data:
    rf: signals.RuleFeatures
    prices: engine.Prices
    source: str
    report: dict = field(default_factory=dict)


def _cut_frame(x, D):
    return x.loc[:D] if isinstance(x, (pd.DataFrame, pd.Series)) else x


def cut(data: Data, D) -> Data:
    """Every frame cut at the close of D (all inputs are causal, so this equals loading through D)."""
    D = pd.Timestamp(D)
    rf = replace(data.rf, **{f: _cut_frame(getattr(data.rf, f), D) for f in data.rf.__dataclass_fields__})
    p = data.prices
    prices = engine.Prices(*(_cut_frame(getattr(p, f), D) for f in ("adj_open", "adj_close", "dollar_volume",
                                                                    "close", "volume")), p.report)
    return Data(rf, prices, data.source, data.report)


def input_sha256() -> dict:
    """SHA-256 of the live input files CW's data come from (prospective.live_inputs_sha256() less model 2's
    own files): model 1's live panel, the trading price cache and the archive; and model 1's fear panel,
    data/raw/dev.parquet and data/raw/holdout.parquet (review finding V4-2; None for a missing file)."""
    from fearsignal.trading import prospective
    out = {k: v for k, v in prospective.live_inputs_sha256().items()
           if k in ("live.parquet", "trade_ohlcv_live.parquet") or k.startswith("archive/")}
    for f in FEAR_PANEL:
        out[f] = _sha(RAW / f) if (RAW / f).exists() else None
    return out


def check_fear_panel(sha: dict) -> dict:
    """Model 1's fear panel (data/raw/dev.parquet and data/raw/holdout.parquet: trading/live.state computes the live
    rule features from them) against config/trading_inputs.json (review finding V4-2). ``sha``: ``input_sha256()``.
    Refuses, writing nothing, when either file is missing or its SHA-256 is not the one that file records. Model 2's
    protocol.check_inputs checks more files and git as well, so CW checks these two itself."""
    try:
        want = json.loads(INPUTS_LOCK.read_text())["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        want = None
    if not isinstance(want, dict):
        raise cw_lock.Refused(f"{INPUTS_LOCK} is missing or has no sha256 table: restore it as committed, then rerun")
    bad = {f: {"locked": want.get(f), "on_disk": sha.get(f)} for f in FEAR_PANEL
           if not want.get(f) or sha.get(f) != want.get(f)}
    if bad:
        raise cw_lock.Refused(f"model 1's fear panel in {RAW} is not the locked one ({bad}; on_disk None: the file is "
                              f"missing): the live rule features are computed from it, so nothing was loaded or "
                              f"written: restore dev.parquet and holdout.parquet as config/trading_inputs.json records "
                              f"them, then rerun")
    return {f: sha[f] for f in FEAR_PANEL}


def live_data(closed) -> Data:
    """Model 2's live inputs, as trading-live builds them (reads the live caches; pulls nothing). The input
    files are hashed before and after loading; a refresh in between refuses. Model 1's fear panel is checked against
    config/trading_inputs.json first (``check_fear_panel``), before anything is loaded."""
    from fearsignal.trading import live
    sha = input_sha256()
    check_fear_panel(sha)
    try:
        mk, st, rf, prices, report = live.state(closed=closed)
    except RuntimeError as exc:                  # e.g. the two live caches end on different sessions
        raise cw_lock.Refused(f"live inputs: {exc}") from None
    if input_sha256() != sha:
        raise cw_lock.Refused("the live input files changed while they were loaded; rerun when no refresh is running")
    return Data(rf, prices, "live", {**report, "input_sha256": sha})


def dev_data() -> Data:
    """Dev inputs only (the rehearsal): cw_dev's loaders, cut at 2025-12-31 on reading."""
    import cw_dev
    rf, prices, hashes = cw_dev.load_dev()
    return Data(rf, prices, "dev rehearsal", {"input_sha256": hashes})


def panel_sha256(rf: signals.RuleFeatures, prices: engine.Prices, D) -> str:
    """SHA-256 of every input frame through the close of D (prices and rule features: values, dates and names).
    An audit field, not a revision signal: the hash through a session covers that session's new bar, so it
    changes at every session, and the live caches may re-adjust past bars for dividends. Each session file
    records it through the session and through the previous session on the same data; a changed hash alone
    writes no divergence. Revisions that matter show as selection_revised (the rule recomputed on past slots)."""
    D = pd.Timestamp(D)
    h = hashlib.sha256()
    frames = [(f"prices.{f}", getattr(prices, f)) for f in ("adj_open", "adj_close", "close", "volume",
                                                           "dollar_volume")]
    frames += [(f"rf.{f}", getattr(rf, f)) for f in rf.__dataclass_fields__]
    for name, x in frames:
        if not isinstance(x, (pd.DataFrame, pd.Series)):
            continue
        x = x.loc[:D]
        h.update(name.encode())
        h.update(np.asarray(pd.DatetimeIndex(x.index).as_unit("ns").asi8).tobytes())
        if isinstance(x, pd.DataFrame):
            h.update("\x1f".join(map(str, x.columns)).encode())
        try:
            arr = x.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError):
            arr = x.astype(str).to_numpy().astype(str)
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ declared exits

_EXIT_KEYS = {"ticker", "date", "reason", "source", "declared_utc"}


def _declared_utc(path: Path, t: str, e: dict) -> pd.Timestamp:
    try:
        return livecal.utc(e["declared_utc"])
    except (ValueError, TypeError, KeyError):
        raise cw_lock.Refused(f"{path.name}: {t}'s declared_utc {e.get('declared_utc')!r} is not a time") from None


def _exit_entry(path: Path, e: dict, retraction: bool = False) -> tuple:
    """((ticker, date), declared_utc) of an exit or a retraction, both with exactly ticker, date, reason, source and
    declared_utc."""
    what = "a retraction" if retraction else "an exit"
    if not isinstance(e, dict) or set(e) != _EXIT_KEYS:
        raise cw_lock.Refused(f"{path.name}: {what} needs exactly ticker, date, reason, source and declared_utc: {e}")
    t = str(e["ticker"])
    if t not in universe.tickers():
        raise cw_lock.Refused(f"{path.name}: {t!r} is not a universe ticker")
    if not str(e["reason"]).strip() or not str(e["source"]).strip():
        raise cw_lock.Refused(f"{path.name}: {t} needs a reason and a source")
    try:
        d = pd.Timestamp(str(e["date"]))
    except ValueError:
        raise cw_lock.Refused(f"{path.name}: {t}'s date {e['date']!r} is not a date") from None
    if str(d.date()) != str(e["date"]) or d < cw.ANCHOR:
        raise cw_lock.Refused(f"{path.name}: {t}'s date must be YYYY-MM-DD on or after {cw.ANCHOR.date()}")
    return (t, d), _declared_utc(path, t, e)


def replay(path: Path, declared: list, retracted: list, lists=("exits", "retractions")) -> tuple[dict, list]:
    """What stands after replaying a declarations file (review finding V3-3). ``declared`` and ``retracted``: [(key,
    declared_utc, entry)] in file order. Per key, the events go in declared_utc order: a declaration makes the key
    stand (a declaration of a key that stands is a no-op, reported), a retraction ends it (a retraction of a key
    that does not stand refuses), and a key may be declared again after its retraction. A declaration and a
    retraction of one key at one declared_utc have no order and refuse. Returns ({key: entry} of the keys that
    stand, the no-ops)."""
    events = [(k, ts, 0, n, e) for n, (k, ts, e) in enumerate(declared)]
    events += [(k, ts, 1, n, e) for n, (k, ts, e) in enumerate(retracted)]
    by: dict = {}
    for ev in events:
        by.setdefault(ev[0], []).append(ev)
    standing, noops = {}, []
    show = lambda k: "=".join(str(x.date()) if isinstance(x, pd.Timestamp) else f"{x:g}" if isinstance(x, float)
                              else str(x) for x in k)
    for key, evs in by.items():
        evs.sort(key=lambda x: (x[1], x[2], x[3]))
        kinds: dict = {}
        for ev in evs:
            kinds.setdefault(ev[1], set()).add(ev[2])
        tie = sorted(ts for ts, s in kinds.items() if len(s) == 2)
        if tie:
            raise cw_lock.Refused(f"{path.name}: {show(key)} is declared and retracted at one declared_utc "
                                  f"({livecal.iso(tie[0])}): the two have no order. Append-only, so it stands in the "
                                  f"committed file: run the tracker's dry run before committing an entry (it reads the "
                                  f"working copy) and give each entry its own declared_utc")
        cur = None
        for k, ts, kind, n, e in evs:
            if kind == 0:
                if cur is not None:
                    noops.append({"list": lists[0], "index": n, "key": show(key), "declared_utc": livecal.iso(ts),
                                  "note": f"declared while it stands (since {cur[1]}): a no-op"})
                    continue
                cur = (e, livecal.iso(ts))
            else:
                if cur is None:
                    raise cw_lock.Refused(f"{path.name}: {lists[1]}[{n}] retracts {show(key)} at {livecal.iso(ts)}, "
                                          f"which does not stand then (never declared, or already retracted): a "
                                          f"retraction must cite a declaration that stands. Run the tracker's dry run "
                                          f"before committing an entry (it reads the working copy) and correct the "
                                          f"uncommitted entry")
                cur = None
        if cur is not None:
            standing[key] = cur[0]
    return standing, noops


def load_exits(path: Path | None = None, report: list | None = None) -> dict:
    """The declared exits that stand, {ticker: its last session}, from the committed append-only file: the replay
    of its "exits" and "retractions" (``replay``). Each entry has exactly ticker, date (YYYY-MM-DD, the name's last
    session), reason, source and declared_utc; a retraction cites an exit (ticker and date) that stands. A name
    stands declared at most once. ``report``: a list the no-ops are appended to."""
    path = EXITS if path is None else Path(path)
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    declared = [(*_exit_entry(path, e), e) for e in doc.get("exits", [])]
    retracted = [(*_exit_entry(path, e, retraction=True), e) for e in doc.get("retractions", [])]
    standing, noops = replay(path, declared, retracted, ("exits", "retractions"))
    out: dict = {}
    for t, d in sorted(standing):
        if t in out:
            raise cw_lock.Refused(f"{path.name}: {t} stands declared to exit twice ({out[t].date()} and {d.date()}): "
                                  f"retract one")
        out[t] = d
    if report is not None:
        report.extend(noops)
    return out


def floor_names(D, exits: dict | None = None) -> float:
    """Names a session needs in each cache: 90% of the universe less the names declared to have left the
    market before D, and never fewer than 75% of the universe (CW.md 6.2; the read's floor)."""
    n = len(universe.tickers())
    gone = sum(1 for d in (exits or {}).values() if d < pd.Timestamp(D))
    return max(EXIT_FLOOR * n, MIN_SHARE * (n - gone))


def last_usable(data: Data) -> dict:
    """Per name, its last usable bar: the later of its last bars in the price cache (open and close) and in
    model 1's panel (a return); None without any."""
    p = data.prices
    out: dict = {}
    for b in ((p.adj_close.notna() & p.adj_open.notna()), data.rf.r.notna()):
        b = b.reindex(columns=universe.tickers(), fill_value=False)
        for t in b.columns[b.any(axis=0).to_numpy()]:
            d = b.index[b[t].to_numpy(bool)].max()
            out[t] = max(out.get(t, d), d)
    return out


def check_exits_data(data: Data, exits: dict) -> None:
    """A declared exit must be the name's last usable bar (the later of its last bars in the two caches),
    with no bar after it in either, on or before the data's last session (a name whose bars resume refuses
    until its exit is retracted)."""
    if not exits:
        return
    last = last_usable(data)
    end = data.prices.dates[-1]
    bad = [f"{t}={d.date()} (last usable bar {last[t].date() if t in last else None})"
           for t, d in sorted(exits.items()) if d > end or last.get(t) != d]
    if bad:
        raise cw_lock.Refused(f"declared exits must be each name's last usable bar, on or before the data's last "
                              f"session ({end.date()}): {bad}; an exit declared in error is withdrawn by a "
                              f"retraction in {EXITS.name}")


# ------------------------------------------------------------------------------------------ declared re-scales

_SPLIT_KEYS = {"ticker", "effective", "ratio", "kind", "source", "declared_utc"}
_SPLIT_RETRACTION_KEYS = _SPLIT_KEYS | {"reason"}


def _split_entry(path: Path, e: dict, retraction: bool = False) -> tuple:
    what = "a retraction" if retraction else "a re-scale"
    want = _SPLIT_RETRACTION_KEYS if retraction else _SPLIT_KEYS
    if not isinstance(e, dict) or set(e) != want:
        raise cw_lock.Refused(f"{path.name}: {what} needs exactly {sorted(want)}: {e}")
    t = str(e["ticker"])
    if t not in universe.tickers():
        raise cw_lock.Refused(f"{path.name}: {t!r} is not a universe ticker")
    if e["kind"] not in ("split", "correction"):
        raise cw_lock.Refused(f"{path.name}: {t}'s kind must be \"split\" or \"correction\", not {e['kind']!r}")
    if not str(e["source"]).strip() or (retraction and not str(e["reason"]).strip()):
        raise cw_lock.Refused(f"{path.name}: {t} needs a source" + (" and a reason" if retraction else ""))
    try:
        d = pd.Timestamp(str(e["effective"]))
    except ValueError:
        raise cw_lock.Refused(f"{path.name}: {t}'s effective {e['effective']!r} is not a date") from None
    if str(d.date()) != str(e["effective"]) or d < cw.ANCHOR:
        raise cw_lock.Refused(f"{path.name}: {t}'s effective must be YYYY-MM-DD on or after {cw.ANCHOR.date()}")
    r = e["ratio"]
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0:
        raise cw_lock.Refused(f"{path.name}: {t}'s ratio must be a positive number, not {r!r}")
    return (t, d, float(r), e["kind"]), _declared_utc(path, t, e)


def load_splits(path: Path | None = None, report: list | None = None) -> dict:
    """The declared re-scales that stand, {ticker: [{"effective", "ratio", "kind"}, ...]} in effective order, from
    the committed append-only config/trading_long_cw_splits.json: the replay of its "splits" and "retractions"
    (``replay``; the key is ticker, effective, ratio and kind). A re-scale has exactly ticker, effective (the first
    session on the new basis), ratio (new shares per old: a 13:1 split is 13; for a correction, the recorded close
    over today's), kind ("split" or "correction"), source and declared_utc; a retraction has the same keys and a
    reason, and cites a re-scale that stands. Two standing re-scales of a name with one effective date refuse. Used
    only for a late session's raw close (``late_closes``). ``report``: a list the no-ops are appended to."""
    path = SPLITS if path is None else Path(path)
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    declared = [(*_split_entry(path, e), e) for e in doc.get("splits", [])]
    retracted = [(*_split_entry(path, e, retraction=True), e) for e in doc.get("retractions", [])]
    standing, noops = replay(path, declared, retracted, ("splits", "retractions"))
    out: dict = {}
    for t, d, r, k in sorted(standing):
        if any(x["effective"] == d for x in out.get(t, [])):
            raise cw_lock.Refused(f"{path.name}: {t} has two standing re-scales effective {d.date()}: retract one")
        out.setdefault(t, []).append({"effective": d, "ratio": r, "kind": k})
    if report is not None:
        report.extend(noops)
    return {t: sorted(v, key=lambda x: x["effective"]) for t, v in out.items()}


def late_closes(data: Data, todo: list, recorded: pd.DataFrame | None, splits: dict) -> tuple[dict, list]:
    """The raw closes a late or restored session records (review finding RV2-2). For each pending session tj that
    is not the data's last, and each name: t_prev is the latest session before tj with a recorded raw close (the
    pin or a session file) and a close in today's data. If they differ by more than 1% the name was re-scaled
    since t_prev, so today's close at tj is ambiguous: the run refuses, writing nothing, until the re-scale is
    declared (``load_splits``). The declared ratios effective in (t_prev, the data's last session] must multiply to
    the detected ratio (recorded / today) within 1%, or the run refuses. Then tj records today's close x the
    ratios of the declared splits effective after tj (a correction: today's close). Returns ({date: {ticker:
    {...}}} for the names whose recorded close is not today's, and what was checked)."""
    dates = data.prices.dates
    last = dates[-1]
    late = [d for d in todo if d < last]
    if not late or recorded is None or recorded.empty:
        return {}, []
    close = data.prices.close if data.prices.close is not None else data.prices.adj_close
    rec = recorded.reindex(columns=universe.tickers()).astype(float)
    today = close.reindex(index=rec.index, columns=universe.tickers()).astype(float)
    ok = rec.notna() & today.notna() & (today > 0)
    undeclared, mismatch, adjust, checked = {}, {}, {}, []
    for tj in late:
        before = rec.index < tj
        for tk in universe.tickers():
            m = ok[tk].to_numpy() & before
            if not m.any():
                continue
            tp = rec.index[np.flatnonzero(m)[-1]]
            ratio = float(rec.at[tp, tk] / today.at[tp, tk])
            window = [x for x in splits.get(tk, []) if tp < x["effective"] <= last]
            if abs(ratio - 1) <= RESCALE_TOL and not window:
                continue
            prod = float(np.prod([x["ratio"] for x in window])) if window else 1.0
            info = {"t_prev": str(tp.date()), "ratio": round(ratio, 6)}
            if not window:
                u = undeclared.setdefault(tk, {**info, "sessions": [], "window": [
                    f"after {tp.date()}", f"on or before {last.date()}"], "standing_outside_window": [
                    {"effective": str(x["effective"].date()), "ratio": x["ratio"], "kind": x["kind"]}
                    for x in splits.get(tk, [])]})
                u["sessions"].append(str(tj.date()))
                continue
            if abs(ratio / prod - 1) > RESCALE_TOL:
                mismatch.setdefault(tk, {**info, "declared": round(prod, 6), "sessions": []})["sessions"].append(
                    str(tj.date()))
                continue
            factor = float(np.prod([x["ratio"] for x in window if x["kind"] == "split" and x["effective"] > tj]))
            used = [{"effective": str(x["effective"].date()), "ratio": x["ratio"], "kind": x["kind"]} for x in window]
            checked.append({"date": str(tj.date()), "ticker": tk, **info, "declared": used, "factor": factor})
            c = close.at[tj, tk] if tj in close.index else np.nan
            if factor != 1.0 and np.isfinite(c):
                # what the session's close was then and why (review finding V3C-4): t_prev and the detected ratio depend
                # on the run that caught the session up (a rerun after a crash can see another t_prev), so the
                # session's record leaves them out and equals a clean run's
                adjust.setdefault(str(tj.date()), {})[tk] = {
                    "raw_close": _full(c * factor), "today_close": _full(c), "factor": factor, "declared": used}
    if undeclared:
        raise cw_lock.Refused(
            f"re-scaled since the last recorded close, with late sessions pending: {undeclared} (ratio = recorded / "
            f"today's close at t_prev; window = the effective dates a declaration is accepted in: after t_prev and on "
            f"or before the data's last session; standing_outside_window = the name's standing declarations, none in "
            f"the window): today's close at those sessions is ambiguous. Declare each re-scale in {SPLITS.name} "
            f"(ticker, effective = the first session on the new basis, in the window; a vendor correction of a bar at "
            f"t_prev or earlier takes effective = the first session after t_prev; ratio = new shares per old, kind "
            f"\"split\" or \"correction\", source, declared_utc), commit it, then rerun")
    if mismatch:
        raise cw_lock.Refused(f"the declared re-scales in {SPLITS.name} do not match the detected ratio within 1% "
                              f"(detected ratio, declared product): {mismatch}; correct the declaration (append a "
                              f"retraction and a new entry), then rerun")
    return adjust, checked


def _history_revisions(path: Path, root: Path, worktree: bool) -> list[tuple[str, dict]]:
    rel = str(path.resolve().relative_to(Path(root).resolve()))
    revs = []
    cw_lock.check_not_shallow(root)               # VD5-1: a shallow clone hides the file's earlier revisions
    for sha in cw_lock.git("log", "--reverse", "--format=%H", "--", rel, cwd=root).split():
        try:
            revs.append((f"commit {sha[:10]}", json.loads(cw_lock.git("show", f"{sha}:{rel}", cwd=root))))
        except cw_lock.GitMissing:                # round 7, E: never read as a malformed file
            raise
        except (cw_lock.Refused, ValueError):
            raise cw_lock.Refused(f"{rel} is missing or malformed in commit {sha[:10]}") from None
    if worktree and path.exists():
        revs.append(("the working copy", json.loads(path.read_text())))
    return revs


def check_history(path: Path, lists: tuple, root: Path | None = None, worktree: bool = False) -> None:
    """Every committed revision of a declarations file (and, with ``worktree``, the file on disk) extends the one
    before it: each of ``lists`` keeps every earlier entry, unchanged and in order (append-only). Refuses in a shallow
    clone, whose history cannot show the earlier revisions (review finding VD5-1). ``root``: the git repository (this
    one by default)."""
    root = ROOT if root is None else Path(root)
    path = Path(path)
    rel = str(path.resolve().relative_to(Path(root).resolve()))
    prev = None
    for name, doc in _history_revisions(path, root, worktree):
        try:
            ents = {k: list(doc.get(k, [])) for k in lists}
        except (AttributeError, TypeError):
            raise cw_lock.Refused(f"{rel} is malformed in {name}") from None
        for k, now in ents.items():
            if prev is not None and now[:len(prev[k])] != prev[k]:
                raise cw_lock.Refused(f"{name} rewrote or removed earlier {k} of {rel} (it is append-only; an entry "
                                      f"declared in error is withdrawn by a retraction)")
        prev = ents


# ------------------------------------------------------------------------------------------ calendar

@dataclass
class Plan:
    """Session positions from the anchor, the schedule slots, and the sample's dates, on today's calendar."""
    cal: pd.DatetimeIndex              # sessions from the anchor: the data's, then the exchange's to COVER_END
    track_from: pd.Timestamp           # first session the tracker covers
    countable_after: pd.Timestamp | None
    countable: dict                    # variant -> [schedule days], in order
    sample: tuple | None               # (first, last, session 242) of the CW1 sample

    def pos(self, d) -> int:
        return int(self.cal.get_loc(pd.Timestamp(d)))

    def is_schedule(self, d) -> bool:
        return self.pos(d) % cw.STEP == 0

    def after(self, d, k: int):
        i = self.pos(d) + k
        return self.cal[i] if i < len(self.cal) else None

    def slot_day(self, k: int):
        """Slot k's schedule day: the session 21k from the anchor (None beyond the NYSE tables)."""
        j = cw.STEP * int(k)
        return self.cal[j] if 0 <= j < len(self.cal) else None

    def exit_open(self, k, H: int):
        """The exit open of a position of slot k: the session 21k + 1 + H from the anchor (None beyond the NYSE
        tables, or without a slot)."""
        if k is None:
            return None
        j = cw.STEP * int(k) + 1 + int(H)
        return self.cal[j] if j < len(self.cal) else None

    def slot_of(self, d) -> int:
        """The slot whose day is nearest to ``d`` (a schedule day's own slot; for rows without a recorded slot)."""
        return int(round(int(self.cal.searchsorted(pd.Timestamp(d), side="left")) / cw.STEP))

    def next_after(self, d):
        """The first session after ``d`` (``d`` itself need not be a session; None beyond the NYSE tables)."""
        j = int(self.cal.searchsorted(pd.Timestamp(d), side="right"))
        return self.cal[j] if j < len(self.cal) else None

    def tag(self, variant: str, t) -> str:
        days = self.countable[variant]
        t = pd.Timestamp(t)
        if t in days:
            return f"countable {days.index(t) + 1}/{N_COUNTABLE[variant]}"
        if self.countable_after is None or cw_lock.open_utc(t) <= self.countable_after:
            return "practice"
        return "after the sample"


def make_plan(dates: pd.DatetimeIndex, track_from=None, countable_after="git") -> Plan:
    past = dates[dates >= cw.ANCHOR]
    fut = livecal.sessions_between(past[-1] + pd.Timedelta(days=1), COVER_END)
    cal = past.append(fut)
    ca = cw_lock.countable_after() if countable_after == "git" else (
        None if countable_after is None else pd.Timestamp(countable_after).tz_convert("UTC")
        if pd.Timestamp(countable_after).tzinfo else pd.Timestamp(countable_after).tz_localize("UTC"))
    if track_from is None:
        decl = cw_lock.author_time(cw_lock.declaration_commit())
        track_from = next(d for d in fut.append(past).sort_values() if cw_lock.open_utc(d) > decl)
    sched = cal[np.arange(len(cal)) % cw.STEP == 0]
    countable = {v: [] for v in cw.VARIANTS}
    sample = None
    if ca is not None:
        days = [d for d in sched if cw_lock.open_utc(d) > ca][:N_COUNTABLE["CW1"]]
        countable = {"CW1": days, "CW2": days[:N_COUNTABLE["CW2"]]}
        p1 = int(cal.get_loc(days[0])) + 1 if days else None
        if days and len(days) == N_COUNTABLE["CW1"] and int(cal.get_loc(days[-1])) + SAMPLE_EXIT < len(cal):
            sample = (cal[p1], cal[int(cal.get_loc(days[-1])) + SAMPLE_EXIT], cal[p1 + INTERIM_SESSION - 1])
    return Plan(cal, pd.Timestamp(track_from), ca, countable, sample)


def check_tables(D) -> pd.Timestamp:
    """The session after D; refuses when the NYSE tables do not cover it (every ticket, fill and exit needs it)."""
    try:
        return livecal.next_session(D)
    except ValueError:
        raise cw_lock.Refused(f"the NYSE holiday and early-close tables end before the session after "
                              f"{pd.Timestamp(D).date()}: extend them (operational, CW.md 10.8), then rerun") from None


# ------------------------------------------------------------------------------------------ ledger

def _split_tail(b: bytes) -> tuple[bytes, bytes]:
    """(the complete lines, the torn tail): the bytes through the last newline, and any bytes after it."""
    k = b.rfind(b"\n") + 1
    return b[:k], b[k:]


def _kind(x) -> str:
    """What a parsed JSON value is, with a short repr, for a refusal (never raises)."""
    if x is None:
        return "null"
    for t, w in ((bool, "a boolean"), (int, "a number"), (float, "a number"), (str, "a string"), (list, "a list"),
                 (dict, "an object")):
        if isinstance(x, t):
            return f"{w}, {_short(x, 60)}"
    return _short(x, 60)


_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_DAY_SPAN = ("1678-01-01", "2261-12-31")       # inside the days pandas' Timestamp holds
_DAYS: set = set()                             # the ISO days already found good (a cache: a ledger repeats them)


def _day(x) -> bool:
    """An ISO day as every writer writes one (str(D.date()): YYYY-MM-DD), a real day pandas' Timestamp holds."""
    if not isinstance(x, str):
        return False
    if x in _DAYS:
        return True
    if not (_DAY.fullmatch(x) and _DAY_SPAN[0] <= x <= _DAY_SPAN[1]):
        return False
    try:
        datetime.date.fromisoformat(x)
    except ValueError:
        return False
    _DAYS.add(x)
    return True


def _utc(x) -> bool:
    """A UTC time as every writer writes one (livecal.iso: YYYY-MM-DDTHH:MM:SSZ), a real day and time."""
    if not (isinstance(x, str) and _UTC.fullmatch(x) and _day(x[:10])):
        return False
    try:
        datetime.time.fromisoformat(x[11:19])
    except ValueError:
        return False
    return True


def _number(x) -> bool:
    """A number (not a boolean) that float() takes: every writer writes a finite one (_f, _full); json also reads NaN
    and Infinity as numbers, which every reader takes as floats."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        float(x)
    except OverflowError:                       # an integer too large for a float
        return False
    return True


_FORMS = {"string": ("a string", lambda x, u: isinstance(x, str)),
          "integer": ("an integer", lambda x, u: isinstance(x, int) and not isinstance(x, bool)),
          "number": ("a number", lambda x, u: _number(x)),
          "object": ("an object", lambda x, u: isinstance(x, dict)),
          "day": ("an ISO date (YYYY-MM-DD)", lambda x, u: _day(x)),
          "utc": ("a UTC time (YYYY-MM-DDTHH:MM:SSZ)", lambda x, u: _utc(x)),
          "action": (f"one of {list(ACTIONS)}", lambda x, u: isinstance(x, str) and x in ACTIONS),
          "status": (f"one of {list(STATUSES)}", lambda x, u: isinstance(x, str) and x in STATUSES),
          "variant": (f"one of the variants {list(cw.VARIANTS)}", lambda x, u: isinstance(x, str) and x in cw.VARIANTS),
          "ticker": ("a ticker of the universe", lambda x, u: isinstance(x, str) and x in u())}


class _Universe:
    """universe.tickers() as a set, made once per caller and only when a ticker is checked (it costs ~0.2 ms)."""

    def __init__(self):
        self.s = None

    def __call__(self) -> frozenset:
        if self.s is None:
            self.s = frozenset(universe.tickers())
        return self.s


def _field(r: dict, k: str):
    """(present, value) of field ``k`` of ``r``; "a.b" is the key b of the object a (an object, checked before)."""
    for part in k.split("."):
        if not isinstance(r, dict) or part not in r:
            return False, None
        r = r[part]
    return True, r


def _wrong_kind(r: dict, rules, u) -> str | None:
    """The first field of ``rules`` (FIELD_RULES' entries) present in ``r`` and not of its form, as the refusal names
    it; None when there is none."""
    for k, form, _ in rules:
        present, v = _field(r, k)
        if present:
            null = form.endswith("|null")
            want, ok = _FORMS[form.removesuffix("|null")]
            if not ((null and v is None) or ok(v, u)):
                return f"field {k} is {_kind(v)}, not {want}{' or null' if null else ''}"
    return None


def _missing(r: dict, rules) -> str | None:
    """The first required field of ``rules`` missing from ``r``; None when there is none."""
    return next((f"field {k} is missing" for k, _, required in rules if required and not _field(r, k)[0]), None)


def _form_damage(r: dict, rules, u) -> str | None:
    """``_wrong_kind``, then ``_missing``: a field of the wrong kind is named before a missing one."""
    return _wrong_kind(r, rules, u) or _missing(r, rules)


def row_damage(r, name: str, u: _Universe | None = None) -> str | None:
    """Why the parsed line ``r`` of ``name``.jsonl is not a row the tracker's readers take; None when it is one (round
    8, C; review findings V7-3, VC7-2; round 9, C, review findings R8V-3, R8V-1). Damaged: not a JSON object with an id;
    or, for an original row (one without corrects), a field some reader uses that is not of the kind or form the
    writers write there, or is missing where every writer writes it (FIELD_RULES: the file's rules, then those of the
    row's action or kind; a field of the wrong kind is named first): an id that is not a string, a null signal_date,
    ticker or variant of a ticket, a tier that is a list, a date that is not an ISO date, a ticker outside the universe,
    a beta that is not a number. Every row a tracker version (be06ba4, b89abc3, 3df9df0, 3203621, this round) writes
    passes. A correction row (one with corrects) is never damaged here: ``correction_problems`` judges it where it is
    applied or listed, and every reader of original rows leaves it out. ``u``: universe.tickers() as a set, shared by
    the rows of one file."""
    if not isinstance(r, dict) or "id" not in r:
        return "field id: it is not a JSON object with an id"
    if "corrects" in r:
        return None
    u = u if u is not None else _Universe()
    rules = FIELD_RULES.get(name, {None: (("id", "string", True), ("data_through", "string|null", False))})
    why = _wrong_kind(r, rules[None], u)
    if why:
        return why
    v = r.get(RULE_KEY[name]) if name in RULE_KEY else None
    sub = rules.get(v, ()) if isinstance(v, str) else ()        # the row's action or kind: valid by now, or absent
    return _wrong_kind(r, sub, u) or _missing(r, rules[None]) or _missing(r, sub)


DAMAGED = ("{p} line {n} is not a row the tracker writes ({why}), and it is not a torn last line (a kill mid-append "
           "leaves only bytes after the last newline): the file is damaged (a hand edit, or damage): restore {f} from "
           "a copy taken before it, or remove that line (keeping a copy of the file), then rerun")
_UNREAD = object()


def _row(p: Path, n: int, line: bytes, name: str, u: _Universe | None = None) -> dict:
    """Line ``n`` of ``p`` (``name``.jsonl) as a row; a damaged line (``row_damage``, or a line json cannot parse,
    RecursionError included: nested deeper than json reads) is the declared refusal DAMAGED, naming the file, the line,
    the field and the step. The one parser of the tracker's rows (round 8, C): ``read_rows`` and ``provisional_tail``."""
    try:
        r = json.loads(line)
    except (ValueError, RecursionError):
        r = _UNREAD
    why = "json cannot parse it, or it nests deeper than json reads" if r is _UNREAD else row_damage(r, name, u)
    if why:
        raise cw_lock.Refused(DAMAGED.format(p=p, n=n, why=why, f=p.name))
    return r


def _blank(line: bytes) -> bool:
    """A line holding nothing but whitespace: never a row, skipped by every reader alike (``read_rows`` and
    ``provisional_tail``; round 9, C). The newline that ends the last line starts no line."""
    return not line.strip()


def read_rows(out: Path, name: str) -> list[dict]:
    """The rows of ``name``.jsonl: every complete line (one ending in a newline), in file order, an incomplete
    session's provisional rows included (``final_rows`` leaves them out). Bytes after the last newline are a torn
    tail (a kill mid-append) and are never read as data; the next session's write phase records and removes them
    (``provisional_tail``). A complete damaged line (``_row``: not JSON, not an object with an id, or an original row
    with a field missing or of the wrong kind or form, ``row_damage``) refuses: a kill cannot leave one, so the file
    is damaged. A blank line is skipped (``_blank``)."""
    p = out / f"{name}.jsonl"
    if not p.exists():
        return []
    body, _ = _split_tail(p.read_bytes())
    u = _Universe()
    return [_row(p, n, x, name, u) for n, x in enumerate(body.split(b"\n"), 1) if not _blank(x)]


def check_rows(out: Path) -> None:
    """Every complete line of the five files and crash_repairs.jsonl parsed (``read_rows``), so a damaged line refuses
    before a run, a dry run, the rehearsal, a correction or the read writes anything (round 8, C): the readers parse
    some files only in the write phase (marks.jsonl, when the session's marks are appended). Round 9 (C): so does a
    complete session file, or a complete pin, whose field a reader uses is missing or of the wrong kind
    (``session_damage``, ``pin_damage``); an empty or partial one (what a kill left while an earlier version wrote it
    in place) is left to ``repair``, as before. A pin other than the one the first session file records is left to
    ``load_pin``, whose refusal names that (it is written once and never changed)."""
    for name in FILES + (REPAIRS,):
        read_rows(out, name)
    docs = []
    for p in sorted(out.glob("session_*.json")) if out.exists() else []:
        doc = _session_doc(p)
        if doc is not None:
            docs.append(_check_session(p, doc))
    pin = out / PIN
    if pin.exists():
        doc = _pin_doc(pin)
        want = (docs[0].get("pinned_closes") or {}).get("sha256") if docs else None
        if doc is not None and (want is None or _sha(pin) == want):
            _check_pin(pin, doc)


def torn_tail(out: Path, name: str) -> dict | None:
    """The torn tail of ``name``.jsonl (bytes after its last newline: a kill mid-append), or None."""
    p = out / f"{name}.jsonl"
    if not p.exists():
        return None
    body, tail = _split_tail(p.read_bytes())
    if not tail:
        return None
    return {"file": p.name, "offset": len(body), "bytes": len(tail), "sha256": hashlib.sha256(tail).hexdigest(),
            "text": tail[:240].decode("utf-8", "replace")}


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _str_ids(rows, corrections: bool = False) -> set:
    """The string ids of ``rows``' original rows (rows without corrects; with ``corrections``, of every row). An
    original row's id is a string (``row_damage``); a correction row is left out of every reader of original rows
    (round 8, C), so a correction row written by hand with a tracker row's id never stops that row's write."""
    return {r["id"] for r in rows if isinstance(r["id"], str) and (corrections or "corrects" not in r)}


def _new_rows(out: Path, name: str, rows: list[dict]) -> list[dict]:
    have = _str_ids(read_rows(out, name))
    new = []
    for r in rows:
        if r["id"] not in have:
            have.add(r["id"])
            new.append(r)
    return new


def _lines(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows).encode()


def append_rows(out: Path, name: str, rows: list[dict]) -> int:
    """Append rows whose id is not already in the file (a divergence recorded by an earlier session is not written
    again): one write of whole lines, flushed and fsynced. A file ending in a torn line refuses: only a session's
    write phase removes a torn tail, after recording it (``cut_tail``)."""
    new = _new_rows(out, name, rows)
    if new:
        t = torn_tail(out, name)
        if t is not None:
            raise cw_lock.Refused(f"{t['file']} ends in a torn line ({t['bytes']} bytes after its last newline, a kill "
                                  f"mid-append): run the tracker; its next session records the repair and removes it")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{name}.jsonl", "ab") as fh:
            fh.write(_lines(new))
            fh.flush()
            os.fsync(fh.fileno())
    return len(new)


def write_new(path: Path, text) -> None:
    """Create ``path`` holding ``text`` (str or bytes) so that a kill at any point leaves either no file or the whole
    file under that name: the text goes to a temporary file in the same directory (written, flushed, fsynced), which
    is then hard-linked to the final name (os.link fails if the name exists: an exclusive create), and the temporary
    is removed. A leftover temporary (``.tmp-*``) is ignored by every reader and removed by the next real run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{TMP_PREFIX}{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "xb") as fh:
        fh.write(text.encode() if isinstance(text, str) else bytes(text))
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)


# ------------------------------------------------------------------------------------------ provisional rows

_DATA_THROUGH = re.compile(rb'"data_through": "(\d{4}-\d{2}-\d{2})"')


def done_sessions(out: Path) -> set:
    """The dates that have a session file (written last by a session's write phase: its rows are final)."""
    return {p.name[len("session_"):-len(".json")] for p in out.glob("session_*.json")} if out.exists() else set()


def _provisional(r: dict, done: set) -> bool:
    """A row of an incomplete session: its data_through is a date without a session file (a correction row, which
    cites another row and has no data_through, is never provisional)."""
    return "corrects" not in r and r.get("data_through") is not None and r["data_through"] not in done


def final_rows(out: Path, name: str, done: set | None = None) -> list[dict]:
    """The rows of ``name``.jsonl that are part of the record: every complete row but an incomplete session's
    (provisional rows: a kill before their session file; the session's next run replaces them)."""
    done = done_sessions(out) if done is None else done
    return [r for r in read_rows(out, name) if not _provisional(r, done)]


def provisional_tail(out: Path, name: str, done: set | None = None) -> dict | None:
    """The bytes a session's write phase cuts from ``name``.jsonl before it appends (review findings V3-2, V3C-2): from
    the first provisional row (an incomplete session's) through the end of the file, a torn last line included, or
    the torn line alone; None when there is neither. Refuses, naming the file and the offsets, when a final row (a
    complete session's, or a correction) lies after the first provisional row: the tail is not an incomplete
    session's alone, so the file was changed after the kill; restore it from a copy taken before that change. A blank
    line is skipped, as ``read_rows`` skips it (round 9, C: it refused here), and is cut with the tail when it lies
    in it."""
    done = done_sessions(out) if done is None else done
    p = out / f"{name}.jsonl"
    if not p.exists():
        return None
    b = p.read_bytes()
    body, torn = _split_tail(b)
    start, ids, days, foreign, off, u = None, [], set(), [], 0, _Universe()
    for k, line in enumerate(body.split(b"\n")[:-1], 1):
        n = len(line) + 1
        m = _DATA_THROUGH.findall(line)
        if _blank(line) or (start is None and m and m[-1].decode() in done and b'"corrects"' not in line):
            off += n                                    # a blank line (as read_rows, round 9, C), or a final row
            continue                                    # before the tail: not parsed here (check_rows)
        r = _row(p, k, line, name, u)                   # a damaged line refuses (round 8, C)
        if _provisional(r, done):
            start = off if start is None else start
            ids.append(r["id"])
            days.add(r["data_through"])
        elif start is not None:
            foreign.append({"offset": off, "id": _text(r["id"]),
                            "row": "a correction" if "corrects" in r else f"a row of {r.get('data_through')}"})
        off += n
    if foreign:
        raise cw_lock.Refused(f"{p.name}: rows that are part of the record lie after the first provisional row (an "
                              f"incomplete session's, at byte {start}): {foreign[:5]} (byte offsets). The provisional "
                              f"rows cannot be cut without them, so the file was changed after the kill: restore "
                              f"{p.name} from a copy taken before that change (or before the kill), then rerun")
    if start is None and not torn:
        return None
    s = len(body) if start is None else start
    cut = b[s:]
    return {"file": p.name, "offset": s, "bytes": len(cut), "sha256": hashlib.sha256(cut).hexdigest(),
            "ids": ids, "sessions": sorted(days), "torn_bytes": len(torn), "_cut": cut}


def _save_whole(path: Path, b: bytes) -> None:
    """``write_new``, where an existing file with exactly these bytes is kept (a rerun of a repair a kill interrupted)."""
    if path.exists():
        if path.read_bytes() != b:
            raise cw_lock.Refused(f"{path} exists with other bytes than the repair it names: the record of the repairs "
                                  f"is damaged; restore {path.parent} from a copy")
        return
    write_new(path, b)


def _record_repair(out: Path, rec: dict) -> dict:
    """Append ``rec`` to crash_repairs.jsonl (fsynced) unless its id is there. A torn last line of that file (a kill
    while an earlier record was written, before its repair) is saved whole and replaced by this record, which notes
    it (replaces_torn_record)."""
    have = {r["id"]: r for r in read_rows(out, REPAIRS) if "corrects" not in r}     # records, not corrections (C)
    if rec["id"] in have:
        return have[rec["id"]]
    p = out / f"{REPAIRS}.jsonl"
    t = torn_tail(out, REPAIRS)
    offset = p.stat().st_size if p.exists() else 0
    if t is not None:
        b = p.read_bytes()[t["offset"]:]
        name = f"{REPAIRS}.jsonl.{t['offset']}.{t['sha256'][:12]}.bytes"
        _save_whole(out / REPAIRS / name, b)
        rec = {**rec, "replaces_torn_record": {"offset": t["offset"], "bytes": t["bytes"], "sha256": t["sha256"],
                                               "saved": f"{REPAIRS}/{name}"}}
        offset = t["offset"]
    out.mkdir(parents=True, exist_ok=True)
    with open(p, "r+b" if p.exists() else "xb") as fh:
        fh.seek(offset)
        fh.write(_lines([rec]))
        fh.truncate()
        fh.flush()
        os.fsync(fh.fileno())
    return rec


def cut_tail(out: Path, name: str, tail: dict, D, stamp: dict) -> dict:
    """Cut ``tail`` (``provisional_tail``, as found at the session's start) from ``name``.jsonl: the bytes are saved
    whole (crash_repairs/<file>.<offset>.<sha256 prefix>.bytes), the cut is recorded in crash_repairs.jsonl, and only
    then is the file cut at the offset (flushed and fsynced). Each step is repeatable, so a kill anywhere in it is
    repaired by the rerun."""
    p = out / f"{name}.jsonl"
    with open(p, "rb") as fh:
        fh.seek(tail["offset"])
        now_b = fh.read()
    if hashlib.sha256(now_b).hexdigest() != tail["sha256"]:
        raise cw_lock.Refused(f"{p.name} changed while the session ran (another writer?): rerun")
    key = f"{tail['file']}.{tail['offset']}.{tail['sha256'][:12]}"
    saved = f"{REPAIRS}/{key}.bytes"
    _save_whole(out / saved, tail["_cut"])
    rec = {"id": f"R:{D}:{key}", "kind": "cut", "session": str(D), "file": tail["file"], "offset": tail["offset"],
           "bytes": tail["bytes"], "sha256": tail["sha256"], "torn_bytes": tail["torn_bytes"], "ids": tail["ids"],
           "sessions_cut": tail["sessions"], "saved": saved,
           "note": f"{tail['file']}: an incomplete session's rows ({len(tail['ids'])}) and torn bytes "
                   f"({tail['torn_bytes']}) from byte {tail['offset']} (a kill before the session file): never part of "
                   f"the record; cut, and the session's rows written again",
           **{k: stamp[k] for k in ("code_sha256", "written_utc")}}
    rec = _record_repair(out, rec)
    with open(p, "r+b") as fh:
        fh.truncate(tail["offset"])
        fh.flush()
        os.fsync(fh.fileno())
    return rec


class _Repr(reprlib.Repr):
    """reprlib's bounded repr, with a dict's keys in their own order (as repr writes them), not sorted."""

    def repr_dict(self, x, level):
        if not x:
            return "{}"
        if level <= 0:
            return "{" + self.fillvalue + "}"
        pieces = [f"{self.repr1(k, level - 1)}: {self.repr1(v, level - 1)}"
                  for k, v in itertools.islice(x.items(), self.maxdict)]
        return "{" + ", ".join(pieces + ([self.fillvalue] if len(x) > self.maxdict else [])) + "}"


_REPR = _Repr(maxlevel=4, maxtuple=10, maxlist=10, maxarray=10, maxdict=10, maxset=10, maxfrozenset=10, maxdeque=10,
              maxstring=200, maxlong=200, maxother=200)


def _short(x, n: int = 80) -> str:
    """A short repr for a refusal (never raises). Bounded work (round 8, E): reprlib writes at most 4 levels and 10
    items a level, so a value nested past Python's recursion limit, or one whose items share references (a value
    whose full repr would be astronomically long), is cut, never written whole."""
    try:
        s = _REPR.repr(x)
    except Exception:                               # noqa: BLE001 - any object's repr, a huge int's included
        s = object.__repr__(x)
    return s if len(s) <= n else s[:n] + "..."


def _text(x) -> str:
    """``x`` itself when it is a string, else its short repr."""
    return x if isinstance(x, str) else _short(x)


def _price(x) -> bool:
    """A finite number > 0 (not a bool)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x)) and x > 0
    except OverflowError:
        return False


_CONTAINERS = (dict, list, tuple)


def _items(y):
    return y.values() if isinstance(y, dict) else y


def _height(x, cap: int) -> int:
    """How many levels ``x`` nests dicts, lists and tuples (0 for any other value; a container holding no container is
    one level), capped at ``cap``; a container met again on its own path (a cycle) counts as ``cap``. Iterative (an
    explicit stack), each distinct container walked once (heights memoized by id(): shared references are not walked
    again), and it stops as soon as the height reaches ``cap`` (round 9, D; review finding R8V-1, lens diff)."""
    if not isinstance(x, _CONTAINERS):
        return 0
    if cap <= 1:
        return cap
    memo: dict = {}
    path = {id(x)}
    stack = [[x, iter(_items(x)), 1]]
    while stack:
        fr = stack[-1]
        for c in fr[1]:
            if not isinstance(c, _CONTAINERS):
                continue
            k = id(c)
            if k in path:                           # a cycle: deeper than any bound
                return cap
            h = memo.get(k)
            if h is None:                           # walked once, then remembered
                path.add(k)
                stack.append([c, iter(_items(c)), 1])
                if len(stack) >= cap:
                    return cap
                break
            if h + 1 > fr[2]:
                fr[2] = h + 1
                if len(stack) - 1 + fr[2] >= cap:
                    return cap
        else:
            stack.pop()
            path.discard(id(fr[0]))
            memo[id(fr[0])] = fr[2]
            if stack and fr[2] + 1 > stack[-1][2]:
                stack[-1][2] = fr[2] + 1
                if len(stack) - 1 + stack[-1][2] >= cap:
                    return cap
    return min(memo[id(x)], cap)


def nests_deeper(x, n: int = MAX_NEST) -> bool:
    """Whether ``x`` nests objects and lists (dicts, lists, tuples) more than ``n`` levels deep: {"note": "x"} is one
    level, {"note": ["x"]} two. Counted with an explicit stack, so it never recurses and never raises at any depth, and
    it stops as soon as a path is deeper than ``n``. Review finding VC7-1: the read lists every correction's fields in
    its result, which protocol.jsonable and json.dumps(indent=1) write by recursion, one Python frame per level, so
    fields about 1,000 levels deep (which json's C encoder and decoder handle) stopped the read after its start record,
    on every rerun. Round 9 (D; review finding R8V-1, lens diff): each distinct container is walked once (``_height``:
    heights memoized by id()), so the work is linear in the distinct containers and their items, a value whose items
    share references included, and a structure that contains itself (a container on its own path) is deeper than any
    ``n``. For a tree (any parsed JSON) the answer is round 8's."""
    return _height(x, n + 1) > n


def holds_more(x, n: int = MAX_VALUES) -> bool:
    """Whether ``x`` holds more than ``n`` values (each item of a dict, list or tuple, nested ones included, counts
    one). Iterative, and it stops once the count passes ``n``, so its work is bounded whatever ``x`` is (a structure
    whose items share references, which json.dumps and repr would write out in full, included; round 8, E)."""
    stack, seen = [x], 0
    while stack:
        y = stack.pop()
        if isinstance(y, (dict, list, tuple)):
            seen += len(y)
            if seen > n:
                return True
            stack.extend(y.values() if isinstance(y, dict) else y)
    return False


def _tree(x) -> bool:
    """Whether no dict, list or tuple is reached twice in ``x`` (no shared reference and no cycle): parsed JSON is
    always a tree. Iterative; it stops at the first container reached again (round 9, D)."""
    seen, stack = set(), [x]
    while stack:
        y = stack.pop()
        if isinstance(y, _CONTAINERS):
            if id(y) in seen:
                return False
            seen.add(id(y))
            stack.extend(_items(y))
    return True


SHARED_TEXT = ("(a value with shared references or a cycle, holding more than 10000 values written out: not written; "
               "record content is parsed JSON, which has none)")


def _json_text(x) -> str:
    """``x``'s JSON text cut to 4,000 characters, or a fallback when json cannot write it (never raises). Round 9 (D):
    a value holding more than MAX_VALUES values written out that is not a tree (shared references, which json.dumps
    writes out in full, or a cycle) is SHARED_TEXT, so the work stays bounded; a tree is written as before."""
    try:
        if holds_more(x) and not _tree(x):
            return SHARED_TEXT
        return json.dumps(x, default=str)[:4000]
    except Exception:                               # noqa: BLE001 - deeper than json's C limit, or circular
        return "(nests too deep for json to write)"


def _scan(x, n: int, finite: bool) -> tuple[dict, bool]:
    """One walk of the distinct dicts, lists and tuples of ``x`` (an explicit stack; each container walked once,
    memoized by id()): ({id: (height capped at n + 1, values written out capped at MAX_VALUES + 1, whether a float that
    is not finite is reachable, with ``finite``)}, whether ``x`` is a tree: no container reached twice). A container
    met again on its own path (a cycle) counts n + 1 levels and MAX_VALUES + 1 values (round 9, D)."""
    memo: dict = {}
    tree = True
    if not isinstance(x, _CONTAINERS):
        return memo, tree
    cap_h, cap_v = n + 1, MAX_VALUES + 1
    path = {id(x)}
    stack = [[x, iter(_items(x)), 1, len(x), False]]
    while stack:
        fr = stack[-1]
        pushed = False
        for c in fr[1]:
            if isinstance(c, _CONTAINERS):
                k = id(c)
                if k in memo:                       # a shared reference
                    tree = False
                    h, v, b = memo[k]
                elif k in path:                     # a cycle
                    tree = False
                    h, v, b = cap_h, cap_v, False
                else:
                    path.add(k)
                    stack.append([c, iter(_items(c)), 1, len(c), False])
                    pushed = True
                    break
                fr[2] = max(fr[2], min(h + 1, cap_h))
                fr[3] = min(fr[3] + v, cap_v)
                fr[4] = fr[4] or b
            elif finite and isinstance(c, float) and not math.isfinite(c):
                fr[4] = True
        if pushed:
            continue
        stack.pop()
        path.discard(id(fr[0]))
        memo[id(fr[0])] = (fr[2], min(fr[3], cap_v), fr[4])
        if stack:
            up = stack[-1]
            up[2] = max(up[2], min(fr[2] + 1, cap_h))
            up[3] = min(up[3] + fr[3], cap_v)
            up[4] = up[4] or fr[4]
    return memo, tree


def bounded(x, n: int = GUARD_NEST, finite: bool = False):
    """``x`` with every dict, list or tuple nested ``n`` levels down (``nests_deeper``'s count) replaced by its JSON
    text (``_json_text``) and, with ``finite``, every float that is not finite replaced by None; ``x`` itself, the same
    object, when there is none (so what is written from it is byte for byte what it was). Iterative: it never recurses.
    Round 8, A (review findings VC7-1, V7-4): the read's result and a session file are written by recursion
    (protocol.jsonable, json.dumps with indent), which Python's recursion limit stops about 1,000 levels down; record
    content (a row written by hand) can nest deeper. Round 9 (D; review finding R8V-1, lens diff; this corrects round
    8's "terminates on a structure that contains itself", which held for a single self-reference only): one walk of the
    distinct containers decides (``_scan``: heights memoized by id(), so the work is linear in the distinct containers
    and their items, whatever references they share). A tree (parsed JSON, and the read's result) is rebuilt as round
    8 rebuilt it, so the output for a tree is unchanged. A value that is not a tree (shared references or a cycle,
    which no caller passes) is rebuilt with each container written out at its first occurrence only: every later
    occurrence, a container met on its own path, and a container ``n`` levels down are each written as its JSON text
    (``_json_text``: SHARED_TEXT for one that is not a tree and holds more than MAX_VALUES values written out). The
    result is then a tree whose size is bounded by the distinct containers."""
    if not isinstance(x, _CONTAINERS):
        return None if finite and isinstance(x, float) and not math.isfinite(x) else x
    memo, tree = _scan(x, n, finite)
    h, _, bad = memo[id(x)]
    if h <= n and not bad:
        return x
    root: list = [None]
    todo = [(root, 0, x, 0)]
    if tree:                                        # round 8's rebuild, unchanged
        while todo:
            parent, key, y, d = todo.pop()
            if isinstance(y, (dict, list, tuple)):
                if d >= n:
                    parent[key] = _json_text(y)
                    continue
                if isinstance(y, dict):
                    c: dict | list = dict.fromkeys(y)
                    todo.extend((c, k, v, d + 1) for k, v in y.items())
                else:
                    c = [None] * len(y)
                    todo.extend((c, i, v, d + 1) for i, v in enumerate(y))
                parent[key] = c
            else:
                parent[key] = None if finite and isinstance(y, float) and not math.isfinite(y) else y
        return root[0]
    texts: dict = {}
    built: set = set()
    while todo:
        parent, key, y, d = todo.pop()
        if isinstance(y, _CONTAINERS):
            k = id(y)
            if d >= n or k in built:                # a later occurrence, a cycle, or n levels down: its text
                if k not in texts:
                    texts[k] = _json_text(y)
                parent[key] = texts[k]
                continue
            built.add(k)
            if isinstance(y, dict):
                c = dict.fromkeys(y)
                todo.extend((c, kk, v, d + 1) for kk, v in y.items())
            else:
                c = [None] * len(y)
                todo.extend((c, i, v, d + 1) for i, v in enumerate(y))
            parent[key] = c
        else:
            parent[key] = None if finite and isinstance(y, float) and not math.isfinite(y) else y
    return root[0]


def correction_problems(name: str, fields) -> list[str]:
    """Why ``fields`` cannot correct a row of ``name``.jsonl; empty when it can (round 7, A; review findings VC6-1,
    VC6-2, VD6-1). Pure (no I/O) and never raises: ``correct`` applies it before it writes a row, ``corrected`` before
    the tracker applies one, and the read reports it (cw_read.corrections).
    - ``name`` is one of the five files or crash_repairs (IDENTITY_KEYS);
    - ``fields`` is a non-empty dict whose keys are strings and which json.dumps(allow_nan=False) writes, holding at
      most MAX_VALUES values (``holds_more``, round 8, E: bounded work) and nesting objects and lists at most
      MAX_NEST levels deep (``nests_deeper``; review finding VC7-1: the read lists every correction's fields, and
      writes its result by recursion);
    - it names no key identifying the row or recording its provenance (IDENTITY_KEYS[name]: id, corrects, fields,
      ticket_id, variant, ticker, signal_date, code_sha256, written_utc, data_through, late, and the file's own);
    - for fills, it names only FILL_FIELDS: status exactly "not entered" (a drop; "entered" is refused: a drop is
      final), open_adj and open_raw a finite number > 0 or null, note and reason a string or null. (A fill's date,
      exit_planned and ticket are not corrected: a moved entry or exit, or another ticket, would make the tracker hold,
      mark and exit a position no order made; review findings VC6-2, VD6-1.)
    Round 8 (review findings VC7-4, R7A-1): it never raises for any Python value of ``name`` and ``fields`` (a list or
    a dict for ``name``, NaN, huge integers, an object whose __eq__ or __hash__ raises, a container whose iteration
    raises): such a value is a problem. The depth is checked before json.dumps, which itself recurses."""
    try:
        return _problems(name, fields)
    except Exception as exc:                        # noqa: BLE001 - an argument whose own methods raise (E)
        return [f"the file name or the fields cannot be read ({_short(type(exc).__name__, 60)}): name one of "
                f"{list(IDENTITY_KEYS)} as a string, and give the fields as a JSON object"]


def _problems(name, fields) -> list[str]:
    if not isinstance(name, str) or name not in IDENTITY_KEYS:      # a list or a dict is never looked up (E)
        return [f"{_short(name)} is not a file a correction can cite (one of {list(IDENTITY_KEYS)})"]
    if not isinstance(fields, dict) or not fields:
        return [f"fields must be a non-empty JSON object (a dict of the fields it replaces), not {_short(fields)}"]
    keys = [k for k in fields if not isinstance(k, str)]
    if keys:
        return [f"every key of fields must be a string, not {_short(keys)}"]
    if holds_more(fields):                          # E: bounded work for whatever follows
        return [f"fields must hold at most {MAX_VALUES} values (a correction replaces a few fields of one row)"]
    if nests_deeper(fields):                        # VC7-1: before json.dumps, which recurses
        return [f"fields must nest objects and lists at most {MAX_NEST} levels deep (the read lists every correction's "
                f"fields and writes its result by recursion)"]
    try:
        json.dumps(fields, allow_nan=False)
    except Exception as exc:                        # noqa: BLE001 - whatever json cannot write
        return [f"fields must be JSON that json.dumps(allow_nan=False) writes ({_short(exc, 120)})"]
    out = []
    ident = sorted(k for k in fields if k in IDENTITY_KEYS[name])
    if ident:
        out.append(f"{ident} identify the row or record its provenance, which no correction replaces")
    if name == "fills":
        other = sorted(k for k in fields if k not in FILL_FIELDS and k not in IDENTITY_KEYS[name])
        if other:
            out.append(f"{other}: a fills correction names only {list(FILL_FIELDS)} (a fill's date, exit_planned and "
                       f"ticket are never corrected)")
        if "status" in fields and fields["status"] != DROP:
            out.append(f"status {_short(fields['status'])}: a fills correction's status is exactly {DROP!r} (a drop, "
                       f"final; a fill is never corrected to entered)")
        for k in ("open_adj", "open_raw"):
            if k in fields and fields[k] is not None and not _price(fields[k]):
                out.append(f"{k} {_short(fields[k])}: a finite number > 0, or null")
        for k in ("note", "reason"):
            if k in fields and fields[k] is not None and not isinstance(fields[k], str):
                out.append(f"{k} {_short(fields[k])}: a string, or null")
    return out


def correct(out: Path, name: str, original_id: str, fields: dict, reason: str, now=None) -> dict:
    """A correction: a new row citing the original, {id C:<original id>:<k>, corrects, fields, reason, code_sha256,
    written_utc}, k the first not yet used (a second and a third correction apply in file order). Nothing is rewritten or
    deleted. It holds the run lock for its whole run (review finding V4C-2: a correction racing a tracker run could
    follow that run's provisional rows, and every rerun would then refuse).

    What a correction does (review finding VC5-1; round 7, A: review findings VC6-1, VC6-2, VD6-1). It annotates the
    record, with one exception the tracker applies from its next run on: a fills correction (``corrected``, in
    ``positions`` and ``session``).
    - fills: ``fields`` names only status, note, reason, open_adj and open_raw (FILL_FIELDS). status is exactly "not
      entered": a drop (the order was never filled), final. A dropped fill's position is no longer held from the next
      run on: no mark, closing ticket or exit is written for it; a closing ticket already written stays, and no exit
      follows it; a later cohort that selects its name buys it (so a roll that would have closed it is a buy, with no
      position to close). Its ticket stays filled (never filled again). Rows written before the drop stay as written.
      open_adj, open_raw, note and reason replace the fill's values, which no later row reads.
    - tickets, marks, exits, divergences and crash_repairs: an annotation. No reader of the tracker applies it, every
      reader skips it, and the tracker writes what it would have written without it.
    The read applies none and lists every correction row (cw_read.corrections: whether the original exists, whether
    the tracker applies the row, and ``correction_problems`` for a row it skips).

    Refusals, each writing nothing and naming the step:
    - ``fields`` that ``correction_problems`` refuses (not a non-empty JSON object; a key that identifies the row or
      records its provenance; for fills a key outside FILL_FIELDS or a value of the wrong kind), a ``reason`` that is
      not a non-empty string, a file other than the five and crash_repairs: write a correction that passes;
    - an id not in the file; a correction row's id: cite the original's id (its corrections apply in file order);
    - a drop of a fill whose status, corrections applied, is already "not entered" (nothing to drop; annotate it with
      a note), or whose position's exit is recorded (it was held and sold: annotate it with a note instead);
    - another run holding the run lock: wait until it ends, then rerun;
    - an incomplete session's rows in any of the five files (a kill during a tracker session): run the tracker first
      (its rerun of that session cuts them), then append the correction;
    - a torn last line in any of the five files, or in crash_repairs.jsonl for a correction of it, with no session's
      rows pending (a kill while a row was written, e.g. inside an earlier correction; a tracker run with nothing to
      process leaves it): the tracker's next session run (after the next close) records and cuts it; append the
      correction after that run (review finding VC6-3).
    Round 8 (review findings VC7-3, VC7-4, R7A-1): an original_id that is not a string refuses before the run lock is
    taken; the row's k is the first that no row of the file uses as C:<original id>:<k> (a row written by hand may
    hold one), and a row that was not written (a row with its id already there) refuses, naming the id. correct()
    raises only Refused, whatever its arguments (an object whose own methods raise included), and then writes nothing.
    Every line of the five files and crash_repairs.jsonl is parsed first (``check_rows``): a damaged line refuses."""
    try:
        name, original_id, fields, reason = _correction_args(name, original_id, fields, reason)
    except cw_lock.Refused:
        raise
    except Exception as exc:                        # noqa: BLE001 - an argument whose own methods raise (E)
        raise cw_lock.Refused(f"a correction's arguments cannot be read ({_short(type(exc).__name__, 60)}): pass the "
                              f"file, the original row's id and the reason as strings and the fields as a JSON object "
                              f"(nothing was written)") from None
    with cw_lock.run_lock("a correction"):
        check_rows(out)                                 # a damaged line refuses (round 8, C)
        rows = read_rows(out, name)
        orig = next((r for r in rows if "corrects" not in r and r["id"] == original_id), None)
        if orig is None:
            corr = next((r for r in rows if "corrects" in r and isinstance(r["id"], str) and r["id"] == original_id),
                        None)
            if corr is not None:                        # VC5-1: corrections cite the original row only
                c = _text(corr["corrects"])
                raise cw_lock.Refused(f"{original_id} is a correction row (it corrects {c}): a correction cites the "
                                      f"original's id; cite {c} (its corrections apply in file order), nothing was "
                                      f"written")
            raise cw_lock.Refused(f"{original_id} is not in {name}.jsonl: cite a row of the file (nothing was written)")
        done = done_sessions(out)
        tails = {k: t for k in FILES if (t := provisional_tail(out, k, done)) is not None}
        busy = [t["file"] for t in tails.values() if t["ids"]]
        if busy:
            sessions = sorted({d for t in tails.values() for d in t["sessions"]})
            raise cw_lock.Refused(f"{busy} hold an incomplete session's rows (session {sessions}: a kill before its "
                                  f"session file): run the tracker first (its rerun of that session cuts them), then "
                                  f"append the correction (nothing was written)")
        torn = [t for t in tails.values() if t["torn_bytes"]]
        if name == REPAIRS and (tr := torn_tail(out, REPAIRS)) is not None:
            torn.append({"file": tr["file"], "offset": tr["offset"], "torn_bytes": tr["bytes"]})
        if torn:
            raise cw_lock.Refused(f"{[(t['file'], t['torn_bytes'], t['offset']) for t in torn]} (file, bytes, offset) end "
                                  f"in a torn last line (a kill while a row was written, e.g. inside an earlier "
                                  f"correction), never part of the record, and no session's rows are pending: the "
                                  f"tracker's next session run (after the next close) records and cuts it "
                                  f"(crash_repairs.jsonl; a tracker run with nothing to process leaves it); append the "
                                  f"correction after that run (nothing was written)")
        if name == "fills" and "status" in fields:      # a drop (round 7, A)
            eff = next(f for f in corrected(rows) if f["id"] == original_id)
            if eff.get("status") != "entered":
                raise cw_lock.Refused(f"{original_id}'s status, its corrections applied, is {_short(eff.get('status'))}: "
                                      f"there is no position to drop; annotate it with a note (fields "
                                      f"{{'note': ...}}) instead (nothing was written)")
            ex = [x["id"] for x in read_rows(out, "exits") if "corrects" not in x
                  and x.get("ticket_id") == orig.get("ticket_id")]
            if ex:
                raise cw_lock.Refused(f"{original_id}: its exit is recorded ({ex[0]}): the position was held and sold, "
                                      f"so it cannot be dropped; annotate it with a note instead (fields "
                                      f"{{'note': ...}}), nothing was written")
        used = _str_ids(rows, corrections=True)         # VC7-3: the first k no row uses
        k = 1
        while f"C:{original_id}:{k}" in used:
            k += 1
        row = {"id": f"C:{original_id}:{k}", "corrects": original_id, "fields": fields, "reason": reason,
               "code_sha256": code_sha256(), "written_utc": iso(now or livecal.now_utc())}
        if append_rows(out, name, [row]) != 1:
            raise cw_lock.Refused(f"the correction {row['id']} was not written ({name}.jsonl holds a row with that id): "
                                  f"nothing was written; rerun (the next k is chosen)")
        return row


def _correction_args(name, original_id, fields, reason) -> tuple:
    """``correct``'s arguments checked and made plain (round 8, E): the declared refusal for any that fails, before the
    run lock is taken; otherwise exact strings and the fields as JSON values (a JSON round trip)."""
    problems = correction_problems(name, fields)
    if not isinstance(original_id, str):            # VC7-3: refused before the run lock is taken
        problems.append(f"original_id {_short(original_id)}: the id of the row it corrects, a string")
    if not isinstance(reason, str) or not str.__str__(reason).strip():
        problems.append(f"reason {_short(reason)}: a non-empty string (why the row is corrected)")
    if problems:
        oid = str.__str__(original_id) if isinstance(original_id, str) else _short(original_id)
        nm = str.__str__(name) if isinstance(name, str) else _short(name)
        raise cw_lock.Refused(f"a correction of {oid} in {nm}.jsonl cannot be written: {'; '.join(problems)}: write "
                              f"one that passes (correct()'s docstring), nothing was written")
    fields = json.loads(json.dumps(fields, allow_nan=False))
    if correction_problems(name, fields):           # as written (a str subclass made plain changes nothing here)
        raise cw_lock.Refused(f"a correction's fields change when written as JSON: {correction_problems(name, fields)}: "
                              f"write plain JSON values, nothing was written")
    return str.__str__(name), str.__str__(original_id), fields, str.__str__(reason)


def corrected(rows: list[dict], name: str = "fills") -> list[dict]:
    """The original rows with their corrections applied, in file order (a correction row cites the original's id and
    lists the fields it replaces). Never raises (round 7, A; review findings VC6-1, VC6-2, VD6-1): a correction row is
    applied, all of its fields, only when it cites an original row of ``rows`` by its id and its fields pass
    ``correction_problems`` for ``name``; any other correction row (one written by hand, or by an earlier correct()
    that did not check) is skipped, and the read lists it with applied_by_tracker false."""
    orig = {}
    for r in rows:                      # the original rows; one whose id is not a string (a hand edit) is kept as is
        if "corrects" not in r:
            orig[r.get("id") if isinstance(r.get("id"), str) else ("an id that is not a string", len(orig))] = dict(r)
    for r in rows:
        c = r.get("corrects") if "corrects" in r else None
        if isinstance(c, str) and c in orig and not correction_problems(name, r.get("fields")):
            orig[c].update(r["fields"])
    return list(orig.values())


def _f(x, nd: int = 6):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


def _full(x):
    """A float at full precision for JSON (exact round trip), None for a missing value."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


@dataclass
class Position:
    variant: str
    signal_date: pd.Timestamp
    ticker: str
    entry: pd.Timestamp
    beta: float
    shares: int | None
    tag: str
    ticket_id: str
    exit_planned: pd.Timestamp | None = None     # the exit open planned at the fill (on that run's calendar)
    tier: int = 0
    slot: int | None = None                      # its cohort's schedule slot

    @property
    def H(self) -> int:
        return cw.VARIANTS[self.variant]


def ticket_slot(t: dict, plan: Plan | None = None) -> int | None:
    """A buy or roll ticket's schedule slot: the one it records; for a ticket without one, the slot nearest
    its signal date on ``plan``'s calendar."""
    if t.get("slot") is not None:
        return int(t["slot"])
    return plan.slot_of(t["signal_date"]) if plan is not None else None


def written(t: dict) -> pd.Timestamp:
    """The close a ticket was written at (its data_through; the signal date for a row without one)."""
    return pd.Timestamp(t.get("data_through") or t["signal_date"])


def _position(t: dict, entry, exit_planned, plan: Plan | None = None) -> Position:
    return Position(t["variant"], pd.Timestamp(t["signal_date"]), t["ticker"], pd.Timestamp(entry),
                    float(t["inputs"]["beta"]), int(t["shares"]) if t.get("shares") is not None else None,
                    t["sample"], t["id"], pd.Timestamp(exit_planned) if exit_planned else None, int(t.get("tier", 0)),
                    ticket_slot(t, plan))


def positions(out: Path, plan: Plan | None = None, done: set | None = None) -> list[Position]:
    """The tracker's entered positions, from its own tickets and fills (final rows only: an incomplete session's are
    provisional; corrections applied)."""
    done = done_sessions(out) if done is None else done
    tickets = {r["id"]: r for r in final_rows(out, "tickets", done)
               if "corrects" not in r and r.get("action") in ("buy", "roll")}         # originals only (round 8, C)
    return [_position(tickets[f["ticket_id"]], f["date"], f.get("exit_planned"), plan)
            for f in corrected(final_rows(out, "fills", done))
            if f.get("status") == "entered" and f.get("ticket_id") in tickets]


def read_doc(p: Path) -> dict:
    """A read's result file. The read writes it whole (temporary file, fsync, exclusive link), so one that is empty
    or not a complete JSON object was never a result (a kill while an earlier version wrote it in place, or damage):
    a declared refusal naming the file and the operator's step, never a traceback (review finding V3C-1)."""
    try:
        doc = json.loads(p.read_bytes())
    except (ValueError, RecursionError):            # RecursionError: nested deeper than json reads (round 8, A)
        doc = None
    if not isinstance(doc, dict):
        raise cw_lock.Refused(f"{p} is empty or not a complete read result (never a result: a kill while it was "
                              f"written, or damage): move it aside, keeping it (e.g. to {PARTIAL_PREFIX}{p.name}); "
                              f"restore it from data/raw/cw_reads/{p.name} if that copy's SHA-256 is the one the read "
                              f"marker's completion record gives, otherwise rerun the read with --rerun-reason; then "
                              f"rerun the tracker")
    return doc


def reads() -> list[tuple[Path, dict]]:
    """Every read result in READS, in name (time) order, each checked whole (``read_doc``)."""
    return [(p, read_doc(p)) for p in (sorted(READS.glob("read_*.json")) if READS.exists() else [])]


def stopped(out: Path) -> str | None:
    """Why the tracker issues no new tickets: the interim harm stop, or a read's closing consequence."""
    for s in session_records(out):
        if (s.get("interim") or {}).get("decision") == "stop for harm":
            return f"interim harm stop at {s['date']}"
    for p, r in reads():
        if (r.get("consequence") or {}).get("tracker") == "stops issuing tickets":
            return f"read {p.name}: {r['consequence']['outcome']}"
    return None


def tier_in_force(D) -> dict:
    """The tier of a CW1 cohort signalled at the close of D: 1 if the latest completed read's consequence is
    Tier 1 and the read finished before that close (CW.md 6.7: Tier 1 for cohorts signalled after the read;
    earlier positions stay paper), else 0. CW2 is never claimed and stays at Tier 0. Sizing a Tier 1 ticket is
    the operational step LOG.md declares."""
    found = reads()
    if not found:
        return {"tier": 0}
    p, r = found[-1]
    done = r.get("completed_utc") or (r.get("start") or {}).get("time_utc")
    if (r.get("consequence") or {}).get("tier") == 1 and done and livecal.close_utc(D) > livecal.utc(done):
        return {"tier": 1, "read": p.name, "IR_post": (r.get("IR_post") or {}).get("IR_post"),
                "sizing": "operational step outside the locked code (research/trading/long/LOG.md, CW.md section 7)"}
    return {"tier": 0}


def _session_doc(path: Path) -> dict | None:
    """A session file's record; None when it is empty or not a complete JSON object for its date (what a kill left
    while an earlier version wrote it in place: never a record)."""
    try:
        doc = json.loads(path.read_bytes())
    except (ValueError, RecursionError):            # RecursionError: nested deeper than json reads (round 8, A)
        return None
    return doc if isinstance(doc, dict) and doc.get("date") == path.name[len("session_"):-len(".json")] else None


def _slot_damage(x, k: str) -> str | None:
    """Why a session file's slot record ``x`` (field ``k``) is not the tracker's: {"index": an integer, "status": a
    string, ...}, as every version writes it (slots_done takes int(index) and compares the status)."""
    if not isinstance(x, dict):
        return f"field {k} is {_kind(x)}, not an object"
    why = _form_damage(x, (("index", "integer", True), ("status", "string", True)), None)
    return f"field {k}.{why[len('field '):]}" if why else None


def session_damage(doc: dict) -> str | None:
    """Why a complete session file's record (``_session_doc``: a JSON object whose date is its file's) is not one the
    tracker writes; None when it is (round 9, C; review findings R8V-3, R8V-1). The fields its readers use (stopped,
    slots_done, load_pin, recorded_closes, the session's processed dates and slots; the read's harm_stop, tracker_code
    and pin_chain_report), in the kinds every tracker version writes: date an ISO date; interim absent, null or an
    object with a string decision; slot absent, null or an object with an integer index and a string status;
    late_slots absent, null or a list of such objects; pinned_closes absent, null or an object with a string sha256;
    raw_closes and schedule_closes absent, null or an object whose raw_close is an object of numbers or nulls.
    Every other field is free (the read takes code_sha256, code and lock_sha256 as found, round 8, A)."""
    if not _day(doc.get("date")):
        return f"field date is {_kind(doc.get('date'))}, not an ISO date (YYYY-MM-DD)"
    it = doc.get("interim")
    if it is not None:
        if not isinstance(it, dict):
            return f"field interim is {_kind(it)}, not an object or null"
        if not isinstance(it.get("decision"), str):
            return f"field interim.decision is {_kind(it.get('decision'))}, not a string"
    if doc.get("slot") is not None:
        why = _slot_damage(doc["slot"], "slot")
        if why:
            return why
    ls = doc.get("late_slots")
    if ls is not None:
        if not isinstance(ls, list):
            return f"field late_slots is {_kind(ls)}, not a list or null"
        for n, x in enumerate(ls):
            why = _slot_damage(x, f"late_slots[{n}]")
            if why:
                return why
    pc = doc.get("pinned_closes")
    if pc is not None:
        if not isinstance(pc, dict):
            return f"field pinned_closes is {_kind(pc)}, not an object or null"
        if not isinstance(pc.get("sha256"), str):
            return f"field pinned_closes.sha256 is {_kind(pc.get('sha256'))}, not a string"
    for k in ("raw_closes", "schedule_closes"):
        v = doc.get(k)
        if v is None:
            continue
        if not isinstance(v, dict):
            return f"field {k} is {_kind(v)}, not an object or null"
        rc = v.get("raw_close")
        if not isinstance(rc, dict):
            return f"field {k}.raw_close is {_kind(rc)}, not an object"
        for tk, c in rc.items():
            if c is not None and not _number(c):
                return f"field {k}.raw_close.{_short(tk, 40)} is {_kind(c)}, not a number or null"
    return None


SESSION_DAMAGED = ("{p} is not a session record the tracker writes ({why}); it is a complete JSON object, so it is not "
                   "what a kill leaves (a real run moves an empty or partial session file aside): the file is damaged (a "
                   "hand edit, or damage): restore {f} from a copy taken before it, then rerun")


def _check_session(p: Path, doc: dict) -> dict:
    why = session_damage(doc)
    if why:
        raise cw_lock.Refused(SESSION_DAMAGED.format(p=p, why=why, f=p.name))
    return doc


def session_records(out: Path) -> list[dict]:
    """The session files, in date order. One that is empty or partial refuses (``repair`` moves it aside first in a
    real run). Round 9 (C): one whose field a reader uses is missing or of the wrong kind (``session_damage``) refuses
    as damaged, naming the file, the field and the step, so every reader of the session files (stopped, slots_done,
    load_pin, recorded_closes, the read) refuses as declared, never with a traceback."""
    recs = []
    for p in sorted(out.glob("session_*.json")) if out.exists() else []:
        doc = _session_doc(p)
        if doc is None:
            raise cw_lock.Refused(f"{p} is empty or not a complete session record (a kill while an earlier version "
                                  f"wrote it): a real tracker run moves it aside and processes {p.name[8:-5]} again")
        recs.append(_check_session(p, doc))
    return recs


def slots_done(records: list[dict], plan: Plan) -> dict:
    """The schedule slots the tracker processed, {k: {"date", "status"}} (the first processing wins): each
    session processed as a schedule day (its "slot"), and each slot issued late ("late_slots"). A record
    without a slot field (an earlier version) counts by its schedule day. A restored schedule day's record
    ("already processed on <day>") only points back to the processing that holds the slot, so it is skipped
    (review finding V2-2/F3: by date it would sort first and hide the slot from the revision check)."""
    done: dict = {}
    for s in records:
        if "slot" in s:
            if s["slot"] is not None and not str(s["slot"].get("status") or "").startswith("already processed"):
                done.setdefault(int(s["slot"]["index"]), {"date": s["date"], "status": s["slot"].get("status")})
        elif s.get("schedule_day") and s.get("tracking"):
            done.setdefault(plan.slot_of(s["date"]), {"date": s["date"],
                                                      "status": "stopped" if s.get("stopped") else "issued"})
        for x in s.get("late_slots") or []:
            done.setdefault(int(x["index"]), {"date": s["date"], "status": x.get("status")})
    return done


# ------------------------------------------------------------------------------------------ recorded closes

def pin_doc(data: Data, track_from) -> dict:
    """The pinned closes: every name's raw close on every session from the anchor through the last session
    before ``track_from``, as ``data`` give them (full precision; null where there is none)."""
    close = data.prices.close if data.prices.close is not None else data.prices.adj_close
    d = close.index[(close.index >= cw.ANCHOR) & (close.index < pd.Timestamp(track_from))]
    c = close.loc[d].reindex(columns=universe.tickers()).to_numpy(float)
    return {"what": "every name's raw close on every session from the anchor through the last session before the "
                    "tracker's start, as the tracker's first run read them (research/trading/long/cw_paper.py; the "
                    "$5 floor of those sessions uses them: review findings N2, R2). Written once; never rewritten.",
            "anchor": str(cw.ANCHOR.date()), "track_from": str(pd.Timestamp(track_from).date()),
            "first": str(d[0].date()) if len(d) else None, "last": str(d[-1].date()) if len(d) else None,
            "n_sessions": int(len(d)), "source": data.source, "tickers": list(universe.tickers()),
            "dates": [str(x.date()) for x in d], "raw_close": [[_full(v) for v in row] for row in c]}


def pin_frame(doc: dict) -> pd.DataFrame:
    vals = np.array([[np.nan if v is None else float(v) for v in row] for row in doc["raw_close"]], float)
    vals = vals.reshape(len(doc["dates"]), len(doc["tickers"]))
    return pd.DataFrame(vals, index=pd.to_datetime(doc["dates"]), columns=doc["tickers"]).reindex(
        columns=universe.tickers())


def _pin_info(doc: dict, sha: str) -> dict:
    return {"file": PIN, "sha256": sha, "first": doc.get("first"), "last": doc.get("last"),
            "n_sessions": doc.get("n_sessions")}


def _pin_doc(path: Path) -> dict | None:
    """The pin's content; None when it is empty or not complete (what a kill left while an earlier version wrote
    it in place)."""
    try:
        doc = json.loads(path.read_bytes())
    except (ValueError, RecursionError):            # RecursionError: nested deeper than json reads (round 8, A)
        return None
    return doc if isinstance(doc, dict) and {"dates", "tickers", "raw_close"} <= set(doc) else None


def pin_damage(doc: dict) -> str | None:
    """Why a complete pin (``_pin_doc``: an object with dates, tickers and raw_close) is not one the tracker writes;
    None when it is (round 9, C). What ``pin_frame`` and ``recorded_closes`` use, in the kinds ``pin_doc`` writes in
    every tracker version: dates a list of distinct ISO dates; tickers a list of distinct strings; raw_close a list of
    one row per date, each a list of one number or null per ticker. Every other field is free."""
    dates, tickers, rc = doc.get("dates"), doc.get("tickers"), doc.get("raw_close")
    if not isinstance(dates, list):
        return f"field dates is {_kind(dates)}, not a list"
    for n, d in enumerate(dates):
        if not _day(d):
            return f"field dates[{n}] is {_kind(d)}, not an ISO date (YYYY-MM-DD)"
    if len(set(dates)) != len(dates):
        return "field dates holds a date twice"
    if not isinstance(tickers, list):
        return f"field tickers is {_kind(tickers)}, not a list"
    for n, t in enumerate(tickers):
        if not isinstance(t, str):
            return f"field tickers[{n}] is {_kind(t)}, not a string"
    if len(set(tickers)) != len(tickers):
        return "field tickers holds a ticker twice"
    if not isinstance(rc, list) or len(rc) != len(dates):
        return f"field raw_close is {_kind(rc)}, not a list of {len(dates)} rows (one per date)"
    for n, row in enumerate(rc):
        if not isinstance(row, list) or len(row) != len(tickers):
            return f"field raw_close[{n}] is {_kind(row)}, not a list of {len(tickers)} closes (one per ticker)"
        for m, v in enumerate(row):
            if v is not None and not _number(v):
                return f"field raw_close[{n}][{m}] is {_kind(v)}, not a number or null"
    return None


PIN_DAMAGED = ("{p} is not the pin the tracker writes ({why}): the file is damaged (a hand edit, or damage): restore "
               "{f} from a copy taken before it, then rerun. While no session file records the pin (before the "
               "tracker's first session file is written) it is not yet part of the record: moving it aside instead "
               "(keeping a copy) lets the next real run write it again")


def _check_pin(p: Path, doc: dict) -> dict:
    why = pin_damage(doc)
    if why:
        raise cw_lock.Refused(PIN_DAMAGED.format(p=p, why=why, f=p.name))
    return doc


def load_pin(out: Path) -> tuple[pd.DataFrame | None, dict | None]:
    """(closes, record) of the pinned closes in ``out``, checked against the SHA-256 the first session file
    records; (None, None) when there is no pin and no session file records one. A pin that is missing or
    changed after the first session file recorded it refuses. A pin no session file records yet is returned as it
    stands (``pinned`` decides whether the run keeps it). Round 9 (C): a complete pin whose dates, tickers or closes
    are of the wrong kind (``pin_damage``) refuses as damaged, naming the file, the field and the step."""
    path = out / PIN
    recs = session_records(out)
    want = (recs[0].get("pinned_closes") or {}).get("sha256") if recs else None
    if not path.exists():
        if want:
            raise cw_lock.Refused(f"{PIN} is missing from {out}, but the first session file records it ({want[:12]}...)")
        return None, None
    sha = _sha(path)
    if want is not None and sha != want:
        raise cw_lock.Refused(f"{PIN} in {out} is not the file the first session file records ({sha[:12]}... against "
                              f"{want[:12]}...): it is written once and never changed")
    doc = _pin_doc(path)
    if doc is None:                     # empty or partial, and no session file records a pin: never a record
        if want is not None:
            raise cw_lock.Refused(f"{PIN} in {out} is not a complete pin")
        return None, None
    return pin_frame(_check_pin(path, doc)), _pin_info(doc, sha)      # a field of the wrong kind refuses (round 9, C)


PIN_KINDS = ("pin_replaced", "pin_replacement_not_made")


def pin_chain(rows: list[dict], session: str | None = None) -> dict:
    """The pin's replacement records in crash_repairs.jsonl (``rows``: its rows) for ``session`` (every session by
    default), correction rows excepted, read as a write-ahead log (review finding VC5-2). A pin_replacement_not_made
    record cancels the pin_replaced record it cites (that replacement was recorded and never made: a kill between the
    record and os.replace, and a rerun whose data gave the pin already on disk); every other pin_replaced record is
    effective. Records in round 5's id format (R:<session>:pinned_closes.json.<old12>.<new12>, no sequence suffix) are
    read the same way: ids are never parsed. Returns {"records", "effective", "cancelled" (ids), "current": the last
    effective record's sha256_new (None without one), "mismatches": each effective record whose sha256 is not the
    previous effective record's sha256_new, and each cancellation citing no pin_replaced record}."""
    recs = [r for r in rows if "corrects" not in r and r.get("kind") in PIN_KINDS
            and (session is None or r.get("session") == session)]
    ids = {r.get("id") for r in recs if r.get("kind") == "pin_replaced"}
    cancelled = [r.get("cites") for r in recs if r.get("kind") == "pin_replacement_not_made"]
    eff = [r for r in recs if r.get("kind") == "pin_replaced" and r.get("id") not in set(cancelled)]
    mism = [{"id": b.get("id"), "sha256": b.get("sha256"), "previous": a.get("id"),
             "previous_sha256_new": a.get("sha256_new")}
            for a, b in zip(eff, eff[1:]) if b.get("sha256") != a.get("sha256_new")]
    mism += [{"id": r.get("id"), "cites": r.get("cites"), "note": "cites no pin_replaced record"}
             for r in recs if r.get("kind") == "pin_replacement_not_made" and r.get("cites") not in ids]
    return {"records": recs, "effective": eff, "cancelled": cancelled,
            "current": eff[-1].get("sha256_new") if eff else None, "mismatches": mism}


def pinned(data: Data, out: Path, plan: Plan, dry_run: bool = False, now=None,
           report: list | None = None) -> tuple[pd.DataFrame, dict]:
    """The pinned closes and their record. Once the first session file records the pin (its SHA-256), the pin is part
    of the record: later runs read and check it (``load_pin``), and nothing rewrites it. Until then the pin is the
    one this run's data give (``pin_doc``; review finding V4C-1, "the pin follows the rerun"): the tracker's first
    real run writes it, exclusive create; a pin left by a first run killed before its first session file is kept if
    its bytes are this run's, and otherwise replaced (``_replace_pin``: the old pin saved whole, the replacement
    recorded in crash_repairs.jsonl as kind pin_replaced, for the first session, whose file lists it; then the new
    pin written atomically), so the pin equals a clean first run's on this run's data. A dry run writes nothing.

    The records are a faithful write-ahead log (review finding VC5-2; ``pin_chain``): a new pin_replaced record is
    skipped only on an immediate retry (the latest effective record for this session has this run's old and new
    SHA-256: recorded, not yet made); otherwise one is appended, with round 5's id when no record has it, else that id
    with a sequence suffix (.<n>, the n-th pin record of the session), so a flip A->B->A->B over killed first runs
    records every replacement. When the latest effective record's replacement was never made (its sha256_new is not
    the pin on disk), a pin_replacement_not_made record citing it is appended first, also when the pin is kept (this
    run's data give the pin on disk). The chain then ends at the pin the first session file records.
    ``now``: the run's clock (the repair records' written_utc); ``report``: a list the planned or made records are
    appended to."""
    pin, info = load_pin(out)
    if session_records(out):
        if pin is None:
            raise cw_lock.Refused(f"{out} has session files but no {PIN}: a record written before the closes were "
                                  f"pinned")
        return pin, info
    doc = pin_doc(data, plan.track_from)
    text = json.dumps(doc, allow_nan=False) + "\n"
    new = text.encode()
    new_info = _pin_info(doc, hashlib.sha256(new).hexdigest())
    if pin is None:
        if not dry_run:
            write_new(out / PIN, text)                      # exclusive and whole
        return pin_frame(doc), new_info
    old = (out / PIN).read_bytes()
    dates = data.prices.dates[data.prices.dates >= pd.Timestamp(plan.track_from)]
    first = str((dates[0] if len(dates) else pd.Timestamp(plan.track_from)).date())
    old_sha, new_sha = hashlib.sha256(old).hexdigest(), new_info["sha256"]
    have = read_rows(out, REPAIRS)
    chain = pin_chain(have, first)
    eff, n = chain["effective"], len(chain["records"])
    stamp = {"code_sha256": code_sha256(), "written_utc": iso(now) if now is not None else None}
    retry = old != new and bool(eff) and eff[-1].get("sha256") == old_sha and eff[-1].get("sha256_new") == new_sha
    recs = []
    if not retry and eff and eff[-1].get("sha256_new") != old_sha:   # recorded, never made (VC5-2)
        n += 1
        recs.append({"id": f"{eff[-1]['id']}.not_made", "kind": "pin_replacement_not_made", "session": first,
                     "file": PIN, "cites": eff[-1]["id"], "sha256": old_sha,
                     "sha256_recorded_new": eff[-1].get("sha256_new"),
                     "note": f"the replacement {eff[-1]['id']} was recorded and never made (a kill after its record and "
                             f"before os.replace): {PIN} is still {old_sha[:12]}..., not "
                             f"{str(eff[-1].get('sha256_new'))[:12]}...; this record cancels it (review finding VC5-2)",
                     **stamp})
    if old != new and not retry:
        n += 1
        base = f"R:{first}:{PIN}.{old_sha[:12]}.{new_sha[:12]}"
        recs.append({"id": base if base not in _str_ids(have, corrections=True) else f"{base}.{n}", "kind": "pin_replaced",
                     "session": first, "file": PIN, "bytes": len(old), "sha256": old_sha, "sha256_new": new_sha,
                     "saved": f"{REPAIRS}/{PIN}.{old_sha[:12]}.bytes",
                     "note": f"{PIN} was written by a first run killed before its first session file (so it was never "
                             f"part of the record) and this run's data give other closes: the old pin is saved whole and "
                             f"replaced by this run's (review finding V4C-1)", **stamp})
    if report is not None:
        report.extend(recs)
    if old == new:                                          # the rerun's data give the same pin: kept
        if not dry_run:
            for r in recs:
                _record_repair(out, r)
        return pin, info
    if not dry_run:
        _replace_pin(out, old, new, recs)
    return pin_frame(doc), new_info


def _replace_pin(out: Path, old: bytes, new: bytes, recs: list[dict]) -> None:
    """Replace a pin no session file records yet (``pinned``): the old bytes are saved whole (``_save_whole``, kept if
    already saved: crash_repairs/pinned_closes.json.<sha256 prefix>.bytes), the records ``pinned`` decided on (none on
    an immediate retry) are appended to crash_repairs.jsonl (fsynced), and only then is the new pin written: a
    temporary file in the same directory (written, flushed, fsynced), os.replace onto the pin's name (atomic: a kill
    leaves the old pin or the new one, and at most a temporary the next real run removes), then the directory fsynced.
    Each step is repeatable, so a kill anywhere in it is repaired by the rerun (``pinned`` decides again from the
    records)."""
    _save_whole(out / f"{REPAIRS}/{PIN}.{hashlib.sha256(old).hexdigest()[:12]}.bytes", old)
    for r in recs:
        _record_repair(out, r)
    tmp = out / f"{TMP_PREFIX}{PIN}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "xb") as fh:
        fh.write(new)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out / PIN)
    _fsync_dir(out)


def recorded_closes(out: Path, pin: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every name's raw close as the tracker recorded it, dates x tickers (NaN where none): the pinned closes
    (the anchor through the session before the tracker's start, as its first run read them; checked) and each
    session file's raw closes (every session it processed, as they stood at that close; schedule_closes for a
    record without raw_closes). A session file's close wins on a date both hold."""
    if pin is None:
        pin, _ = load_pin(out)
    rows = {}
    for s in session_records(out):
        rc = (s.get("raw_closes") or {}).get("raw_close") or (s.get("schedule_closes") or {}).get("raw_close")
        if rc:
            rows[pd.Timestamp(s["date"])] = {k: (np.nan if v is None else float(v)) for k, v in rc.items()}
    sess = (pd.DataFrame.from_dict(rows, orient="index").reindex(columns=universe.tickers()).astype(float).sort_index()
            if rows else pd.DataFrame(columns=universe.tickers(), dtype=float))
    if pin is None or pin.empty:
        return sess
    pin = pin[~pin.index.isin(sess.index)]
    return pd.concat([pin, sess] if len(sess) else [pin]).sort_index().reindex(columns=universe.tickers())


def price_ok_as_recorded(rf: signals.RuleFeatures, rec: pd.DataFrame | None, close: pd.DataFrame | None = None):
    """(rf, differences): the $5 floor (price_ok) of each recorded session taken from the raw close the tracker
    recorded (or pinned), where it recorded a finite one; elsewhere the data's own. A vendor's 'Close' is
    re-scaled by every later split, so a level filter on today's data would use split information from after t
    (review findings F2, N2, R2); the floor enters the CW set on schedule days and ND1's block on every day. Each
    name-day where the recorded close and today's data fall on different sides of $5 is a difference (a
    correction of fact)."""
    if rec is None or rec.empty:
        return rf, []
    po = rf.price_ok
    r = rec.reindex(columns=po.columns).astype(float)
    r = r[r.index.isin(po.index)]                          # a date no longer a session (declared closed later)
    if r.empty:
        return rf, []
    fin = r.notna().to_numpy()
    want = (r >= PRICE_FLOOR).to_numpy()
    have = po.loc[r.index].to_numpy(bool)
    diffs = []
    for a, j in zip(*np.nonzero(fin & (want != have))):
        d, tk = r.index[a], po.columns[j]
        diffs.append({"date": str(d.date()), "ticker": tk, "recorded_close": _f(r.iat[a, j], 4),
                      "data_close": _f(close.at[d, tk], 4) if close is not None and tk in close.columns
                      and d in close.index else None,
                      "price_ok_recorded": bool(want[a, j]), "price_ok_data": bool(have[a, j])})
    po2 = po.copy()
    po2.loc[r.index] = np.where(fin, want, have)
    return replace(rf, price_ok=po2), diffs


# ------------------------------------------------------------------------------------------ checks

def coverage(data: Data, D) -> tuple[int, int]:
    """Names with a usable bar on D: in the price cache (open and close) and in model 1's panel (a return)."""
    p = data.prices
    D = pd.Timestamp(D)
    px = (p.adj_close.loc[D].notna() & p.adj_open.loc[D].notna()).reindex(universe.tickers(), fill_value=False)
    pn = data.rf.r.loc[D].reindex(universe.tickers()).notna()
    return int(px.sum()), int(pn.sum())


def check_data(data: Data, D: pd.Timestamp, now: pd.Timestamp, exits: dict | None = None) -> dict:
    """Refuse a session that is not final, a stale panel or a broken one; return the coverage."""
    dates = data.prices.dates
    if dates[-1] != D:
        raise cw_lock.Refused(f"the data end {dates[-1].date()}, not {D.date()}")
    if not livecal.is_session([D])[0]:
        raise cw_lock.Refused(f"{D.date()} is not a session the exchange holds (calendar or declared closure)")
    if not calendar.final([D], now)[0]:
        raise cw_lock.Refused(f"{D.date()}'s bars are not final before {iso(livecal.close_utc(D) + calendar.SETTLE)}")
    held = livecal.sessions_between(cw.ANCHOR, D)
    have = dates[dates >= cw.ANCHOR]
    if not have.equals(held):
        extra, miss = have.difference(held), held.difference(have)
        raise cw_lock.Refused(f"broken panel: price dates are not the sessions held: extra "
                              f"{[str(d.date()) for d in extra[:5]]}, missing {[str(d.date()) for d in miss[:5]]}")
    n = len(universe.tickers())
    fl = floor_names(D, exits)
    gone = sorted(t for t, d in (exits or {}).items() if d < D)
    n_px, n_r = coverage(data, D)
    need = f"{fl:.1f} needed: 90% of the universe less {len(gone)} declared exit(s), never fewer than 75%"
    if n_px < fl:
        raise cw_lock.Refused(f"broken panel: usable bars for {n_px} of {n} names on {D.date()} ({need})")
    if n_r < fl:
        raise cw_lock.Refused(f"broken panel: model 1's panel has returns for {n_r} names on {D.date()} ({need})")
    return {"floor": round(fl, 2), "price_cache": n_px, "model1_returns": n_r, "exits_before": gone}


def check_fresh(dates: pd.DatetimeIndex, now: pd.Timestamp) -> None:
    """Stale: a session after the data's last one is already final (refuses, too, when the NYSE tables do not
    cover that session)."""
    nxt = check_tables(dates[-1])
    if calendar.final([nxt], now)[0]:
        raise cw_lock.Refused(f"stale panel: the caches end {dates[-1].date()} but {nxt.date()}'s bars are final; "
                              f"refresh both caches first")


# ------------------------------------------------------------------------------------------ one session

def _value(ac: np.ndarray, ao: np.ndarray, e: int, i: int, J) -> np.ndarray:
    """Value at the close of i of $1 bought at the open of e (missing closes carry the last value)."""
    J = np.atleast_1d(J)
    filled = pd.DataFrame(ac[e:i + 1][:, J]).ffill().to_numpy()[-1]
    entry = ao[e, J]
    return np.where(np.isfinite(filled), filled, entry) / entry


def _first_on_or_after(dates: pd.DatetimeIndex, d) -> int:
    return int(dates.searchsorted(pd.Timestamp(d), side="left"))


def closes_at(t: dict) -> pd.Timestamp:
    """The open at which a sell or roll ticket was planned to close the position it cites (a roll's exit_open is
    the new position's exit; it closes the old one at its entry open). It executes at the first session after
    the ticket's write date in today's data (``written``), which differs only when the calendar moved."""
    return pd.Timestamp(t["exit_open"] if t["action"] == "sell" else t["entry_open"])


def session(rule: cw.Rule, i: int, plan: Plan, out: Path, now: pd.Timestamp, report: dict | None = None,
            dry_run: bool = False, ctx: dict | None = None) -> dict:
    """Everything the tracker writes at the close of session i (rows <= i only). ``ctx`` (prepare): the declared
    exits, the exits file's SHA-256, the data as loaded (coverage, panel hashes), the recorded-close
    differences, the pinned closes' record and the lock's SHA-256."""
    ctx = ctx if ctx is not None else {}
    p = rule.prices
    dates = p.dates
    D = dates[i]
    sfile = out / f"session_{D.date()}.json"
    if sfile.exists():
        return {"date": str(D.date()), "status": "already written; nothing new"}
    nxt = check_tables(D)
    late = bool(now >= cw_lock.open_utc(nxt))
    stamp = {"code_sha256": code_sha256(), "data_through": str(D.date()), "written_utc": iso(now), "late": late}
    ao, ac = p.adj_open.to_numpy(float), p.adj_close.to_numpy(float)
    raw_c = p.close.to_numpy(float) if p.close is not None else ac
    ok_t = engine.tradable(p)
    cols = p.adj_close.columns
    col = {c: j for j, c in enumerate(cols)}
    pos_ix = {d: k for k, d in enumerate(dates)}
    rows = {k: [] for k in FILES}
    div: dict = {}

    def divergence(kind: str, key: str, **kw) -> None:
        rid = f"V:{kind}:{key}"
        div.setdefault(rid, {"id": rid, "kind": kind, "date": str(D.date()), **kw, **stamp})

    # crash repairs (review findings F1, V3-2, V3C-2, V3C-3): an incomplete session's rows (data_through without a
    # session file: a kill before it) are provisional, never read as part of the record here, and cut (recorded
    # first) before this session's rows are appended; the cut is planned now, so a non-contiguous tail refuses
    # before anything is written
    done_files = done_sessions(out)
    tails = {k: tl for k in FILES if (tl := provisional_tail(out, k, done_files)) is not None}
    torn_rec = torn_tail(out, REPAIRS)              # a kill while a record was written: replaced first, and noted
    have_repairs = _str_ids(read_rows(out, REPAIRS))
    moved_files = [m for m in moved_aside(out) if f"R:moved:{m['moved_to']}" not in have_repairs]
    records = session_records(out)
    done = slots_done(records, plan)
    processed = {s["date"] for s in records}
    # F (RV2-2): a late session's raw closes re-based by declared splits (late_closes); every other name's raw close
    # at this close is today's
    adj = (ctx.get("late_raw") or {}).get(str(D.date()), {})
    raw_i = raw_c[i].copy()
    for tk, a in adj.items():
        raw_i[col[tk]] = a["raw_close"]
    rec_frame = ctx.get("recorded")

    def raw_at(s_day, j: int) -> float:
        """A name's raw close at the close of ``s_day`` as recorded (this session's own; an earlier session's, or the
        pin's; today's data where none was recorded)."""
        if s_day == D:
            return float(raw_i[j])
        a = (ctx.get("late_raw") or {}).get(str(s_day.date()), {}).get(cols[j])
        if a is not None:
            return float(a["raw_close"])
        if rec_frame is not None and s_day in rec_frame.index and cols[j] in rec_frame.columns:
            v = rec_frame.at[s_day, cols[j]]
            if np.isfinite(v):
                return float(v)
        return float(raw_c[pos_ix[s_day], j])
    by_name: dict = {}
    for x in ctx.get("closes_differ", []):
        by_name.setdefault(x["ticker"], []).append(x)
    for tk, xs in by_name.items():
        divergence("recorded_close", f"{tk}:{xs[0]['date']}:{xs[-1]['date']}:{len(xs)}", ticker=tk, n_days=len(xs),
                   first=xs[0]["date"], last=xs[-1]["date"], days=xs,
                   note="the raw closes the tracker recorded (pinned before its start, or at each close since) and "
                        "today's data fall on different sides of $5 on these sessions (a split after them); the "
                        "recorded closes decide the $5 floor")
    # the record: final rows only (an incomplete session's provisional rows are replaced by this run's). A correction
    # row (``correct``: it cites a row and has no variant or action) is not a ticket or an exit: ticket and exit
    # corrections annotate the record and never change what the tracker does, as in ``positions``; fill corrections
    # are applied (``corrected``), as before (review finding VC5-1: a ticket correction stopped every schedule day's
    # run and every rerun with a KeyError)
    tickets = [t for t in final_rows(out, "tickets", done_files) if "corrects" not in t]
    exited = {x["ticket_id"] for x in final_rows(out, "exits", done_files) if "corrects" not in x and x.get("ticket_id")}
    filled = {f["ticket_id"] for f in corrected(final_rows(out, "fills", done_files)) if f.get("ticket_id")}
    closing = {t["closes_position"]: t for t in tickets
               if t.get("action") in ("sell", "roll") and t.get("closes_position")}
    # 1. fills: every buy or roll ticket written before D without a fill fills at D's open (normally the session
    #    after its signal; later if the calendar moved, and for a late cohort the session after it was issued)
    new_pos = []
    for t in tickets:
        if t.get("action") not in ("buy", "roll") or t["id"] in filled or written(t) >= D:
            continue
        j = col[t["ticker"]]
        H = cw.VARIANTS[t["variant"]]
        ts = pos_ix.get(pd.Timestamp(t["signal_date"]), i - 1)
        entered = bool(ok_t[ts, j] and np.isfinite(ao[i, j]))
        reason = None if entered else ("no open at the entry session" if not np.isfinite(ao[i, j])
                                       else "untradable at the signal close (no close, or 20-session median "
                                            "dollar volume < $5M)")
        raw_open = ao[i, j] * raw_i[j] / ac[i, j] if entered and np.isfinite(ac[i, j]) else None
        xp = plan.exit_open(ticket_slot(t, plan), H) if entered else None   # None beyond the NYSE tables
        row = {"id": f"F:{t['variant']}:{t['signal_date']}:{t['ticker']}", "ticket_id": t["id"],
               "variant": t["variant"], "ticker": t["ticker"], "signal_date": t["signal_date"],
               "date": str(D.date()), "status": "entered" if entered else "not entered",
               "reason": reason, "open_adj": _f(ao[i, j]) if entered else None,
               "open_raw": _f(raw_open), "exit_planned": str(xp.date()) if xp is not None else None,
               "ticket_late": bool(t.get("late")), **stamp}
        if t.get("late"):
            if livecal.utc(t["written_utc"]) >= cw_lock.open_utc(D):
                row["note"] = ("the ticket was written at or after this open, so this fill is a paper reconstruction, "
                               "not an order that could have been placed")
            elif t.get("late_cohort"):
                row["note"] = ("a late cohort (its slot's day was processed as a non-schedule day): the ticket was "
                               "written before this open, so the fill is an order that could have been placed")
            else:
                row["note"] = "the ticket was written late but before this open: an order that could have been placed"
        if t.get("entry_open") and t["entry_open"] != str(D.date()):
            row["calendar_correction"] = (f"planned entry {t['entry_open']}; {D.date()} is the first session after "
                                          f"the ticket in today's data (a closure declared or retracted after the "
                                          f"ticket)")
            divergence("calendar_correction", f"fill:{t['id']}", ticket_id=t["id"], note=row["calendar_correction"])
        rows["fills"].append(row)
        if entered:
            new_pos.append(_position(t, D, xp, plan))
    held = {q.ticket_id: q for q in positions(out, plan, done_files)}
    for q in new_pos:
        held.setdefault(q.ticket_id, q)
    # 2. exits at today's open, marks at today's close
    open_now = []                                            # (position, its entry row in today's data)
    later = []                                               # entered after D (D is processed late): still held
    for q in held.values():
        if q.ticket_id in exited:
            continue
        e = pos_ix.get(q.entry)
        if e is None:                                       # the entry session was declared closed after the fill
            e = _first_on_or_after(dates, q.entry)
            if e > i:
                later.append(q)
                continue
            divergence("calendar_correction", f"entry:{q.ticket_id}", ticket_id=q.ticket_id,
                       note=f"the entry session {q.entry.date()} is not a session in today's data (declared closed "
                            f"after the fill); the position is valued from {dates[e].date()}'s open")
        if e > i:
            later.append(q)
            continue
        j = col[q.ticker]
        univ = np.flatnonzero(ok_t[max(e - 1, 0)] & np.isfinite(ao[e]))
        ct = closing.get(q.ticket_id)
        ex = plan.next_after(written(ct)) if ct is not None else None   # a closing ticket executes here
        if ex is not None and ex <= D:
            if e >= i:
                raise cw_lock.Refused(
                    f"position {q.ticket_id} ({q.variant} {q.ticker}, valued from {dates[e].date()}'s open) would exit at "
                    f"{D.date()}'s open by closing ticket {ct['id']}, at or before its entry open: the record is "
                    f"inconsistent, so nothing is written for {D.date()}; find how the closing ticket came to cite it "
                    f"(the tickets, fills and session files of {written(ct).date()}) before any rerun")
            v = engine._paths(ao, ac, e, i, np.array([j]))[0, -1]
            vb = engine._paths(ao, ac, e, i, univ)[:, -1].mean()
            R, RB = v - 1, vb - 1
            rec = {"id": f"X:{q.variant}:{q.signal_date.date()}:{q.ticker}", "ticket_id": q.ticket_id,
                   "variant": q.variant, "ticker": q.ticker, "signal_date": str(q.signal_date.date()),
                   "entry": str(dates[e].date()), "exit_open": str(D.date()), "H": q.H,
                   "sessions_held": int(i - e), "sample": q.tag,
                   "exit_open_adj": _f(ao[i, j]), "exit_open_missing": bool(not np.isfinite(ao[i, j])),
                   "ret_gross": _f(R), "basket_ret": _f(RB), "beta": _f(q.beta), "shares": q.shares,
                   "exit_planned": str(q.exit_planned.date()) if q.exit_planned is not None else None}
            for bps in (10, 25):
                c = bps / 1e4
                rec[f"ret_net_{bps}bps"] = _f((1 - c) ** 2 * (1 + R) - 1)
                rec[f"excess_net_{bps}bps"] = _f(R - q.beta * RB - (1 - (1 - c) ** 2))
            cal = []
            planned = closes_at(ct)
            if ex < D:
                cal.append(f"the first session after the ticket's close ({written(ct).date()}) is {ex.date()}, which "
                           f"was processed before the ticket was written (a restored session); sold at "
                           f"{D.date()}'s open")
            elif planned < D:
                cal.append(f"the sell was planned for the open of {planned.date()}, which is not a session in today's "
                           f"data (declared closed after the ticket); sold at {D.date()}'s open, the first session "
                           f"after the ticket")
            elif planned > D:
                cal.append(f"the sell was planned for the open of {planned.date()}, but {D.date()} (a session restored "
                           f"after the ticket) is the first session after it; sold at {D.date()}'s open")
            if i - e != q.H:
                X = plan.exit_open(q.slot, q.H)
                s_entry = plan.cal[cw.STEP * q.slot + 1] if X is not None else None
                if X == D and dates[e] > s_entry:
                    cal.append(f"held {i - e} sessions, not {q.H}: it entered at {dates[e].date()}, after its slot's "
                               f"entry open {s_entry.date()} (a late cohort, or a fill the calendar moved), and exits "
                               f"at its slot's exit open, the rule's")
                else:
                    cal.append(f"held {i - e} sessions, not {q.H}: the calendar changed after the fill")
            if cal:
                rec["calendar_correction"] = "; ".join(cal)
                divergence("calendar_correction", f"exit:{q.ticket_id}", ticket_id=q.ticket_id, note=rec["calendar_correction"])
            rows["exits"].append({**rec, **stamp})
        else:
            open_now.append((q, e))
            v = _value(ac, ao, e, i, j)[0]
            vb = _value(ac, ao, e, i, univ).mean()
            rows["marks"].append({"id": f"M:{q.variant}:{q.signal_date.date()}:{q.ticker}:{D.date()}",
                                  "ticket_id": q.ticket_id, "variant": q.variant, "ticker": q.ticker,
                                  "signal_date": str(q.signal_date.date()), "entry": str(dates[e].date()),
                                  "sample": q.tag, "session_of_hold": int(i - e + 1), "close_adj": _f(ac[i, j]),
                                  "close_raw": _f(raw_i[j]), "ret_since_entry": _f(v - 1),
                                  "beta": _f(q.beta), "basket_since_entry": _f(vb - 1),
                                  "excess_since_entry": _f(v - 1 - q.beta * (vb - 1) - cw.BASE_BPS / 1e4),
                                  **stamp})
    # 3. tickets for the next open: a closing ticket for every position whose exit open (its slot's, on today's
    #    calendar) is the next open or has passed; the cohort of this schedule day's slot, and of any slot whose
    #    day was processed as a non-schedule day (issued late)
    why_stopped = stopped(out)
    tier = tier_in_force(D)
    exiting = {v: {} for v in cw.ORDER}                      # positions that leave at the next open
    leaving = set()                                          # ticket ids: a closing ticket is already out
    moved: dict = {}
    for q, e in open_now:
        ct = closing.get(q.ticket_id)
        if ct is not None:                                  # executes at the first session after its close
            ex = plan.next_after(written(ct))
            if ex is not None and ex <= nxt:
                leaving.add(q.ticket_id)
            continue
        X = plan.exit_open(q.slot, q.H) if q.slot is not None else q.exit_planned
        if X is None or X > nxt:                            # None: beyond the NYSE tables, not needed yet
            continue
        exiting[q.variant][q.ticker] = q
        if X < nxt:
            divergence("calendar_correction", f"sell:{q.ticket_id}", ticket_id=q.ticket_id, exit_open=str(X.date()),
                       exit_planned=str(q.exit_planned.date()) if q.exit_planned is not None else None,
                       note=f"the position's exit open on today's calendar, {X.date()}, has passed without a sell (the "
                            f"calendar moved after the close before it); sold at the next open, {nxt.date()}")
        elif q.exit_planned is not None and X != q.exit_planned:
            m = moved.setdefault((q.variant, str(q.signal_date.date())), {"from": str(q.exit_planned.date()), "n": 0})
            m["n"] += 1
    for (v, sd), m in moved.items():
        divergence("exit_moved", f"{v}:{sd}", variant=v, signal_date=sd, exit_planned=m["from"], exit_open=str(nxt.date()),
                   n_positions=m["n"],
                   note=f"the cohort's exit open moved from {m['from']}, planned at the fill, to {nxt.date()}: a closure "
                        f"declared or retracted after the fill and before the sell; the positions follow today's "
                        f"calendar, leaving at their slot's exit open (not a calendar correction)")
    holding = {v: {} for v in cw.ORDER}                      # positions still held after the next open
    for q, e in open_now:
        if q.ticket_id not in leaving and exiting[q.variant].get(q.ticker) is not q:
            holding[q.variant][q.ticker] = q
    for q in later:                                          # entered after D: held, never bought again
        holding[q.variant].setdefault(q.ticker, q)
    schedule_day = bool(plan.is_schedule(D))
    tracking = bool(D >= plan.track_from)
    cohorts = []                                             # (slot, signal day, issued late)
    slot_rec, late_slots = None, []
    if tracking and schedule_day:
        k = plan.pos(D) // cw.STEP
        if k in done:                                       # a restored schedule day: its slot has its cohort
            first = done[k]
            slot_rec = {"index": k, "day": str(D.date()), "status": f"already processed on {first['date']}"}
            for name in cw.ORDER:
                mine = [t for t in tickets if t["variant"] == name and t.get("action") in ("buy", "roll")
                        and ticket_slot(t, plan) == k]
                sel = rule.selected(name).iloc[i]
                divergence("calendar_correction", f"cohort:{name}:{D.date()}", variant=name, slot=k,
                           slot_processed_on=first["date"],
                           slot_cohort_signal_dates=sorted({t["signal_date"] for t in mine}),
                           slot_cohort_names=sorted({t["ticker"] for t in mine}, key=col.get),
                           not_bought=sorted(sel.index[sel.to_numpy(bool)], key=col.get),
                           note=f"{D.date()} is slot {k}'s schedule day on today's calendar, but the slot already has "
                                f"its cohort, issued on {first['date']} on the calendar of that run (a closure declared "
                                f"or retracted since moved the slot's day: e.g. a closure on {D.date()} retracted after "
                                f"later sessions ran, so {D.date()} is processed late): no name is bought for "
                                f"{D.date()}, one cohort per slot")
        elif why_stopped:
            slot_rec = {"index": k, "day": str(D.date()), "status": f"stopped: {why_stopped}"}
        else:
            slot_rec = {"index": k, "day": str(D.date()), "status": "issued"}
            cohorts.append((k, D, False))
    if tracking:
        for k in range(plan.pos(D) // cw.STEP + 1):         # slots whose day ran as a non-schedule day
            d_k = plan.slot_day(k)
            if (d_k is None or d_k < plan.track_from or d_k >= D or k in done
                    or str(d_k.date()) not in processed):
                continue
            if why_stopped:
                late_slots.append({"index": k, "day": str(d_k.date()), "status": f"stopped: {why_stopped}"})
                continue
            late_slots.append({"index": k, "day": str(d_k.date()), "status": "issued late"})
            cohorts.append((k, d_k, True))
    issued = {v: {} for v in cw.ORDER}                       # variant -> ticker -> (slot, signal day, late)
    for k, s, is_late in sorted(cohorts, key=lambda c: c[0]):
        si = pos_ix[s]
        for name in cw.ORDER:
            path = rule.selected(name)
            sel = path.iloc[si]
            new = list(sel.index[sel.to_numpy(bool)])
            for tk in [x for x in new if x in holding[name]]:  # the rule's path moved (review finding VP-1)
                q = holding[name][tk]
                ptk = path[tk]
                recent = ptk[(ptk.index >= q.signal_date - pd.Timedelta(days=200)) & (ptk.index <= D)]
                divergence("held_not_rebought", f"{name}:{s.date()}:{tk}", variant=name, ticker=tk,
                           signal_date=str(s.date()),
                           ticket_id=q.ticket_id, held_from=str(q.signal_date.date()), entry=str(q.entry.date()),
                           exit_planned=str(q.exit_planned.date()) if q.exit_planned is not None else None,
                           recomputed_path={"selected_on": [str(d.date()) for d in recent.index[recent.to_numpy(bool)]],
                                            "selects_on_the_held_signal_date":
                                                bool(ptk.get(q.signal_date, False)) if q.signal_date in ptk.index
                                                else None},
                           note="the rule recomputed from the anchor on today's data selects a name this variant "
                                "still holds (a name is held at most once per variant, CW.md 3.4): its path no longer "
                                "holds it, e.g. after a revision of past bars; not bought again")
            for tk in [x for x in new if x not in holding[name] and x in issued[name]]:
                s0 = issued[name][tk][1]                       # an earlier slot issued at this close has it
                divergence("held_not_rebought", f"{name}:{s.date()}:{tk}", variant=name, ticker=tk,
                           signal_date=str(s.date()), ticket_id=None, held_from=str(s0.date()),
                           note=f"selected by two cohorts issued at this close (slot {issued[name][tk][0]}'s, issued "
                                f"late, and slot {k}'s): bought once, for the earlier slot (a name is held at most "
                                f"once per variant, CW.md 3.4)")
            new = [x for x in new if x not in holding[name] and x not in issued[name]]
            if is_late:
                divergence("calendar_correction", f"cohort:{name}:{s.date()}", variant=name, slot=k,
                           signal_date=str(s.date()), issued_at=str(D.date()), entry_open=str(nxt.date()),
                           names=sorted(new, key=col.get),
                           note=f"slot {k}'s schedule day on today's calendar, {s.date()}, was processed as a "
                                f"non-schedule day (a closure retracted after it ran, before the shifted schedule "
                                f"day's run); its cohort is issued late, at the close of {D.date()} for the open of "
                                f"{nxt.date()}, with the selections of {s.date()}")
            else:
                prev = [pd.Timestamp(t["signal_date"]) for t in tickets
                        if t["variant"] == name and t.get("action") in ("buy", "roll")]
                if new and prev:
                    gap = i - _first_on_or_after(dates, max(prev))
                    if 0 < gap < cw.STEP:
                        divergence("calendar_correction", f"cohort:{name}:{D.date()}", variant=name,
                                   note=f"this schedule day is {gap} sessions after the variant's cohort of "
                                        f"{max(prev).date()}: the schedule moved (a closure declared or retracted "
                                        f"after that cohort); names still held are not bought again")
            for tk in new:
                issued[name][tk] = (k, s, is_late)
    actions = []
    inputs: dict = {}
    for name in cw.ORDER:
        names = sorted(set(issued[name]) | set(exiting[name]), key=lambda x: col[x])
        for tk in names:
            j = col[tk]
            act = "roll" if (tk in issued[name] and tk in exiting[name]) else ("buy" if tk in issued[name] else "sell")
            q_out = exiting[name].get(tk)
            if act == "sell":
                row = {"id": f"T:{name}:{D.date()}:{tk}:sell", "variant": name, "signal_date": str(D.date()),
                       "ticker": tk, "tier": q_out.tier, "action": "sell", "shares": q_out.shares,
                       "shares_sold": q_out.shares, "entry_open": None, "exit_open": str(nxt.date()),
                       "sample": q_out.tag, "closes_position": q_out.ticket_id,
                       "inputs": {"beta": _f(q_out.beta)}, **stamp}
                sd = div.get(f"V:calendar_correction:sell:{q_out.ticket_id}")
                if sd is not None:
                    row["calendar_correction"] = sd["note"]
            else:
                k, s, is_late = issued[name][tk]
                si = pos_ix[s]
                if s not in inputs:
                    inputs[s] = rule.inputs_at(s, list(cols)).set_index("ticker")
                x = inputs[s].loc[tk]
                raw = raw_at(s, j)
                shares = int(PAPER_NOTIONAL // raw) if (np.isfinite(raw) and raw > 0) else None
                xo = plan.exit_open(k, cw.VARIANTS[name])
                tr = tier_in_force(s) if is_late else tier
                row = {"id": f"T:{name}:{s.date()}:{tk}:{act}", "variant": name, "signal_date": str(s.date()),
                       "ticker": tk, "tier": tr["tier"] if name == cw.PRIMARY else 0, "action": act,
                       "shares": shares, "shares_sold": q_out.shares if act == "roll" else None,
                       "entry_open": str(nxt.date()), "exit_open": str(xo.date()) if xo is not None else None,
                       "sample": plan.tag(name, s), "closes_position": q_out.ticket_id if q_out is not None else None,
                       "inputs": {kk: (_f(x[kk]) if kk not in ("segment", "nd1_block", "beta_missing") else
                                       (bool(x[kk]) if kk != "segment" else x[kk]))
                                  for kk in ("MOM", "ID", "n", "MOM_rank", "ID_rank", "n_U", "n_winners", "n_CW",
                                             "beta", "beta_missing", "sigma", "segment", "raw_close", "dv_med20",
                                             "nd1_block", "M_pct")},
                       **stamp, "slot": k}
                if _f(raw) != row["inputs"]["raw_close"] and np.isfinite(raw):   # recorded, not today's re-scaled
                    row["inputs"]["raw_close"] = _f(raw)
                    row["inputs"]["raw_close_today"] = _f(x["raw_close"])
                if is_late:
                    row["late"] = True
                    row["late_cohort"] = {"slot": k, "slot_day": str(s.date()), "issued_at": str(D.date()),
                                          "note": "its slot's day was processed as a non-schedule day; issued late"}
            rows["tickets"].append(row)
            actions.append({"variant": name, "ticker": tk, "action": act, "shares": row["shares"],
                            "at": str(nxt.date()) + " open"})
    # 4. the interim harm look (one look, at the sample's 242nd session)
    interim = None
    if plan.sample is not None and D == plan.sample[2]:
        sig = rule.entries("CW1")
        sig = sig[pd.to_datetime(sig["date"]).isin(plan.countable["CW1"])]
        ct = cw.calendar_time(sig, p, 63, beta=rule.rf.beta, through=D)["ct_excess_net"]
        x = ct[(ct.index >= plan.sample[0]) & (ct.index <= D)]
        tt = gates.variant_stats(x, plan.sample[0], D)["t"]
        interim = ({"decision": "stop for harm", "t": tt, "sessions": int(len(x))} if tt <= HARM_T
                   else {"decision": "continue"})
    # 5. revisions: the rule recomputed on today's data (recorded closes applied) on every slot the tracker issued
    #    in an earlier session, against the buy and roll tickets issued for it (review finding N4)
    by_slot: dict = {}
    for t in tickets:
        if t.get("action") in ("buy", "roll"):
            g = by_slot.setdefault((t["variant"], ticket_slot(t, plan)), {"names": set(), "signal_dates": set()})
            g["names"].add(t["ticker"])
            g["signal_dates"].add(t["signal_date"])
    old_div = final_rows(out, "divergences", done_files)
    kept = {(r.get("variant"), r.get("signal_date") or r.get("date"), r.get("ticker"))
            for r in old_div if "corrects" not in r and r.get("kind") == "held_not_rebought"}
    for k, info in sorted(done.items()):
        if not str(info.get("status") or "").startswith("issued"):
            continue
        d_k = plan.slot_day(k)
        if d_k is None or d_k > D or d_k not in pos_ix:
            continue
        for name in cw.ORDER:
            sel = rule.selected(name).iloc[pos_ix[d_k]]
            now_sel = set(sel.index[sel.to_numpy(bool)])
            g = by_slot.get((name, k), {"names": set(), "signal_dates": set()})
            sigs = sorted(g["signal_dates"]) or [info["date"]]
            moved_day = [sd for sd in sigs if sd != str(d_k.date())]
            cause = (f"the slot's day moved from {moved_day} to {d_k.date()} (a calendar correction)" if moved_day
                     else "past bars or rule inputs were revised after the slot was issued")
            for tk in sorted(now_sel - g["names"], key=col.get):
                if any((name, sd, tk) in kept for sd in sigs):
                    continue                                  # recorded when issued (held_not_rebought)
                divergence("selection_revised", f"{name}:{k}:{tk}:selected", variant=name, slot=k,
                           slot_day=str(d_k.date()), issued_signal_dates=sigs, ticker=tk,
                           side="selected on today's data, not issued",
                           note=f"the rule recomputed from the anchor on today's data selects {tk} on slot {k}'s day; "
                                f"the tracker did not issue it: {cause}")
            for tk in sorted(g["names"] - now_sel, key=col.get):
                divergence("selection_revised", f"{name}:{k}:{tk}:issued", variant=name, slot=k,
                           slot_day=str(d_k.date()), issued_signal_dates=sigs, ticker=tk,
                           side="issued, not selected on today's data",
                           note=f"the tracker issued {tk} for slot {k}; the rule recomputed from the anchor on today's "
                                f"data does not select it on the slot's day: {cause}")
    rows["divergences"] = list(div.values())
    have_div = _str_ids(old_div)
    counts = {k: len(v) for k, v in rows.items()}
    counts["divergences"] = sum(1 for r in rows["divergences"] if r["id"] not in have_div)
    counts["open_after_close"] = {v: int(sum(1 for q, _ in open_now if q.variant == v)) for v in cw.ORDER}
    data = ctx.get("data")
    exits = ctx.get("exits") or {}
    n_px, n_r = coverage(data, D) if data is not None else (None, None)
    hrf, hp = (data.rf, data.prices) if data is not None else (rule.rf, p)
    srec = {"date": str(D.date()), "next_open": str(nxt.date()), "tier": tier["tier"],
            "schedule_day": schedule_day, "tracking": tracking,
            "counts": counts, "next_open_actions": actions, "stopped": why_stopped,
            "divergences": [r["id"] for r in rows["divergences"] if r["id"] not in have_div],
            "sample": {"countable_after_utc": iso(plan.countable_after) if plan.countable_after is not None else None,
                       "first_session": str(plan.sample[0].date()) if plan.sample else None,
                       "last_session": str(plan.sample[1].date()) if plan.sample else None},
            "inputs_sha256": {"files": (report or {}).get("input_sha256"),
                              "panel_through_session": panel_sha256(hrf, hp, D),
                              "panel_through_previous_session": panel_sha256(hrf, hp, dates[i - 1]) if i > 0 else None,
                              "exits_file": ctx.get("exits_sha256"), "splits_file": ctx.get("splits_sha256"),
                              "closures_file": ctx.get("closures_sha256")},
            "coverage": {"floor": round(floor_names(D, exits), 2), "price_cache": n_px, "model1_returns": n_r,
                         "exits_declared": {t: str(d.date()) for t, d in sorted(exits.items())}},
            "data": {k: v for k, v in (report or {}).items() if k not in ("history_bars_filled", "input_sha256")},
            "slot": slot_rec, "pinned_closes": ctx.get("pin"), "lock_sha256": ctx.get("lock_sha256"),
            "code": {"environment": cw_lock.environment(), "git_head": ctx.get("git_head")},
            **stamp}
    if ctx.get("declaration_noops"):
        srec["declarations"] = {"no_ops": ctx["declaration_noops"]}
    if late_slots:
        srec["late_slots"] = late_slots
    if adj:
        srec["late_raw_closes"] = {"what": "names whose raw close at this late session is today's close x the declared "
                                           "splits effective after it (config/trading_long_cw_splits.json)",
                                   "names": adj}
    if tier["tier"]:
        srec["tier_detail"] = tier
    srec["raw_closes"] = {"what": "every name's raw close at this close, as the tracker read it (full precision); the "
                                  "$5 floor of this session uses it from now on (review findings F2, N2)",
                          "raw_close": {c: _full(raw_i[col[c]]) for c in cols}}
    if schedule_day:
        srec["schedule_closes"] = {"what": "every name's raw close at this close, as the tracker read it (the read's "
                                           "$5 floor uses it: review finding F2)",
                                   "raw_close": {c: _f(raw_i[col[c]], 4) for c in cols}}
    if interim is not None:
        srec["interim"] = interim
    if dry_run:
        pin_rep = [r for r in ctx.get("pin_replace") or [] if r.get("session") == str(D.date())]
        if tails or moved_files or torn_rec or pin_rep:
            srec["crash_repair_planned"] = {"cut": [{k: v for k, v in tl.items() if k != "_cut"}
                                                    for tl in tails.values()], "moved": moved_files,
                                            "torn_record": torn_rec, "pin_replaced": pin_rep}
        return {"session": srec, "rows": rows}
    out.mkdir(parents=True, exist_ok=True)
    if torn_rec is not None:                                # replaced by this record even when no new cut is recorded
        _record_repair(out, {"id": f"R:{D.date()}:{REPAIRS}.jsonl.{torn_rec['offset']}.{torn_rec['sha256'][:12]}",
                             "kind": "torn_record", "session": str(D.date()),
                             "note": f"a torn last line of {REPAIRS}.jsonl ({torn_rec['bytes']} bytes: a kill while a "
                                     f"record was written): never a record; saved whole and replaced by this record",
                             "code_sha256": stamp["code_sha256"], "written_utc": stamp["written_utc"]})
    for m in moved_files:                                   # recorded before the session's rows (crash_repairs.jsonl)
        _record_repair(out, {"id": f"R:moved:{m['moved_to']}", "kind": "moved", "session": str(D.date()), **m,
                             "note": f"{m['file']} was empty or not complete (a kill while an earlier version wrote it "
                                     f"in place): never a record; moved aside to {m['moved_to']} and written again",
                             "code_sha256": stamp["code_sha256"], "written_utc": stamp["written_utc"]})
    for k in FILES:                                         # each cut recorded, then made (cut_tail)
        if k in tails:
            cut_tail(out, k, tails[k], D.date(), stamp)
    for k in ("divergences",) + tuple(x for x in FILES if x != "divergences"):
        append_rows(out, k, rows[k])
    reps = [r for r in read_rows(out, REPAIRS) if "corrects" not in r and r.get("session") == str(D.date())]
    if reps:                                                # every repair of this session, earlier partial runs' too
        srec["crash_repair"] = bounded(reps, finite=True)  # record content: never stops the write (round 8, A)
    write_new(sfile, json.dumps(srec, indent=1, allow_nan=False, default=str) + "\n")   # exclusive and whole
    return srec


def pending(dates: pd.DatetimeIndex, plan: Plan, out: Path, bad=()) -> list[int]:
    """Sessions from the tracker's start through the data's last one that have no session file (or only an empty or
    partial one, named in ``bad``, which a real run moves aside first)."""
    return [k for k, d in enumerate(dates) if d >= plan.track_from and
            (not (out / f"session_{d.date()}.json").exists() or f"session_{d.date()}.json" in bad)]


def repair_plan(out: Path) -> dict:
    """What a kill can leave besides torn lines (read only): leftover temporaries of ``write_new``, and session
    files, or a pin that no session file records, that are empty or not complete (what an earlier version, which
    wrote them in place, could leave)."""
    if not out.exists():
        return {"tmp": [], "sessions": [], "pin": []}
    sess = sorted(out.glob("session_*.json"))
    bad = [p for p in sess if _session_doc(p) is None]
    recorded = any((_session_doc(p) or {}).get("pinned_closes") for p in sess)
    pin = out / PIN
    tmp = sorted(out.glob(TMP_PREFIX + "*")) + sorted((out / REPAIRS).glob(TMP_PREFIX + "*"))
    return {"tmp": tmp, "sessions": bad,
            "pin": [pin] if pin.exists() and not recorded and _pin_doc(pin) is None else []}


def repair(out: Path) -> list[dict]:
    """Set right, before a real run reads the record, what a kill can leave besides torn lines: a leftover
    temporary is removed; an empty or partial session file, or such a pin that no session file records, was never a
    record, so it is moved aside to ``.partial-<name>.<sha256 prefix>`` (kept for audit) and written again: the
    session is processed again, the pin written again. Idempotent; each file moved aside is recorded in
    crash_repairs.jsonl (kind moved) by the next session written (``moved_aside``)."""
    found = repair_plan(out)
    for t in found["tmp"]:
        t.unlink(missing_ok=True)
    moved = []
    for f in found["sessions"] + found["pin"]:
        b = f.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        dest = f.parent / f"{PARTIAL_PREFIX}{f.name}.{sha[:12]}"
        os.replace(f, dest)
        moved.append(dest.name)
    if found["tmp"] or moved:
        _fsync_dir(out)
        if (out / REPAIRS).exists():
            _fsync_dir(out / REPAIRS)
    return moved


def moved_aside(out: Path) -> list[dict]:
    """The files ``repair`` moved aside, as crash_repair records."""
    res = []
    for f in sorted(out.glob(PARTIAL_PREFIX + "*")) if out.exists() else []:
        b = f.read_bytes()
        name = f.name[len(PARTIAL_PREFIX):].rsplit(".", 1)[0]
        res.append({"file": name, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "moved_to": f.name})
    return res


def prepare(data: Data, out: Path, exits: dict, plan: Plan | None = None, dry_run: bool = False,
            lock: dict | None = None, late_raw: dict | None = None, git_head: str | None = None,
            splits_sha256: str | None = None, noops: list | None = None, now=None) -> tuple[cw.Rule, dict]:
    """The rule on the data, with the $5 floor of every recorded session (pinned and per session) from the
    recorded closes, and of every late session from the raw closes it will record (``late_closes``), and the
    context every session of the run records (the declarations files' SHA-256: exits, splits and declared closures,
    which are not locked, review item F; the declarations' no-ops). With ``plan``, the pinned closes are written
    first when this is the tracker's first real run, or replaced when a first run killed before its first session
    file left a pin this run's data do not give (``pinned``; ``now``: the run's clock, for that record)."""
    pin_rep: list = []
    pin, pin_info = pinned(data, out, plan, dry_run, now=now, report=pin_rep) if plan is not None else load_pin(out)
    rec = recorded_closes(out, pin)
    if late_raw:
        extra = pd.DataFrame({pd.Timestamp(d): {tk: a["raw_close"] for tk, a in v.items()}
                              for d, v in late_raw.items()}).T.reindex(columns=universe.tickers()).astype(float)
        extra = extra[~extra.index.isin(rec.index)]
        rec = pd.concat([rec, extra]).sort_index() if len(rec) else extra.sort_index()
    rf, diffs = price_ok_as_recorded(data.rf, rec, data.prices.close)
    ctx = {"exits": exits, "exits_sha256": cw_lock.sha256(EXITS) if EXITS.exists() else None, "data": data,
           "closes_differ": diffs, "pin": pin_info, "lock_sha256": (lock or {}).get("lock_sha256"),
           "recorded": rec, "late_raw": late_raw or {}, "git_head": git_head,
           "splits_sha256": splits_sha256 if splits_sha256 is not None else
           (cw_lock.sha256(SPLITS) if SPLITS.exists() else None),
           "closures_sha256": cw_lock.sha256(livecal.CLOSURES) if Path(livecal.CLOSURES).exists() else None,
           "declaration_noops": list(noops or []), "pin_replace": pin_rep}
    return cw.Rule(rf, data.prices), ctx


def run(data: Data, out: Path, now=None, plan: Plan | None = None, dry_run: bool = False,
        exits: dict | None = None, splits: dict | None = None) -> list[dict]:
    """Process every pending session in order (each from rows through it only), after the lock check, holding the
    run lock (one CW run at a time). Without a ``plan`` (the live path, which reads git for the countable start
    anyway) the lock on disk must be HEAD's committed lock (cw_lock.check_committed, review finding VD4-1), the
    declarations' history is checked append-only and the session files record git HEAD; with one (the tests, the
    rehearsal) git is not read."""
    lock = cw_lock.check_files()                            # before anything is read or written
    with cw_lock.run_lock("the tracker" + (" (dry run)" if dry_run else "")):
        return _run(data, out, lock, now, plan, dry_run, exits, splits)


def _run(data: Data, out: Path, lock: dict, now, plan: Plan | None, dry_run: bool, exits: dict | None,
         splits: dict | None) -> list[dict]:
    live = plan is None
    if live:
        cw_lock.check_committed()                           # VD4-1: HEAD's committed lock, before anything is read
    now = livecal.utc(now) if now is not None else livecal.now_utc()
    noops: list = []
    exits = load_exits(report=noops) if exits is None else exits
    splits = load_splits(report=noops) if splits is None else splits
    reads()                                                 # a damaged read result refuses before anything is written
    check_rows(out)                                         # so does a damaged line (round 8, C)
    head = None
    if live:
        check_history(EXITS, ("exits", "retractions"), worktree=True)
        check_history(SPLITS, ("splits", "retractions"), worktree=True)
        head = cw_lock.head()
    D = data.prices.dates[-1]
    check_exits_data(data, exits)
    check_data(data, D, now, exits)
    check_fresh(data.prices.dates, now)
    check_tables(D)
    plan = plan or make_plan(data.prices.dates)
    found = repair_plan(out)
    todo = pending(data.prices.dates, plan, out, {f.name for f in found["sessions"]})   # missed: caught up, late
    for k in todo:                                          # every pending session is checked before anything is written
        Dk = data.prices.dates[k]
        check_data(cut(data, Dk), Dk, now, exits)
    if not todo:                                            # nothing to process: nothing is written, no pin either
        load_pin(out)
        return []
    if dry_run and (found["sessions"] or found["pin"]):
        raise cw_lock.Refused(f"empty or partial files a kill left (an earlier version): "
                              f"{[f.name for f in found['sessions'] + found['pin']]}; a real run moves them aside and "
                              f"writes them again")
    if not dry_run:
        repair(out)
    # the closes the run records against: the pin as this run will hold it (on the tracker's first session, the one
    # its data give, which replaces a killed first run's: review finding V4C-1), computed without writing anything
    pin_now, _ = pinned(data, out, plan, dry_run=True)
    late_raw, _ = late_closes(data, [data.prices.dates[k] for k in todo], recorded_closes(out, pin_now), splits)
    rule, ctx = prepare(data, out, exits, plan, dry_run, lock, late_raw=late_raw, git_head=head, noops=noops, now=now)
    return [session(rule, k, plan, out, now, {"source": data.source, **data.report}, dry_run=dry_run, ctx=ctx)
            for k in todo]


def rehearse(first, last, out: Path, countable_after) -> dict:
    """Replay dev sessions one by one on dev inputs, each with the data cut at that session and a clock
    31 minutes after its close (the rehearsal CW.md section 8 requires; no 2026 data). No exit is declared
    on dev. The lock is checked first, the run lock held, leftover temporaries and partial files a kill left are set
    right as a real run does (``repair``), and the closes before ``first`` are pinned from dev data."""
    lock = cw_lock.check_files()
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if last > pd.Timestamp("2025-12-31"):
        raise cw_lock.Refused("the rehearsal runs on dev sessions only")
    with cw_lock.run_lock("the rehearsal"):
        return _rehearse(first, last, out, countable_after, lock)


def _rehearse(first, last, out: Path, countable_after, lock: dict) -> dict:
    reads()
    check_rows(out)                                         # a damaged line refuses before anything is written
    repair(out)
    full = dev_data()
    plan = make_plan(full.prices.dates, track_from=first, countable_after=countable_after)
    days = [k for k, d in enumerate(full.prices.dates) if first <= d <= last]
    now0 = livecal.close_utc(full.prices.dates[days[0]]) + pd.Timedelta(minutes=31) if days else None
    rule, ctx = prepare(full, out, {}, plan, lock=lock, now=now0)
    log = []
    for k in days:
        D = full.prices.dates[k]
        now = livecal.close_utc(D) + pd.Timedelta(minutes=31)
        check_data(cut(full, D), D, now, {})
        log.append(session(rule, k, plan, out, now, {"source": full.source, **full.report}, ctx=ctx))
    return {"sessions": len(log), "plan": {"track_from": str(plan.track_from.date()),
                                           "countable": {v: [str(d.date()) for d in x] for v, x in plan.countable.items()}}}


def main(argv=None, now=None) -> int:
    """The command line. ``now``: an injected clock for the live run (the wall clock by default)."""
    ap = argparse.ArgumentParser(description="CW's daily paper tracker (Tier 0)")
    ap.add_argument("--out", default=str(PAPER))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rehearse-dev", nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--countable-after", default="2025-01-01T00:00:00Z", help="rehearsal only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    cw_lock.check_files()                                   # before any data are loaded
    if a.rehearse_dev:
        if out.resolve() == PAPER.resolve():
            raise cw_lock.Refused("a rehearsal never writes the live record; pass --out")
        print(json.dumps(rehearse(*a.rehearse_dev, out, a.countable_after), indent=1))
        return 0
    with cw_lock.run_lock("the tracker" + (" (dry run)" if a.dry_run else "")):   # held while the data load, too
        cw_lock.check_committed()                           # VD4-1: HEAD's committed lock, before the data load
        data = live_data(closed=livecal.closures())
        res = run(data, out, now=now, dry_run=a.dry_run)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except cw_lock.Refused as exc:
        print("refused:", exc)
        sys.exit(3)
