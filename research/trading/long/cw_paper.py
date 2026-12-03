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
append-only, its "exits" (ticker, date = the name's last session, reason, source) less its "retractions"
(the same keys and declared_utc; a retraction must cite a declared exit), as livecal subtracts retracted
closures; the read takes the same file.

Every run (live, dry run and rehearsal) first checks each locked file's SHA-256 against
config/trading_long_cw_lock.json (cw_lock.check_files: not git, not the tree's cleanliness) and refuses,
writing nothing, on a mismatch. It refuses a stale panel (a later session's bars are final but the caches
end earlier), a broken one (price dates that are not the sessions the exchange held from the anchor, or
usable bars in either cache for fewer than 90% of the universe less the names declared to have left the
market before the session, never fewer than 75%), a declared exit that is not the name's last usable bar,
a session whose bars are not final yet, and a session whose next session the NYSE tables do not cover
(extend them: operational, CW.md 10.8). It writes only under outputs/trading/long/CW/paper/ (or --out),
append-only:

- pinned_closes.json  written once, by the tracker's first real run (the one writing its first session
                 file), exclusive create: every name's raw close on every session from the 2024-01-02 anchor
                 through the last session before the tracker's start, as that run's data give them. Its
                 SHA-256 is in every session file; a run refuses if it changed or is missing. A dry run writes
                 nothing; a rerun never rewrites it (the rehearsal pins from dev data);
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
- session_<date>.json, written once per session (exclusive create): counts, next open's actions, the tier,
                 the slot it processed (and any slot issued late), the inputs' SHA-256 (the input files; the
                 panel through the session and through the previous session on the same data, audit fields
                 only), the pinned closes' and the lock's SHA-256, the coverage floor and the declared exits,
                 every name's raw close at that close (raw_closes; schedule_closes repeats them on schedule
                 days), and at the sample's 242nd session the harm decision only ("continue", or the stop).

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

Every row has an id, the code's SHA-256, data_through and its write time; a row written at or after the
next open is marked late (and a late cohort's tickets), and a fill carries its ticket's late flag. A session
already written is never written again (rerunning writes nothing). A crash between files is repaired on the
rerun: rows whose id is already present are not appended twice. A correction is a new row citing the
original (``correct``); nothing is rewritten or deleted. Positions are those the tracker issued: names the
rule still holds from cohorts before the tracker started are not tracked, and no return of any session
before the tracker's start is computed.

Tier: 0 until a completed read's consequence is Tier 1, then 1 for cohorts signalled after the read
(CW.md 6.7). Tier 1 sizing (CW.md section 7) is not computed here: research/trading/long/LOG.md declares
it an operational step outside the locked code that executes section 7's formula unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "live"))
import cw  # noqa: E402
import cw_lock  # noqa: E402
import livecal  # noqa: E402

from fearsignal import universe  # noqa: E402
from fearsignal.trading import calendar, engine, gates, signals  # noqa: E402

ROOT = cw.ROOT
PAPER = ROOT / "outputs" / "trading" / "long" / "CW" / "paper"
READS = ROOT / "outputs" / "trading" / "long" / "CW" / "prospective"
EXITS = ROOT / "config" / "trading_long_cw_exits.json"
PIN = "pinned_closes.json"
FILES = ("tickets", "fills", "marks", "exits", "divergences")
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
            "cw_lock.py": cw_lock.sha256(Path(cw_lock.__file__)), "livecal.py": cw_lock.sha256(Path(livecal.__file__))}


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
    own files): model 1's live panel, the trading price cache and the archive."""
    from fearsignal.trading import prospective
    return {k: v for k, v in prospective.live_inputs_sha256().items()
            if k in ("live.parquet", "trade_ohlcv_live.parquet") or k.startswith("archive/")}


def live_data(closed) -> Data:
    """Model 2's live inputs, as trading-live builds them (reads the live caches; pulls nothing). The input
    files are hashed before and after loading; a refresh in between refuses."""
    from fearsignal.trading import live
    sha = input_sha256()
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

_EXIT_KEYS = {"ticker", "date", "reason", "source"}
_RETRACTION_KEYS = _EXIT_KEYS | {"declared_utc"}


def _exit_entry(path: Path, e: dict, retraction: bool = False) -> tuple[str, pd.Timestamp]:
    what = "a retraction" if retraction else "an exit"
    keys_ok = set(e) == _RETRACTION_KEYS if retraction else _EXIT_KEYS <= set(e) <= _RETRACTION_KEYS
    if not keys_ok:
        need = "ticker, date, reason, source and declared_utc" if retraction else \
            "ticker, date, reason and source (and optionally declared_utc)"
        raise cw_lock.Refused(f"{path.name}: {what} needs exactly {need}: {e}")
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
    if "declared_utc" in e:
        try:
            livecal.utc(e["declared_utc"])
        except (ValueError, TypeError):
            raise cw_lock.Refused(f"{path.name}: {t}'s declared_utc {e['declared_utc']!r} is not a time") from None
    return t, d


def load_exits(path: Path | None = None) -> dict:
    """The declared exits that stand, {ticker: its last session}, from the committed append-only file: its
    "exits" less its "retractions", as livecal subtracts retracted closures. An exit has exactly ticker, date
    (YYYY-MM-DD, the name's last session), reason and source, and optionally declared_utc; a retraction has
    ticker, date, reason, source and declared_utc, and must cite a declared exit (ticker and date). An exit or
    a retraction listed twice refuses, and a name stands declared at most once."""
    path = EXITS if path is None else Path(path)
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    declared = [_exit_entry(path, e) for e in doc.get("exits", [])]
    retracted = [_exit_entry(path, e, retraction=True) for e in doc.get("retractions", [])]
    for items, what in ((declared, "declared to exit"), (retracted, "retracted")):
        twice = sorted({x for x in items if items.count(x) > 1})
        if twice:
            raise cw_lock.Refused(f"{path.name}: {twice[0][0]}={twice[0][1].date()} is {what} twice")
    for t, d in retracted:
        if (t, d) not in declared:
            raise cw_lock.Refused(f"{path.name}: the exit {t}={d.date()} is retracted but was never declared")
    gone = set(retracted)
    out: dict = {}
    for t, d in declared:
        if (t, d) in gone:
            continue
        if t in out:
            raise cw_lock.Refused(f"{path.name}: {t} is declared to exit twice")
        out[t] = d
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

def read_rows(out: Path, name: str) -> list[dict]:
    p = out / f"{name}.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def append_rows(out: Path, name: str, rows: list[dict]) -> int:
    """Append rows whose id is not already in the file (a rerun after a crash writes no duplicate)."""
    have = {r["id"] for r in read_rows(out, name)}
    new = []
    for r in rows:
        if r["id"] not in have:
            have.add(r["id"])
            new.append(r)
    if new:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"{name}.jsonl", "a") as fh:
            for r in new:
                fh.write(json.dumps(r, allow_nan=False) + "\n")
    return len(new)


def correct(out: Path, name: str, original_id: str, fields: dict, reason: str, now=None) -> dict:
    """A correction: a new row citing the original. Nothing is rewritten or deleted."""
    rows = read_rows(out, name)
    if original_id not in {r["id"] for r in rows}:
        raise cw_lock.Refused(f"{original_id} is not in {name}.jsonl")
    k = sum(1 for r in rows if r.get("corrects") == original_id) + 1
    row = {"id": f"C:{original_id}:{k}", "corrects": original_id, "fields": fields, "reason": reason,
           "code_sha256": code_sha256(), "written_utc": iso(now or livecal.now_utc())}
    append_rows(out, name, [row])
    return row


def corrected(rows: list[dict]) -> list[dict]:
    """The original rows with their corrections applied, in file order (a correction row cites the
    original's id and lists the fields it replaces)."""
    orig = {r["id"]: dict(r) for r in rows if "corrects" not in r}
    for r in rows:
        if "corrects" in r and r["corrects"] in orig:
            orig[r["corrects"]].update(r.get("fields") or {})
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


def positions(out: Path, plan: Plan | None = None) -> list[Position]:
    """The tracker's entered positions, from its own tickets and fills (corrections applied)."""
    tickets = {r["id"]: r for r in read_rows(out, "tickets") if r.get("action") in ("buy", "roll")}
    return [_position(tickets[f["ticket_id"]], f["date"], f.get("exit_planned"), plan)
            for f in corrected(read_rows(out, "fills"))
            if f.get("status") == "entered" and f.get("ticket_id") in tickets]


def stopped(out: Path) -> str | None:
    """Why the tracker issues no new tickets: the interim harm stop, or a read's closing consequence."""
    for p in sorted(out.glob("session_*.json")):
        s = json.loads(p.read_text())
        if (s.get("interim") or {}).get("decision") == "stop for harm":
            return f"interim harm stop at {s['date']}"
    for p in sorted(READS.glob("read_*.json")) if READS.exists() else []:
        r = json.loads(p.read_text())
        if r.get("consequence", {}).get("tracker") == "stops issuing tickets":
            return f"read {p.name}: {r['consequence']['outcome']}"
    return None


def tier_in_force(D) -> dict:
    """The tier of a CW1 cohort signalled at the close of D: 1 if the latest completed read's consequence is
    Tier 1 and the read finished before that close (CW.md 6.7: Tier 1 for cohorts signalled after the read;
    earlier positions stay paper), else 0. CW2 is never claimed and stays at Tier 0. Sizing a Tier 1 ticket is
    the operational step LOG.md declares."""
    reads = sorted(READS.glob("read_*.json")) if READS.exists() else []
    if not reads:
        return {"tier": 0}
    r = json.loads(reads[-1].read_text())
    done = r.get("completed_utc") or (r.get("start") or {}).get("time_utc")
    if (r.get("consequence") or {}).get("tier") == 1 and done and livecal.close_utc(D) > livecal.utc(done):
        return {"tier": 1, "read": reads[-1].name, "IR_post": (r.get("IR_post") or {}).get("IR_post"),
                "sizing": "operational step outside the locked code (research/trading/long/LOG.md, CW.md section 7)"}
    return {"tier": 0}


def session_records(out: Path) -> list[dict]:
    """The session files, in date order."""
    return [json.loads(p.read_text()) for p in sorted(out.glob("session_*.json"))] if out.exists() else []


def slots_done(records: list[dict], plan: Plan) -> dict:
    """The schedule slots the tracker processed, {k: {"date", "status"}} (the first processing wins): each
    session processed as a schedule day (its "slot"), and each slot issued late ("late_slots"). A record
    without a slot field (an earlier version) counts by its schedule day."""
    done: dict = {}
    for s in records:
        if "slot" in s:
            if s["slot"] is not None:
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


def load_pin(out: Path) -> tuple[pd.DataFrame | None, dict | None]:
    """(closes, record) of the pinned closes in ``out``, checked against the SHA-256 the first session file
    records; (None, None) when there is no pin and no session file records one. A pin that is missing or
    changed after the first session file recorded it refuses."""
    path = out / PIN
    first = sorted(out.glob("session_*.json"))[:1] if out.exists() else []
    want = (json.loads(first[0].read_text()).get("pinned_closes") or {}).get("sha256") if first else None
    if not path.exists():
        if want:
            raise cw_lock.Refused(f"{PIN} is missing from {out}, but the first session file records it ({want[:12]}...)")
        return None, None
    sha = _sha(path)
    if want is not None and sha != want:
        raise cw_lock.Refused(f"{PIN} in {out} is not the file the first session file records ({sha[:12]}... against "
                              f"{want[:12]}...): it is written once and never changed")
    doc = json.loads(path.read_text())
    return pin_frame(doc), _pin_info(doc, sha)


def pinned(data: Data, out: Path, plan: Plan, dry_run: bool = False) -> tuple[pd.DataFrame, dict]:
    """The pinned closes and their record. The tracker's first real run (no session file yet) writes them from
    its data, exclusive create; later runs read and check them. A dry run writes nothing, and a rerun never
    rewrites the pin (one left by a run that stopped before its first session file is kept)."""
    pin, info = load_pin(out)
    if pin is not None:
        return pin, info
    if out.exists() and any(out.glob("session_*.json")):
        raise cw_lock.Refused(f"{out} has session files but no {PIN}: a record written before the closes were pinned")
    doc = pin_doc(data, plan.track_from)
    text = json.dumps(doc, allow_nan=False) + "\n"
    info = _pin_info(doc, hashlib.sha256(text.encode()).hexdigest())
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / PIN, "x") as fh:                   # exclusive: written once
            fh.write(text)
    return pin_frame(doc), info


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
    ctx = ctx or {}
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

    records = session_records(out)
    done = slots_done(records, plan)
    processed = {s["date"] for s in records}
    by_name: dict = {}
    for x in ctx.get("closes_differ", []):
        by_name.setdefault(x["ticker"], []).append(x)
    for tk, xs in by_name.items():
        divergence("recorded_close", f"{tk}:{xs[0]['date']}:{xs[-1]['date']}:{len(xs)}", ticker=tk, n_days=len(xs),
                   first=xs[0]["date"], last=xs[-1]["date"], days=xs,
                   note="the raw closes the tracker recorded (pinned before its start, or at each close since) and "
                        "today's data fall on different sides of $5 on these sessions (a split after them); the "
                        "recorded closes decide the $5 floor")
    tickets = read_rows(out, "tickets")
    exited = {x["ticket_id"] for x in read_rows(out, "exits") if x.get("ticket_id")}
    filled = {f["ticket_id"] for f in corrected(read_rows(out, "fills")) if f.get("ticket_id")}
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
        raw_open = ao[i, j] * raw_c[i, j] / ac[i, j] if entered and np.isfinite(ac[i, j]) else None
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
    held = {q.ticket_id: q for q in positions(out, plan)}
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
                                  "close_raw": _f(raw_c[i, j]), "ret_since_entry": _f(v - 1),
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
                raw = raw_c[si, j]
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
    kept = {(r.get("variant"), r.get("signal_date") or r.get("date"), r.get("ticker"))
            for r in read_rows(out, "divergences") if r.get("kind") == "held_not_rebought"}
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
    have_div = {r["id"] for r in read_rows(out, "divergences")}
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
                              "exits_file": ctx.get("exits_sha256")},
            "coverage": {"floor": round(floor_names(D, exits), 2), "price_cache": n_px, "model1_returns": n_r,
                         "exits_declared": {t: str(d.date()) for t, d in sorted(exits.items())}},
            "data": {k: v for k, v in (report or {}).items() if k not in ("history_bars_filled", "input_sha256")},
            "slot": slot_rec, "pinned_closes": ctx.get("pin"), "lock_sha256": ctx.get("lock_sha256"),
            **stamp}
    if late_slots:
        srec["late_slots"] = late_slots
    if tier["tier"]:
        srec["tier_detail"] = tier
    srec["raw_closes"] = {"what": "every name's raw close at this close, as the tracker read it (full precision); the "
                                  "$5 floor of this session uses it from now on (review findings F2, N2)",
                          "raw_close": {c: _full(raw_c[i, col[c]]) for c in cols}}
    if schedule_day:
        srec["schedule_closes"] = {"what": "every name's raw close at this close, as the tracker read it (the read's "
                                           "$5 floor uses it: review finding F2)",
                                   "raw_close": {c: _f(raw_c[i, col[c]], 4) for c in cols}}
    if interim is not None:
        srec["interim"] = interim
    if dry_run:
        return {"session": srec, "rows": rows}
    for k in FILES:
        append_rows(out, k, rows[k])
    out.mkdir(parents=True, exist_ok=True)
    with open(sfile, "x") as fh:                       # exclusive: a session is written once
        fh.write(json.dumps(srec, indent=1, allow_nan=False, default=str) + "\n")
    return srec


def pending(dates: pd.DatetimeIndex, plan: Plan, out: Path) -> list[int]:
    """Sessions from the tracker's start through the data's last one that have no session file."""
    return [k for k, d in enumerate(dates) if d >= plan.track_from and not (out / f"session_{d.date()}.json").exists()]


def prepare(data: Data, out: Path, exits: dict, plan: Plan | None = None, dry_run: bool = False,
            lock: dict | None = None) -> tuple[cw.Rule, dict]:
    """The rule on the data, with the $5 floor of every recorded session (pinned and per session) from the
    recorded closes, and the context every session of the run records. With ``plan``, the pinned closes are
    written first when this is the tracker's first real run (``pinned``)."""
    pin, pin_info = pinned(data, out, plan, dry_run) if plan is not None else load_pin(out)
    rf, diffs = price_ok_as_recorded(data.rf, recorded_closes(out, pin), data.prices.close)
    ctx = {"exits": exits, "exits_sha256": cw_lock.sha256(EXITS) if EXITS.exists() else None, "data": data,
           "closes_differ": diffs, "pin": pin_info, "lock_sha256": (lock or {}).get("lock_sha256")}
    return cw.Rule(rf, data.prices), ctx


def run(data: Data, out: Path, now=None, plan: Plan | None = None, dry_run: bool = False,
        exits: dict | None = None) -> list[dict]:
    """Process every pending session in order (each from rows through it only), after the lock check."""
    lock = cw_lock.check_files()                            # before anything is read or written
    now = livecal.utc(now) if now is not None else livecal.now_utc()
    exits = load_exits() if exits is None else exits
    D = data.prices.dates[-1]
    check_exits_data(data, exits)
    check_data(data, D, now, exits)
    check_fresh(data.prices.dates, now)
    check_tables(D)
    plan = plan or make_plan(data.prices.dates)
    todo = pending(data.prices.dates, plan, out)            # a missed session is caught up, marked late
    for k in todo:                                          # every pending session is checked before anything is written
        Dk = data.prices.dates[k]
        check_data(cut(data, Dk), Dk, now, exits)
    rule, ctx = prepare(data, out, exits, plan, dry_run, lock)
    return [session(rule, k, plan, out, now, {"source": data.source, **data.report}, dry_run=dry_run, ctx=ctx)
            for k in todo]


def rehearse(first, last, out: Path, countable_after) -> dict:
    """Replay dev sessions one by one on dev inputs, each with the data cut at that session and a clock
    31 minutes after its close (the rehearsal CW.md section 8 requires; no 2026 data). No exit is declared
    on dev. The lock is checked first, and the closes before ``first`` are pinned from dev data."""
    lock = cw_lock.check_files()
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if last > pd.Timestamp("2025-12-31"):
        raise cw_lock.Refused("the rehearsal runs on dev sessions only")
    full = dev_data()
    plan = make_plan(full.prices.dates, track_from=first, countable_after=countable_after)
    rule, ctx = prepare(full, out, {}, plan, lock=lock)
    days = [k for k, d in enumerate(full.prices.dates) if first <= d <= last]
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
