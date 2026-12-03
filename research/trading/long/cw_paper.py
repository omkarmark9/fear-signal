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
append-only, one entry per name (ticker, date = its last session, reason, source); the read takes the
same file.

It refuses a stale panel (a later session's bars are final but the caches end earlier), a broken one
(price dates that are not the sessions the exchange held from the anchor, or usable bars in either cache
for fewer than 90% of the universe less the names declared to have left the market before the session,
never fewer than 75%), a declared exit that is not the name's last usable bar, and a session whose bars
are not final yet. It writes only under outputs/trading/long/CW/paper/ (or --out), append-only:

- tickets.jsonl  at each schedule day's close: every buy, roll and sell for the next open, per variant;
                 a name the variant still holds is never bought again (see divergences);
- fills.jsonl    at the next session's close: the open used, or "not entered" (no open, or untradable at
                 t); the position's planned exit open (the H-th session after its entry on the calendar
                 of the fill) and the ticket's late flag;
- marks.jsonl    at every close: each open position's return since entry, beta x its cohort's basket
                 since the same open, and its excess since entry (entry cost only);
- exits.jsonl    at the exit session's close: exit open, H-session gross and net returns at 10 and 25 bps,
                 the basket return, beta and the excess (engine.run_cohorts' trades.excess_net);
- divergences.jsonl  where the record departs from the rule recomputed on today's data: a name the rule
                 selects that the variant still holds (the rule's path moved, e.g. after a revision of
                 past bars; not bought again), a calendar correction (a closure declared or retracted after
                 a ticket or a fill), and a raw close the tracker recorded on a schedule day that the data
                 now give on the other side of $5 (a later split);
- session_<date>.json, written once per session (exclusive create): counts, next open's actions, the tier,
                 the inputs' SHA-256 (the input files, and the panel through the session), the coverage
                 floor and the declared exits; on schedule days every name's raw close as it stood at the
                 close; at the sample's 242nd session the harm decision only ("continue", or the stop).

Positions exit by date. A position's planned exit open is fixed at its fill; its sell (or roll) ticket is
written at the close before that open, or, if the planned open is no longer a session (a closure declared
later), for the first session after it, with a calendar correction. A closure declared or retracted after
the tracker processed a session therefore never stalls it, and every position gets one closing ticket and
one exit. On every run the rule is recomputed from the anchor on today's data, with the $5 floor of each
schedule day the tracker already processed taken from the raw closes it recorded then.

Every row has an id, the code's SHA-256, data_through and its write time; a row written at or after the
next open is marked late, and a fill carries its ticket's late flag. A session already written is never
written again (rerunning writes nothing). A crash between files is repaired on the rerun: rows whose id is
already present are not appended twice. A correction is a new row citing the original (``correct``);
nothing is rewritten or deleted. Positions are those the tracker issued: names the rule still holds from
cohorts before the tracker started are not tracked, and no return of any session before the tracker's
start is computed.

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
    """SHA-256 of every input frame through the close of D (prices and rule features, values, dates and
    names): a revision of any past bar changes it, so two session files show whether the panel moved."""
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


def load_exits(path: Path | None = None) -> dict:
    """The declared exits, {ticker: its last session}, from the committed append-only file. Each entry has
    exactly ticker, date (YYYY-MM-DD, the name's last session), reason and source, and optionally
    declared_utc."""
    path = EXITS if path is None else Path(path)
    if not path.exists():
        return {}
    doc = json.loads(path.read_text())
    out: dict = {}
    for e in doc.get("exits", []):
        if not (_EXIT_KEYS <= set(e) <= _EXIT_KEYS | {"declared_utc"}):
            raise cw_lock.Refused(f"{path.name}: an exit needs exactly ticker, date, reason and source "
                                  f"(and optionally declared_utc): {e}")
        t = str(e["ticker"])
        if t not in universe.tickers():
            raise cw_lock.Refused(f"{path.name}: {t!r} is not a universe ticker")
        if t in out:
            raise cw_lock.Refused(f"{path.name}: {t} is declared to exit twice")
        if not str(e["reason"]).strip() or not str(e["source"]).strip():
            raise cw_lock.Refused(f"{path.name}: {t} needs a reason and a source")
        try:
            d = pd.Timestamp(str(e["date"]))
        except ValueError:
            raise cw_lock.Refused(f"{path.name}: {t}'s date {e['date']!r} is not a date") from None
        if str(d.date()) != str(e["date"]) or d < cw.ANCHOR:
            raise cw_lock.Refused(f"{path.name}: {t}'s date must be YYYY-MM-DD on or after {cw.ANCHOR.date()}")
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
    with no bar after it in either, on or before the data's last session."""
    if not exits:
        return
    last = last_usable(data)
    end = data.prices.dates[-1]
    bad = [f"{t}={d.date()} (last usable bar {last[t].date() if t in last else None})"
           for t, d in sorted(exits.items()) if d > end or last.get(t) != d]
    if bad:
        raise cw_lock.Refused(f"declared exits must be each name's last usable bar, on or before the data's last "
                              f"session ({end.date()}): {bad}")


# ------------------------------------------------------------------------------------------ calendar

@dataclass
class Plan:
    """Session positions from the anchor, the schedule, and the sample's dates."""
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
    exit_planned: pd.Timestamp | None = None     # the H-th session after the entry, on the calendar of the fill
    tier: int = 0

    @property
    def H(self) -> int:
        return cw.VARIANTS[self.variant]


def _position(t: dict, entry, exit_planned) -> Position:
    return Position(t["variant"], pd.Timestamp(t["signal_date"]), t["ticker"], pd.Timestamp(entry),
                    float(t["inputs"]["beta"]), int(t["shares"]) if t.get("shares") is not None else None,
                    t["sample"], t["id"], pd.Timestamp(exit_planned) if exit_planned else None, int(t.get("tier", 0)))


def positions(out: Path) -> list[Position]:
    """The tracker's entered positions, from its own tickets and fills (corrections applied)."""
    tickets = {r["id"]: r for r in read_rows(out, "tickets") if r.get("action") in ("buy", "roll")}
    return [_position(tickets[f["ticket_id"]], f["date"], f.get("exit_planned"))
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


# ------------------------------------------------------------------------------------------ recorded closes

def recorded_closes(out: Path) -> pd.DataFrame:
    """Every name's raw close on each schedule day the tracker processed, as it stood at that close (the
    session files' schedule_closes); dates x tickers, NaN where no close was recorded."""
    rows = {}
    for p in sorted(out.glob("session_*.json")) if out.exists() else []:
        s = json.loads(p.read_text())
        rc = (s.get("schedule_closes") or {}).get("raw_close")
        if rc:
            rows[pd.Timestamp(s["date"])] = {k: (np.nan if v is None else float(v)) for k, v in rc.items()}
    if not rows:
        return pd.DataFrame(columns=universe.tickers(), dtype=float)
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=universe.tickers()).sort_index()


def price_ok_as_recorded(rf: signals.RuleFeatures, rec: pd.DataFrame | None, close: pd.DataFrame | None = None):
    """(rf, differences): the $5 floor (price_ok) of each recorded schedule day taken from the raw closes the
    tracker recorded at that close, where it recorded a finite one; elsewhere the data's own. A vendor's
    'Close' is re-scaled by every later split, so a level filter on today's data would use split information
    from after t (review finding F2). Each name-day where the recorded close and today's data fall on
    different sides of $5 is a difference (a correction of fact)."""
    if rec is None or rec.empty:
        return rf, []
    po = rf.price_ok.copy()
    diffs = []
    for d, row in rec.iterrows():
        if d not in po.index:
            continue                               # no longer a session (a closure declared later)
        r = row.reindex(po.columns).astype(float)
        fin = r.notna().to_numpy()
        want = (r >= PRICE_FLOOR).to_numpy()
        have = po.loc[d].to_numpy(bool)
        for j in np.flatnonzero(fin & (want != have)):
            tk = po.columns[j]
            diffs.append({"date": str(d.date()), "ticker": tk, "recorded_close": _f(r.iloc[j], 4),
                          "data_close": _f(close.at[d, tk], 4) if close is not None and tk in close.columns else None,
                          "price_ok_recorded": bool(want[j]), "price_ok_data": bool(have[j])})
        vals = po.loc[d].to_numpy(bool).copy()
        vals[fin] = want[fin]
        po.loc[d] = vals
    return replace(rf, price_ok=po), diffs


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
    """Stale: a session after the data's last one is already final."""
    nxt = livecal.next_session(dates[-1])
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
    """The open at which a sell or roll ticket closes the position it cites (a roll's exit_open is the new
    position's planned exit; it closes the old one at its entry open)."""
    return pd.Timestamp(t["exit_open"] if t["action"] == "sell" else t["entry_open"])


def session(rule: cw.Rule, i: int, plan: Plan, out: Path, now: pd.Timestamp, report: dict | None = None,
            dry_run: bool = False, ctx: dict | None = None) -> dict:
    """Everything the tracker writes at the close of session i (rows <= i only). ``ctx``: the declared exits,
    the exits file's SHA-256, the data as loaded (for the panel hash) and the recorded-close differences."""
    ctx = ctx or {}
    p = rule.prices
    dates = p.dates
    D = dates[i]
    sfile = out / f"session_{D.date()}.json"
    if sfile.exists():
        return {"date": str(D.date()), "status": "already written; nothing new"}
    nxt = livecal.next_session(D)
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

    for x in ctx.get("closes_differ", []):
        divergence("recorded_close", f"{x['date']}:{x['ticker']}", **x,
                   note="the raw close the tracker recorded at that schedule day's close and today's data fall on "
                        "different sides of $5 (a split after the day); the recorded close decides the $5 floor")
    tickets = read_rows(out, "tickets")
    exited = {x["ticket_id"] for x in read_rows(out, "exits") if x.get("ticket_id")}
    filled = {f["ticket_id"] for f in corrected(read_rows(out, "fills")) if f.get("ticket_id")}
    closing = {t["closes_position"]: t for t in tickets
               if t.get("action") in ("sell", "roll") and t.get("closes_position")}
    # 1. fills: every buy or roll ticket signalled before D without a fill fills at D's open (normally the
    #    session after its signal; later only if the calendar moved)
    new_pos = []
    for t in tickets:
        if t.get("action") not in ("buy", "roll") or t["id"] in filled or pd.Timestamp(t["signal_date"]) >= D:
            continue
        j = col[t["ticker"]]
        H = cw.VARIANTS[t["variant"]]
        ts = pos_ix.get(pd.Timestamp(t["signal_date"]), i - 1)
        entered = bool(ok_t[ts, j] and np.isfinite(ao[i, j]))
        reason = None if entered else ("no open at the entry session" if not np.isfinite(ao[i, j])
                                       else "untradable at the signal close (no close, or 20-session median "
                                            "dollar volume < $5M)")
        raw_open = ao[i, j] * raw_c[i, j] / ac[i, j] if entered and np.isfinite(ac[i, j]) else None
        try:
            xp = str(livecal.sessions_after(D, H)[-1].date()) if entered else None
        except ValueError:
            xp = None                                       # the NYSE tables end: dated from today's calendar later
        row = {"id": f"F:{t['variant']}:{t['signal_date']}:{t['ticker']}", "ticket_id": t["id"],
               "variant": t["variant"], "ticker": t["ticker"], "signal_date": t["signal_date"],
               "date": str(D.date()), "status": "entered" if entered else "not entered",
               "reason": reason, "open_adj": _f(ao[i, j]) if entered else None,
               "open_raw": _f(raw_open), "exit_planned": xp, "ticket_late": bool(t.get("late")), **stamp}
        if t.get("late"):
            row["note"] = ("the ticket was written at or after this open, so this fill is a paper reconstruction, "
                           "not an order that could have been placed")
        if t.get("entry_open") and t["entry_open"] != str(D.date()):
            row["calendar_correction"] = (f"planned entry {t['entry_open']}; {D.date()} is the first session after "
                                          f"the signal in today's data (a closure declared or retracted after the "
                                          f"ticket)")
            divergence("calendar_correction", f"fill:{t['id']}", ticket_id=t["id"], note=row["calendar_correction"])
        rows["fills"].append(row)
        if entered:
            new_pos.append(_position(t, D, xp))
    held = {q.ticket_id: q for q in positions(out)}
    for q in new_pos:
        held.setdefault(q.ticket_id, q)
    # 2. exits at today's open, marks at today's close
    open_now = []                                            # (position, its entry row in today's data)
    for q in held.values():
        if q.ticket_id in exited:
            continue
        e = pos_ix.get(q.entry)
        if e is None:                                       # the entry session was declared closed after the fill
            e = _first_on_or_after(dates, q.entry)
            if e > i:
                continue
            divergence("calendar_correction", f"entry:{q.ticket_id}", ticket_id=q.ticket_id,
                       note=f"the entry session {q.entry.date()} is not a session in today's data (declared closed "
                            f"after the fill); the position is valued from {dates[e].date()}'s open")
        if e > i:
            continue
        j = col[q.ticker]
        univ = np.flatnonzero(ok_t[max(e - 1, 0)] & np.isfinite(ao[e]))
        ct = closing.get(q.ticket_id)
        if ct is not None and closes_at(ct) <= D:
            v = engine._paths(ao, ac, e, i, np.array([j]))[0, -1]
            vb = engine._paths(ao, ac, e, i, univ)[:, -1].mean()
            R, RB = v - 1, vb - 1
            rec = {"id": f"X:{q.variant}:{q.signal_date.date()}:{q.ticker}", "ticket_id": q.ticket_id,
                   "variant": q.variant, "ticker": q.ticker, "signal_date": str(q.signal_date.date()),
                   "entry": str(dates[e].date()), "exit_open": str(D.date()), "H": q.H,
                   "sessions_held": int(i - e), "sample": q.tag,
                   "exit_open_adj": _f(ao[i, j]), "exit_open_missing": bool(not np.isfinite(ao[i, j])),
                   "ret_gross": _f(R), "basket_ret": _f(RB), "beta": _f(q.beta), "shares": q.shares}
            for bps in (10, 25):
                c = bps / 1e4
                rec[f"ret_net_{bps}bps"] = _f((1 - c) ** 2 * (1 + R) - 1)
                rec[f"excess_net_{bps}bps"] = _f(R - q.beta * RB - (1 - (1 - c) ** 2))
            cal = []
            if closes_at(ct) != D:
                cal.append(f"the sell was planned for the open of {closes_at(ct).date()}, which is not a session in "
                           f"today's data (declared closed after the ticket); sold at {D.date()}'s open")
            if i - e != q.H:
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
    # 3. tickets for the next open: a closing ticket for every position whose planned exit is the next open
    #    (or has passed), and on schedule days from the tracker's start, the rule's new names
    why_stopped = stopped(out)
    tier = tier_in_force(D)
    exiting = {v: {} for v in cw.ORDER}                      # positions that leave at the next open
    leaving = set()                                          # ticket ids: a closing ticket is already out
    for q, e in open_now:
        ct = closing.get(q.ticket_id)
        if ct is not None:                                  # written before a session was inserted (a retraction)
            if closes_at(ct) <= nxt:
                leaving.add(q.ticket_id)
            continue
        X = q.exit_planned
        if X is None:                                       # a fill without one: the H-th session after its entry
            k = plan.pos(dates[e]) + q.H
            X = plan.cal[k] if k < len(plan.cal) else None
        if X is None or X > nxt:
            continue
        exiting[q.variant][q.ticker] = q
        if X < nxt:
            divergence("calendar_correction", f"sell:{q.ticket_id}", ticket_id=q.ticket_id,
                       note=f"the planned exit open {X.date()} is not a session in today's data or has passed "
                            f"without a sell; sold at the next open, {nxt.date()}")
    holding = {v: {} for v in cw.ORDER}                      # positions still held after the next open
    for q, e in open_now:
        if q.ticket_id not in leaving and exiting[q.variant].get(q.ticker) is not q:
            holding[q.variant][q.ticker] = q
    schedule_day = bool(plan.is_schedule(D))
    tracking = bool(D >= plan.track_from)
    actions = []
    inp = None
    for name in cw.ORDER:
        new = []
        if schedule_day and tracking and not why_stopped:
            path = rule.selected(name)
            sel = path.iloc[i]
            new = list(sel.index[sel.to_numpy(bool)])
            for tk in [x for x in new if x in holding[name]]:  # the rule's path moved (review finding VP-1)
                q = holding[name][tk]
                ptk = path[tk]
                recent = ptk[(ptk.index >= q.signal_date - pd.Timedelta(days=200)) & (ptk.index <= D)]
                divergence("held_not_rebought", f"{name}:{D.date()}:{tk}", variant=name, ticker=tk,
                           ticket_id=q.ticket_id, held_from=str(q.signal_date.date()), entry=str(q.entry.date()),
                           exit_planned=str(q.exit_planned.date()) if q.exit_planned is not None else None,
                           recomputed_path={"selected_on": [str(d.date()) for d in recent.index[recent.to_numpy(bool)]],
                                            "selects_on_the_held_signal_date":
                                                bool(ptk.get(q.signal_date, False)) if q.signal_date in ptk.index
                                                else None},
                           note="the rule recomputed from the anchor on today's data selects a name this variant "
                                "still holds (a name is held at most once per variant, CW.md 3.4): its path no longer "
                                "holds it, e.g. after a revision of past bars; not bought again")
            new = [x for x in new if x not in holding[name]]
            prev = [pd.Timestamp(t["signal_date"]) for t in tickets
                    if t["variant"] == name and t.get("action") in ("buy", "roll")]
            if new and prev:
                gap = i - _first_on_or_after(dates, max(prev))
                if 0 < gap < cw.STEP:
                    divergence("calendar_correction", f"cohort:{name}:{D.date()}", variant=name,
                               note=f"this schedule day is {gap} sessions after the variant's cohort of "
                                    f"{max(prev).date()}: the schedule moved (a closure declared or retracted after "
                                    f"that cohort); names still held are not bought again")
        names = sorted(set(new) | set(exiting[name]), key=lambda x: col[x])
        if not names:
            continue
        if inp is None:
            inp = rule.inputs_at(D, list(cols)).set_index("ticker")
        try:
            exit_plan = str(livecal.sessions_after(nxt, cw.VARIANTS[name])[-1].date())
        except ValueError:
            exit_plan = None                                # the NYSE tables end: dated once extended
        for tk in names:
            j = col[tk]
            act = "roll" if (tk in new and tk in exiting[name]) else ("buy" if tk in new else "sell")
            q_out = exiting[name].get(tk)
            raw = raw_c[i, j]
            shares = int(PAPER_NOTIONAL // raw) if (act != "sell" and np.isfinite(raw) and raw > 0) else None
            x = inp.loc[tk]
            row = {"id": f"T:{name}:{D.date()}:{tk}:{act}", "variant": name, "signal_date": str(D.date()),
                   "ticker": tk, "tier": (tier["tier"] if name == cw.PRIMARY else 0) if act != "sell" else q_out.tier,
                   "action": act,
                   "shares": shares if act != "sell" else q_out.shares,
                   "shares_sold": q_out.shares if act in ("roll", "sell") else None,
                   "entry_open": str(nxt.date()) if act != "sell" else None,
                   "exit_open": exit_plan if act != "sell" else str(nxt.date()),
                   "sample": plan.tag(name, D) if act != "sell" else q_out.tag,
                   "closes_position": q_out.ticket_id if q_out is not None else None,
                   "inputs": {k: (_f(x[k]) if k not in ("segment", "nd1_block", "beta_missing") else
                                  (bool(x[k]) if k != "segment" else x[k]))
                              for k in ("MOM", "ID", "n", "MOM_rank", "ID_rank", "n_U", "n_winners", "n_CW",
                                        "beta", "beta_missing", "sigma", "segment", "raw_close", "dv_med20",
                                        "nd1_block", "M_pct")},
                   **stamp}
            if act == "sell":
                row["inputs"] = {"beta": _f(q_out.beta)}
                if not (schedule_day and tracking):
                    row["calendar_correction"] = (f"{D.date()} is not a schedule day: the schedule moved after the "
                                                  f"fill (a closure declared or retracted); the position leaves at its "
                                                  f"planned exit")
                    divergence("calendar_correction", f"sell:{q_out.ticket_id}", ticket_id=q_out.ticket_id,
                               note=row["calendar_correction"])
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
    rows["divergences"] = list(div.values())
    have_div = {r["id"] for r in read_rows(out, "divergences")}
    counts = {k: len(v) for k, v in rows.items()}
    counts["divergences"] = sum(1 for r in rows["divergences"] if r["id"] not in have_div)
    counts["open_after_close"] = {v: int(sum(1 for q, _ in open_now if q.variant == v)) for v in cw.ORDER}
    data = ctx.get("data")
    exits = ctx.get("exits") or {}
    n_px, n_r = coverage(data, D) if data is not None else (None, None)
    srec = {"date": str(D.date()), "next_open": str(nxt.date()), "tier": tier["tier"],
            "schedule_day": schedule_day, "tracking": tracking,
            "counts": counts, "next_open_actions": actions, "stopped": why_stopped,
            "divergences": [r["id"] for r in rows["divergences"] if r["id"] not in have_div],
            "sample": {"countable_after_utc": iso(plan.countable_after) if plan.countable_after is not None else None,
                       "first_session": str(plan.sample[0].date()) if plan.sample else None,
                       "last_session": str(plan.sample[1].date()) if plan.sample else None},
            "inputs_sha256": {"files": (report or {}).get("input_sha256"),
                              "panel_through_session": panel_sha256(data.rf, data.prices, D) if data is not None
                              else panel_sha256(rule.rf, p, D),
                              "exits_file": ctx.get("exits_sha256")},
            "coverage": {"floor": round(floor_names(D, exits), 2), "price_cache": n_px, "model1_returns": n_r,
                         "exits_declared": {t: str(d.date()) for t, d in sorted(exits.items())}},
            "data": {k: v for k, v in (report or {}).items() if k not in ("history_bars_filled", "input_sha256")},
            **stamp}
    if tier["tier"]:
        srec["tier_detail"] = tier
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


def prepare(data: Data, out: Path, exits: dict) -> tuple[cw.Rule, dict]:
    """The rule on the data, with the $5 floor of recorded schedule days from the recorded closes, and the
    context every session of the run records."""
    rf, diffs = price_ok_as_recorded(data.rf, recorded_closes(out), data.prices.close)
    ctx = {"exits": exits, "exits_sha256": cw_lock.sha256(EXITS) if EXITS.exists() else None, "data": data,
           "closes_differ": diffs}
    return cw.Rule(rf, data.prices), ctx


def run(data: Data, out: Path, now=None, plan: Plan | None = None, dry_run: bool = False,
        exits: dict | None = None) -> list[dict]:
    """Process every pending session in order (each from rows through it only)."""
    now = livecal.utc(now) if now is not None else livecal.now_utc()
    exits = load_exits() if exits is None else exits
    D = data.prices.dates[-1]
    check_exits_data(data, exits)
    check_data(data, D, now, exits)
    check_fresh(data.prices.dates, now)
    plan = plan or make_plan(data.prices.dates)
    rule, ctx = prepare(data, out, exits)
    out_ = []
    for k in pending(data.prices.dates, plan, out):         # a missed session is caught up, marked late
        Dk = data.prices.dates[k]
        check_data(cut(data, Dk), Dk, now, exits)
        out_.append(session(rule, k, plan, out, now, {"source": data.source, **data.report}, dry_run=dry_run,
                            ctx=ctx))
    return out_


def rehearse(first, last, out: Path, countable_after) -> dict:
    """Replay dev sessions one by one on dev inputs, each with the data cut at that session and a clock
    31 minutes after its close (the rehearsal CW.md section 8 requires; no 2026 data). No exit is declared
    on dev."""
    full = dev_data()
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if last > pd.Timestamp("2025-12-31"):
        raise cw_lock.Refused("the rehearsal runs on dev sessions only")
    plan = make_plan(full.prices.dates, track_from=first, countable_after=countable_after)
    rule, ctx = prepare(full, out, {})
    days = [k for k, d in enumerate(full.prices.dates) if first <= d <= last]
    log = []
    for k in days:
        D = full.prices.dates[k]
        now = livecal.close_utc(D) + pd.Timedelta(minutes=31)
        check_data(cut(full, D), D, now, {})
        log.append(session(rule, k, plan, out, now, {"source": full.source, **full.report}, ctx=ctx))
    return {"sessions": len(log), "plan": {"track_from": str(plan.track_from.date()),
                                           "countable": {v: [str(d.date()) for d in x] for v, x in plan.countable.items()}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CW's daily paper tracker (Tier 0)")
    ap.add_argument("--out", default=str(PAPER))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rehearse-dev", nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--countable-after", default="2025-01-01T00:00:00Z", help="rehearsal only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.rehearse_dev:
        if out.resolve() == PAPER.resolve():
            raise cw_lock.Refused("a rehearsal never writes the live record; pass --out")
        print(json.dumps(rehearse(*a.rehearse_dev, out, a.countable_after), indent=1))
        return 0
    data = live_data(closed=livecal.closures())
    res = run(data, out, dry_run=a.dry_run)
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except cw_lock.Refused as exc:
        print("refused:", exc)
        sys.exit(3)
