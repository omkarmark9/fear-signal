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

It refuses a stale panel (a later session's bars are final but the caches end earlier), a broken one
(price dates that are not the sessions the exchange held from the anchor, or usable bars for fewer than
90% of the universe on the session), and a session whose bars are not final yet. It writes only under
outputs/trading/long/CW/paper/ (or --out), append-only:

- tickets.jsonl  at each schedule day's close: every buy, roll and sell for the next open, per variant;
- fills.jsonl    at the next close: the open used, or "not entered" (no open, or untradable at t);
- marks.jsonl    at every close: each open position's return since entry, beta x its cohort's basket
                 since the same open, and its excess since entry (entry cost only);
- exits.jsonl    at the exit session's close: exit open, H-session gross and net returns at 10 and 25 bps,
                 the basket return, beta and the excess (engine.run_cohorts' trades.excess_net);
- session_<date>.json, written once per session (exclusive create): counts, next open's actions, tier;
                 at the sample's 242nd session the harm decision only ("continue", or the stop).

Every row has an id, the code's SHA-256, data_through and its write time; a row written at or after the
next open is marked late. A session already written is never written again (rerunning writes nothing).
A crash between files is repaired on the rerun: rows whose id is already present are not appended
twice. A correction is a new row citing the original (``correct``); nothing is rewritten or deleted.
Positions are those the tracker issued: names the rule still holds from cohorts before the tracker
started are not tracked, and no return of any session before the tracker's start is computed.
"""

from __future__ import annotations

import argparse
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
FILES = ("tickets", "fills", "marks", "exits")
PAPER_NOTIONAL = 10_000.0          # USD per position for the paper share count (Tier 0; no money)
N_COUNTABLE = {"CW1": 21, "CW2": 18}
SAMPLE_EXIT = 64                   # the sample ends at the 21st cohort's exit, t21 + 64 sessions
INTERIM_SESSION = 242
HARM_T = -2.0
MIN_SHARE = 0.90
COVER_END = min(pd.Timestamp(livecal.HALF_DAYS_COVER_THROUGH),
                calendar.NYSE_HOLIDAYS.max() + pd.offsets.YearEnd(0))


def code_sha256() -> dict:
    return {"cw.py": cw.code_sha256(), "cw_paper.py": cw_lock.sha256(Path(__file__)),
            "cw_lock.py": cw_lock.sha256(Path(cw_lock.__file__))}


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


def live_data(closed) -> Data:
    """Model 2's live inputs, as trading-live builds them (reads the live caches; pulls nothing)."""
    from fearsignal.trading import live
    try:
        mk, st, rf, prices, report = live.state(closed=closed)
    except RuntimeError as exc:                  # e.g. the two live caches end on different sessions
        raise cw_lock.Refused(f"live inputs: {exc}") from None
    return Data(rf, prices, "live", report)


def dev_data() -> Data:
    """Dev inputs only (the rehearsal): cw_dev's loaders, cut at 2025-12-31 on reading."""
    import cw_dev
    rf, prices, hashes = cw_dev.load_dev()
    return Data(rf, prices, "dev rehearsal", {"input_sha256": hashes})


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
    new = [r for r in rows if r["id"] not in have]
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
    shares: int
    tag: str
    ticket_id: str

    @property
    def H(self) -> int:
        return cw.VARIANTS[self.variant]


def positions(out: Path) -> list[Position]:
    """The tracker's entered positions, from its own tickets and fills."""
    tickets = {r["id"]: r for r in read_rows(out, "tickets") if r.get("action") in ("buy", "roll")}
    out_ = []
    for f in read_rows(out, "fills"):
        if f.get("status") != "entered" or f["ticket_id"] not in tickets:
            continue
        t = tickets[f["ticket_id"]]
        out_.append(Position(t["variant"], pd.Timestamp(t["signal_date"]), t["ticker"], pd.Timestamp(f["date"]),
                             float(t["inputs"]["beta"]), int(t["shares"]), t["sample"], t["id"]))
    return out_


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


# ------------------------------------------------------------------------------------------ checks

def check_data(data: Data, D: pd.Timestamp, now: pd.Timestamp) -> None:
    """Refuse a session that is not final, a stale panel or a broken one."""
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
    p = data.prices
    ok = (p.adj_close.iloc[-1].notna() & p.adj_open.iloc[-1].notna()).reindex(universe.tickers(), fill_value=False)
    if ok.sum() < MIN_SHARE * len(universe.tickers()):
        raise cw_lock.Refused(f"broken panel: usable bars for {int(ok.sum())} of {len(universe.tickers())} names on "
                              f"{D.date()} (90% needed)")
    r_ok = data.rf.r.iloc[-1].notna().sum()
    if r_ok < MIN_SHARE * len(universe.tickers()):
        raise cw_lock.Refused(f"broken panel: model 1's panel has returns for {int(r_ok)} names on {D.date()}")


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


def session(rule: cw.Rule, i: int, plan: Plan, out: Path, now: pd.Timestamp, report: dict | None = None,
            dry_run: bool = False) -> dict:
    """Everything the tracker writes at the close of session i (rows <= i only)."""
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
    # 1. fills for the previous session's tickets
    if i >= 1:
        prev = dates[i - 1]
        for t in read_rows(out, "tickets"):
            if t["action"] not in ("buy", "roll") or pd.Timestamp(t["signal_date"]) != prev:
                continue
            j = col[t["ticker"]]
            entered = bool(ok_t[i - 1, j] and np.isfinite(ao[i, j]))
            reason = None if entered else ("no open at the entry session" if not np.isfinite(ao[i, j])
                                           else "untradable at the signal close (no close, or 20-session median "
                                                "dollar volume < $5M)")
            raw_open = ao[i, j] * raw_c[i, j] / ac[i, j] if entered and np.isfinite(ac[i, j]) else None
            rows["fills"].append({"id": f"F:{t['variant']}:{t['signal_date']}:{t['ticker']}", "ticket_id": t["id"],
                                  "variant": t["variant"], "ticker": t["ticker"], "signal_date": t["signal_date"],
                                  "date": str(D.date()), "status": "entered" if entered else "not entered",
                                  "reason": reason, "open_adj": _f(ao[i, j]) if entered else None,
                                  "open_raw": _f(raw_open), **stamp})
    held = {q.ticket_id: q for q in positions(out)}
    issued = {x["id"]: x for x in read_rows(out, "tickets")}
    for f in rows["fills"]:                            # positions entered at today's open
        if f["status"] == "entered" and f["ticket_id"] not in held:
            t = issued[f["ticket_id"]]
            held[t["id"]] = Position(t["variant"], pd.Timestamp(t["signal_date"]), t["ticker"], D,
                                     float(t["inputs"]["beta"]), int(t["shares"]), t["sample"], t["id"])
    held = list(held.values())
    # 2. exits at today's open, marks at today's close
    open_now = []
    for q in held:
        e = pos_ix.get(q.entry)
        if e is None or e > i:
            continue
        j = col[q.ticker]
        t = e - 1
        univ = np.flatnonzero(ok_t[t] & np.isfinite(ao[e]))
        if e + q.H == i:
            v = engine._paths(ao, ac, e, i, np.array([j]))[0, -1]
            vb = engine._paths(ao, ac, e, i, univ)[:, -1].mean()
            R, RB = v - 1, vb - 1
            rec = {"id": f"X:{q.variant}:{q.signal_date.date()}:{q.ticker}", "ticket_id": q.ticket_id,
                   "variant": q.variant, "ticker": q.ticker, "signal_date": str(q.signal_date.date()),
                   "entry": str(q.entry.date()), "exit_open": str(D.date()), "H": q.H, "sample": q.tag,
                   "exit_open_adj": _f(ao[i, j]), "exit_open_missing": bool(not np.isfinite(ao[i, j])),
                   "ret_gross": _f(R), "basket_ret": _f(RB), "beta": _f(q.beta), "shares": q.shares}
            for bps in (10, 25):
                c = bps / 1e4
                rec[f"ret_net_{bps}bps"] = _f((1 - c) ** 2 * (1 + R) - 1)
                rec[f"excess_net_{bps}bps"] = _f(R - q.beta * RB - (1 - (1 - c) ** 2))
            rows["exits"].append({**rec, **stamp})
        elif e + q.H > i:
            open_now.append(q)
            v = _value(ac, ao, e, i, j)[0]
            vb = _value(ac, ao, e, i, univ).mean()
            rows["marks"].append({"id": f"M:{q.variant}:{q.signal_date.date()}:{q.ticker}:{D.date()}",
                                  "ticket_id": q.ticket_id, "variant": q.variant, "ticker": q.ticker,
                                  "signal_date": str(q.signal_date.date()), "entry": str(q.entry.date()),
                                  "sample": q.tag, "session_of_hold": int(i - e + 1), "close_adj": _f(ac[i, j]),
                                  "close_raw": _f(raw_c[i, j]), "ret_since_entry": _f(v - 1),
                                  "beta": _f(q.beta), "basket_since_entry": _f(vb - 1),
                                  "excess_since_entry": _f(v - 1 - q.beta * (vb - 1) - cw.BASE_BPS / 1e4),
                                  **stamp})
    # 3. tickets for the next open (schedule days from the tracker's start)
    why_stopped = stopped(out)
    actions = []
    if plan.is_schedule(D) and D >= plan.track_from:
        inp = None
        for name in cw.ORDER:
            sel = rule.selected(name).iloc[i]
            new = list(sel.index[sel.to_numpy(bool)])
            exiting = {q.ticker: q for q in open_now if q.variant == name and pos_ix[q.entry] + q.H == i + 1}
            if why_stopped:
                new = []
            names = sorted(set(new) | set(exiting), key=lambda x: col[x])
            if inp is None:
                inp = rule.inputs_at(D, list(cols)).set_index("ticker")
            try:
                exit_plan = livecal.sessions_after(D, 1 + cw.VARIANTS[name])[-1]
                exit_plan = str(exit_plan.date())
            except ValueError:
                exit_plan = None                              # the NYSE tables end: dated once extended
            for tk in names:
                j = col[tk]
                act = "roll" if (tk in new and tk in exiting) else ("buy" if tk in new else "sell")
                raw = raw_c[i, j]
                shares = int(PAPER_NOTIONAL // raw) if (act != "sell" and np.isfinite(raw) and raw > 0) else None
                x = inp.loc[tk]
                row = {"id": f"T:{name}:{D.date()}:{tk}:{act}", "variant": name, "signal_date": str(D.date()),
                       "ticker": tk, "tier": 0, "action": act,
                       "shares": shares if act != "sell" else exiting[tk].shares,
                       "shares_sold": exiting[tk].shares if act in ("roll", "sell") else None,
                       "entry_open": str(nxt.date()) if act != "sell" else None,
                       "exit_open": exit_plan if act != "sell" else str(nxt.date()),
                       "sample": plan.tag(name, D) if act != "sell" else exiting[tk].tag,
                       "closes_position": exiting[tk].ticket_id if tk in exiting else None,
                       "inputs": {k: (_f(x[k]) if k not in ("segment", "nd1_block", "beta_missing") else
                                      (bool(x[k]) if k != "segment" else x[k]))
                                  for k in ("MOM", "ID", "n", "MOM_rank", "ID_rank", "n_U", "n_winners", "n_CW",
                                            "beta", "beta_missing", "sigma", "segment", "raw_close", "dv_med20",
                                            "nd1_block", "M_pct")},
                       **stamp}
                if act == "sell":
                    row["inputs"] = {"beta": _f(exiting[tk].beta)}
                rows["tickets"].append(row)
                actions.append({"variant": name, "ticker": tk, "action": act, "shares": row["shares"],
                                "at": str(nxt.date()) + " open"})
    else:                                                   # sells only happen after schedule days
        for q in open_now:
            if pos_ix[q.entry] + q.H == i + 1:
                raise RuntimeError(f"{q.ticker} exits at the next open but {D.date()} is not a schedule day")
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
    counts = {k: len(v) for k, v in rows.items()}
    counts["open_after_close"] = {v: int(sum(1 for q in open_now if q.variant == v)) for v in cw.ORDER}
    srec = {"date": str(D.date()), "next_open": str(nxt.date()), "tier": 0,
            "schedule_day": bool(plan.is_schedule(D)), "tracking": bool(D >= plan.track_from),
            "counts": counts, "next_open_actions": actions, "stopped": why_stopped,
            "sample": {"countable_after_utc": iso(plan.countable_after) if plan.countable_after is not None else None,
                       "first_session": str(plan.sample[0].date()) if plan.sample else None,
                       "last_session": str(plan.sample[1].date()) if plan.sample else None},
            "data": {k: v for k, v in (report or {}).items() if k != "history_bars_filled"}, **stamp}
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


def run(data: Data, out: Path, now=None, plan: Plan | None = None, dry_run: bool = False) -> list[dict]:
    """Process every pending session in order (each from rows through it only)."""
    now = livecal.utc(now) if now is not None else livecal.now_utc()
    D = data.prices.dates[-1]
    check_data(data, D, now)
    check_fresh(data.prices.dates, now)
    plan = plan or make_plan(data.prices.dates)
    rule = cw.Rule(data.rf, data.prices)
    out_ = []
    for k in pending(data.prices.dates, plan, out):         # a missed session is caught up, marked late
        Dk = data.prices.dates[k]
        check_data(cut(data, Dk), Dk, now)
        out_.append(session(rule, k, plan, out, now, {"source": data.source, **data.report}, dry_run=dry_run))
    return out_


def rehearse(first, last, out: Path, countable_after) -> dict:
    """Replay dev sessions one by one on dev inputs, each with the data cut at that session and a clock
    31 minutes after its close (the rehearsal CW.md section 8 requires; no 2026 data)."""
    full = dev_data()
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if last > pd.Timestamp("2025-12-31"):
        raise cw_lock.Refused("the rehearsal runs on dev sessions only")
    plan = make_plan(full.prices.dates, track_from=first, countable_after=countable_after)
    rule = cw.Rule(full.rf, full.prices)
    days = [k for k, d in enumerate(full.prices.dates) if first <= d <= last]
    log = []
    for k in days:
        D = full.prices.dates[k]
        now = livecal.close_utc(D) + pd.Timedelta(minutes=31)
        check_data(cut(full, D), D, now)
        log.append(session(rule, k, plan, out, now, {"source": full.source, **full.report}))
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
