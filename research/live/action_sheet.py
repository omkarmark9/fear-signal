"""A plain-language action sheet from the latest trading-live record.

Rewritten 2026-12-05 for audit finding F3 (fix items 1-8), with conflict C6's resolution and F11
fix item C. The sheet is the user's decision input at the open, so it states what trading-live's
record holds (src/fearsignal/trading/live.py, pinned by the prospective lock) and nothing else:

- The record: the latest close, at its highest revision. trading-live never overwrites a record:
  a rerun of the same close is live_<d>_r<k>.json with k = 2, 3, ... The base file live_<d>.json
  counts as revision 1, and revisions compare as integers (_r10 beats _r2). One line says so when
  the chosen revision's next-session actions or ND tier differ from the base record's.
- Staleness: a record is current only before 09:30 New York on its next_session. Otherwise the
  sheet prints STALE first and issues no typed exit, whatever an entry's family field says: each
  ND ticket, and any entry whose action is a typed exit, prints only as
  "do not add <ticker> until <window end>". (A Tier-0 ticket, "none (Tier 0)", carries no action
  and is printed as it is.)
- Actions: every next_session_actions entry with its tier and its action verbatim (SR's own text;
  ND's action and its long_put field). The sheet holds no tier of its own.
- Beside every typed exit: one caveat line on the evidence and on the noise of a single event.
- One ND status line from the record: tier and why, the monitor's suspension, demotions and
  pending review, the closed prospective events, the next guard look. A record at Tier 0 has no
  monitor, because trading-live runs none at Tier 0 (live.py, live_monitors). Never the monitor's
  running statistics, a ticket's marks or a working/not-working label: one ticket's running excess
  says almost nothing about the rule (audit F3).
- A pending review prints its own line after the status line, which keeps the record's tier (C6):
  "pending_review: Tier <n> after the read's review" when the record's prospective_read holds
  tier_after_review n (live.py:138), and a generic line when the live monitor's review is pending.
- A closing line built from ND's tier in the record. It says "(none for this session)" when the
  record holds no typed exit. At Tier 2 or above, ND long puts are marked not evaluated and not
  recommended (F11 C).
It computes nothing from outcomes.

Usage: python research/live/action_sheet.py [AS_OF] [--now TIME]
  AS_OF  a close, YYYY-MM-DD (default: the latest record);
  TIME   the time to judge staleness at, ISO 8601 with a zone (default: now),
         e.g. 2026-12-07T06:12-05:00.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from fearsignal import pipeline

LIVE = pipeline.OUT / "trading" / "live"
FC = pipeline.OUT / "live"
NY = "America/New_York"
OPEN = "09:30"                           # every session opens at 09:30 New York, early-close days too
NAME = re.compile(r"live_(\d{4}-\d{2}-\d{2})(?:_r(\d+))?\.json")
GUARD_EVERY, DEMOTE_FROM = 25, 40        # the declared monitors (src/fearsignal/trading/prospective.py:120-121)

# The caveat beside a typed exit is audit F3's fix item 5, word for word:
# - "dev edge marginal, 2026 read uninformative": README.md:49 (ND's dev and 2026 columns).
# - "sd about 11-14 points": audit estimate (2026-12-05), the sd of one ND1 event's 20-session excess.
#   No committed code in this batch computes it.
# - "an expected edge of 0-2": audit estimate (2026-12-05). It sits at or below the dev mean of +2.32%
#   per event (config/trading_selected.json:62) and the 2026 mean of +2.08%
#   (research/trading/v2/REVIEW_hvol_prospective.md:456).
EVIDENCE = "dev edge marginal, 2026 read uninformative"
NOISE = "one event's 20-session excess has sd about 11-14 points against an expected edge of 0-2"
PUTS = "ND long puts: not evaluated; not recommended"
PENDING = "pending_review: true (the record's tier stands; any later tier needs the declared review)"


# ----------------------------------------------------------------------------- the record

def _date(s) -> str | None:
    """``s`` if it is a date written YYYY-MM-DD, else None."""
    if not isinstance(s, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        return s if str(pd.Timestamp(s).date()) == s else None
    except ValueError:
        return None


def _revisions() -> dict[str, dict[int, Path]]:
    """{close: {revision: file}} over the trading-live records in LIVE. Other names are skipped."""
    found: dict[str, dict[int, Path]] = {}
    for p in sorted(LIVE.glob("live_*.json")):
        m = NAME.fullmatch(p.name)
        if not m:
            continue
        d, k = m.group(1), int(m.group(2)) if m.group(2) is not None else 1
        if _date(d) is None:
            raise SystemExit(f"{p.name}: not a record of a YYYY-MM-DD close; rename or remove it")
        if k in found.setdefault(d, {}):
            raise SystemExit(f"{p.name} and {found[d][k].name} are both revision {k} of the {d} close; "
                             "remove the one trading-live did not write")
        found[d][k] = p
    return found


def choose(as_of: str | None = None) -> tuple[str, int, Path, Path | None]:
    """(close, revision, its file, the base file or None): the latest close, or ``as_of``, at its
    highest revision. The base file is revision 1."""
    if as_of is not None and _date(as_of) is None:
        raise SystemExit(f"AS_OF {as_of!r} is not a YYYY-MM-DD date")
    found = _revisions()
    if not found:
        raise SystemExit(f"no trading-live record (live_<date>.json) in {LIVE}")
    d = as_of or max(found)
    if d not in found:
        raise SystemExit(f"no trading-live record of the {d} close in {LIVE}")
    k = max(found[d])
    return d, k, found[d][k], found[d].get(1)


def _read(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path.name}: not readable as JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise SystemExit(f"{path.name}: not a trading-live record")
    return doc


def _status(rec: dict) -> dict:
    s = rec.get("status")
    return s if isinstance(s, dict) else {}


def _nd(rec: dict) -> dict:
    nd = _status(rec).get("ND")
    return nd if isinstance(nd, dict) else {}


def _int(v) -> int | None:
    """A tier or a count as the record holds it (an int; an older file may hold a digit string), else None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
        return int(v)
    return None


def _tier_text(t: int | None) -> str:
    return f"Tier {t}" if t is not None else "tier not in record"


def _text(v) -> str | None:
    return v if isinstance(v, str) and v.strip() else None


# ----------------------------------------------------------------------------- time

def _now(now=None) -> pd.Timestamp:
    t = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if t.tzinfo is None:
        raise ValueError(f"now={now!r} has no time zone; give one, e.g. 2026-12-07T06:12-05:00")
    return t.tz_convert(NY)


def opens(day: str) -> pd.Timestamp:
    """09:30 New York on ``day``."""
    return pd.Timestamp(f"{day} {OPEN}").tz_localize(NY)


def current(rec: dict, now=None) -> bool:
    """True only before 09:30 New York on the record's next_session (a record without a readable
    next_session is never current)."""
    nxt = _date(rec.get("next_session"))
    return nxt is not None and _now(now) < opens(nxt)


# ----------------------------------------------------------------------------- lines

def _differences(rec: dict, base: dict) -> list[str]:
    out = []
    if rec.get("next_session_actions") != base.get("next_session_actions"):
        out.append("its next-session actions differ")
    t1, t0 = _int(_nd(rec).get("tier")), _int(_nd(base).get("tier"))
    if t1 != t0:
        out.append(f"ND's tier changed from {_tier_text(t0)} to {_tier_text(t1)}")
    return out


def _model1(rec: dict) -> str:
    m1 = rec.get("model1")
    row = m1[-1] if isinstance(m1, list) and m1 and isinstance(m1[-1], dict) else None
    if row is None:
        return "Model 1 (market fear): not in record."

    def num(k):
        try:
            return float(row.get(k))
        except (TypeError, ValueError):
            return None

    m, br = num("M_pct"), num("breadth")
    return ("Model 1 (market fear): " + ", ".join([
        f"M_pct {m:.2f}" if m is not None else "M_pct not in record",
        str(row["band"]) if _text(row.get("band")) else "band not in record",
        f"{br:.0%} of names not calm" if br is not None else "breadth not in record"]) + ".")


def _next_session(nxt: str | None) -> list[str]:
    fc = FC / f"forecast_{nxt}.json" if nxt else None
    if fc is None or not fc.exists():
        return []
    try:
        f = json.loads(fc.read_text())
        q = f["market"]["next_m_pct"]
        bands = sorted(f["market"]["next_band_probabilities"].items(), key=lambda kv: -kv[1])
        return [f"  Next session: M_pct median {q['q50']:.2f} (90% range {q['q05']:.2f}-{q['q95']:.2f}); "
                + ", ".join(f"{k} {v:.0%}" for k, v in bands[:3]) + "."]
    except (KeyError, TypeError, ValueError, AttributeError):
        return [f"  Next session: {fc.name} holds no readable market forecast."]


def _window_end(a: dict) -> str | None:
    w = _text(a.get("window"))
    return (w.split("->")[-1].strip() or None) if w and "->" in w else None


def caveat(t: int | None) -> str:
    """The caveat beside a typed exit. "Tier 1 pilot" only when the ticket's tier in the record is 1."""
    lead = "Tier 1 pilot" if t == 1 else f"Caveat ({_tier_text(t)})"
    return f"{lead}: {EVIDENCE}; {NOISE}."


def _typed(a) -> bool:
    """True when an entry's action is a typed exit, whatever its family field says."""
    act = _text(a.get("action")) if isinstance(a, dict) else None
    return bool(act and act.startswith("typed exit"))


def action_lines(a: dict, stale: bool) -> list[str]:
    """One next_session_actions entry, verbatim. On a stale record an ND ticket, and any entry whose
    action is a typed exit (with or without a family field), is only "do not add"."""
    fam = _text(a.get("family"))
    tic = _text(a.get("ticker")) or "ticker not in record"
    t = _int(a.get("tier"))
    act = _text(a.get("action"))
    head = f"  {fam or 'family not in record'} {tic} ({_tier_text(t)})"
    if stale and (_typed(a) or (fam == "ND" and not (act and act.startswith("none")))):
        end = _window_end(a)
        return [f"{head}: do not add {tic} until {end or 'its window ends (window not in record)'}."]
    w = _text(a.get("window"))
    line = f"{head}: {act or 'action not in record'}. " + (f"Window {w}." if w else "Window not in record.")
    if fam == "ND" or "long_put" in a:
        lp = _text(a.get("long_put"))
        line += f" Long put: {lp or 'not in record'}"
        if (t is not None and t >= 2) or (lp and lp.startswith("allowed")):
            line += f" ({PUTS})"
        line += "."
    return [line] + ([f"    {caveat(t)}"] if _typed(a) else [])


def _flag(v) -> str:
    return "not in record" if v is None else ("true" if v else "false")


def nd_status(rec: dict) -> list[str]:
    """ND's status line from the record, which keeps the record's tier, then one line for each pending
    review (C6): the read's claim, "pending_review: Tier <n> after the read's review", and the live
    monitor's, a generic line."""
    nd = _nd(rec)
    if not nd:
        return ["ND status: not in record."]
    t = _int(nd.get("tier"))
    parts = [f"ND status: {_tier_text(t)} ({_text(nd.get('why')) or 'why not in record'})"]
    read = nd.get("prospective_read") if isinstance(nd.get("prospective_read"), dict) else {}
    after_review = read.get("tier_after_review")
    read_pending = after_review is not None        # the read's claim waits for the review (live.py:138)
    mon = nd.get("monitor")
    mon_pending = isinstance(mon, dict) and bool(mon.get("pending_review"))
    pending = read_pending or mon_pending
    if isinstance(mon, dict):
        susp, pr = mon.get("suspended"), mon.get("pending_review")
        dem = _int(mon.get("demotions"))
        n = _int(mon.get("closed_events"))
        parts += [f"suspended {_flag(susp)}", f"demotions {dem if dem is not None else 'not in record'}",
                  f"pending_review {'true' if pending else _flag(pr)}"]
        if n is not None:
            after = _text(mon.get("counts_signals_after"))
            parts.append(f"closed prospective events {n}" + (f" (signalled after {after})" if after else ""))
            parts.append("no further guard look (suspended)" if susp else
                         f"next guard look at event {(max(n, 0) // GUARD_EVERY + 1) * GUARD_EVERY}")
        else:
            parts.append("closed prospective events not in record")
        parts.append(f"demotion checks from event {DEMOTE_FROM}")
    else:
        if t is None:
            parts.append("monitor: not in record")
        elif t <= 0:                         # live.py, live_monitors: no monitor runs at Tier 0
            parts.append("monitors not run at Tier 0")
        else:
            parts.append(f"monitor: not in record (guard looks every {GUARD_EVERY} closed events; "
                         f"demotion checks from event {DEMOTE_FROM})")
        if pending:
            parts.append("pending_review true")
    out = ["; ".join(parts) + "."]
    if read_pending:
        n_after = _int(after_review)
        out.append(f"pending_review: Tier {n_after} after the read's review" if n_after is not None else
                   "pending_review: the read's claim waits for its review (its tier is not readable in the record)")
    if mon_pending:
        out.append(PENDING)
    return out


def closing(rec: dict, actions: list, stale: bool) -> str:
    """The closing line, from ND's tier in the record. It says "(none for this session)" when the
    record holds no typed exit."""
    t = _int(_nd(rec).get("tier"))
    if stale:
        return ("Bottom line: no current model-2 action: the record is stale; rerun the close steps."
                + (f" {PUTS}." if t is not None and t >= 2 else ""))
    if t is None:
        return "Bottom line: ND's tier is not in the record, so it gives no declared model-2 action."
    if t <= 0:
        return "Bottom line: no declared model-2 action."
    none = "" if any(_typed(a) for a in actions) else " (none for this session)"
    if t == 1:
        return ("Bottom line: the only declared action is ND's typed exit for new signals, as printed"
                f"{none}; no option trade (ND puts need Tier 2).")
    puts = sorted({a["long_put"] for a in actions if isinstance(a, dict) and _text(a.get("long_put"))})
    lp = "; ".join(puts) if puts else "not in this record (no entry for this session holds one)"
    return (f"Bottom line: ND is at Tier {t}; its declared actions are the typed exit for new signals, as "
            f"printed{none}, and the long_put field: {lp}. {PUTS}.")


def _rf(rec: dict) -> str:
    rf = _status(rec).get("RF")
    if not isinstance(rf, dict):
        return "RF risk-off overlay: not in record."
    state = _text(rf.get("state")) or "state not in record"
    line = f"RF risk-off overlay: {state} ({_text(rf.get('why')) or 'why not in record'})"
    return line + ("; the exposure figures in trading-live's output are display only while RF is off."
                   if state == "OFF" else ".")


# ----------------------------------------------------------------------------- the sheet

def sheet(as_of: str | None = None, now=None) -> str:
    """The sheet for the latest record (or the ``as_of`` close), judged current or stale at ``now``
    (default: the current time; a time without a zone is refused)."""
    t_now = _now(now)
    d, k, path, base = choose(as_of)
    rec = _read(path)
    nxt = _date(rec.get("next_session"))
    stale = not current(rec, t_now)
    out = []
    if stale:
        out.append(f"STALE: record for {nxt}, whose session has opened; rerun the close steps" if nxt else
                   "STALE: the record has no readable next_session; rerun the close steps")
    asof = rec.get("as_of_close")
    out.append(f"ACTION SHEET: data through the close of {asof or d}, for the session of "
               f"{nxt or 'next_session not in record'} (record {path.name}, revision {k}).")
    if asof is not None and asof != d:
        out.append(f"Note: {path.name} holds as_of_close {asof}.")
    if k > 1:
        try:
            diff = None if base is None else _differences(rec, _read(base))
        except SystemExit:
            diff = None
        if diff is None:
            out.append(f"Revision {k}: the base record live_{d}.json is missing or unreadable, so it cannot be "
                       "compared.")
        elif diff:
            out.append(f"Revision {k} differs from the base record {base.name}: " + "; ".join(diff) + ".")
    out += ["", _model1(rec)] + _next_session(nxt) + [""]
    out.append(f"Model 2, from the stale record for {nxt or 'its session'} (ND tickets as do-not-add only):" if stale
               else f"Model 2 actions for the session of {nxt}:")
    acts = rec.get("next_session_actions")
    if not isinstance(acts, list):
        out.append("  next_session_actions: not in record.")
        acts = []
    elif not acts:
        out.append("  none in the record.")
    for a in acts:
        out += action_lines(a if isinstance(a, dict) else {}, stale)
    out += nd_status(rec)
    out += ["", _rf(rec), "", closing(rec, acts, stale)]
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="The model-2 action sheet from the latest trading-live record.")
    ap.add_argument("as_of", nargs="?", default=None, help="a close, YYYY-MM-DD (default: the latest record)")
    ap.add_argument("--now", default=None,
                    help="the time to judge staleness at, ISO 8601 with a zone (default: now)")
    a = ap.parse_args(argv)
    try:
        print(sheet(a.as_of, a.now))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
