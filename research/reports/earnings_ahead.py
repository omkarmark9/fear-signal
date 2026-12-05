"""Reported only, print-only: the names for the pre-open message's Earnings line (audit of 2026-12-05, F14).

What it reads:
- outputs/live/layers_<T>.json (under fearsignal.pipeline.OUT), when it exists: F2's reaction_names and
  timing_filled, F2's display state (computed, displayed, monitor_error, harm_stop.triggered) and drift label
  (F2.label), and the earnings_snapshot it records (file, sha256, fetched_utc);
- that snapshot, through research/live/earnings_pit.py's MANIFEST and DIR (the module is imported read-only,
  not copied), after checking its SHA-256 against the layers file and the manifest;
- earnings_pit.flags(rows, origin=T, horizon=1) for the session after T. flags reads the stored calendar only
  to fill a missing am/pm label with a name's usual timing, exactly as the layers do.
It writes nothing.

It computes no statistic and no score, and it is not a trade signal. It never prints the harm-stop t, a p-value,
a hit count, a q or any score.

Today's names are F2's reaction names in T's layers file. A name whose report has its own am/pm reported after
the previous session's close or before T's open, so its gap is not avoidable at the regular open. A name whose
report has no am/pm of its own (flags lists it in timing_filled) is marked "timing unknown", followed by its
usual timing when the stored calendar has one, as "(usual: pm)". The usual timing is never printed as the
timing: flags put the name on T only by assuming it. Such a name whose report date is T itself may report
after T's close; it is printed apart from the others and listed under tomorrow too.

Tomorrow's names are
- the verified reporters with their own am/pm whose reaction session is the next session (they report after
  T's close or before the next open);
- the verified reports with no am/pm of their own dated from T to the next session, whatever their usual
  timing, since either timing may hold (marked "timing unknown");
- the names with an unverified date within one session of it (marked "date unverified").
Without a layers file or a usable snapshot, tomorrow's reporters are printed as unknown, never as none.

Exit status: 0; 2 when T is not a live NYSE session, or when the layers file or the snapshot it names cannot be
read or verified (tomorrow's reporters are then printed as unknown). A refused target prints a JSON object with
"error" (with --text, a line that says the Earnings line is unavailable, and why).

Usage: python research/reports/earnings_ahead.py --target YYYY-MM-DD [--text]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "live"))
import earnings_pit  # noqa: E402
from fearsignal import pipeline, universe  # noqa: E402

livecal = earnings_pit.livecal            # the calendar module earnings_pit itself uses

TODAY = ("reported after the previous session's close or before {T}'s open: the gap is not avoidable at the "
         "regular open; not a trade signal")
TOMORROW = ("report after {T}'s close or before {N}'s open, or may when the timing is unknown; not a trade "
            "signal")
AFTER_CLOSE = ("they report today at an unknown time: if after today's close, the gap is at {N}'s open, not "
               "today's; listed under tomorrow too; not a trade signal")
UNKNOWN = "tomorrow's reporters unknown (no fresh snapshot)"
UNVERIFIED = "date unverified"
NONE_TODAY = "no reporters in F2's reaction list"


class Refused(Exception):
    """A layers file or snapshot that cannot be read or verified."""


def layers_path(target: str) -> Path:
    return pipeline.OUT / "live" / f"layers_{target}.json"


def f2_state(lay: dict) -> dict:
    """F2's display state and drift label, from the fields layers._f2_part writes (f2_monitor's
    displayed / label, harm_stop.triggered, monitor_error). Nothing else of F2's block is read."""
    F2 = lay.get("F2")
    if not isinstance(F2, dict):
        return {"state": "no F2 block in the layers file", "drift_label": None}
    if not F2.get("computed"):
        return {"state": f"not computed ({F2.get('why') or F2.get('error') or 'no reason recorded'})",
                "drift_label": None}
    if "monitor_error" in F2:
        state = "not displayed (its monitors failed)"
    elif F2.get("displayed") is True:
        state = "displayed"
    elif (F2.get("harm_stop") or {}).get("triggered") is True:
        state = "harm-stopped"
    else:
        state = "not displayed"
    return {"state": state, "drift_label": "on (outside validated range)" if F2.get("label") else "off"}


def today_names(lay: dict, target: str, nxt: pd.Timestamp, rows: list[dict] | None) -> dict:
    """F2's reaction names for ``target``, each with its timing: from the verified snapshot's rows when there
    are any (``rows``), else only what F2's timing_filled says (a name in it is "timing unknown"; a name not in
    it had its own am/pm, which is not printed without the rows)."""
    F2 = lay.get("F2") if isinstance(lay.get("F2"), dict) else {}
    if not F2.get("computed"):
        return {"known": False, "line": f"today's reporters unknown (F2 not computed for {target})"}
    filled = F2.get("timing_filled") or {}
    T = pd.Timestamp(target)
    prev = pd.Timestamp(lay.get("made_from_close_of") or livecal.sessions_between(T - pd.Timedelta(days=14),
                                                                                  T - pd.Timedelta(days=1))[-1])
    names = []
    for k in sorted(F2.get("reaction_names") or []):
        e = _today_entry(rows, k, prev, T, filled) if rows is not None else None
        tm, maybe = (e[1], e[2]) if e else (_unknown(_habit(filled, k)) if k in filled else None, False)
        names.append({"ticker": k, **({"timing": tm} if tm else {}),
                      **({"may_report_after_close": True} if maybe else {})})
    out = {"known": True, "label": TODAY.format(T=target), "names": names}
    if any(n.get("may_report_after_close") for n in names):
        out["after_close_note"] = AFTER_CLOSE.format(N=nxt.date())
    return out


def snapshot_rows(lay: dict) -> tuple[list[dict], dict, dict]:
    """The rows of the snapshot the layers file names, its manifest entry and what is printed about it.
    Refused when the file, its manifest entry and the layers file do not agree."""
    snap = lay.get("earnings_snapshot")
    if not isinstance(snap, dict):
        raise Refused("the layers file's earnings_snapshot is not a record")
    name = snap.get("file")
    info = {"file": name, "sha256": snap.get("sha256"), "fetched_utc": snap.get("fetched_utc")}
    if not isinstance(name, str) or Path(name).name != name:
        raise Refused(f"the snapshot's name {name!r} is not a plain file name")
    ents = [e for e in earnings_pit.manifest() if e.get("file") == name]
    if len(ents) != 1:
        raise Refused(f"{name} has {len(ents)} entries in {earnings_pit.MANIFEST.name}, not one")
    ent = ents[0]
    if ent.get("sha256") != snap.get("sha256"):
        raise Refused(f"{name}: the manifest's SHA-256 differs from the one the layers file records")
    path = earnings_pit.DIR / name
    if not path.exists():
        raise Refused(f"{name} is not in {earnings_pit.DIR.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != snap.get("sha256"):
        raise Refused(f"{name} does not match the SHA-256 the layers file and the manifest record")
    try:
        doc = json.loads(raw)
    except ValueError:
        raise Refused(f"{name} is not JSON") from None
    for k in ("start_date", "days"):
        if k in snap and (ent.get(k) != snap[k] or (doc.get("input") or {}).get(k) != snap[k]):
            raise Refused(f"{name}: its {k} differs between the file, the manifest and the layers file")
    if not (doc.get("fetched_utc") == ent.get("fetched_utc") == snap.get("fetched_utc")):
        raise Refused(f"{name}: its fetch time differs between the file, the manifest and the layers file")
    rows = ((doc.get("payload") or {}).get("data") or {}).get("results")
    if not isinstance(rows, list):
        raise Refused(f"{name} has no data.results")
    return rows, ent, info


def _report(r: dict) -> dict:
    return r.get("report") if isinstance(r.get("report"), dict) else {}


def _verified(rows: list[dict], tk: str) -> list[tuple[pd.Timestamp, str | None]]:
    """``tk``'s verified report rows with a date: (report date, the row's own am/pm or None)."""
    out = []
    for r in rows:
        rp = _report(r)
        if r.get("symbol") == tk and rp.get("verified") and rp.get("date"):
            out.append((pd.Timestamp(rp["date"]), rp.get("timing") if rp.get("timing") in ("am", "pm") else None))
    return out


def _habit(filled: dict, tk: str) -> str | None:
    """The usual timing flags filled in for ``tk`` (timing_filled), or None ("unknown (report date)", absent)."""
    return filled.get(tk) if filled.get(tk) in ("am", "pm") else None


def _unknown(habit: str | None) -> str:
    return "timing unknown" + (f" (usual: {habit})" if habit else "")


def _today_entry(rows: list[dict], tk: str, prev: pd.Timestamp, T: pd.Timestamp,
                 filled: dict) -> tuple[int, str, bool] | None:
    """How F2's reaction name ``tk`` reacts on T (``prev`` the session before): (rank, timing, may report after
    T's close), or None when no verified row reacts on T. The row is found by flags' rule (a missing am/pm takes
    the usual timing in timing_filled); a row without its own am/pm is "timing unknown"."""
    habit = _habit(filled, tk)
    found = []
    for d, own in _verified(rows, tk):
        if own and d == prev and own == "pm":
            found.append((0, f"pm on {prev.date()}", False))
        elif own and d == T and own == "am":
            found.append((0, "am today", False))
        elif prev < d < T:
            found.append((0, f"report date {d.date()}, between the two sessions"
                             + ("" if own else f", {_unknown(habit)}"), False))
        elif not own and d == prev and habit == "pm":
            found.append((1, f"reported {prev.date()}, {_unknown(habit)}", False))
        elif not own and d == T and habit != "pm":
            found.append((1, f"reports today, {_unknown(habit)}", True))
    return min(found) if found else None


def _tomorrow_entry(rows: list[dict], tk: str, T: pd.Timestamp, N: pd.Timestamp, filled: dict) -> str | None:
    """How ``tk``'s verified report bears on N, the session after T: with its own am/pm, when its reaction session
    is N; without one, when its date is from T to N, whatever its usual timing. None otherwise."""
    habit = _habit(filled, tk)
    found = []
    for d, own in _verified(rows, tk):
        if own and d == T and own == "pm":
            found.append((0, "pm today"))
        elif own and d == N and own == "am":
            found.append((0, "am tomorrow"))
        elif T < d < N:
            found.append((0, f"report date {d.date()}, between the two sessions"
                             + ("" if own else f", {_unknown(habit)}")))
        elif not own and d == T:
            found.append((1, f"reports today, {_unknown(habit)}"))
        elif not own and d == N:
            found.append((1, f"reports tomorrow, {_unknown(habit)}"))
    return min(found)[1] if found else None


def tomorrow_names(rows: list[dict], ent: dict, target: str, nxt: pd.Timestamp) -> dict:
    T = pd.Timestamp(target)
    lo, hi = earnings_pit._window(ent)
    if not (lo <= T and hi >= nxt):
        return {"known": False, "line": UNKNOWN,
                "why": f"the snapshot's window {lo.date()}..{hi.date()} does not cover {T.date()}..{nxt.date()}"}
    fl = earnings_pit.flags(rows, T, horizon=1)
    key = str(nxt.date())
    names = set(universe.tickers())
    no_own = {r.get("symbol") for r in rows                     # flags put some on T or after the next session
              if r.get("symbol") in names and _report(r).get("verified") and _report(r).get("date")
              and _report(r).get("timing") not in ("am", "pm") and T <= pd.Timestamp(_report(r)["date"]) <= nxt}
    ver = sorted({k for k, v in fl["verified"].items() if key in v} | no_own)
    unc = sorted(k for k, v in fl["uncertain"].items() if key in v and k not in ver)
    filled = fl.get("timing_filled") or {}
    out_v = [{"ticker": k, "timing": _tomorrow_entry(rows, k, T, nxt, filled) or "timing unknown"} for k in ver]
    out_u = []
    for k in unc:
        dates = sorted({str(pd.Timestamp(_report(r)["date"]).date()) for r in rows
                        if r.get("symbol") == k and not _report(r).get("verified") and _report(r).get("date")
                        and T - pd.Timedelta(days=7) <= pd.Timestamp(_report(r)["date"]) <= nxt + pd.Timedelta(days=7)})
        out_u.append({"ticker": k, "note": UNVERIFIED, **({"tentative_report_dates": dates} if dates else {})})
    return {"known": True, "session": key, "label": TOMORROW.format(T=T.date(), N=key), "verified": out_v,
            "unverified": out_u}


def build(target: str) -> tuple[dict, int]:
    target = livecal.canon(target)
    if not livecal.is_session([target])[0]:
        raise Refused(f"{target} is not a live NYSE session")
    nxt = livecal.next_session(target)
    out = {"target": target, "next_session": str(nxt.date()), "next_session_is_half_day": livecal.is_half_day(nxt),
           "reported_only": "names and timing only; not a trade signal; no statistic or score"}
    path = layers_path(target)
    if not path.exists():
        out.update({"layers_file": None, "F2": {"state": "no layers file", "drift_label": None},
                    "earnings_snapshot": None,
                    "today": {"known": False, "line": f"today's reporters unknown (no layers file for {target})"},
                    "tomorrow": {"known": False, "line": UNKNOWN, "why": "no layers file"}})
        return out, 0
    out["layers_file"] = livecal.rel(path)
    try:
        lay = json.loads(path.read_text())
        if not isinstance(lay, dict) or lay.get("target_session") != target:
            raise ValueError("not a layers file for this target")
    except (OSError, ValueError) as e:
        out.update({"F2": {"state": "layers file unreadable", "drift_label": None}, "earnings_snapshot": None,
                    "today": {"known": False, "line": "today's reporters unknown (layers file unreadable)"},
                    "tomorrow": {"known": False, "line": UNKNOWN, "why": f"layers file unreadable: {e}"}})
        return out, 2
    out["F2"] = f2_state(lay)
    if not lay.get("earnings_snapshot"):
        out["earnings_snapshot"] = None
        out["today"] = today_names(lay, target, nxt, None)
        out["tomorrow"] = {"known": False, "line": UNKNOWN, "why": "the layers file records no earnings snapshot"}
        return out, 0
    try:
        rows, ent, info = snapshot_rows(lay)
    except (Refused, OSError) as e:
        snap = lay["earnings_snapshot"] if isinstance(lay["earnings_snapshot"], dict) else {}
        out["earnings_snapshot"] = {"file": snap.get("file"), "sha256": snap.get("sha256"),
                                    "fetched_utc": snap.get("fetched_utc"), "verified": False}
        out["today"] = today_names(lay, target, nxt, None)
        out["tomorrow"] = {"known": False, "line": UNKNOWN, "why": f"snapshot refused: {e}"}
        return out, 2
    out["earnings_snapshot"] = {**info, "verified": True}
    try:
        out["today"] = today_names(lay, target, nxt, rows)
        out["tomorrow"] = tomorrow_names(rows, ent, target, nxt)
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as e:
        # a malformed entry or row, or no stored calendar for the usual timing
        out["today"] = today_names(lay, target, nxt, None)
        out["tomorrow"] = {"known": False, "line": UNKNOWN,
                           "why": f"the snapshot's entry or rows could not be used: {type(e).__name__}: {e}"}
        return out, 2
    return out, 0


def text(out: dict) -> str:
    T = out["target"]
    td = out["today"]
    if td["known"]:
        fmt = lambda n: n["ticker"] + (f" ({n['timing']})" if n.get("timing") else "")
        past = [fmt(n) for n in td["names"] if not n.get("may_report_after_close")]
        maybe = [fmt(n) for n in td["names"] if n.get("may_report_after_close")]
        parts = [f"today: {', '.join(past) or NONE_TODAY} ({td['label']})"] if past or not maybe else []
        if maybe:
            parts.append(f"F2 reaction names reporting today: {', '.join(maybe)} ({td['after_close_note']})")
        today = "; ".join(parts)
    else:
        today = td["line"]
    tm = out["tomorrow"]
    if tm["known"]:
        parts = [f"{n['ticker']} ({n['timing']})" for n in tm["verified"]]
        parts += [f"{n['ticker']} ({n['note']})" for n in tm["unverified"]]
        snap = out["earnings_snapshot"]["fetched_utc"]
        tomorrow = (f"tomorrow {tm['session']}: {', '.join(parts) or f'no reporters in the snapshot fetched {snap}'}"
                    f" ({tm['label']})")
    else:
        tomorrow = tm["line"]
    half = "a half-day" if out["next_session_is_half_day"] else "not a half-day"
    f2 = out["F2"]["state"] + (f", drift label {out['F2']['drift_label']}" if out["F2"]["drift_label"] else "")
    return f"Earnings {T}: {today}; {tomorrow}; the next session ({out['next_session']}) is {half}; F2 {f2}."


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True, help="an NYSE session, YYYY-MM-DD")
    ap.add_argument("--text", action="store_true", help="one human line instead of JSON")
    a = ap.parse_args(argv)
    try:
        out, code = build(a.target)
    except (Refused, OSError, ValueError, SystemExit) as e:
        print(f"earnings_ahead refuses: {e}", file=sys.stderr)
        print(f"Earnings {a.target}: line unavailable ({e}); today's and tomorrow's reporters unknown." if a.text
              else json.dumps({"target": a.target, "error": str(e), "today": {"known": False},
                               "tomorrow": {"known": False}}, indent=1, sort_keys=True))
        return 2
    print(text(out) if a.text else json.dumps(out, indent=1, sort_keys=True))
    if code:
        print(f"earnings_ahead: {out['tomorrow'].get('why')}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
