"""Reported only, operational: decided losses against the F2 and V1 missing-session allowances (audit F24).

What it reads:
- the prospective blocks of config/layer_earnings_f2.json and config/layer_vol_v1.json (through layers.spec):
  the sample sizes and max_missing_share;
- for every sample session that has opened by --now (default: the clock; a later time is refused), the
  (doc is None, why) pair that layers.tail_counts / layers.vol_counts return with livecal.lock_view(): exactly
  how layers.read() counts a missing session. A score that counts is only counted; nothing in it is read;
- for a sample session with no score yet, only whether its layers file exists and can be parsed, its written
  time, its snapshot's fetch time, its recorded specs and code version, its origin, and whether F2, V1 or that
  horizon was computed.
It never reads or prints a score value (no log loss or Brier gain, no reaction rows or hits, no QLIKE or
difference field), and it writes nothing.

It computes no statistic and is not a trigger: a loss changes no spec, sample or threshold (audit F24), and it
exits 0 whatever it finds.

A sample session that does not count is
- not yet due: its score cannot exist yet (its target's layers file is still due before the target's open, or
  the bars the score needs are not final: for V1, its h-session window is still open);
- pending: the bars the score needs are final, and it is within the READ_GRACE (3) sessions after them that
  the scorers may take (audit F24 item 4: a missing score is pending for 3 sessions);
- overdue: no score yet, its files can still count, and it is past that grace: run the scorers;
- decided: it can never count (WHY_MAP says how each reason the layers functions return maps);
- undetermined: it is decided only because the lock has problems and a declared code version has no effective
  time (livecal.lock_view gives no version one while git cannot read the lock's history, as in a shallow clone).
  With that version taking effect at its declared_utc, the earliest it can, the session would not be decided. It
  is not counted as a loss.
Guarded score files are not opened (they hold realized counts), so a target whose guarded score turns out
unscoreable or void shows as pending or overdue until its tail score is written, and as decided after.

The --text line does not grow with the sample. It gives, per sample, the decided losses against the allowance
(and any undetermined), the decided losses counted by reason (a new loss shows as a higher count beside its
reason), the scores pending within the grace, and the overdue sessions with the scorers to run (at most 5 named
per sample). The JSON lists every session of every class with its full reason.

Usage: python research/reports/layers_budget.py [--now ISO-TIME] [--text]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "live"))
import layers  # noqa: E402

livecal = layers.livecal                 # the calendar module layers itself uses

SAMPLES = (("F2", "F2", None), ("V1_h5", "V1", 5), ("V1_h20", "V1", 20))
RUN = {"tail score": "guard.py score --pending, then layers.py score --pending",
       "vol score": "layers.py score-vol"}
COUNTED, DECIDED, UNDET, PENDING, OVERDUE, NOT_DUE = (
    "counted", "decided", "undetermined", "pending", "overdue", "not_yet_due")
SHOW = 5                                 # overdue sessions named per sample in the line (the JSON has all)
WHY_MAP = {
    "no layers file": "decided once the target has opened: a layers file is written only before its target opens",
    "no tail score": "not yet due, pending or overdue (READ_GRACE), unless its layers file can never count: then "
                     "decided, with that reason (unreadable, late, specs or code not declared, F2 not computed)",
    "no vol score": "not yet due, pending or overdue (READ_GRACE), unless its target's layers file is missing after "
                    "the target's open, cannot count, comes from another origin, or V1 or that horizon was not "
                    "computed: then decided, with that reason",
    "unreadable tail file": "decided: a tail score is written once",
    "unreadable vol file": "decided: a vol score is written once",
    "void (declared closure)": "decided",
    "unscoreable": "decided",
    "F2 not computed": "decided",
    "its layers file was not written before the target's open": "decided (late)",
    "its snapshot was fetched at or after the target's open": "decided (late)",
    "its specs are not the declared ones": "decided",
    "no code version recorded": "decided (not a declared code version)",
    "written with uncommitted changes or untracked files in research/live, config or src/fearsignal":
        "decided (not a declared code version)",
    "written where git could not tell whether the code was committed": "decided (not a declared code version)",
    "its code version was not declared in config/layers_lock.json before the file was written":
        "decided (not a declared code version), or undetermined while the lock's problems give that version no "
        "effective time",
    "its guarded score: <reason>": "decided (its guarded score does not count)",
    "its layers file's target is a declared closure (void)": "decided",
    "its origin is no longer the live session before its target (a closure was retracted)": "decided",
}
SHORT = (                                # (part of a reason, its short form in the line); the first match wins
    ("F2 not computed", "F2 not computed"),
    ("its guarded score:", "guarded score does not count"),
    ("no layers file", "no layers file"),
    ("cannot be read", "layers file unreadable"),
    ("unreadable", "score file unreadable"),
    ("was not written before the target's open", "layers file late"),
    ("fetched at or after the target's open", "snapshot late"),
    ("specs are not the declared ones", "specs not declared"),
    ("code version", "code not a declared version"),
    ("uncommitted changes", "code not a declared version"),
    ("git could not tell", "code not a declared version"),
    ("declared closure", "void (closure)"),
    ("closure was retracted", "closure retracted"),
    ("made from the close of", "layers file from another origin"),
    ("unscoreable", "unscoreable"),
    ("V1 not computed", "V1 not computed"),
    ("no earnings snapshot", "no snapshot (h = 5 not computed)"),
    ("not computed for any name", "layer not computed for any name"),
)


def short(why: str) -> str:
    """A reason's short form for the line (the JSON keeps the full reason); an unknown reason stays whole."""
    return next((s for part, s in SHORT if part in why), why)


def allowance(n: int, share: float) -> int:
    """The largest number of missing sessions m that leaves the read unimpaired: layers.read() marks it impaired
    when m / n > max_missing_share."""
    return max(m for m in range(n + 1) if not (m / n > share))


def _wait(what: str, last: pd.Timestamp, now: pd.Timestamp) -> tuple[str, dict]:
    """A score still missing whose files can count. Not yet due until the bars of ``last`` (the session whose
    bars the score needs) are final; pending until the READ_GRACE-th session after ``last`` has final bars (the
    wait layers._read_waits gives the scorers); overdue after that."""
    if not livecal.final(last, now):
        return NOT_DUE, {"why": f"no {what} yet: it needs {last.date()}'s bars, which are not final",
                         "due": str(last.date())}
    end = livecal.sessions_after(last, layers.READ_GRACE)[-1]
    if not livecal.final(end, now):
        return PENDING, {"why": f"no {what} yet: {last.date()}'s bars are final, within the "
                                f"{layers.READ_GRACE}-session grace", "until": str(end.date())}
    return OVERDUE, {"why": f"no {what} although {end.date()}'s bars are final: run {RUN[what]}", "run": RUN[what]}


def _never_counts(lay: dict | None, target: str, lockd: dict | None) -> str | None:
    """Why a layers file can never count (unreadable, late, specs or code not declared), or None. The checks
    are layers._late and layers._counts, applied to the layers file itself."""
    if lay is None:
        return "its layers file cannot be read (a layers file is written once)"
    late = layers._late(lay, target)
    if late:
        return late
    if lockd is None:
        return None
    prov = lay.get("provenance") or {}
    return layers._counts(lay, prov.get("code"), lay.get("written_utc"), lockd)


def f2_status(d: pd.Timestamp, now: pd.Timestamp, lockd: dict | None) -> tuple[str, dict | None]:
    doc, why = layers.tail_counts(d, lockd)
    if doc is not None:
        return COUNTED, None
    ds = str(d.date())
    if why == "no layers file":
        return DECIDED, {"why": "no layers file written before the target's open"}
    if why != "no tail score":
        return DECIDED, {"why": why}
    lay = layers._load(layers.OUT / f"layers_{ds}.json")
    bad = _never_counts(lay, ds, lockd)
    if bad:
        return DECIDED, {"why": bad}
    F2 = lay.get("F2") if isinstance(lay.get("F2"), dict) else {}
    if not F2.get("computed"):
        detail = F2.get("why") or F2.get("error")
        return DECIDED, {"why": "F2 not computed" + (f" ({detail})" if detail else "")}
    return _wait("tail score", d, now)


def v1_status(d: pd.Timestamp, h: int, now: pd.Timestamp, lockd: dict | None) -> tuple[str, dict | None]:
    doc, why = layers.vol_counts(d, h, lockd)
    if doc is not None:
        return COUNTED, None
    if why != "no vol score":
        return DECIDED, {"why": why}
    t = livecal.next_session(d)
    ts = str(t.date())
    path = layers.OUT / f"layers_{ts}.json"
    if not path.exists():
        if now >= livecal.open_utc(t):
            return DECIDED, {"why": f"no layers file written before its target's open ({ts})"}
        return NOT_DUE, {"why": f"its target's layers file ({ts}) is still due before {ts}'s open", "due": ts}
    lay = layers._load(path)
    bad = _never_counts(lay, ts, lockd)
    if bad:
        return DECIDED, {"why": f"{bad} (the layers file of its target, {ts})"}
    if lay.get("made_from_close_of") != str(d.date()):
        return DECIDED, {"why": f"its target's layers file was made from the close of "
                                f"{lay.get('made_from_close_of')}, not of {d.date()}"}
    V1 = lay.get("V1") if isinstance(lay.get("V1"), dict) else {}
    if not V1.get("computed"):
        return DECIDED, {"why": "V1 not computed in its target's layers file"}
    if h == 5 and V1.get("h5_not_computed_for") == "all (no snapshot)":
        return DECIDED, {"why": "no earnings snapshot: V1's h = 5 layer was not computed"}
    stocks = V1.get("stocks") if isinstance(V1.get("stocks"), dict) else {}
    if not any(isinstance(v, dict) and v.get(f"F_{h}") is not None and v.get(f"Fv1_{h}") is not None
               for v in stocks.values()):
        return DECIDED, {"why": f"V1's h = {h} layer was not computed for any name"}
    return _wait("vol score", livecal.sessions_after(d, h)[-1], now)


def optimistic(lockd: dict | None) -> dict | None:
    """The lock view with each declared version that has no effective time taking effect at its declared_utc,
    the earliest it can (livecal.lock_view: effective_utc is the later of declared_utc and the version's first
    commit). None unless the lock has problems and some version has no effective time: then a code-version loss
    may come from what git could not read, not from the file."""
    if not lockd or not lockd.get("problems") or all(v.get("effective_utc") for v in lockd["versions"]):
        return None
    best = json.loads(json.dumps(lockd))
    for v in best["versions"]:
        if not v.get("effective_utc"):
            v["effective_utc"] = v.get("declared_utc")
    return best


def classify(status, lockd: dict | None, best: dict | None) -> tuple[str, dict | None]:
    """``status(lock view)`` as this file reports it. A session decided under the lock view but not under the
    optimistic one is undetermined; one decided under both keeps the reason that holds whatever git says."""
    cls, info = status(lockd)
    if cls != DECIDED or best is None:
        return cls, info
    cls_b, info_b = status(best)
    if cls_b == DECIDED:
        return DECIDED, info_b
    return UNDET, {"why": f"{info['why']}: the lock's history gives that code version no effective time",
                   "if_effective_at_declared_utc": cls_b}


def budget(now=None) -> dict:
    clock = livecal.now_utc()
    now = clock if now is None else livecal.utc(now)
    if now > clock:
        raise ValueError(f"--now {livecal.iso(now)} is later than the clock ({livecal.iso(clock)}): files that can "
                         "still be written would count as decided")
    lockd = livecal.lock_view()
    best = optimistic(lockd)
    f2_sample, v1_sample = layers.f2_sample(), layers.v1_sample()
    out = {"now_utc": livecal.iso(now), "reported_only": "operational count, not a trigger; no score is read",
           "lock": {"present": lockd is not None, "problems": list(lockd["problems"]) if lockd else [],
                    "versions_without_effective_time": [v.get("number") for v in (lockd or {}).get("versions", [])
                                                        if not v.get("effective_utc")]},
           "allowance_rule": "layers.read() marks a read impaired when missing sessions / sample size > "
                             "max_missing_share (from the spec); the allowance is the largest count that is not, so "
                             "one more decided loss than the allowance impairs that read",
           "happened": "a sample session counts here once it has opened (09:30 New York) at now_utc",
           "classes": {NOT_DUE: "its score cannot exist yet (its target's layers file is still due, or the bars it "
                                "needs are not final); due: the session whose open or final bars ends that",
                       PENDING: f"the bars its score needs are final; within the {layers.READ_GRACE}-session grace "
                                "the scorers may take; until: the session whose final bars ends it",
                       OVERDUE: "no score although the grace has passed and its files can still count: run the "
                                "scorers",
                       DECIDED: "it can never count",
                       UNDET: "decided only because the lock's problems give a declared code version no effective "
                              "time; not counted as a loss"},
           "impaired_now_rule": "a sample's impaired_now is true when its decided losses exceed the allowance, "
                                "null when only its undetermined sessions could make them exceed it, else false",
           "why_map": WHY_MAP}
    for key, layer, h in SAMPLES:
        sp = layers.spec(layer)["prospective"]
        sample = f2_sample if layer == "F2" else v1_sample
        share = float(sp["max_missing_share"])
        res = {"sample_size": int(len(sample)), "first": str(sample[0].date()), "max_missing_share": share,
               "allowance": allowance(len(sample), share), "happened": 0, COUNTED: 0,
               DECIDED: [], UNDET: [], PENDING: [], OVERDUE: [], NOT_DUE: []}
        for d in sample:
            if now < livecal.open_utc(d):
                break
            res["happened"] += 1
            status = ((lambda lk, d=d: f2_status(d, now, lk)) if layer == "F2"
                      else (lambda lk, d=d: v1_status(d, h, now, lk)))
            cls, info = classify(status, lockd, best)
            if cls == COUNTED:
                res[COUNTED] += 1
            else:
                res[cls].append({"session": str(d.date()), **info})
        n_dec, n_und = len(res[DECIDED]), len(res[UNDET])
        res["decided_losses"] = n_dec
        res["impaired_at"] = res["allowance"] + 1
        res["impaired_now"] = (True if n_dec > res["allowance"]
                               else None if n_dec + n_und > res["allowance"] else False)
        out[key] = res
    out["line"] = line(out)
    return out


def line(out: dict) -> str:
    keys = [k for k, _, _ in SAMPLES]
    name = lambda k: k.replace("_", " ")
    losses = []
    for k in keys:
        r = out[k]
        losses.append(f"{name(k)} {r['decided_losses']} of {r['allowance']} allowed"
                      + (f" (+{len(r[UNDET])} undetermined)" if r[UNDET] else ""))
    s = "decided losses: " + ", ".join(losses) + " (one more than the allowance impairs that read)"
    why = []
    for k in keys:
        c = Counter(short(e["why"]) for e in out[k][DECIDED])
        if c:
            ranked = sorted(c.items(), key=lambda t: (-t[1], t[0]))          # most frequent first
            why.append(f"{name(k)}: " + ", ".join(f"{w} {n}" for w, n in ranked))
    s += ("; by reason: " + "; ".join(why)) if why else "; no decided losses"
    s += (f"; pending within the {layers.READ_GRACE}-session grace: "
          + ", ".join(f"{name(k)} {len(out[k][PENDING])}" for k in keys))
    late = []
    for k in keys:
        e = out[k][OVERDUE]
        if e:
            listed = ", ".join(x["session"] for x in e[:SHOW]) + (f" and {len(e) - SHOW} more" if len(e) > SHOW else "")
            late.append(f"{name(k)} {listed} (run {e[0]['run']})")
    s += "; overdue: " + ("; ".join(late) if late else "none")
    if not out["lock"]["present"]:
        s += ("; config/layers_lock.json is missing: specs and code versions were not checked, so losses for those "
              "reasons are not counted (the read itself refuses without a lock)")
    elif out["lock"]["problems"]:
        s += "; lock problems: " + "; ".join(out["lock"]["problems"])
        if any(out[k][UNDET] for k in keys):
            s += (" (the undetermined sessions are decided only because of them, so they are not counted as "
                  "losses)")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--now", default=None, help="count as of this time (ISO; default: the clock; not later than it)")
    ap.add_argument("--text", action="store_true", help="one line instead of JSON")
    a = ap.parse_args(argv)
    try:
        out = budget(a.now)
    except Exception as e:                       # operational: report and exit 0, never block the routine
        msg = f"{type(e).__name__}: {e}"
        print(f"decided losses: unknown (the count failed: {msg})" if a.text else json.dumps({"error": msg}, indent=1))
        return 0
    print(out["line"] if a.text else json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
