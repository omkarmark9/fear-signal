"""The action sheet prints trading-live's record as written (audit F3, C6, F11 C): every action and
tier verbatim, STALE once the record's session has opened, the highest revision, ND's status from
the record, a closing line built from ND's tier, and never a mark or a working/not-working label.
Synthetic records in tmp_path only."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# trading-live's own texts (src/fearsignal/trading/live.py, next_actions)
TYPED = ("typed exit, as a rotation: if held, sell at the open and put the proceeds into the rest of the AI "
         "basket until the window ends; do not buy the name before then")
OPEN_WINDOW = "do not add before the window ends (a sell started mid-window was not tested)"
SR_TEXT = "none (Tier 0: SR not adopted on dev; display only)"
PUT = {0: "not allowed below Tier 2", 1: "not allowed below Tier 2", 2: "allowed if rho <= 0.90"}
CAVEAT = ("Tier 1 pilot: dev edge marginal, 2026 read uninformative; one event's 20-session excess has sd "
          "about 11-14 points against an expected edge of 0-2.")          # audit F3, fix item 5, word for word
CLOSING = {0: "no declared model-2 action",
           1: ("the only declared action is ND's typed exit for new signals, as printed; no option trade "
               "(ND puts need Tier 2)"),
           2: "ND long puts: not evaluated; not recommended"}
NO_EXIT_T1 = ("Bottom line: the only declared action is ND's typed exit for new signals, as printed (none for this "
              "session); no option trade (ND puts need Tier 2).")
MONITOR_PENDING = "pending_review: true (the record's tier stands; any later tier needs the declared review)"
BEFORE_OPEN = "2026-12-07T06:12:00-05:00"          # the pre-open message, Monday 12-07
AT_OPEN = "2026-12-07T14:30:00Z"                   # 09:30 New York


def _load():
    spec = importlib.util.spec_from_file_location("action_sheet", ROOT / "research/live/action_sheet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def AS(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "LIVE", tmp_path)
    monkeypatch.setattr(mod, "FC", tmp_path)
    return mod


def _nd(ticker, tier, new, entry, exit_):
    act = "none (Tier 0)" if tier < 1 else (TYPED if new else OPEN_WINDOW)
    return {"ticker": ticker, "family": "ND", "tier": tier, "action": act, "window": f"{entry} -> {exit_}",
            "long_put": PUT[min(tier, 2)]}


def _actions(tier):
    return [_nd("MDB", tier, True, "2026-12-07", "2027-01-06"),
            _nd("NVDA", tier, False, "2026-11-10", "2026-12-09"),
            {"ticker": "AMD", "family": "SR", "tier": 0, "action": SR_TEXT, "window": "2026-12-04 -> 2026-12-11"}]


def _monitor(n=3, suspended=False, demotions=0, pending=False):
    return {"closed_events": n, "tier_declared": 1, "suspended_at": None, "demotions_at": [],
            "suspended": suspended, "demotions": demotions, "tier_effective": 1, "pending_review": pending,
            "counts_signals_after": "2026-11-27",
            "running": {"n_events": n, "mean": 0.0777, "se": 0.0123,
                        "episode": {"n_events": n, "mean": 0.0777, "se": 0.02, "t": 3.9}}}


def _record(tier=1, actions=None, monitor="default", why="adopted; holdout agrees with t < 1",
            as_of="2026-12-04", nxt="2026-12-07", **nd_extra):
    nd = {"chosen": "ND1", "adopted": True, "tier": tier, "why": why, **nd_extra}
    if monitor == "default":
        monitor = _monitor()
    if monitor is not None:
        nd["monitor"] = monitor
    tickets = [{"family": "ND", "tier": str(tier), "status": "open", "signal": "2026-11-07", "ticker": "NVDA",
                "entry_open": "2026-11-10", "ret": "-0.12", "excess": "0.11"},
               {"family": "ND", "tier": str(tier), "status": "pending", "signal": "2026-12-04", "ticker": "MDB",
                "entry_open": "2026-12-07", "ret": None, "excess": None}]
    return {"as_of_close": as_of, "next_session": nxt,
            "status": {"SR": {"chosen": "SR1", "adopted": False, "tier": 0, "why": "not adopted on dev"},
                       "ND": nd,
                       "RF": {"chosen": "RF1", "adopted": True, "state": "OFF", "why": "not confirmed on 2026"}},
            "model1": [{"date": as_of, "M_pct": "1.16", "band": "uneasy", "breadth": "0.67"}],
            "tickets": tickets, "next_session_actions": _actions(tier) if actions is None else actions,
            "rf_exposure": {as_of: 0.85}, "revision": 1}


def _write(d, name, doc):
    (d / name).write_text(json.dumps(doc))


def _clean(text):
    """What no sheet may print: a working/not-working label, the old wording, a ticket's marks, the
    monitor's running statistics."""
    for bad in ("call working", "call not working", "working so far", "No buy, sell or option trade",
                "DO NOT ADD", "-12.0%", "+11.0%", "-11.0%", "0.0777", "7.8%", "running", "3.9"):
        assert bad not in text, bad


def test_a_tier1_new_signal_prints_the_typed_exit_and_the_caveat(AS, tmp_path):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=1))
    _write(tmp_path, "forecast_2026-12-07.json", {"market": {
        "next_m_pct": {"q05": 0.71, "q50": 1.02, "q95": 1.64},
        "next_band_probabilities": {"calm": 0.2, "uneasy": 0.5, "fearful": 0.25, "panic": 0.05}}})
    text = AS.sheet(now=BEFORE_OPEN)
    lines = text.splitlines()
    assert lines[0] == ("ACTION SHEET: data through the close of 2026-12-04, for the session of 2026-12-07 "
                        "(record live_2026-12-04.json, revision 1).")
    i = lines.index(f"  ND MDB (Tier 1): {TYPED}. Window 2026-12-07 -> 2027-01-06. Long put: not allowed below Tier 2.")
    assert lines[i + 1] == f"    {CAVEAT}"                     # the caveat sits beside the typed exit
    assert text.count("Tier 1 pilot") == 1                      # and only there
    assert f"  SR AMD (Tier 0): {SR_TEXT}. Window 2026-12-04 -> 2026-12-11." in lines
    assert "Model 1 (market fear): M_pct 1.16, uneasy, 67% of names not calm." in lines
    assert "  Next session: M_pct median 1.02 (90% range 0.71-1.64); uneasy 50%, fearful 25%, calm 20%." in lines
    assert ("RF risk-off overlay: OFF (not confirmed on 2026); the exposure figures in trading-live's output are "
            "display only while RF is off.") in lines
    assert ("ND status: Tier 1 (adopted; holdout agrees with t < 1); suspended false; demotions 0; "
            "pending_review false; closed prospective events 3 (signalled after 2026-11-27); "
            "next guard look at event 25; demotion checks from event 40.") in lines
    assert lines[-1] == "Bottom line: " + CLOSING[1] + "."
    assert "STALE" not in text and "pending_review: true" not in text
    _clean(text)


def test_an_open_window_prints_do_not_add(AS, tmp_path):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=1, actions=_actions(1)[1:2]))
    text = AS.sheet(now=BEFORE_OPEN)
    assert (f"  ND NVDA (Tier 1): {OPEN_WINDOW}. Window 2026-11-10 -> 2026-12-09. "
            "Long put: not allowed below Tier 2.") in text.splitlines()
    assert "typed exit, as a rotation" not in text and "Tier 1 pilot" not in text   # no typed exit, no caveat
    assert text.splitlines()[-1] == NO_EXIT_T1                    # the closing line says none is due
    _clean(text)


def test_tier0_prints_none_and_no_tier1_text(AS, tmp_path):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=0, monitor=None, why="not adopted on dev"))
    text = AS.sheet(now=BEFORE_OPEN)
    assert "  ND MDB (Tier 0): none (Tier 0). Window 2026-12-07 -> 2027-01-06. Long put: not allowed below Tier 2." \
        in text.splitlines()
    assert "Tier 1" not in text and "typed exit, as a rotation" not in text and "pilot" not in text
    # trading-live runs no monitor at Tier 0 (live.py, live_monitors): no guard look is promised
    assert "ND status: Tier 0 (not adopted on dev); monitors not run at Tier 0." in text.splitlines()
    assert "guard look" not in text and "demotion checks" not in text
    assert text.splitlines()[-1] == "Bottom line: " + CLOSING[0] + "."
    _clean(text)


def test_a_stale_record_prints_stale_first_and_issues_no_typed_exit(AS, tmp_path):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=1))
    assert "STALE" not in AS.sheet(now="2026-12-07T09:29:59-05:00")                 # one second before the open
    for now in (AT_OPEN, "2026-12-07T09:30:00-05:00", "2026-12-08T06:12:00-05:00"):
        text = AS.sheet(now=now)
        lines = text.splitlines()
        assert lines[0] == "STALE: record for 2026-12-07, whose session has opened; rerun the close steps"
        assert "typed exit" not in text and "Tier 1 pilot" not in text and "Long put" not in text
        assert "  ND MDB (Tier 1): do not add MDB until 2027-01-06." in lines
        assert "  ND NVDA (Tier 1): do not add NVDA until 2026-12-09." in lines
        assert f"  SR AMD (Tier 0): {SR_TEXT}. Window 2026-12-04 -> 2026-12-11." in lines
        assert lines[-1] == "Bottom line: no current model-2 action: the record is stale; rerun the close steps."
        _clean(text)


def test_an_entry_without_a_family_gets_no_typed_exit_when_stale_and_its_caveat_when_current(AS, tmp_path):
    rec = _record(tier=1)
    for a in rec["next_session_actions"]:
        a.pop("family")
    _write(tmp_path, "live_2026-12-04.json", rec)
    stale = AS.sheet(now=AT_OPEN)
    lines = stale.splitlines()
    assert lines[0].startswith("STALE: record for 2026-12-07")
    assert "typed exit" not in stale and "sell at the open" not in stale and "Tier 1 pilot" not in stale
    assert "  family not in record MDB (Tier 1): do not add MDB until 2027-01-06." in lines
    assert f"  family not in record AMD (Tier 0): {SR_TEXT}. Window 2026-12-04 -> 2026-12-11." in lines
    current = AS.sheet(now=BEFORE_OPEN).splitlines()
    i = current.index(f"  family not in record MDB (Tier 1): {TYPED}. Window 2026-12-07 -> 2027-01-06. "
                      "Long put: not allowed below Tier 2.")
    assert current[i + 1] == f"    {CAVEAT}"                    # the caveat sits beside every typed exit
    assert current[-1] == "Bottom line: " + CLOSING[1] + "."


def test_staleness_follows_new_york_time_across_daylight_saving(AS, tmp_path):
    _write(tmp_path, "live_2027-05-28.json", _record(tier=1, as_of="2027-05-28", nxt="2027-06-01"))
    assert "STALE" not in AS.sheet(now="2027-06-01T13:29:00Z")                       # 09:29 EDT
    assert AS.sheet(now="2027-06-01T13:30:00Z").startswith("STALE: record for 2027-06-01")
    with pytest.raises(ValueError, match="no time zone"):
        AS.sheet(now="2027-06-01 09:00")                                              # a bare clock time is refused


def test_a_record_without_a_next_session_is_never_current(AS, tmp_path):
    rec = _record(tier=1)
    del rec["next_session"]
    _write(tmp_path, "live_2026-12-04.json", rec)
    text = AS.sheet(now=BEFORE_OPEN)
    assert text.splitlines()[0] == "STALE: the record has no readable next_session; rerun the close steps"
    assert "typed exit" not in text and "do not add MDB until 2027-01-06." in text


def test_revision_10_is_chosen_over_2_and_a_difference_is_said(AS, tmp_path):
    base = _record(tier=1)
    _write(tmp_path, "live_2026-12-03.json", _record(tier=1, as_of="2026-12-03", nxt="2026-12-04"))
    _write(tmp_path, "live_2026-12-03_r11.json", _record(tier=0, as_of="2026-12-03", nxt="2026-12-04"))
    _write(tmp_path, "live_2026-12-04.json", base)
    _write(tmp_path, "live_2026-12-04_r2.json", base)
    _write(tmp_path, "live_2026-12-04_r10.json", _record(tier=0, monitor=_monitor(suspended=True, pending=True),
                                                         why="adopted; holdout agrees with t < 1; lowered to "
                                                             "Tier 0 by the live monitor"))
    text = AS.sheet(now=BEFORE_OPEN)
    lines = text.splitlines()
    assert lines[0].endswith("(record live_2026-12-04_r10.json, revision 10).")       # the latest close, r10 not r2
    assert lines[1] == ("Revision 10 differs from the base record live_2026-12-04.json: its next-session actions "
                        "differ; ND's tier changed from Tier 1 to Tier 0.")
    assert "  ND MDB (Tier 0): none (Tier 0)." in text and lines[-1] == "Bottom line: " + CLOSING[0] + "."
    # the same actions and tier as the base: no difference line
    (tmp_path / "live_2026-12-04_r10.json").unlink()
    text = AS.sheet(now=BEFORE_OPEN)
    assert "(record live_2026-12-04_r2.json, revision 2)." in text and "differs" not in text
    # an earlier close, asked for: its own highest revision
    old = AS.sheet("2026-12-03", now="2026-12-03T20:00:00-05:00")
    assert "(record live_2026-12-03_r11.json, revision 11)." in old and "ND's tier changed from Tier 1 to Tier 0" in old


def test_record_choice_refuses_ambiguous_or_missing_records(AS, tmp_path):
    with pytest.raises(SystemExit, match="no trading-live record"):
        AS.sheet(now=BEFORE_OPEN)
    _write(tmp_path, "live_2026-12-04.json", _record())
    _write(tmp_path, "live_2026-12-04_notes.txt.json", {})                           # not a record name: skipped
    with pytest.raises(SystemExit, match="no trading-live record of the 2026-12-02 close"):
        AS.sheet("2026-12-02", now=BEFORE_OPEN)
    with pytest.raises(SystemExit, match="not a YYYY-MM-DD date"):
        AS.sheet("2026-12-4", now=BEFORE_OPEN)
    _write(tmp_path, "live_2026-12-04_r02.json", _record())
    _write(tmp_path, "live_2026-12-04_r2.json", _record())
    with pytest.raises(SystemExit, match="both revision 2"):
        AS.sheet(now=BEFORE_OPEN)


def test_a_revision_without_a_readable_base_is_said(AS, tmp_path):
    said = "Revision 3: the base record live_2026-12-04.json is missing or unreadable, so it cannot be compared."
    _write(tmp_path, "live_2026-12-04_r3.json", _record())
    text = AS.sheet(now=BEFORE_OPEN)
    assert said in text and "typed exit, as a rotation" in text
    (tmp_path / "live_2026-12-04.json").write_text("{not json")       # a torn base never blocks the sheet
    text = AS.sheet(now=BEFORE_OPEN)
    assert said in text and "(record live_2026-12-04_r3.json, revision 3)." in text


def test_a_record_without_monitor_tier_or_long_put_does_not_crash(AS, tmp_path):
    old = _record(tier=1, monitor=None)
    for a in old["next_session_actions"]:
        a.pop("tier")
        a.pop("long_put", None)
    del old["status"]["RF"]
    del old["model1"]
    _write(tmp_path, "live_2026-12-04.json", old)
    text = AS.sheet(now=BEFORE_OPEN)
    lines = text.splitlines()
    assert ("ND status: Tier 1 (adopted; holdout agrees with t < 1); monitor: not in record (guard looks every "
            "25 closed events; demotion checks from event 40).") in lines
    i = lines.index(f"  ND MDB (tier not in record): {TYPED}. Window 2026-12-07 -> 2027-01-06. Long put: not in record.")
    assert lines[i + 1].startswith("    Caveat (tier not in record): dev edge marginal")   # no tier it cannot read
    assert "Model 1 (market fear): not in record." in lines and "RF risk-off overlay: not in record." in lines
    assert lines[-1] == "Bottom line: " + CLOSING[1] + "."
    _clean(text)
    # an ND status with neither tier nor monitor: no monitor schedule is claimed
    no_tier = _record(tier=1, monitor=None)
    del no_tier["status"]["ND"]["tier"]
    _write(tmp_path, "live_2026-12-04.json", no_tier)
    text = AS.sheet(now=BEFORE_OPEN)
    assert "ND status: tier not in record (adopted; holdout agrees with t < 1); monitor: not in record." \
        in text.splitlines()
    assert "guard look" not in text
    # no status and no actions at all
    _write(tmp_path, "live_2026-12-04.json", {"as_of_close": "2026-12-04", "next_session": "2026-12-07"})
    text = AS.sheet(now=BEFORE_OPEN)
    assert "  next_session_actions: not in record." in text and "ND status: not in record." in text
    assert text.splitlines()[-1] == "Bottom line: ND's tier is not in the record, so it gives no declared model-2 action."


def test_tier2_prints_the_long_put_text_and_not_evaluated(AS, tmp_path):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=2, why="prospective read: P2-1 claimed"))
    text = AS.sheet(now=BEFORE_OPEN)
    lines = text.splitlines()
    i = lines.index(f"  ND MDB (Tier 2): {TYPED}. Window 2026-12-07 -> 2027-01-06. "
                    "Long put: allowed if rho <= 0.90 (ND long puts: not evaluated; not recommended).")
    assert lines[i + 1].startswith("    Caveat (Tier 2): dev edge marginal, 2026 read uninformative; one event's")
    assert "Tier 1" not in text
    assert lines[-1] == ("Bottom line: ND is at Tier 2; its declared actions are the typed exit for new signals, "
                         "as printed, and the long_put field: allowed if rho <= 0.90. "
                         "ND long puts: not evaluated; not recommended.")
    _clean(text)
    stale = AS.sheet(now=AT_OPEN)                                  # stale at Tier 2: no put text, the warning stays
    assert "allowed if rho" not in stale and stale.splitlines()[-1].endswith(CLOSING[2] + ".")


def test_pending_review_prints_its_own_line_beside_the_record_s_tier(AS, tmp_path):
    read_line = "pending_review: Tier 2 after the read's review"                  # C6's resolution
    # the monitors suspended ND: Tier 0 in the record, the monitor's review pending
    _write(tmp_path, "live_2026-12-04.json", _record(
        tier=0, actions=[_nd("MDB", 0, True, "2026-12-07", "2027-01-06")],
        monitor=_monitor(n=25, suspended=True, pending=True),
        why="adopted; holdout agrees with t < 1; lowered to Tier 0 by the live monitor"))
    text = AS.sheet(now=BEFORE_OPEN)
    lines = text.splitlines()
    status = ("ND status: Tier 0 (adopted; holdout agrees with t < 1; lowered to Tier 0 by the live monitor); "
              "suspended true; demotions 0; pending_review true; closed prospective events 25 (signalled after "
              "2026-11-27); no further guard look (suspended); demotion checks from event 40.")
    assert lines[lines.index(status) + 1] == MONITOR_PENDING
    assert "after the read's review" not in text
    assert "Tier 1" not in text and "Tier 2" not in text.replace("not allowed below Tier 2", "")
    assert lines[-1] == "Bottom line: " + CLOSING[0] + "."
    # a P2-1 claim waiting for the review: live.py:138 stores tier_after_review; the record's tier is 0, and
    # trading-live runs no monitor at Tier 0
    claim = _record(tier=0, actions=[], monitor=None,
                    why="prospective read: P2-1 claimed; Tier 2 waits for the declared review on dev data only",
                    prospective_read={"window": ["2026-11-30", "2028-07-03"], "tier_after_review": 2,
                                      "read_closed_events": 110, "read_demotions_at": []})
    _write(tmp_path, "live_2026-12-04.json", claim)
    text = AS.sheet(now=BEFORE_OPEN)
    lines = text.splitlines()
    status = [x for x in lines if x.startswith("ND status:")]
    assert status == ["ND status: Tier 0 (prospective read: P2-1 claimed; Tier 2 waits for the declared review on "
                      "dev data only); monitors not run at Tier 0; pending_review true."]   # the record's tier only
    assert lines[lines.index(status[0]) + 1] == read_line          # the pending tier on its own line
    assert MONITOR_PENDING not in lines and "  none in the record." in lines
    assert lines[-1] == "Bottom line: " + CLOSING[0] + "."         # never Tier 2's closing line
    assert "allowed if rho" not in text and "ND long puts" not in text
    # both reviews pending (not a shape trading-live writes today): both lines, the read's first
    both = _record(tier=0, actions=[], monitor=_monitor(n=40, demotions=2, pending=True),
                   prospective_read={"tier_after_review": 2})
    _write(tmp_path, "live_2026-12-04.json", both)
    lines = AS.sheet(now=BEFORE_OPEN).splitlines()
    i = lines.index(read_line)
    assert lines[i - 1].startswith("ND status: Tier 0 (") and lines[i + 1] == MONITOR_PENDING
    # a tier after review the sheet cannot read: the line still prints, with no tier
    _write(tmp_path, "live_2026-12-04.json", _record(tier=0, actions=[], monitor=None,
                                                     prospective_read={"tier_after_review": "two"}))
    lines = AS.sheet(now=BEFORE_OPEN).splitlines()
    assert ("pending_review: the read's claim waits for its review (its tier is not readable in the record)"
            in lines) and not any(x.startswith("pending_review: Tier") for x in lines)


@pytest.mark.parametrize("tier", [0, 1, 2, 3])
def test_the_closing_line_follows_the_record_s_tier(AS, tmp_path, tier):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=tier))
    last = AS.sheet(now=BEFORE_OPEN).splitlines()[-1]
    assert CLOSING[min(tier, 2)] in last
    if tier >= 2:
        assert last.startswith(f"Bottom line: ND is at Tier {tier};") and "allowed if rho <= 0.90" in last
    assert "No buy, sell or option trade is recommended." not in last
    assert "(none for this session)" not in last                   # this record holds a typed exit at Tier 1+


@pytest.mark.parametrize("which", ["SR only", "open window only", "no actions"])
def test_without_a_typed_exit_the_closing_line_says_none_for_this_session(AS, tmp_path, which):
    for tier in (1, 2):
        acts = {"SR only": _actions(tier)[2:], "open window only": _actions(tier)[1:2], "no actions": []}[which]
        _write(tmp_path, "live_2026-12-04.json", _record(tier=tier, actions=acts))
        text = AS.sheet(now=BEFORE_OPEN)
        last = text.splitlines()[-1]
        assert "typed exit, as a rotation" not in text and "pilot" not in text and "Caveat" not in text
        if tier == 1:
            assert last == NO_EXIT_T1
        else:
            lp = "allowed if rho <= 0.90" if which == "open window only" else \
                "not in this record (no entry for this session holds one)"
            assert last == ("Bottom line: ND is at Tier 2; its declared actions are the typed exit for new signals, "
                            f"as printed (none for this session), and the long_put field: {lp}. "
                            "ND long puts: not evaluated; not recommended.")


def test_the_command_line_takes_a_close_and_a_time(AS, tmp_path, capsys):
    _write(tmp_path, "live_2026-12-04.json", _record(tier=1))
    AS.main(["2026-12-04", "--now", BEFORE_OPEN])
    assert "typed exit, as a rotation" in capsys.readouterr().out
    AS.main(["--now", AT_OPEN])
    assert capsys.readouterr().out.startswith("STALE: record for 2026-12-07")
    with pytest.raises(SystemExit, match="no time zone"):
        AS.main(["--now", "2026-12-07 06:12"])


def test_the_monitor_constants_are_the_declared_ones(AS):
    from fearsignal.trading import prospective as P
    assert (AS.GUARD_EVERY, AS.DEMOTE_FROM) == (P.GUARD_EVERY, P.DEMOTE_WINDOW)
