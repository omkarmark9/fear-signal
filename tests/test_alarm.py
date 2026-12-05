"""The alarm's first firing, trailing count and scope (audit completeness gap 2): while scores arrive
only for later sessions, a fired alarm stays fired, so a later cluster must stay visible beside it.
A late first score for an earlier session, or a change to the declared closures, can still move or
clear the first firing (nothing is stored). The rule itself is unchanged. Synthetic score files in
tmp_path only."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import live_synth as SY  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AL = _load("alarm", "research/live/alarm.py")
SCOPE = ("the stated operating characteristics (docs/LIVE.md) cover 400 scored sessions; after 400 scored "
         "sessions this alarm ends, and any later monitoring needs its own declared rule; a new model version "
         "gets its own alarm, counted from its own freeze; trailing_20 is reported only; a late first score "
         "for an earlier session, or a change to the declared closures, can move or clear first_fired")
DAYS = [str(d.date()) for d in pd.bdate_range("2027-01-04", periods=240)]


def _out(tmp_path, monkeypatch):
    out = tmp_path / "live"
    out.mkdir()
    monkeypatch.setattr(AL, "OUT", out)
    SY.declare(monkeypatch, AL.livecal, tmp_path, [])          # no declared closures
    return out


def _score(out, target, flagged):
    doc = {"flagged": flagged}
    if target >= AL.GUARDED_FROM:                                # from here only guard.py's first scores count
        doc.update({"scoreable": True, "guard": {"rule": "... one-session x on the target (gap mask) ..."}})
    (out / f"score_{target}_guarded.json").write_text(json.dumps(doc))


def test_the_rule_is_unchanged():
    assert (AL.K, AL.W, AL.GUARDED_FROM) == (9, 20, "2026-12-02")


def test_a_second_cluster_after_200_clean_sessions_stays_visible(tmp_path, monkeypatch):
    out = _out(tmp_path, monkeypatch)
    flagged = set(range(11, 20)) | set(range(231, 240))          # 9 in the first 20, 200 clean, 9 in the last 20
    for i, d in enumerate(DAYS[:220]):
        _score(out, d, i in flagged)
    first = {"session": DAYS[19], "window_start": DAYS[0], "window_end": DAYS[19], "flags_in_window": 9}
    r = AL.alarm()
    assert r["alarm"] is True and r["max_in_any_20"] == 9 and r["first_fired"] == first
    assert r["trailing_20"] == 0                                 # the latest 20 are clean
    for i, d in enumerate(DAYS[220:], start=220):
        _score(out, d, i in flagged)
    r = AL.alarm()
    assert r["sessions_scored"] == 240 and r["flagged"] == 18
    assert r["alarm"] is True and r["max_in_any_20"] == 9        # the verdict alone cannot tell the clusters apart
    assert r["first_fired"] == first                             # later sessions' scores do not move it
    assert r["trailing_20"] == 9                                 # the second cluster shows
    assert r["rule"] == ">= 9 flagged sessions within any 20" and r["scope"] == SCOPE
    assert json.loads(json.dumps(r)) == r                        # plain JSON


def test_a_late_first_score_or_a_closure_can_move_or_clear_the_first_firing(tmp_path, monkeypatch):
    """What the docstring and the scope say: nothing is stored, so a target's first score written after
    later sessions' (guard.py write_pending scores a waiting target on a later run) re-slots the windows,
    and so does a closure declared after a first score."""
    out = _out(tmp_path, monkeypatch)
    flagged = {0} | set(range(13, 21))                           # 9 flags across sessions 0-20
    for i, d in enumerate(DAYS[:22]):
        if i != 5:                                               # session 5's score waits
            _score(out, d, i in flagged)
    r = AL.alarm()
    fired = {"session": DAYS[20], "window_start": DAYS[0], "window_end": DAYS[20], "flags_in_window": 9}
    assert r["alarm"] is True and r["first_fired"] == fired
    _score(out, DAYS[5], False)                                  # its late first score lands, not flagged
    r = AL.alarm()
    assert r["sessions_scored"] == 22 and r["max_in_any_20"] == 8
    assert r["alarm"] is False and r["first_fired"] is None      # no declared closure, yet the firing is gone
    SY.declare(monkeypatch, AL.livecal, tmp_path, [DAYS[4]])     # a closure declared after session 4's score
    r = AL.alarm()
    assert r["void_after_declaration"] == [DAYS[4]]
    assert r["alarm"] is True and r["first_fired"] == fired      # it fires again, on the same window ends


def test_the_first_firing_names_its_full_window(tmp_path, monkeypatch):
    out = _out(tmp_path, monkeypatch)
    for i, d in enumerate(DAYS[:60]):
        _score(out, d, 30 <= i < 39 or i == 45)
    r = AL.alarm()
    assert r["first_fired"] == {"session": DAYS[38], "window_start": DAYS[19], "window_end": DAYS[38],
                                "flags_in_window": 9}
    assert r["max_in_any_20"] == 10 and r["trailing_20"] == 1   # sessions 26-45 later hold 10; the firing stays put


def test_no_flags_gives_no_first_firing(tmp_path, monkeypatch):
    out = _out(tmp_path, monkeypatch)
    r = AL.alarm()                                               # nothing scored yet
    assert (r["first_fired"], r["trailing_20"], r["max_in_any_20"], r["alarm"]) == (None, 0, 0, False)
    for d in DAYS[:30]:
        _score(out, d, False)
    r = AL.alarm()
    assert r["first_fired"] is None and r["trailing_20"] == 0 and r["alarm"] is False and r["scope"] == SCOPE


def test_eight_in_twenty_has_not_fired_and_short_runs_count_every_session(tmp_path, monkeypatch):
    out = _out(tmp_path, monkeypatch)
    for i, d in enumerate(DAYS[:12]):
        _score(out, d, i in (2, 5, 7))
    r = AL.alarm()
    assert r["trailing_20"] == 3 and r["first_fired"] is None    # fewer than 20 scored: all of them
    for i, d in enumerate(DAYS[12:30], start=12):
        _score(out, d, 12 <= i <= 16)                            # 2, 5, 7 and 12-16: 8 within the first 20
    r = AL.alarm()
    assert r["max_in_any_20"] == 8 and r["alarm"] is False and r["first_fired"] is None
    assert r["trailing_20"] == 5                                 # sessions 10-29 hold 12-16


def test_the_first_firing_agrees_with_the_rule_on_random_runs(tmp_path, monkeypatch):
    _out(tmp_path, monkeypatch)
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, p = int(rng.integers(0, 90)), float(rng.uniform(0.05, 0.6))
        fl = [(DAYS[i], bool(rng.random() < p)) for i in range(n)]
        monkeypatch.setattr(AL, "flags", lambda fl=fl: fl)
        r = AL.alarm()
        assert (r["first_fired"] is not None) == r["alarm"]
        assert r["trailing_20"] == sum(v for _, v in fl[-20:])
        trailing = [sum(v for _, v in fl[max(0, i - 19):i + 1]) for i in range(n)]
        hits = [i for i in range(n) if trailing[i] >= 9]
        if hits:
            i = hits[0]
            assert r["first_fired"] == {"session": DAYS[i], "window_start": DAYS[max(0, i - 19)],
                                        "window_end": DAYS[i], "flags_in_window": 9}
