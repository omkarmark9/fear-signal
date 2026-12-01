import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AL = _load("alarm", "research/live/alarm.py")


def _score(d, target, flagged, guarded=False):
    name = f"score_{target}{'_guarded' if guarded else ''}.json"
    (d / name).write_text(json.dumps({"flagged": flagged}))


def test_the_alarm_uses_one_score_per_session_and_prefers_the_guarded_one(tmp_path, monkeypatch):
    monkeypatch.setattr(AL, "OUT", tmp_path)
    _score(tmp_path, "2026-11-27", True)                 # the unguarded score flagged it ...
    _score(tmp_path, "2026-11-27", False, guarded=True)  # ... the guarded one did not
    _score(tmp_path, "2026-11-30", False)
    assert AL.flags() == [("2026-11-27", False), ("2026-11-30", False)]
    assert AL.alarm()["alarm"] is False


def test_the_alarm_fires_at_nine_flags_within_twenty_sessions(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(AL, "OUT", tmp_path)
    days = [str(d.date()) for d in pd.bdate_range("2027-01-04", periods=30)]
    for i, d in enumerate(days):
        _score(tmp_path, d, 5 <= i < 13)                  # 8 flags within 20: no alarm
    assert AL.alarm()["max_in_any_20"] == 8 and not AL.alarm()["alarm"]
    _score(tmp_path, days[20], True)                     # a 9th within the window from day 5
    assert AL.alarm()["alarm"]
