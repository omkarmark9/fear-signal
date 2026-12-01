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
    doc = {"flagged": flagged}
    if target >= "2026-12-02":                          # from here only guard.py's first scores are accepted
        doc.update({"scoreable": True, "guard": {"rule": "... one-session x on the target (gap mask) ..."}})
    (d / name).write_text(json.dumps(doc))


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


def test_extra_scores_are_written_once_per_outcome_and_carried_over(tmp_path, monkeypatch):
    import sys
    import pandas as pd
    import pytest
    sys.path.insert(0, str(ROOT / "research" / "live"))
    sys.path.insert(0, str(ROOT / "tests"))
    import guard as G
    import live_synth as SY
    XS = _load("extra_scores", "research/live/extra_scores.py")
    SY.declare(monkeypatch, G.livecal, tmp_path, [])
    p = SY.panel(end="2026-12-11")
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-02")), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}
    s = SY.state(monkeypatch, G, p)
    monkeypatch.setattr(XS.guard, "live_state", lambda source, closed=None: s)
    monkeypatch.setattr(XS, "OUT", tmp_path)
    monkeypatch.setattr(XS, "EXTRA", tmp_path / "extra_scores")
    (tmp_path / "forecast_2026-12-03.json").write_text(json.dumps(fc, default=float))
    (tmp_path / "extra_scores.json").write_text(json.dumps([{"target_session": "2026-12-01", "source": "yahoo",
        "band": {"realized": "calm", "rps": 0.9, "p_realized_band": 0.1}}]))      # not carried: only 32a889e's rows are
    assert XS.update(now="2026-12-03T20:00:00Z") == []                 # 12-03 is not final yet
    new = XS.update(now="2026-12-04T02:00:00Z")
    assert [x.name for x in new] == ["2026-12-03_band.json"]
    assert sorted(x.name for x in XS.update(now="2026-12-12T00:00:00Z")) == ["2026-12-03_calm_within_5.json",
                                                                         "2026-12-03_volatility.json"]
    assert XS.update(now="2026-12-12T00:00:00Z") == []                 # written once
    band = json.loads((tmp_path / "extra_scores" / "2026-12-03_band.json").read_text())
    assert band["target_bars"]["bars"] == "yahoo" and band["rps"] == pytest.approx(
        XS.rps(fc["market"]["next_band_probabilities"], band["realized"]))
    old = json.loads((tmp_path / "extra_scores" / "2026-11-27_band.json").read_text())
    assert old["rps"] == pytest.approx(0.0503472222) and "carried_over" in old and old["source"] == "robinhood"
    assert "Yahoo's raw 11-27 rows" in old["target_bars"]["bars"]                   # as the correction says
    assert not (tmp_path / "extra_scores" / "2026-12-01_band.json").exists()
    XS.rebuild()
    rows = json.loads((tmp_path / "extra_scores.json").read_text())
    assert [r["target_session"] for r in rows] == ["2026-11-27", "2026-11-30", "2026-12-03"]
    assert "2026-12-03 | " in (tmp_path / "EXTRA_SCORES.md").read_text()
    SY.declare(monkeypatch, G.livecal, tmp_path, ["2026-12-03"])                   # declared closed afterwards
    XS.rebuild()
    assert "| 2026-12-03 | void (declared closure) |" in (tmp_path / "EXTRA_SCORES.md").read_text()
