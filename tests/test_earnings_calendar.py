import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("earnings_calendar", ROOT / "research" / "trading" / "earnings_calendar.py")
EC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EC)
SYMS = ["AAA", "BBB"]


def _write(d, name, start, days, symbols, results, mtime, data=True, stamp=True):
    """One saved call; its fetched_utc is ``mtime`` (seconds), and the file's own mtime is set to the
    same value only to show the merge never reads it."""
    import datetime as dt
    f = d / name
    pay = {"data": {"results": results}} if data else {"data": None}
    doc = {"input": {"start_date": start, "days": days, "symbols": symbols}, "payload": pay}
    if stamp:
        doc["fetched_utc"] = dt.datetime.fromtimestamp(mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    f.write_text(json.dumps(doc))
    os.utime(f, (mtime, mtime))


def _row(sym, date, est="1.0"):
    return {"symbol": sym, "year": 2027, "quarter": 1, "eps": {"estimate": est, "actual": "1.1"},
            "report": {"date": date, "timing": "pm", "verified": True}}


@pytest.fixture
def two_months(monkeypatch):
    monkeypatch.setattr(EC, "FIRST", (2027, 1))
    monkeypatch.setattr(EC, "LAST", (2027, 2))
    monkeypatch.setattr(EC.expected_windows, "__defaults__", ((2027, 1), (2027, 2)))


def test_merge_writes_only_complete_windows_and_stamps_the_earliest_fetch(tmp_path, two_months):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(raw, "a.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20")], 1_900_000_000)
    _write(raw, "b.json", "2027-02-01", 28, SYMS, [_row("BBB", "2027-02-10")], 1_900_100_000)
    _write(raw, "c.json", "2027-03-01", 31, SYMS, [_row("AAA", "2027-03-10")], 1_999_000_000)   # not a window
    out = tmp_path / "cal.json"
    rep = EC.merge(raw, out, SYMS)
    assert rep["written"] and rep["missing"] == []
    doc = json.loads(out.read_text())
    assert doc["fetched_utc"].startswith("2030-03-17")              # the earliest counted call
    assert [r["report"]["date"] for r in doc["rows"]] == ["2027-01-20", "2027-02-10"]


def test_merge_refuses_a_gap_and_counts_a_null_payload_as_failed(tmp_path, two_months):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(raw, "a.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20")], 1_900_000_000)
    _write(raw, "b.json", "2027-02-01", 28, SYMS, [], 1_900_100_000, data=False)
    rep = EC.merge(raw, tmp_path / "cal.json", SYMS)
    assert not rep["written"] and rep["failed_calls"] == ["b.json"] and rep["missing"]
    assert not (tmp_path / "cal.json").exists()


def test_merge_prefers_the_newest_fetch_of_a_duplicate(tmp_path, two_months):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(raw, "a_old.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20", est="1.0")], 1_900_000_000)
    _write(raw, "z_new.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20", est="1.2")], 1_900_050_000)
    _write(raw, "b.json", "2027-02-01", 28, SYMS, [], 1_900_100_000)
    out = tmp_path / "cal.json"
    rep = EC.merge(raw, out, SYMS)
    assert rep["written"] and json.loads(out.read_text())["rows"][0]["eps"]["estimate"] == "1.2"
    assert rep["conflicting_duplicates"] == []                      # the older call is superseded whole


def test_merge_ignores_a_superseded_trial_fetch(tmp_path, two_months):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(raw, "trial.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20")], 1_800_000_000)   # early trial
    _write(raw, "a.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-27")], 1_900_000_000)       # date moved
    _write(raw, "b.json", "2027-02-01", 28, SYMS, [_row("BBB", "2027-02-10")], 1_900_100_000)
    out = tmp_path / "cal.json"
    assert EC.merge(raw, out, SYMS)["written"]
    doc = json.loads(out.read_text())
    assert doc["fetched_utc"].startswith("2030-03-17")              # not the trial's 2027 time
    assert [r["report"]["date"] for r in doc["rows"]] == ["2027-01-27", "2027-02-10"]


def test_merge_orders_calls_by_their_recorded_time_not_the_files(tmp_path, two_months):
    """Round 5: a restore that resets every file's mtime must not let a trial fetch win."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(raw, "a_trial_jan.json", "2027-01-01", 31, SYMS, [_row("BBB", "2027-01-29")], 1_800_000_000)
    _write(raw, "b_jan.json", "2027-01-01", 31, SYMS, [_row("BBB", "2027-01-27")], 1_900_000_000)
    _write(raw, "c_feb.json", "2027-02-01", 28, SYMS, [_row("AAA", "2027-02-10")], 1_900_100_000)
    for f in raw.iterdir():
        os.utime(f, (2_000_000_000, 2_000_000_000))               # restored: one mtime for all
    out = tmp_path / "cal.json"
    rep = EC.merge(raw, out, SYMS)
    doc = json.loads(out.read_text())
    assert rep["written"] and [r["report"]["date"] for r in doc["rows"]] == ["2027-01-27", "2027-02-10"]
    assert doc["fetched_utc"] == "2030-03-17T17:46:40Z" and {c["file"] for c in doc["calls_used"]} == {"b_jan.json", "c_feb.json"}


def test_merge_refuses_an_untimed_or_tied_call(tmp_path, two_months):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(raw, "a.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20")], 1_900_000_000, stamp=False)
    _write(raw, "b.json", "2027-02-01", 28, SYMS, [_row("BBB", "2027-02-10")], 1_900_100_000)
    rep = EC.merge(raw, tmp_path / "cal.json", SYMS)
    assert not rep["written"] and rep["untimed_calls"] == ["a.json"]
    _write(raw, "a.json", "2027-01-01", 31, SYMS, [_row("AAA", "2027-01-20")], 1_900_000_000)
    _write(raw, "a2.json", "2027-01-01", 31, ["AAA"], [_row("AAA", "2027-01-21")], 1_900_000_000)   # same time
    rep = EC.merge(raw, tmp_path / "cal.json", SYMS)
    assert not rep["written"] and rep["tied_calls"] == [("a.json", "a2.json")]
    assert not (tmp_path / "cal.json").exists()
