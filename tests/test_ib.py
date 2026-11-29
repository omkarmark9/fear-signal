import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IB = _load("ib", "research/trading/v2/ib.py")
COL = _load("ib_collect", "research/trading/v2/ib_collect.py")


def _rec(tk="INTC", owner="A", date="2024-08-05", filed="2024-08-07", shares=7500.0, price=20.0,
         officer=True, director=True, kind="P", ad="A"):
    return {"ticker": tk, "date": date, "file_date": filed, "owner": owner, "transaction_type": kind,
            "acquired_disposed": ad, "shares": shares, "price": price, "is_officer": officer, "is_director": director}


def test_qualifying_keeps_officer_and_director_purchases_once_at_the_earliest_filing():
    recs = [_rec(), _rec(filed="2024-08-09"),                       # an amendment of the same purchase
            _rec(owner="B", officer=None, director=None),           # a 10% owner only
            _rec(owner="C", shares=0.0), _rec(owner="D", price=0.0),
            _rec(owner="E", kind="S"), _rec(owner="F", ad="D"),
            _rec(owner="G", officer=None, director=True)]
    q = IB.qualifying(recs)
    assert sorted(q["owner"]) == ["A", "G"]
    assert q.loc[q.owner == "A", "file_date"].iloc[0] == pd.Timestamp("2024-08-07")
    assert q["value"].tolist() == [150000.0, 150000.0]


def test_the_signal_is_the_first_session_on_or_after_the_filing_never_the_trade_date():
    sess = pd.bdate_range("2024-08-01", "2024-08-20")
    q = IB.qualifying([_rec(date="2024-08-01", filed="2024-08-10"),          # a Saturday filing
                       _rec(tk="AMD", owner="X", filed="2024-08-30")])      # after the last session: left out
    V = IB.daily_value(q, sess, ["INTC", "AMD"])
    assert V.loc["2024-08-12", "INTC"] == 150000.0 and V.drop(pd.Timestamp("2024-08-12")).to_numpy().sum() == 0


def test_the_grid_is_the_plans_twelve_trials():
    ids = [t.id for t in IB.trials()]
    assert len(ids) == len(set(ids)) == 12
    assert {t.params["cond"] for t in IB.trials()} == {"none", "name_fear", "market_fear"}
    assert {t.params["V"] for t in IB.trials()} == {50_000.0, 250_000.0}
    assert {t.params["H"] for t in IB.trials()} == {20, 60}


def _transcript(path, calls):
    """A transcript with one tool_use and its tool_result per call: (input, records, is_error)."""
    lines = []
    for k, (inp, recs, err) in enumerate(calls):
        lines.append({"timestamp": f"2026-11-29T12:{k:02d}:00Z", "message": {"content": [
            {"type": "tool_use", "id": f"u{k}", "name": COL.TOOL, "input": inp}]}})
        parts = [{"type": "text", "text": json.dumps(r, indent=2)} for r in recs] if not err else [
            {"type": "text", "text": "upstream error"}]
        lines.append({"timestamp": f"2026-11-29T12:{k:02d}:01Z", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"u{k}", "content": parts, "is_error": err}]}})
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


@pytest.fixture
def two_names(monkeypatch, tmp_path):
    monkeypatch.setattr(COL.universe, "tickers", lambda: ["INTC", "AMD"])
    monkeypatch.setattr(COL, "RAW", tmp_path / "raw" / "insider_purchases.jsonl")
    monkeypatch.setattr(COL, "MANIFEST", tmp_path / "raw" / "manifest.json")
    monkeypatch.setattr(COL, "LOCK", tmp_path / "lock.json")
    return tmp_path


def test_collect_takes_the_records_verbatim_and_locks_them(two_names):
    t = two_names / "t.jsonl"
    _transcript(t, [({"ticker": "INTC", **COL.REQUEST}, [_rec(), _rec(owner="B")], False),
                    ({"ticker": "AMD", **COL.REQUEST}, [], True),                 # failed, then retried
                    ({"ticker": "AMD", **COL.REQUEST}, [], False)])
    lock = COL.collect([t])
    rows = [json.loads(x) for x in COL.RAW.read_text().splitlines()]
    assert rows == [_rec(), _rec(owner="B")]
    assert lock["insider_purchases.jsonl"]["by_name"] == {"INTC": 2, "AMD": 0}


def test_collect_refuses_a_missing_name_or_other_arguments(two_names):
    t = two_names / "t.jsonl"
    _transcript(t, [({"ticker": "INTC", **COL.REQUEST}, [_rec()], False)])
    with pytest.raises(SystemExit, match="never fetched"):
        COL.collect([t])
    _transcript(t, [({"ticker": "INTC", **COL.REQUEST}, [_rec()], False),
                    ({"ticker": "AMD", **{**COL.REQUEST, "limit": 100}}, [], False)])
    with pytest.raises(SystemExit, match="other arguments"):
        COL.collect([t])


def test_collect_requires_the_next_page_after_a_full_one(two_names, monkeypatch):
    monkeypatch.setattr(COL, "PAGE", 2)
    t = two_names / "t.jsonl"
    _transcript(t, [({"ticker": "INTC", **COL.REQUEST}, [_rec(), _rec(owner="B")], False),
                    ({"ticker": "AMD", **COL.REQUEST}, [], False)])
    with pytest.raises(SystemExit, match="never fetched"):
        COL.collect([t])
    _transcript(t, [({"ticker": "INTC", **COL.REQUEST}, [_rec(), _rec(owner="B")], False),
                    ({"ticker": "INTC", "offset": 2, **COL.REQUEST}, [_rec(owner="C")], False),
                    ({"ticker": "AMD", **COL.REQUEST}, [], False)])
    assert COL.collect([t])["insider_purchases.jsonl"]["by_name"] == {"INTC": 3, "AMD": 0}


def test_collect_reads_the_vendors_wrapper_and_checks_its_count():
    recs, notes = COL._records([json.dumps({"count": 0, "results": [], "message": "No data found for this query."})])
    assert recs == [] and notes == ["No data found for this query."]
    recs, _ = COL._records([json.dumps({"count": 1, "results": [_rec()]})])
    assert recs == [_rec()]
    with pytest.raises(SystemExit, match="count 2"):
        COL._records([json.dumps({"count": 2, "results": [_rec()]})])


def test_amendment_1_keeps_only_prices_the_listed_security_traded_at():
    bars = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB"], "date": pd.to_datetime(["2024-08-05", "2024-08-06", "2024-08-05"]),
                         "low": [100.0, 50.0, 20.0], "high": [110.0, 55.0, 21.0]}).set_index(["ticker", "date"])
    recs = [_rec(tk="AAA", owner="in", price=105.0),
            _rec(tk="AAA", owner="edge", price=110.0 * 1.009),               # within high + 1%
            _rec(tk="AAA", owner="ordinary", price=21.0),                    # a fifth of the listed price
            _rec(tk="AAA", owner="split", date="2024-08-06", price=520.0),   # before a 10:1 split
            _rec(tk="AAA", owner="weekend", date="2024-08-04", price=105.0),  # no bar that day
            _rec(tk="BBB", owner="ipo", price=10.0)]
    q = IB.qualifying(recs, bars)
    assert sorted(q["owner"]) == ["edge", "in", "split"]
    assert len(IB.qualifying(recs)) == 6                                  # without bars: the plan's filter only
