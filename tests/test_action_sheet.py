"""The action sheet restates trading-live's file; a new ND signal (its window not started) has no marks yet."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("action_sheet", ROOT / "research/live/action_sheet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_pending_nd_signal_is_listed_without_marks(tmp_path, monkeypatch):
    AS = _load()
    monkeypatch.setattr(AS, "LIVE", tmp_path)
    monkeypatch.setattr(AS, "FC", tmp_path)
    nd = {"family": "ND", "tier": "1", "status": "open", "signal": "2026-11-09", "ticker": "NVDA",
          "entry_open": "2026-11-10", "ret": "-0.12", "excess": "0.11"}
    new = {"family": "ND", "tier": "1", "status": "pending", "signal": "2026-12-02", "ticker": "MDB",
           "entry_open": "2026-12-03", "ret": None, "excess": None}
    doc = {"as_of_close": "2026-12-02", "next_session": "2026-12-03", "status": {"RF": {"state": "OFF", "why": "x"}},
           "model1": [{"M_pct": "1.16", "band": "uneasy", "breadth": "0.67"}], "tickets": [nd, new],
           "next_session_actions": [{"ticker": "NVDA", "family": "ND", "window": "2026-11-10 -> 2026-12-09"},
                                    {"ticker": "MDB", "family": "ND", "window": "2026-12-03 -> 2027-01-04"}]}
    (tmp_path / "live_2026-12-02.json").write_text(json.dumps(doc))
    text = AS.sheet()
    assert "DO NOT ADD NVDA until the window ends (2026-12-09); since the signal (2026-11-09): stock -12.0%" in text
    assert "DO NOT ADD MDB until the window ends (2027-01-04); new signal at the close of 2026-12-02" in text
    assert "No buy, sell or option trade is recommended." in text
