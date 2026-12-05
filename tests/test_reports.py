"""Tests for the reported-only scripts in research/reports/.

Synthetic fixtures under tmp_path only (layers files, scores, snapshots, the clock and the lock are
monkeypatched). The one exception is caveat_numbers' reproduction test, which reads v3's committed in-sample
files (through 2026-11-23), the only inputs that script has.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "live"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CN = _load("reports_caveat_numbers", "research/reports/caveat_numbers.py")
EA = _load("reports_earnings_ahead", "research/reports/earnings_ahead.py")
LB = _load("reports_layers_budget", "research/reports/layers_budget.py")

import live_synth as SY  # noqa: E402
from fearsignal import universe  # noqa: E402

LC = LB.livecal
assert EA.livecal is LC                    # one calendar module, as the live code uses


# --------------------------------------------------------------------------- caveat_numbers

def test_caveat_numbers_reproduce_the_committed_file_exactly():
    committed = (ROOT / "outputs" / "reports" / "caveats.json").read_text()
    assert CN.render(CN.build()) == committed
    doc = json.loads(committed)
    assert doc["window"]["last_session"] <= "2026-11-23"
    assert all(v["last_date"] <= "2026-11-23" for v in doc["inputs"].values())
    edge = doc["at_risk"]["alignment"]["x_at_threshold"]
    assert edge["n_pairs"] == len(edge["pairs"]) and "exactly 3.0000" in doc["at_risk"]["alignment"]["event"]
    assert CN.main(["--check"]) == 0


def test_caveat_citations_point_at_the_cited_lines():
    for key, (path, line, snippet) in CN.CITED.items():
        text = (ROOT / path).read_text().splitlines()[line - 1]
        assert snippet in text, (key, path, line, text)


def _insample_like(tmp_path, last="2026-11-20", extra=None):
    days = pd.bdate_range("2026-11-02", last)
    mk = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "M_pct": np.linspace(0.5, 2.6, len(days))})
    mk["band"] = CN.scoring.band(mk["M_pct"].to_numpy(float))
    st = pd.DataFrame([(d, tk, 0.5, 0.03) for d in mk["date"] for tk in ("NVDA", "AMD")],
                      columns=["date", "ticker", "x", "q_next"])
    if extra == "market":
        mk = pd.concat([mk, pd.DataFrame({"date": ["2026-11-24"], "M_pct": [1.0], "band": ["uneasy"]})])
    if extra == "stock":
        st = pd.concat([st, pd.DataFrame({"date": ["2026-11-24"], "ticker": ["NVDA"], "x": [0.1], "q_next": [0.03]})])
    mp, sp = tmp_path / "market.csv", tmp_path / "stock.csv.gz"
    mk.to_csv(mp, index=False)
    st.to_csv(sp, index=False)
    return mp, sp


@pytest.mark.parametrize("which", ["market", "stock"])
def test_caveat_numbers_refuse_a_row_after_2026_11_23(tmp_path, capsys, which):
    mp, sp = _insample_like(tmp_path, extra=which)
    with pytest.raises(CN.Refused, match="dated after 2026-11-23"):
        CN.load(mp, sp)
    out = tmp_path / "caveats.json"
    assert CN.main(["--market", str(mp), "--stock", str(sp), "--out", str(out)]) == 2
    assert not out.exists()
    assert "refuses" in capsys.readouterr().err


@pytest.mark.filterwarnings("ignore::RuntimeWarning")         # the tiny fixture's strata are empty (0/0 means)
def test_caveat_numbers_list_paired_stock_days_stored_at_exactly_3(tmp_path):
    """A stored x of 3.0000 may be just below 3 unrounded, which the read does not count (T2-V4)."""
    mp, sp = _insample_like(tmp_path)
    st = pd.read_csv(sp)
    st.loc[(st["date"] == "2026-11-10") & (st["ticker"] == "NVDA"), "x"] = 3.0      # paired: origin 11-09
    st.loc[(st["date"] == "2026-11-02") & (st["ticker"] == "AMD"), "x"] = 3.0       # first session: no origin
    st.loc[(st["date"] == "2026-11-11") & (st["ticker"] == "AMD"), "x"] = 3.0001    # above 3 whatever the rounding
    st.to_csv(sp, index=False)
    m, s, _ = CN.load(mp, sp)
    edge = CN.stock_numbers(s, m)[0]["alignment"]["x_at_threshold"]
    assert edge["n_pairs"] == 1
    assert edge["pairs"] == [{"origin": "2026-11-09", "forecast_session": "2026-11-10", "ticker": "NVDA"}]


def test_the_episode_rule_joins_days_at_most_five_sessions_apart():
    v = np.array([2.1, 0, 0, 0, 0, 2.0, 0, 0, 0, 0, 0, 2.3, 1.9, 2.0])
    assert CN.episodes(v).tolist() == [0, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 1, -1, 1]


# --------------------------------------------------------------------------- earnings_ahead

def _snapshot(tmp_path, rows, fetched="2026-12-07T21:40:00Z", start="2026-12-07", days=14,
              name="20261207T214000Z_abcd1234.json"):
    pit = tmp_path / "pit"
    pit.mkdir(exist_ok=True)
    doc = {"input": {"symbols": sorted(universe.tickers()), "start_date": start, "days": days},
           "fetched_utc": fetched, "tool_use_id": "toolu_abcd1234", "payload": {"data": {"results": rows}}}
    raw = (json.dumps(doc, indent=1) + "\n").encode()
    (pit / name).write_bytes(raw)
    ent = {"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "fetched_utc": fetched,
           "tool_use_id": "toolu_abcd1234", "start_date": start, "days": days, "rows": len(rows)}
    with open(pit / "MANIFEST.jsonl", "a") as fh:
        fh.write(json.dumps(ent) + "\n")
    return ent


F2_BLOCK = {"computed": True, "displayed": True, "label": None, "reaction_names": ["NVDA", "MDB"],
            "timing_filled": {"MDB": "pm"}, "harm_stop": {"t": -1.234567, "triggered": False},
            "sum_q_F2": 4.56789, "stocks": {"NVDA": {"q_v3": 0.0412345, "q_F2": 0.3352, "reaction": True}}}

ROWS = [{"symbol": "NVDA", "report": {"date": "2026-12-08", "timing": "am", "verified": True}},
        {"symbol": "MDB", "report": {"date": "2026-12-07", "timing": None, "verified": True}},
        {"symbol": "ORCL", "report": {"date": "2026-12-08", "timing": "pm", "verified": True}},
        {"symbol": "ADBE", "report": {"date": "2026-12-09", "timing": None, "verified": True}},
        {"symbol": "AVGO", "report": {"date": "2026-12-09", "timing": "am", "verified": True}},
        {"symbol": "CIEN", "report": {"date": "2026-12-09", "timing": None, "verified": True}},
        {"symbol": "MU", "report": {"date": "2026-12-09", "timing": "pm", "verified": False}},
        {"symbol": "ZZZZ", "report": {"date": "2026-12-09", "timing": "am", "verified": True}}]


def _ea_env(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    monkeypatch.setattr(EA.pipeline, "OUT", tmp_path)
    monkeypatch.setattr(EA.earnings_pit, "DIR", tmp_path / "pit")
    monkeypatch.setattr(EA.earnings_pit, "MANIFEST", tmp_path / "pit" / "MANIFEST.jsonl")
    monkeypatch.setattr(EA.earnings_pit, "STORED", tmp_path / "no_stored_calendar.json")
    monkeypatch.setattr(EA.earnings_pit, "habitual_timing", lambda: {"ADBE": "am"})
    (tmp_path / "live").mkdir(exist_ok=True)


def _ea_layers(tmp_path, target, origin, ent=None, F2=None):
    doc = {"target_session": target, "made_from_close_of": origin, "written_utc": f"{origin}T23:00:00Z",
           "earnings_snapshot": None if ent is None else {k: ent[k] for k in ("file", "sha256", "fetched_utc",
                                                                              "start_date", "days")},
           "F2": json.loads(json.dumps(F2_BLOCK if F2 is None else F2))}
    (tmp_path / "live" / f"layers_{target}.json").write_text(json.dumps(doc))


def _run_ea(capsys, *args):
    code = EA.main(list(args))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_earnings_ahead_lists_todays_and_tomorrows_names_with_timing(tmp_path, monkeypatch, capsys):
    _ea_env(tmp_path, monkeypatch)
    ent = _snapshot(tmp_path, ROWS)
    _ea_layers(tmp_path, "2026-12-08", "2026-12-07", ent)
    out, code = EA.build("2026-12-08")
    assert code == 0 and out["next_session"] == "2026-12-09" and out["next_session_is_half_day"] is False
    assert out["earnings_snapshot"]["verified"] is True
    assert out["today"]["names"] == [{"ticker": "MDB", "timing": "reported 2026-12-07, timing unknown (usual: pm)"},
                                     {"ticker": "NVDA", "timing": "am today"}]
    assert "after_close_note" not in out["today"]
    tm = out["tomorrow"]
    assert tm["known"] and tm["session"] == "2026-12-09"
    assert tm["verified"] == [{"ticker": "ADBE", "timing": "reports tomorrow, timing unknown (usual: am)"},
                              {"ticker": "AVGO", "timing": "am tomorrow"},
                              {"ticker": "CIEN", "timing": "reports tomorrow, timing unknown"},
                              {"ticker": "ORCL", "timing": "pm today"}]
    assert tm["unverified"] == [{"ticker": "MU", "note": "date unverified", "tentative_report_dates": ["2026-12-09"]}]
    assert out["F2"] == {"state": "displayed", "drift_label": "off"}
    code, line, _ = _run_ea(capsys, "--target", "2026-12-08", "--text")
    assert code == 0
    assert "today: MDB (reported 2026-12-07, timing unknown (usual: pm)), NVDA (am today)" in line
    assert ("tomorrow 2026-12-09: ADBE (reports tomorrow, timing unknown (usual: am)), AVGO (am tomorrow), "
            "CIEN (reports tomorrow, timing unknown), ORCL (pm today), MU (date unverified)") in line
    assert "is not a half-day" in line and "ZZZZ" not in line
    assert "usual timing" not in line and "pm on 2026-12-07" not in line     # a usual timing is never the timing
    code, js, _ = _run_ea(capsys, "--target", "2026-12-08")
    for printed in (line, js):                        # no score, no q, no harm-stop t
        for bad in ("-1.234567", "1.234567", "4.56789", "0.0412345", "0.3352", "harm_stop", "q_F2", "sum_q"):
            assert bad not in printed


def test_earnings_ahead_reports_with_unknown_timing_on_t_or_the_next_session(tmp_path, monkeypatch, capsys):
    """A verified report dated T with no am/pm reacts on T by flags' rule (its usual am, or none), so it is an F2
    reaction name; it may come after T's close, so it is printed apart and listed under tomorrow. A report dated
    the next session with a usual pm is listed too: it may come before that session's open."""
    _ea_env(tmp_path, monkeypatch)
    monkeypatch.setattr(EA.earnings_pit, "habitual_timing", lambda: {"ADBE": "am", "ORCL": "pm", "NVDA": "pm"})
    rows = [{"symbol": "CIEN", "report": {"date": "2026-12-08", "timing": None, "verified": True}},
            {"symbol": "ADBE", "report": {"date": "2026-12-08", "timing": None, "verified": True}},
            {"symbol": "NVDA", "report": {"date": "2026-12-08", "timing": None, "verified": True}},
            {"symbol": "ORCL", "report": {"date": "2026-12-09", "timing": None, "verified": True}},
            {"symbol": "AVGO", "report": {"date": "2026-12-09", "timing": "pm", "verified": True}}]
    ent = _snapshot(tmp_path, rows)
    fl = EA.earnings_pit.flags(rows, "2026-12-07")                  # the flags layers.py writes for 12-08
    react = sorted(k for k, v in fl["verified"].items() if "2026-12-08" in v)
    assert react == ["ADBE", "CIEN"]                                # NVDA's usual pm puts it on 12-09
    _ea_layers(tmp_path, "2026-12-08", "2026-12-07", ent,
               F2={**F2_BLOCK, "reaction_names": react, "timing_filled": fl["timing_filled"]})
    out, code = EA.build("2026-12-08")
    assert code == 0
    assert out["today"]["names"] == [
        {"ticker": "ADBE", "timing": "reports today, timing unknown (usual: am)", "may_report_after_close": True},
        {"ticker": "CIEN", "timing": "reports today, timing unknown", "may_report_after_close": True}]
    assert out["tomorrow"]["verified"] == [
        {"ticker": "ADBE", "timing": "reports today, timing unknown (usual: am)"},
        {"ticker": "CIEN", "timing": "reports today, timing unknown"},
        {"ticker": "NVDA", "timing": "reports today, timing unknown (usual: pm)"},
        {"ticker": "ORCL", "timing": "reports tomorrow, timing unknown (usual: pm)"}]   # AVGO reacts on 12-10
    code, line, _ = _run_ea(capsys, "--target", "2026-12-08", "--text")
    assert code == 0 and line.startswith("Earnings 2026-12-08: F2 reaction names reporting today: ")
    assert EA.NONE_TODAY not in line                                # no empty "today:" clause before them
    assert ("F2 reaction names reporting today: ADBE (reports today, timing unknown (usual: am)), CIEN (reports "
            "today, timing unknown) (they report today at an unknown time: if after today's close, the gap is at "
            "2026-12-09's open, not today's; listed under tomorrow too") in line
    assert "the gap is not avoidable" not in line                   # T's label is not put on them
    assert "tomorrow 2026-12-09: ADBE (reports today, timing unknown (usual: am)), CIEN" in line and "AVGO" not in line


def test_earnings_ahead_prints_unknown_never_none_without_a_fresh_snapshot(tmp_path, monkeypatch, capsys):
    _ea_env(tmp_path, monkeypatch)
    code, line, _ = _run_ea(capsys, "--target", "2026-12-08", "--text")          # no layers file
    assert code == 0 and EA.UNKNOWN in line and "none" not in line.lower()
    no_f2 = {"computed": False, "why": "no point-in-time earnings snapshot fetched on the origin's date or later"}
    _ea_layers(tmp_path, "2026-12-08", "2026-12-07", None, F2=no_f2)             # a layers file, no snapshot
    code, line, _ = _run_ea(capsys, "--target", "2026-12-08", "--text")
    assert code == 0 and EA.UNKNOWN in line and "today's reporters unknown (F2 not computed" in line
    assert "none" not in line.lower()
    out, _ = EA.build("2026-12-08")
    assert out["tomorrow"]["known"] is False and out["earnings_snapshot"] is None


def test_earnings_ahead_refuses_a_snapshot_whose_sha256_differs(tmp_path, monkeypatch, capsys):
    _ea_env(tmp_path, monkeypatch)
    ent = _snapshot(tmp_path, ROWS)
    _ea_layers(tmp_path, "2026-12-08", "2026-12-07", ent)
    path = tmp_path / "pit" / ent["file"]
    path.write_bytes(path.read_bytes().replace(b'"am"', b'"pm"', 1))               # tampered after saving
    code, line, err = _run_ea(capsys, "--target", "2026-12-08", "--text")
    assert code == 2 and EA.UNKNOWN in line and "SHA-256" in err
    assert "NVDA" in line                               # today's names still come from the layers file
    assert "today: MDB (timing unknown (usual: pm)), NVDA (" in line     # timing_filled alone: timing unknown
    out, code = EA.build("2026-12-08")
    assert code == 2 and out["earnings_snapshot"]["verified"] is False and "SHA-256" in out["tomorrow"]["why"]
    lay = json.loads((tmp_path / "live" / "layers_2026-12-08.json").read_text())
    lay["earnings_snapshot"]["sha256"] = "0" * 64                                # the layers file disagrees
    (tmp_path / "live" / "layers_2026-12-08.json").write_text(json.dumps(lay))
    out, code = EA.build("2026-12-08")
    assert code == 2 and "manifest's SHA-256 differs" in out["tomorrow"]["why"]


def test_earnings_ahead_half_day_harm_stop_and_non_sessions(tmp_path, monkeypatch, capsys):
    _ea_env(tmp_path, monkeypatch)
    ent = _snapshot(tmp_path, [{"symbol": "MU", "report": {"date": "2026-12-23", "timing": "pm", "verified": True}}],
                    fetched="2026-12-22T21:40:00Z", start="2026-12-22", name="20261222T214000Z_abcd5678.json")
    stopped = {**F2_BLOCK, "displayed": False, "harm_stop": {"t": -2.345678, "triggered": True},
               "label": "outside validated range", "reaction_names": [], "timing_filled": {}}
    _ea_layers(tmp_path, "2026-12-23", "2026-12-22", ent, F2=stopped)
    code, line, _ = _run_ea(capsys, "--target", "2026-12-23", "--text")
    assert code == 0 and "the next session (2026-12-24) is a half-day" in line
    assert "MU (pm today)" in line and "F2 harm-stopped, drift label on (outside validated range)" in line
    assert "2.345678" not in line and EA.NONE_TODAY in line
    code, line, err = _run_ea(capsys, "--target", "2026-12-25", "--text")         # Christmas: no session
    assert code == 2 and "not a live NYSE session" in err
    assert line.strip() == ("Earnings 2026-12-25: line unavailable (2026-12-25 is not a live NYSE session); "
                            "today's and tomorrow's reporters unknown.")
    assert "no fresh snapshot" not in line and "none" not in line.lower()
    code, js, err = _run_ea(capsys, "--target", "2026-12-25")                       # JSON mode stays JSON
    assert code == 2 and json.loads(js) == {"target": "2026-12-25", "error": "2026-12-25 is not a live NYSE session",
                                            "today": {"known": False}, "tomorrow": {"known": False}}


# --------------------------------------------------------------------------- layers_budget

A_CODE = {"sha256": {"f": "A"}, "dirty": False}
NOW = "2026-12-18T22:00:00Z"
FORBIDDEN = ("log_loss_gain", "brier_gain", "reaction_hits", "reaction_rows", "qlike", "diff_")
SCORE_VALUES = ("0.123456", "0.0234567", "0.3456789", "0.2987654", "0.0469135", "9.87654")


def _lock(monkeypatch, problems=()):
    lockd = {"specs_sha256": LB.layers.spec_sha(), "problems": list(problems),
             "versions": [{"number": 1, "code_sha256": {"f": "A"}, "declared_utc": "2026-12-01T20:00:00Z",
                           "effective_utc": "2026-12-01T20:00:00Z"}]}
    monkeypatch.setattr(LC, "lock_view", lambda: json.loads(json.dumps(lockd)))


def _lb_layers(tmp_path, target, origin, late=False, snapshot=True):
    t = pd.Timestamp(target)
    op = LC.open_utc(t)
    snap = ({"file": "s.json", "sha256": "0" * 64, "fetched_utc": LC.iso(op - pd.Timedelta(hours=12)),
             "start_date": str(pd.Timestamp(origin).date()), "days": 14} if snapshot else None)
    f2 = ({"computed": True, "displayed": True, "label": None, "harm_stop": {"t": -9.87654, "triggered": False},
           "stocks": {"NVDA": {"q_v3": 0.03, "q_F2": 0.3352, "reaction": True, "uncertain": False}}}
          if snapshot else {"computed": False, "why": "no point-in-time earnings snapshot fetched on the origin's "
                                                       "date or later and before the target's open"})
    v1 = {"computed": True, "h5_not_computed_for": [] if snapshot else "all (no snapshot)",
          "stocks": {"NVDA": {"F_5": 0.0011, "Fv1_5": 0.0012 if snapshot else None, "F_20": 0.0041, "Fv1_20": 0.0043}}}
    doc = {"target_session": str(t.date()), "made_from_close_of": str(pd.Timestamp(origin).date()),
           "written_utc": LC.iso(op + pd.Timedelta(minutes=1) if late else op - pd.Timedelta(hours=10)),
           "target_open_utc": LC.iso(op), "provenance": {"specs_sha256": LB.layers.spec_sha(), "code": A_CODE},
           "earnings_snapshot": snap, "F2": f2, "H": {"computed": False}, "V1": v1}
    (tmp_path / f"layers_{t.date()}.json").write_text(json.dumps(doc))


def _lb_tail(tmp_path, target, scoreable=True, code="A"):
    t = pd.Timestamp(target)
    op = LC.open_utc(t)
    lay = json.loads((tmp_path / f"layers_{t.date()}.json").read_text())
    doc = {"target_session": str(t.date()), "scored_at_utc": LC.iso(op + pd.Timedelta(hours=8)),
           "code": {"sha256": {"f": code}, "dirty": False},
           "layers_file": {k: lay.get(k) for k in ("written_utc", "target_open_utc", "earnings_snapshot", "provenance")},
           "guarded_score": {"scoreable": scoreable, "void": False, "code": A_CODE,
                             "scored_at_utc": LC.iso(op + pd.Timedelta(hours=7))},
           "scoreable": scoreable}
    if scoreable:
        doc.update({"stocks": 134, "hits": 3, "F2": {"log_loss_gain": 0.123456, "brier_gain": 0.0234567,
                                                      "reaction_rows": 4, "reaction_hits": 2, "displayed": True}})
    (tmp_path / "ls" / f"tail_{t.date()}.json").write_text(json.dumps(doc))


def _lb_vol(tmp_path, origin, h):
    o = pd.Timestamp(origin)
    t = LC.next_session(o)
    lay = json.loads((tmp_path / f"layers_{t.date()}.json").read_text())
    win = LC.sessions_after(o, h)
    doc = {"origin": str(o.date()), "h": h, "window": [str(d.date()) for d in win], "stocks": 120,
           "qlike_yardstick": 0.3456789, "qlike_layer": 0.2987654, "diff_layer_minus_yardstick": -0.0469135,
           "scored_at_utc": LC.iso(LC.close_utc(win[-1]) + pd.Timedelta(hours=3)), "code": A_CODE,
           "layers": {"file": f"layers_{t.date()}.json", "target_session": str(t.date()),
                      **{k: lay.get(k) for k in ("written_utc", "target_open_utc", "earnings_snapshot", "provenance")}}}
    (tmp_path / "ls" / f"vol_h{h}_{o.date()}.json").write_text(json.dumps(doc))


def _lb_env(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    monkeypatch.setattr(LB.layers, "OUT", tmp_path)
    monkeypatch.setattr(LB.layers, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp(NOW))
    (tmp_path / "ls").mkdir()
    _lock(monkeypatch)
    S = [str(d.date()) for d in LB.layers.f2_sample()[:13]]
    assert S == ["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10",
                 "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    assert [str(d.date()) for d in LB.layers.v1_sample()[:13]] == S
    _lb_layers(tmp_path, S[0], "2026-12-01")
    _lb_tail(tmp_path, S[0])                                       # counts
    _lb_layers(tmp_path, S[1], S[0])
    _lb_tail(tmp_path, S[1], scoreable=False)                      # decided: unscoreable
    _lb_vol(tmp_path, S[0], 5)                                     # V1 h5 origin S0 counts
    _lb_layers(tmp_path, S[3], S[2], late=True)                    # S2: no layers file; S3: late
    _lb_layers(tmp_path, S[4], S[3])                               # no tail score yet
    _lb_layers(tmp_path, S[5], S[4], snapshot=False)               # F2 and V1's h = 5 not computed
    _lb_layers(tmp_path, S[6], S[5])
    _lb_tail(tmp_path, S[6], code="B")                             # decided: undeclared code
    _lb_layers(tmp_path, S[7], S[6])
    _lb_tail(tmp_path, S[7])                                       # counts
    for k in range(8, 13):
        _lb_layers(tmp_path, S[k], S[k - 1])                       # no tail scores yet
    return S


def _sessions(entries):
    return [e["session"] for e in entries]


def test_layers_budget_allowance_follows_the_reads_rule():
    assert LB.allowance(252, 0.05) == 12 and LB.allowance(100, 0.05) == 5
    assert LB.allowance(20, 0.05) == 1 and LB.allowance(19, 0.05) == 0
    for n, share in ((252, 0.05), (100, 0.05), (19, 0.05)):
        a = LB.allowance(n, share)
        assert not a / n > share and (a + 1) / n > share


def test_layers_budget_classifies_pending_overdue_and_decided(tmp_path, monkeypatch):
    S = _lb_env(tmp_path, monkeypatch)
    out = LB.budget()                                              # the clock: NOW
    f2, v5, v20 = out["F2"], out["V1_h5"], out["V1_h20"]
    for r in (f2, v5, v20):
        assert r["sample_size"] == 252 and r["max_missing_share"] == 0.05
        assert r["allowance"] == 12 and r["impaired_at"] == 13 and r["happened"] == 13
        assert r["undetermined"] == [] and r["impaired_now"] is False
    assert f2["counted"] == 2 and f2["not_yet_due"] == []
    dec = {e["session"]: e["why"] for e in f2["decided"]}
    assert dec == {S[1]: "unscoreable", S[2]: "no layers file written before the target's open",
                   S[3]: "its layers file was not written before the target's open",
                   S[5]: "F2 not computed (no point-in-time earnings snapshot fetched on the origin's date or later "
                         "and before the target's open)",
                   S[6]: "its code version was not declared in config/layers_lock.json before the file was written"}
    assert _sessions(f2["overdue"]) == [S[4], S[8], S[9]]
    assert all(e["run"] == "guard.py score --pending, then layers.py score --pending" for e in f2["overdue"])
    assert _sessions(f2["pending"]) == [S[10], S[11], S[12]]
    assert [e["until"] for e in f2["pending"]] == ["2026-12-21", "2026-12-22", "2026-12-23"]
    assert v5["counted"] == 1 and _sessions(v5["overdue"]) == [S[3]]
    assert v5["overdue"][0]["run"] == "layers.py score-vol"
    v5dec = {e["session"]: e["why"] for e in v5["decided"]}
    assert v5dec == {S[1]: f"no layers file written before its target's open ({S[2]})",
                     S[2]: f"its layers file was not written before the target's open (the layers file of its "
                           f"target, {S[3]})",
                     S[4]: "no earnings snapshot: V1's h = 5 layer was not computed"}
    assert _sessions(v5["pending"]) == S[5:8]                      # windows final, within the grace
    assert _sessions(v5["not_yet_due"]) == S[8:13]                 # windows still open, or the layers file due
    assert v5["not_yet_due"][-1]["why"] == "its target's layers file (2026-12-21) is still due before 2026-12-21's open"
    assert v20["counted"] == 0 and v20["overdue"] == [] and set(_sessions(v20["decided"])) == {S[1], S[2]}
    assert v20["pending"] == [] and _sessions(v20["not_yet_due"]) == [S[0]] + S[3:13]
    assert out["line"] == (
        "decided losses: F2 5 of 12 allowed, V1 h5 3 of 12 allowed, V1 h20 2 of 12 allowed (one more than the "
        "allowance impairs that read); by reason: F2: F2 not computed 1, code not a declared version 1, layers file "
        "late 1, no layers file 1, unscoreable 1; V1 h5: layers file late 1, no layers file 1, no snapshot (h = 5 not "
        "computed) 1; V1 h20: layers file late 1, no layers file 1; pending within the 3-session grace: F2 3, V1 h5 "
        "3, V1 h20 0; overdue: F2 2026-12-08, 2026-12-14, 2026-12-15 (run guard.py score --pending, then layers.py "
        "score --pending); V1 h5 2026-12-07 (run layers.py score-vol)")
    early = LB.budget(now="2026-12-18T20:00:00Z")                  # before 12-18's bars are final
    assert _sessions(early["F2"]["overdue"]) == [S[4], S[8]] and _sessions(early["F2"]["pending"]) == S[9:12]
    assert _sessions(early["F2"]["not_yet_due"]) == [S[12]]
    assert early["F2"]["not_yet_due"][0]["why"] == "no tail score yet: it needs 2026-12-18's bars, which are not final"
    _lb_tail(tmp_path, S[4], scoreable=False)                      # the scorers ran: S4 becomes decided
    after = LB.budget()
    assert S[4] in _sessions(after["F2"]["decided"]) and _sessions(after["F2"]["overdue"]) == [S[8], S[9]]


def test_layers_budget_pending_counts_only_scores_that_could_exist(tmp_path, monkeypatch):
    """Every file that can exist by the close run of 2027-01-08 exists and counts: nothing is pending or overdue,
    and the V1 windows still open are not yet due (T2-RS-1)."""
    now = pd.Timestamp("2027-01-08 16:50", tz="America/New_York").tz_convert("UTC")
    SY.declare(monkeypatch, LC, tmp_path, [])
    monkeypatch.setattr(LB.layers, "OUT", tmp_path)
    monkeypatch.setattr(LB.layers, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(LC, "now_utc", lambda: now)
    (tmp_path / "ls").mkdir()
    _lock(monkeypatch)
    live = LC.sessions_from("2026-12-01", 40)
    for t in [d for d in live if d >= pd.Timestamp("2026-12-02") and LC.open_utc(d) <= now]:
        _lb_layers(tmp_path, str(t.date()), str(live[live.get_loc(t) - 1].date()))
        if LC.final(t, now):
            _lb_tail(tmp_path, str(t.date()))
    for o in LB.layers.v1_sample()[:26]:
        for h in (5, 20):
            if LC.final(LC.sessions_after(o, h)[-1], now):
                _lb_vol(tmp_path, str(o.date()), h)
    out = LB.budget()
    assert out["F2"]["counted"] == out["F2"]["happened"] == 25
    assert [len(out[k]["not_yet_due"]) for k in ("F2", "V1_h5", "V1_h20")] == [0, 5, 20]
    assert out["line"] == ("decided losses: F2 0 of 12 allowed, V1 h5 0 of 12 allowed, V1 h20 0 of 12 allowed (one "
                           "more than the allowance impairs that read); no decided losses; pending within the "
                           "3-session grace: F2 0, V1 h5 0, V1 h20 0; overdue: none")


def test_layers_budget_line_stays_short_as_losses_grow(tmp_path, monkeypatch):
    """Losses are counted by reason in the line, not listed one by one (the JSON lists them): T2-RS-2."""
    SY.declare(monkeypatch, LC, tmp_path, [])
    monkeypatch.setattr(LB.layers, "OUT", tmp_path)
    monkeypatch.setattr(LB.layers, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp(NOW))
    (tmp_path / "ls").mkdir()
    _lock(monkeypatch)                                             # no layers file at all: 13 F2 targets lost
    out = LB.budget()
    assert out["F2"]["decided_losses"] == 13 and out["F2"]["impaired_now"] is True
    assert out["V1_h5"]["decided_losses"] == 12 and out["V1_h5"]["impaired_now"] is False
    assert len(out["F2"]["decided"]) == 13 and out["F2"]["decided"][0]["why"] == ("no layers file written before "
                                                                                  "the target's open")
    assert out["line"] == ("decided losses: F2 13 of 12 allowed, V1 h5 12 of 12 allowed, V1 h20 12 of 12 allowed "
                           "(one more than the allowance impairs that read); by reason: F2: no layers file 13; V1 h5: "
                           "no layers file 12; V1 h20: no layers file 12; pending within the 3-session grace: F2 0, "
                           "V1 h5 0, V1 h20 0; overdue: none")


def test_layers_budget_reports_code_losses_as_undetermined_while_git_cannot_read_the_lock(tmp_path, monkeypatch):
    """A shallow clone gives every declared version no effective time, so each file fails the code check. Such a
    session is undetermined, not a loss; one that is decided whatever git says keeps that reason (T2-RS-3)."""
    S = _lb_env(tmp_path, monkeypatch)
    lockd = {"specs_sha256": LB.layers.spec_sha(),
             "problems": ["the git history is shallow, so the lock's commits cannot be read (git fetch --unshallow)"],
             "versions": [{"number": 1, "code_sha256": {"f": "A"}, "declared_utc": "2026-12-01T20:00:00Z",
                           "effective_utc": None}]}
    monkeypatch.setattr(LC, "lock_view", lambda: json.loads(json.dumps(lockd)))
    out = LB.budget()
    f2 = out["F2"]
    assert f2["counted"] == 0 and out["lock"]["versions_without_effective_time"] == [1]
    dec = {e["session"]: e["why"] for e in f2["decided"]}
    assert sorted(dec) == [S[1], S[2], S[3], S[5], S[6]]           # S6's code B is declared in no version
    assert dec[S[5]].startswith("F2 not computed") and dec[S[6]].startswith("its code version was not declared")
    und = {e["session"]: e["if_effective_at_declared_utc"] for e in f2["undetermined"]}
    assert und == {S[0]: "counted", S[4]: "overdue", S[7]: "counted", S[8]: "overdue", S[9]: "overdue",
                   S[10]: "pending", S[11]: "pending", S[12]: "pending"}
    assert f2["decided_losses"] == 5 and f2["impaired_now"] is None   # 5 + 8 undetermined could pass 12
    assert out["V1_h5"]["impaired_now"] is False
    assert out["line"].startswith("decided losses: F2 5 of 12 allowed (+8 undetermined), V1 h5 3 of 12 allowed (+9 "
                                  "undetermined), V1 h20 2 of 12 allowed (+10 undetermined)")
    assert out["line"].endswith("lock problems: the git history is shallow, so the lock's commits cannot be read (git "
                                "fetch --unshallow) (the undetermined sessions are decided only because of them, so "
                                "they are not counted as losses)")


def test_layers_budget_refuses_a_now_later_than_the_clock(tmp_path, monkeypatch, capsys):
    """A later --now would call files that can still be written decided."""
    _lb_env(tmp_path, monkeypatch)                                 # the clock: NOW (2026-12-18T22:00Z)
    with pytest.raises(ValueError, match="later than the clock"):
        LB.budget(now="2026-12-24T22:00:00Z")
    assert LB.main(["--now", "2026-12-24T22:00:00Z", "--text"]) == 0
    assert capsys.readouterr().out.startswith("decided losses: unknown (the count failed: ValueError: --now "
                                              "2026-12-24T22:00:00Z is later than the clock")


def test_layers_budget_prints_no_score_and_exits_zero(tmp_path, monkeypatch, capsys):
    _lb_env(tmp_path, monkeypatch)
    assert LB.main(["--now", NOW, "--text"]) == 0
    line = capsys.readouterr().out
    assert LB.main(["--now", NOW]) == 0
    js = capsys.readouterr().out
    assert json.loads(js)["F2"]["counted"] == 2 and line.startswith("decided losses: F2 5 of 12 allowed")
    for printed in (line, js):
        low = printed.lower()
        assert not [k for k in FORBIDDEN if k in low]
        assert not [v for v in SCORE_VALUES if v in printed]
    _lock(monkeypatch, problems=["the git history is shallow, so the lock's commits cannot be read"])
    assert LB.main(["--text"]) == 0
    line = capsys.readouterr().out
    assert "lock problems: the git history is shallow" in line and "undetermined" not in line   # effective times read

    def broken():
        raise RuntimeError("git is gone")
    monkeypatch.setattr(LC, "lock_view", broken)
    assert LB.main(["--text"]) == 0                                # operational: never a non-zero exit
    assert capsys.readouterr().out.startswith("decided losses: unknown (the count failed: RuntimeError: git is gone)")
    assert LB.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {"error": "RuntimeError: git is gone"}
