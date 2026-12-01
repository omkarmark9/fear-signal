"""Tests for the fixes from the verification of 509f702 (research/trading/v2/LOG.md, 2026-12-01 evening):
Robinhood coverage by the bars a call holds, waiting scores, closures checked against the bars,
placeholder sessions, v3's window, the layers lock read from git, writers that refuse undeclared code,
pending scores, void targets, the read written once, and the snapshot and bar savers."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "live"))
sys.path.insert(0, str(ROOT / "tests"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EP = _load("earnings_pit", "research/live/earnings_pit.py")
L = _load("layers", "research/live/layers.py")
LC = L.livecal
G = L.guard

import live_synth as SY  # noqa: E402
from fearsignal import data, universe  # noqa: E402


@pytest.fixture
def no_closures(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])


# --------------------------------------------------------------------------- closures, placeholders, v3's window

def test_a_declared_closure_with_traded_bars_breaks_the_panel_until_retracted(tmp_path, monkeypatch):
    p = SY.panel(end="2026-12-04")                                     # 12-02 traded
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])               # declared by mistake
    s = SY.state(monkeypatch, G, p)
    row = [r for r in s.guard["dropped_rows_on_non_sessions"] if r["date"] == "2026-12-02"][0]
    assert row["declared_closure"] and row["names_moved"] == len(SY.UNIVERSE)
    assert any("declared closures with traded bars" in b for b in G.broken(s.guard))
    f = tmp_path / "live_closures.json"
    doc = json.loads(f.read_text())
    doc["retractions"] = [{"date": "2026-12-02", "reason": "the exchange was open", "source": "test",
                           "declared_utc": "2026-12-03T00:00:00Z"}]
    f.write_text(json.dumps(doc))
    assert list(LC.closures()) == [] and LC.closures_info()["retracted"] == ["2026-12-02"]
    s2 = SY.state(monkeypatch, G, p)
    assert G.broken(s2.guard) == [] and s2.guard["dropped_rows_on_non_sessions"] == []
    doc["retractions"].append({"date": "2026-12-09", "reason": "x", "source": "x", "declared_utc": "2026-12-03T00:00:00Z"})
    f.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="never declared"):
        LC.closures()


def _without_row(p, i):
    keep = np.ones(len(p.dates), bool)
    keep[i] = False
    return data.Panel(p.dates[keep], list(p.tickers), p.adj_close[keep], p.close[keep], p.low[keep])


def test_a_closure_filled_with_placeholder_bars_is_refused_until_declared(tmp_path, monkeypatch):
    p = SY.panel(end="2026-12-04")
    i = p.dates.get_loc(pd.Timestamp("2026-12-02"))
    ac, c, lo = p.adj_close.copy(), p.close.copy(), p.low.copy()
    ac[i], c[i], lo[i] = ac[i - 1], c[i - 1], c[i - 1]                # every name repeats its previous close
    q = data.Panel(p.dates, list(p.tickers), ac, c, lo)
    SY.declare(monkeypatch, LC, tmp_path, [])
    s = SY.state(monkeypatch, G, q)
    assert [r["date"] for r in s.guard["placeholder_sessions"]] == ["2026-12-02"]
    assert any("placeholder" in b for b in G.broken(s.guard)) and G.broken(s.guard, through="2026-12-01") == []
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    s2 = SY.state(monkeypatch, G, q)
    assert G.broken(s2.guard) == [] and s2.guard["dropped_rows_on_non_sessions"][0]["names_moved"] == 0
    s3 = SY.state(monkeypatch, G, _without_row(q, i))                   # the same closure with no rows at all
    pd.testing.assert_series_equal(s2.mk["M_pct"], s3.mk["M_pct"])


def test_v3s_estimation_window_never_changes_silently(tmp_path, monkeypatch, no_closures):
    s = SY.state(monkeypatch, G, SY.panel(end="2026-12-01", stray=["2026-11-21"]))     # a Saturday in v3's window
    assert s.guard["in_sample_non_session_dates"] == ["2026-11-21"]
    assert any("estimation window that are no session" in b for b in G.broken(s.guard))
    s2 = SY.state(monkeypatch, G, SY.panel(end="2026-12-01", holes=[("2026-11-18", SY.UNIVERSE[0])]))
    assert s2.guard["in_sample_gaps"] and any("estimation window whose previous" in b for b in G.broken(s2.guard))


def test_a_forecast_refuses_a_thin_panel_and_a_declared_target(tmp_path, monkeypatch, no_closures):
    monkeypatch.setattr(G, "OUT", tmp_path / "o")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 00:30", tz="UTC"))
    thin = SY.state(monkeypatch, G, SY.panel(end="2026-12-01", holes=[("2026-12-01", t) for t in SY.UNIVERSE[:20]]))
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: thin)
    with pytest.raises(SystemExit, match="broken"):
        G.write_forecast("2026-12-02", "yahoo")
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    with pytest.raises(SystemExit, match="declared closure"):
        G.write_forecast("2026-12-02", "yahoo")


def test_reaction_sessions_skip_a_declared_closure(tmp_path, monkeypatch):
    monkeypatch.setattr(EP, "habitual_timing", lambda: {})
    rows = [{"symbol": "MRVL", "report": {"date": "2026-12-01", "timing": "pm", "verified": True}}]
    assert EP.flags(rows, "2026-12-01")["verified"] == {"MRVL": ["2026-12-02"]}
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    assert EP.flags(rows, "2026-12-01")["verified"] == {"MRVL": ["2026-12-03"]}


# --------------------------------------------------------------------------- the layers lock, read from git

def _git(repo, *a, when=None):
    env = {**os.environ}
    if when:
        env.update(GIT_COMMITTER_DATE=when, GIT_AUTHOR_DATE=when)
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, env=env)


def test_the_lock_takes_effect_when_committed_and_is_append_only(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    (repo / "config").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "README").write_text("x")
    _git(repo, "add", "README")
    _git(repo, "commit", "-qm", "start", when="2026-12-01T12:00:00+00:00")
    lock = repo / "config" / "layers_lock.json"
    monkeypatch.setattr(LC, "ROOT", repo)
    monkeypatch.setattr(LC, "LAYERS_LOCK", lock)
    v1 = {"number": 1, "code_sha256": {"f": "A"}, "declared_utc": "2026-12-01T23:00:00Z"}
    lock.write_text(json.dumps({"specs_sha256": {}, "versions": [v1]}))
    assert LC.lock_history()[1] == ["config/layers_lock.json is not committed"]
    assert LC.lock_view()["versions"][0]["effective_utc"] is None           # never counts while uncommitted
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "lock", when="2026-12-01T23:30:00+00:00")
    view = LC.lock_view()
    assert view["problems"] == [] and view["versions"][0]["effective_utc"] == "2026-12-01T23:30:00Z"
    code = {"sha256": {"f": "A"}, "dirty": False}
    assert LC.declared(code, "2026-12-01T23:20:00Z", view) is not None       # declared, but not yet committed
    assert LC.declared(code, "2026-12-01T23:31:00Z", view) is None
    assert "could not tell" in LC.declared({**code, "dirty": None}, "2026-12-01T23:31:00Z", view)
    v2 = {"number": 2, "code_sha256": {"f": "B"}, "declared_utc": "2026-12-02T10:00:00Z"}
    lock.write_text(json.dumps({"specs_sha256": {}, "versions": [{**v1, "declared_utc": "2026-10-01T00:00:00Z"}, v2]}))
    assert LC.lock_history()[1] == ["config/layers_lock.json has uncommitted changes"]
    _git(repo, "commit", "-qam", "rewrite", when="2026-12-02T10:05:00+00:00")
    assert any("rewrote earlier entries" in x for x in LC.lock_history()[1])


def test_the_lock_keeps_its_time_through_an_amend_and_refuses_a_shallow_history(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    (repo / "config").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "README").write_text("x")
    _git(repo, "add", "README")
    _git(repo, "commit", "-qm", "start", when="2026-12-01T12:00:00+00:00")
    lock = repo / "config" / "layers_lock.json"
    monkeypatch.setattr(LC, "ROOT", repo)
    monkeypatch.setattr(LC, "LAYERS_LOCK", lock)
    lock.write_text(json.dumps({"specs_sha256": {}, "versions": [
        {"number": 1, "code_sha256": {"f": "A"}, "declared_utc": "2026-12-01T23:00:00Z"}]}))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "lock", when="2026-12-01T23:01:00+00:00")
    env = {**os.environ, "GIT_COMMITTER_DATE": "2026-12-02T03:00:00+00:00"}           # amended hours later
    subprocess.run(["git", "commit", "-q", "--amend", "-m", "lock (amended)"], cwd=repo, check=True,
                   capture_output=True, env=env)
    assert LC.lock_view()["versions"][0]["effective_utc"] == "2026-12-01T23:01:00Z"     # the author time stands
    for k in range(2):
        (repo / f"n{k}").write_text(str(k))
        _git(repo, "add", ".")
        _git(repo, "commit", "-qm", f"night {k}", when=f"2026-12-0{2 + k}T01:00:00+00:00")
    shallow = tmp_path / "s"
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)], check=True, capture_output=True)
    monkeypatch.setattr(LC, "ROOT", shallow)
    monkeypatch.setattr(LC, "LAYERS_LOCK", shallow / "config" / "layers_lock.json")
    assert any("shallow" in x for x in LC.lock_history()[1])


def test_a_layers_file_finished_after_the_open_is_not_written(tmp_path, monkeypatch, no_closures):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(LC, "write_problems", lambda now=None: [])
    clock = iter([pd.Timestamp("2026-12-02 14:29:59", tz="UTC"), pd.Timestamp("2026-12-02 14:30:35", tz="UTC")])
    monkeypatch.setattr(LC, "now_utc", lambda: next(clock))
    monkeypatch.setattr(L, "make", lambda target: {"target_open_utc": "2026-12-02T14:30:00Z",
                                                   "written_utc": LC.iso(LC.now_utc())})
    with pytest.raises(SystemExit, match="before the layers file was written"):
        L.write_layers("2026-12-02")
    assert not (tmp_path / "layers_2026-12-02.json").exists()
    assert L.ewc([])["n"] == 0 and np.isnan(L.ewc([])["t"])


def test_writers_refuse_code_that_is_not_declared(tmp_path, monkeypatch, no_closures):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(G, "OUT", tmp_path)
    monkeypatch.setattr(LC, "LAYERS_LOCK", tmp_path / "missing.json")
    assert "missing" in LC.write_problems()[0]
    monkeypatch.setattr(LC, "write_problems", lambda now=None: ["the running code is not a declared version"])
    with pytest.raises(SystemExit, match="not written: the running code"):
        L.write_layers("2026-12-02")
    (tmp_path / "layers_2026-12-02.json").write_text("{}")
    with pytest.raises(SystemExit, match="not written"):
        L.write_tail_score("2026-12-02")
    with pytest.raises(SystemExit, match="has a layers file"):
        G.write_score("2026-12-02")
    assert not list(tmp_path.glob("score_*")) and not list((tmp_path / "ls").glob("*"))        # nothing written


def test_the_lock_needs_a_clean_tree_and_a_clean_lock(tmp_path, monkeypatch):
    import types
    monkeypatch.setattr(LC, "LAYERS_LOCK", tmp_path / "lock.json")
    monkeypatch.setattr(L, "subprocess", types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(stdout="")))
    monkeypatch.setattr(LC, "code_info", lambda: {"sha256": {"f": "A"}, "git_head": "h", "dirty": None})
    with pytest.raises(SystemExit, match="cannot tell"):
        L.lock("first")
    monkeypatch.setattr(LC, "code_info", lambda: {"sha256": {"f": "A"}, "git_head": "h", "dirty": False})
    monkeypatch.setattr(LC, "lock_history", lambda: ({}, []))
    assert L.lock("first")["number"] == 1
    monkeypatch.setattr(LC, "code_info", lambda: {"sha256": {"f": "B"}, "git_head": "h", "dirty": False})
    monkeypatch.setattr(LC, "lock_history", lambda: ({}, ["config/layers_lock.json is not committed"]))
    with pytest.raises(SystemExit, match="not committed"):
        L.lock("second")


# --------------------------------------------------------------------------- waiting and pending scores

def test_a_tail_score_waits_for_its_guarded_score_and_pending_catches_up(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(LC, "write_problems", lambda now=None: [])
    (tmp_path / "layers_2026-12-02.json").write_text("{}")
    (tmp_path / "forecast_2026-12-02.json").write_text("{}")
    with pytest.raises(SystemExit, match="waits for its guarded score"):
        L.write_tail_score("2026-12-02")
    assert L.write_pending_tails() == {}                                # no guarded score yet: not pending
    (tmp_path / "score_2026-12-02_guarded.json").write_text(json.dumps({"flagged": False}))
    assert "not a first score written by guard.py" in L.write_pending_tails()["2026-12-02"]


def test_guarded_scores_pending_are_scored_or_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "OUT", tmp_path)
    for d in ("2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"):
        (tmp_path / f"forecast_{d}.json").write_text("{}")
    (tmp_path / "score_2026-12-01_guarded.json").write_text("{}")

    def fake(target, reason=None):
        if target == "2026-12-03":
            raise SystemExit("waits: not final")
        (tmp_path / f"score_{target}_guarded.json").write_text("{}")
        return tmp_path / f"score_{target}_guarded.json"
    monkeypatch.setattr(G, "write_score", fake)
    out = G.write_pending()
    assert set(out) == {"2026-12-02", "2026-12-03"} and "waits" in out["2026-12-03"]


# --------------------------------------------------------------------------- void targets in the layers

def test_layers_refuse_a_closure_target_and_v1_uses_the_next_targets_file(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 00:30", tz="UTC"))
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    with pytest.raises(SystemExit, match="declared closure"):
        L.make("2026-12-02")
    s = SY.state(monkeypatch, G, SY.panel(end="2026-12-11", drop=["2026-12-02"]))
    monkeypatch.setattr(LC, "write_problems", lambda now=None: [])
    st = {t: {"F_5": 0.002, "Fv1_5": 0.0018, "F_20": 0.008, "Fv1_20": 0.007} for t in SY.UNIVERSE}
    for tgt, scale in (("2026-12-02", 9.0), ("2026-12-03", 1.0)):     # both from 12-01's close; 12-02 is void
        (tmp_path / f"forecast_{tgt}.json").write_text(json.dumps({"data": {"source": "yahoo"}}))
        (tmp_path / f"layers_{tgt}.json").write_text(json.dumps({
            "made_from_close_of": "2026-12-01", "target_session": tgt, "written_utc": "2026-12-01T23:30:00Z",
            "V1": {"computed": True, "stocks": {k: {kk: vv * scale for kk, vv in v.items()} for k, v in st.items()}}}))
    done = L.score_vol(states={"yahoo": s}, now="2026-12-12T00:00:00Z")
    doc = json.loads(done[0].read_text())
    assert doc["layers"]["target_session"] == "2026-12-03" and doc["window"][0] == "2026-12-03"
    lockd = {"specs_sha256": L.spec_sha(), "versions": []}
    (tmp_path / "ls" / "vol_h5_2026-11-30.json").write_text(json.dumps({"layers": {"target_session": "2026-12-02"}}))
    assert "void" in L.vol_counts("2026-11-30", 5, lockd)[1]
    (tmp_path / "ls" / "vol_h5_2026-11-27.json").write_text(json.dumps({"layers": {"target_session": "2026-11-30"}}))
    assert L.vol_counts("2026-11-27", 5, lockd)[1] == "no layers file"


def test_contradictions_count_only_targets_the_later_calendar_covers(tmp_path, monkeypatch, no_closures):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(EP, "habitual_timing", lambda: {})
    for o, t in (("2026-12-01", "2026-12-02"), ("2026-12-14", "2026-12-15")):
        (tmp_path / f"layers_{t}.json").write_text(json.dumps({
            "made_from_close_of": o, "target_session": t, "F2": {"computed": True, "reaction_names": ["MRVL"]}}))
    cal = tmp_path / "later.json"
    cal.write_text(json.dumps({"input": {"start_date": "2026-11-20", "days": 18}, "payload": {"data": {"results": [
        {"symbol": "MRVL", "report": {"date": "2026-12-01", "timing": "pm", "verified": True}}]}}}))
    r = L.contradictions(cal)
    assert r["flags"] == 1 and r["contradicted"] == 0 and r["targets_not_covered"] == ["2026-12-15"]
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({"rows": []}))
    with pytest.raises(SystemExit, match="--from"):
        L.contradictions(rows)


# --------------------------------------------------------------------------- the read, written once

def test_the_read_is_written_once_and_a_blank_reason_is_no_reason(tmp_path, monkeypatch, no_closures):
    monkeypatch.setattr(L, "READ", tmp_path / "layers_read.json")
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "read", lambda now=None, reason=None: {"F2": {}, "reason": reason})
    p = L.write_read(now="2029-06-01T00:00:00Z")
    assert p.name == "layers_read.json" and json.loads(p.read_text())["read_at_utc"] == "2029-06-01T00:00:00Z"
    with pytest.raises(SystemExit, match="made once"):
        L.write_read(now="2029-06-02T00:00:00Z", rerun_reason="   ")
    r2 = L.write_read(now="2029-06-02T00:00:00Z", rerun_reason="a corrected input")
    assert r2.name == "layers_read_r2.json" and json.loads(r2.read_text())["rerun"]["reason"] == "a corrected input"


# --------------------------------------------------------------------------- snapshots and bars

def _pit(monkeypatch, tmp_path):
    monkeypatch.setattr(EP, "DIR", tmp_path / "pit")
    monkeypatch.setattr(EP, "MANIFEST", tmp_path / "pit" / "MANIFEST.jsonl")
    monkeypatch.setattr(EP, "habitual_timing", lambda: {})


def _cal_calls(path, calls):
    lines = []
    for k, (inp, pay, ts) in enumerate(calls):
        lines.append({"timestamp": ts, "message": {"content": [
            {"type": "tool_use", "id": f"toolu_y{k:07d}", "name": EP.TOOL, "input": inp}]}})
        lines.append({"timestamp": ts, "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"toolu_y{k:07d}", "content": [{"type": "text", "text": json.dumps(pay)}]}]}})
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_a_bad_manifest_line_is_skipped_and_unused_newer_snapshots_are_reported(tmp_path, monkeypatch, capsys,
                                                                                 no_closures):
    _pit(monkeypatch, tmp_path)
    pay = {"data": {"results": [{"symbol": "MRVL", "report": {"date": "2026-12-01", "timing": "pm", "verified": True}}]}}
    names = universe.tickers()
    tr = tmp_path / "t.jsonl"
    _cal_calls(tr, [({"symbols": names, "start_date": "2026-12-01", "days": 14}, pay, "2026-12-01T21:30:00Z"),
                    ({"symbols": names, "start_date": "2026-12-01", "days": 3}, pay, "2026-12-01T22:30:00Z")])
    EP.collect([tr])
    assert "does not reach the fifth session" in capsys.readouterr().err
    with open(EP.MANIFEST, "a") as fh:
        fh.write("{torn line\n[1, 2]\n")
    assert len(EP.manifest()) == 2 and "not JSON objects: [3, 4]" in capsys.readouterr().err
    seen = {}
    s = EP.snapshot_for("2026-12-01", "2026-12-01T23:00:00Z", "2026-12-02", report=seen)
    assert s["fetched_utc"] == "2026-12-01T21:30:00Z"
    assert [r["fetched_utc"] for r in seen["rejected"]] == ["2026-12-01T22:30:00Z"] and "window" in seen["rejected"][0]["why"]


def test_rh_bars_writes_a_later_call_for_the_same_window_under_a_later_name(tmp_path, monkeypatch):
    RB = _load("rh_bars", "research/live/rh_bars.py")
    monkeypatch.setattr(RB, "DIR", tmp_path / "rh")
    U = universe.tickers()

    def res(syms, days):
        return {"data": {"results": [{"symbol": s, "bars": [{"begins_at": f"{d}T00:00:00Z", "close_price": "1",
                                                              "low_price": "1"} for d in days]} for s in syms]}}
    base = {"interval": "day", "adjustment_type": "all", "bounds": "regular", "end_time": "2026-12-02",
            "start_time": "2026-11-13"}

    def transcript(calls, name):
        lines = []
        for k, (inp, pay, ts) in enumerate(calls):
            lines.append({"timestamp": ts, "message": {"content": [
                {"type": "tool_use", "id": f"toolu_{name}{k}", "name": RB.TOOL, "input": inp}]}})
            lines.append({"timestamp": ts, "message": {"content": [
                {"type": "tool_result", "tool_use_id": f"toolu_{name}{k}", "content": [{"type": "text", "text": json.dumps(pay)}]}]}})
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return p
    early = transcript([({**base, "symbols": U[:75]}, res(U[:75], ["2026-11-30"]), "2026-12-02T00:05:00Z"),
                        ({**base, "symbols": list(reversed(U[:75]))}, res(U[:75], ["2026-11-30"]), "2026-12-02T00:06:00Z")],
                       "a")
    out = RB.save([early])
    assert out["written"] == ["bars_batch1_20261113_20261201.json"] and "order" in out["skipped"][0]["why"]
    late = transcript([({**base, "symbols": U[:75]}, res(U[:75], ["2026-11-30", "2026-12-01"]), "2026-12-02T00:50:00Z")], "b")
    out2 = RB.save([early, late])
    assert out2["written_as_later_call"] == ["bars_batch1_20261113_20261201_r20261202T005000Z.json"]
    files = sorted((tmp_path / "rh").glob("*.json"))
    monkeypatch.setattr(LC, "RH_DIR", tmp_path / "rh")
    assert set(LC.rh_served_through().values()) == {pd.Timestamp("2026-12-01")}
    assert files[-1].name.endswith("_r20261202T005000Z.json")              # sorts last, so its bars win
    assert sorted(["bars_batch1_20261113_20261201_r20261202T005000Z.json", "bars_batch1_20261113_20261202.json"])[-1] \
        == "bars_batch1_20261113_20261202.json"                             # and the next window still sorts after it


# --------------------------------------------------------------------------- F2's monitors are display states

def test_a_failing_monitor_keeps_f2_computed_and_hides_it(tmp_path, monkeypatch, no_closures):
    def boom(*a, **k):
        raise OSError("disk")
    monkeypatch.setattr(L, "f2_monitor", boom)
    monkeypatch.setattr(L, "f2_history", lambda: pd.DataFrame({"pred": np.linspace(1, 9, 300),
                                                               "real": np.arange(300) % 7}))
    q = pd.Series({"MRVL": 0.05, "NVDA": 0.02})
    fl = {"verified": {"MRVL": ["2026-12-02"]}, "uncertain": {}, "timing_filled": {}, "rows_skipped": []}
    out = L._f2_part(q, fl, None, "2026-12-02", pd.Timestamp("2026-12-01"))
    assert out["computed"] and out["displayed"] is False and "OSError" in out["monitor_error"]
    assert out["stocks"]["MRVL"]["q_F2"] == pytest.approx(L.spec("F2")["params"]["p_E"], abs=1e-5)


# --------------------------------------------------------------------------- the critic of 509f702's review

def test_targets_are_canonical_and_only_guarded_forecasts_are_scored_from_12_02(tmp_path, monkeypatch, no_closures):
    with pytest.raises(SystemExit, match="YYYY-MM-DD"):
        LC.canon("2026-12-2")
    assert LC.canon("2026-12-02") == "2026-12-02"
    monkeypatch.setattr(G, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="YYYY-MM-DD"):
        G.write_forecast("2026-12-2", "yahoo")
    with pytest.raises(SystemExit, match="YYYY-MM-DD"):
        G.write_score("2026-12-02T00:00")
    p = SY.panel(end="2026-12-04")
    s = SY.state(monkeypatch, G, p)
    fc = G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-02")), "2026-12-03")
    old = {k: v for k, v in fc.items() if k not in ("guards", "made_at_utc")}       # the old CLI's shape
    with pytest.raises(SystemExit, match="not written by guard.py forecast"):
        G.score("2026-12-03", state=s, fc=old, now="2026-12-04T00:00:00Z")
    early = {**old, "target_session": "2026-12-01", "made_from_close_of": "2026-11-30"}
    assert G.score("2026-12-01", state=s, fc=early, now="2026-12-04T00:00:00Z")["scoreable"]   # before 12-02: allowed
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-03 00:30", tz="UTC"))
    (tmp_path / "forecast_2026-12-03.json").write_text(json.dumps(old, default=float))
    with pytest.raises(SystemExit, match="not written by guard.py forecast"):
        L.make("2026-12-03")
    AL = _load("alarm", "research/live/alarm.py")
    monkeypatch.setattr(AL, "OUT", tmp_path)
    (tmp_path / "score_2026-12-3_guarded.json").write_text(json.dumps({"flagged": True}))
    with pytest.raises(SystemExit, match="not a score file of a YYYY-MM-DD session"):
        AL.flags()


def test_a_forecast_records_its_origin_bars_and_its_score_lists_their_revisions(tmp_path, monkeypatch, no_closures):
    p = SY.panel(end="2026-12-04")
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-02")), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}
    i = p.dates.get_loc(pd.Timestamp("2026-12-02"))
    assert fc["origin_bars"]["NVDA"] == [float(p.close[i, SY.UNIVERSE.index("NVDA")]),
                                         float(p.low[i, SY.UNIVERSE.index("NVDA")])]
    same = G.score("2026-12-03", state=SY.state(monkeypatch, G, p), fc=fc, now="2026-12-04T00:00:00Z")
    assert same["guard"]["origin_bar_revisions"] == []
    ac, c, lo = p.adj_close.copy(), p.close.copy(), p.low.copy()
    j = SY.UNIVERSE.index("NVDA")
    ac[i, j] *= 1.002
    c[i, j] *= 1.002                                                    # the settled close differs by 20 bp
    moved = data.Panel(p.dates, list(p.tickers), ac, c, lo)
    res = G.score("2026-12-03", state=SY.state(monkeypatch, G, moved), fc=fc, now="2026-12-04T00:00:00Z")
    rev = res["guard"]["origin_bar_revisions"]
    assert [r["ticker"] for r in rev] == ["NVDA"] and rev[0]["now"][0] == pytest.approx(rev[0]["before"][0] * 1.002)


def test_f2s_tail_statistic_matches_an_independent_computation(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    names = ["A", "B", "C", "D", "E"]
    q0 = {"A": 0.05, "B": 0.02, "C": 0.10, "D": 0.03, "E": 0.04}
    q2 = {"A": 0.3352, "B": 0.018, "C": 0.10, "D": 0.026, "E": 0.035}          # A reacts; C is uncertain (raw q)
    stocks = {k: {"q_v3": q0[k], "q_F2": q2[k], "reaction": k == "A", "uncertain": k == "C"} for k in names}
    (tmp_path / "layers_2026-12-02.json").write_text(json.dumps({
        "written_utc": "2026-12-02T00:30:00Z", "target_open_utc": "2026-12-02T14:30:00Z",
        "F2": {"computed": True, "displayed": True, "stocks": stocks}, "H": {"computed": False}}))
    (tmp_path / "forecast_2026-12-02.json").write_text(json.dumps({"stocks_q_next": q0}))
    (tmp_path / "score_2026-12-02_guarded.json").write_text(json.dumps({
        "scoreable": True, "realized_count_ge_3sigma": 2, "stocks_hit": ["A", "E"],
        "guard": {"rule": G.RULE, "left_out": ["D"]}, "code": {"sha256": {}}, "scored_at_utc": "2026-12-03T00:40:00Z"}))
    res = L.score_tail("2026-12-02")
    kept = ["A", "B", "C", "E"]                                         # D is left out of the guarded score
    y = np.array([1.0, 0.0, 0.0, 1.0])
    p0, p2 = np.array([q0[k] for k in kept]), np.array([q2[k] for k in kept])
    ll = lambda p: y * np.log(p) + (1 - y) * np.log(1 - p)
    assert res["stocks"] == 4 and res["hits"] == 2
    assert res["F2"]["log_loss_gain"] == pytest.approx(np.mean(ll(p2) - ll(p0)), rel=1e-12)
    assert res["F2"]["brier_gain"] == pytest.approx(np.mean((p0 - y) ** 2 - (p2 - y) ** 2), rel=1e-12)
    assert res["F2"]["reaction_rows"] == 1 and res["F2"]["reaction_hits"] == 1 and res["F2"]["log_loss_gain"] > 0
    assert res["guarded_score"]["scored_at_utc"] == "2026-12-03T00:40:00Z"


# --------------------------------------------------------------------------- the review of b723854

def test_a_void_score_waits_for_the_bars_and_a_wrong_declaration_is_refused(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    p = SY.panel(end="2026-12-04")                                     # 12-02 traded
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-01")), "2026-12-02"),
          "made_at_utc": "2026-12-01T23:00:00Z"}
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])               # declared by mistake, after the forecast
    s = SY.state(monkeypatch, G, p)
    with pytest.raises(SystemExit, match="waits: 2026-12-02 is a declared closure"):
        G.score("2026-12-02", state=s, fc=fc, now="2026-12-02T22:00:00Z")
    with pytest.raises(SystemExit, match="traded on it"):
        G.score("2026-12-02", state=s, fc=fc, now="2026-12-04T00:00:00Z")
    i = p.dates.get_loc(pd.Timestamp("2026-12-02"))
    flat = _without_row(p, i)                                          # a real closure: no rows on the date
    void = G.score("2026-12-02", state=SY.state(monkeypatch, G, flat), fc=fc, now="2026-12-04T00:00:00Z")
    assert void["void"] and void["guard"]["closure_checked"]["through"] == "2026-12-03"


def test_a_forecast_across_a_retracted_closure_is_unscoreable(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    p = SY.panel(end="2026-12-04")
    i = p.dates.get_loc(pd.Timestamp("2026-12-02"))
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(_without_row(p, i), "2026-12-01")), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}                        # from 12-01's close, over the closure
    assert fc["made_from_close_of"] == "2026-12-01"
    SY.declare(monkeypatch, LC, tmp_path, [])                           # the closure is withdrawn: 12-02 traded
    res = G.score("2026-12-03", state=SY.state(monkeypatch, G, p), fc=fc, now="2026-12-04T00:00:00Z")
    assert res["scoreable"] is False and "no longer the live session before" in res["why_not_scored"]


def test_rh_bars_compares_fetch_times_and_lists_failed_calls(tmp_path, monkeypatch):
    RB = _load("rh_bars", "research/live/rh_bars.py")
    monkeypatch.setattr(RB, "DIR", tmp_path / "rh")
    U = universe.tickers()
    pay = {"data": {"results": [{"symbol": s, "bars": [{"begins_at": "2026-12-01T00:00:00Z", "close_price": "1",
                                                         "low_price": "1"}]} for s in U[:75]]}}
    base = {"interval": "day", "adjustment_type": "all", "bounds": "regular", "end_time": "2026-12-02",
            "start_time": "2026-11-13", "symbols": U[:75]}

    def transcript(name, calls):
        lines = []
        for k, (ts, res) in enumerate(calls):
            lines.append({"timestamp": ts, "message": {"content": [
                {"type": "tool_use", "id": f"toolu_{name}{k}", "name": RB.TOOL, "input": base}]}})
            lines.append({"timestamp": ts, "message": {"content": [{"type": "tool_result", "tool_use_id": f"toolu_{name}{k}",
                                                                    **res}]}})
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return p
    ok = {"content": [{"type": "text", "text": json.dumps(pay)}]}
    first = transcript("a", [("2026-12-01T23:50:00Z", ok), ("2026-12-02T00:20:00Z", {"is_error": True, "content": "boom"})])
    out = RB.save([first])
    assert out["written"] == ["bars_batch1_20261113_20261201.json"] and out["skipped"][0]["why"] == "the call failed"
    monkeypatch.setattr(LC, "RH_DIR", tmp_path / "rh")
    assert set(LC.rh_served_through().values()) == {pd.Timestamp("2026-11-30")}      # fetched before midnight
    later = transcript("b", [("2026-12-02T00:40:00Z", ok)])                         # identical data, a later date
    assert RB.save([first, later])["written_as_later_call"] == ["bars_batch1_20261113_20261201_r20261202T004000Z.json"]
    assert set(LC.rh_served_through().values()) == {pd.Timestamp("2026-12-01")}
    older = transcript("c", [("2026-12-01T22:00:00Z", {"content": [{"type": "text", "text": json.dumps(
        {"data": {"results": [{"symbol": s, "bars": []} for s in U[:75]]}})}]})])
    res = RB.save([older])
    assert res["written"] == [] and res["written_as_later_call"] == [] and "not newer" in res["skipped"][0]["why"]
