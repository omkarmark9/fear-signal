"""Part B, 19.2 "parser" and "fixtures": the transcript reader, decoder, matcher, validator and saver of fyl_rh.py on
Robinhood-shaped fixtures with synthetic values (tests/fixtures/fyl/, made by make_fyl_fixtures.py)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

import fyl_common as C
import fyl_rh as RH
import fyl_world as W
import make_fyl_fixtures as MF

FIX = MF.load_fixtures()
T_FIX = "2027-12-17"                     # the fixtures' synthetic calendar: the source's dates + 364 days


def _with_saved(fx: dict, tmp: Path, root: Path | None = None):
    """The fixture's content with the saved-file placeholder pointing at a real file under ``root``."""
    if fx["envelope"] not in ("saved", "persisted"):
        return fx["content"]
    d = (root or tmp) / "sess" / "tool-results"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"mcp-Robinhood-{fx['tool']}-fixture{fx['index']}.txt"
    p.write_text(fx["saved_text"])
    return fx["content"].replace(MF.PLACEHOLDER, str(p))


# --------------------------------------------------------------------------- fixtures

def test_fixtures_cover_every_tool_and_envelope():
    tools = {f["tool"] for f in FIX}
    assert tools == set(C.cfg()["rh"]["allowlist"])
    assert {f["envelope"] for f in FIX} == {"inline", "saved", "persisted", "error"}
    # the persisted fixtures are derived from fixtures 1 and 9 (make_fyl_fixtures.derive_persisted): same payload
    for f in FIX:
        if f["envelope"] == "persisted":
            src = next(g for g in FIX if g["index"] == f["derived_from"])
            assert f["saved_text"] == (src["saved_text"] or src["content"]) and f["input"] == src["input"]


def test_fixtures_have_no_long_digit_strings_and_no_personal_paths():
    for p in sorted(MF.OUT.glob("*.json")):
        t = p.read_text()
        assert not MF.DIGITS8.search(t), p.name
        assert "/root/" not in t and "746ee66c" not in t and "session_" not in t, p.name


def test_fixtures_keep_keys_and_drop_every_source_value():
    """Opt-in (FYL_FIXTURE_SOURCE_CHECK=1): it reads the raw Robinhood copies, which are recent data, so it runs only
    when asked and logs the read first; make_fyl_fixtures.py runs the same check before it writes any fixture."""
    if os.environ.get("FYL_FIXTURE_SOURCE_CHECK") != "1":
        pytest.skip("opt-in: reads the raw Robinhood copies (recent data); set FYL_FIXTURE_SOURCE_CHECK=1")
    src = MF.latest_source()
    if src is None:
        pytest.skip("the raw fixture source is not on this disk (data/raw is never committed)")
    MF.log_source_read(src, "tests/test_fyl_rh.py (opt-in, FYL_FIXTURE_SOURCE_CHECK=1)",
                       "fixture check: no value of the raw Robinhood copies survives in tests/fixtures/fyl/")
    recs = [json.loads(x) for x in (src / "calls.jsonl").read_text().splitlines() if x.strip()]
    srcs = [MF._payload_of(r, src) for r in recs if not r.get("is_error")]
    pays = [json.loads(f["saved_text"] or f["content"]) for f in FIX if f["envelope"] != "error"]
    texts = [json.dumps(f) for f in FIX]
    assert MF.problems(srcs, pays, texts) == []
    # same list lengths and envelopes as the source
    for f, r in zip(FIX, recs):
        assert f["is_error"] == bool(r.get("is_error"))
        if f["envelope"] == "error":
            continue
        a, b = json.loads(f["saved_text"] or f["content"]), MF._payload_of(r, src)
        assert len(a["data"].get("results", a["data"].get("quotes", a["data"].get("indexes", [])))) == \
            len(b["data"].get("results", b["data"].get("quotes", b["data"].get("indexes", []))))


def test_a_read_of_the_source_is_logged_first(tmp_path):
    src = tmp_path / "fixture_src" / "20990101T0000Z"
    src.mkdir(parents=True)
    pay = {"data": {"results": [{"symbol": "X", "bars": [{"begins_at": "2099-01-05T00:00:00Z"},
                                                          {"begins_at": "2099-01-02T00:00:00Z"}]}]}}
    rec = {"name": "mcp__Robinhood__get_equity_historicals", "is_error": False, "content": json.dumps(pay)}
    rec2 = {"name": "mcp__Robinhood__get_equity_quotes", "is_error": False,
            "content": json.dumps({"data": {"quotes": [{"updated_at": "2099-01-06T21:00:00Z"}]}})}
    (src / "calls.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(rec2) + "\n")
    (src / "saved_mcp-Robinhood-get_equity_historicals-abc123xyz.txt").write_text(
        json.dumps({"data": {"results": [{"begins_at": "2098-12-31T00:00:00Z"}] * 3}}))
    log = tmp_path / "live_state_reads.jsonl"
    MF.log_source_read(src, "r", "p", log=log)
    MF.log_source_read(src, "r2", "p2", log=log)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["reader"] for x in lines] == ["r", "r2"] and lines[0]["computed"] == "nothing from the values"
    calls, saved = lines[0]["files"]
    assert calls[0].endswith("calls.jsonl") and calls[1:4] == ["2099-01-02", "2099-01-06", 2]
    assert saved[0].endswith("saved_mcp-Robinhood-get_equity_historicals-*.txt")          # no harness file id
    assert saved[1:4] == ["2098-12-31", "2098-12-31", 3]
    assert all(len(f[4]) == 8 for f in (calls, saved))


def test_scrubber_catches_a_surviving_value():
    src = [{"data": {"results": [{"symbol": "X", "price": "12.345600"}]}}]
    fix = [{"data": {"results": [{"symbol": "X", "price": "12.345600"}]}}]
    assert any("survive" in p for p in MF.problems(src, fix, ["{}"]))
    assert any("keys outside" in p for p in MF.problems(src, [{"data": {"foo": 1}}], ["{}"]))
    assert any("digit string" in p for p in MF.problems(src, fix, ["12345678"]))


# --------------------------------------------------------------------------- decoder

def _pit():
    sys.path.insert(0, str(C.REPO / "research" / "live"))
    import earnings_pit                                   # model 1's locked module: read only, called only here
    return earnings_pit


PIT_FIX = [f for f in FIX if f["envelope"] != "persisted"]        # model 1's decoder knows the first notice only


@pytest.mark.parametrize("fx", PIT_FIX, ids=[f"{f['index']:02d}_{f['tool']}_{f['envelope']}" for f in PIT_FIX])
def test_decoder_equals_earnings_pit(fx, tmp_path):
    pit = _pit()
    content = _with_saved(fx, tmp_path)
    variants = [content]
    if isinstance(content, str):
        variants.append([{"type": "text", "text": content}])                       # a list of text parts
        if fx["envelope"] == "inline":
            variants.append(content[:len(content) // 2])                           # truncated JSON
    for v in variants:
        assert RH.decode_pit(v) == pit._results(v)
    if fx["envelope"] == "saved":                       # the saved file as a JSON array of parts
        p = Path(content.split("saved to ")[1].split(".txt")[0] + ".txt")
        p.write_text(json.dumps([{"type": "text", "text": fx["saved_text"]}]))
        assert RH.decode_pit(content) == pit._results(content)
        assert RH.decode_pit(content)[0] is not None
        p.unlink()                                      # a missing saved file
        assert RH.decode_pit(content) == pit._results(content)
        assert "missing" in RH.decode_pit(content)[1]


# --------------------------------------------------------------------------- both saved-file envelopes (A1, P1)

def _notice(form: str, path, preview: str = "") -> str:
    if form == "saved":
        return (f"Error: result (1,234 characters) exceeds maximum allowed tokens. Output has been saved to {path}."
                "\nFormat: JSON with schema: {data: {results: [{...}]}, guide: string}\n")
    return MF.persisted_envelope("x" * 100, preview).replace(MF.PLACEHOLDER, str(path))


@pytest.mark.parametrize("fx", [f for f in FIX if f["envelope"] in ("saved", "persisted")],
                         ids=lambda f: f"{f['index']:02d}_{f['envelope']}")
def test_decoder_reads_both_saved_file_envelopes(fx, tmp_path):
    content = _with_saved(fx, tmp_path)
    for v in (content, [{"type": "text", "text": content}]):
        pay, reason, text = RH.decode(v, root=tmp_path)
        assert reason is None and text == fx["saved_text"] and pay == json.loads(fx["saved_text"])
        assert RH.decode_pit(v, root=tmp_path)[0] is not None
    if fx["envelope"] == "persisted":
        prev = content.split("Preview (first 2KB):\n")[1].rsplit("\n...\n", 1)[0]
        with pytest.raises(json.JSONDecodeError):
            json.loads(prev)                                  # the preview itself is not JSON
        p = Path(content.split("Full output saved to: ")[1].split("\n")[0])
        p.write_text(json.dumps([{"type": "text", "text": fx["saved_text"]}]))       # a file of text parts
        assert RH.decode(content, root=tmp_path)[0] == json.loads(fx["saved_text"])
        p.unlink()
        pay, reason, _ = RH.decode(content, root=tmp_path)
        assert pay is None and "missing" in reason


def test_persisted_preview_is_never_read_for_a_path(tmp_path):
    """Only the notice's first line names the file: a path inside the preview (JSON or not) is never opened."""
    good = tmp_path / "s1" / "tool-results" / "a.txt"
    decoy = tmp_path / "s1" / "tool-results" / "decoy.txt"
    good.parent.mkdir(parents=True)
    good.write_text('{"data": {"results": [1]}}')
    decoy.write_text('{"data": {"results": [2]}}')
    pv = f'{{"data":{{"results":[{{"x":"Output has been saved to {decoy}. Full output saved to: {decoy}'
    pay, reason, _ = RH.decode(_notice("persisted", good, pv), root=tmp_path)
    assert reason is None and pay["data"]["results"] == [1]
    # a notice whose first line names no file, with paths only in the preview: refused, nothing opened
    head_only = "<persisted-output>\nOutput too large (9KB).\n\nPreview (first 2KB):\n" + pv + "\n...\n</persisted-output>"
    pay, reason, _ = RH.decode(head_only, root=tmp_path)
    assert pay is None and reason == "result is not JSON"
    # an inline result that only mentions a notice in its text is not a notice either
    pay, reason, _ = RH.decode('{"data": {"results": ["Output has been saved to /x.txt"]}', root=tmp_path)
    assert pay is None and reason == "result is not JSON"


@pytest.mark.parametrize("form", ["saved", "persisted"])
def test_decoder_path_rules(form, tmp_path):
    """Only files inside a tool-results folder of the transcript's project folder: no traversal, no symlink out, no
    relative path, no other folder of the project."""
    proj = tmp_path / "proj"
    tr = proj / "sess" / "tool-results"
    tr.mkdir(parents=True)
    outside = tmp_path / "elsewhere" / "tool-results"
    outside.mkdir(parents=True)
    body = '{"data": {"results": []}}'
    for d in (tr, outside, proj):
        (d / "r.txt").write_text(body)
    ok = RH.decode(_notice(form, tr / "r.txt"), root=proj)
    assert ok[1] is None and ok[2] == body
    cases = {
        "outside": outside / "r.txt",
        "traversal": f"{tr}/../../../elsewhere/tool-results/r.txt",
        "inner traversal": f"{tr}/../tool-results/r.txt",
        "not a tool-results folder": proj / "r.txt",
        "relative": "sess/tool-results/r.txt",
    }
    link = tr / "link.txt"
    os.symlink(outside / "r.txt", link)
    cases["symlink out"] = link
    ldir = proj / "sess2"
    ldir.mkdir()
    os.symlink(outside, ldir / "tool-results")
    cases["symlinked folder"] = ldir / "tool-results" / "r.txt"
    for why, path in cases.items():
        pay, reason, _ = RH.decode(_notice(form, path), root=proj)
        assert pay is None and reason, why
        assert "missing" not in reason, why            # refused before any look at the file
    # a symlink that stays inside the project's tool-results folders is followed
    inner = tr / "inner.txt"
    os.symlink(tr / "r.txt", inner)
    assert RH.decode(_notice(form, inner), root=proj)[2] == body


def test_lost_calls_required_retry_and_optional_warn(env, tmp_path):
    """A required call whose result cannot be decoded: exit 3, the call in the retry list. An optional call that is
    lost (here an undecodable persisted envelope): a warning and an optional_lost entry, never silence."""
    ctx, proj, now = env
    hist = next(f for f in FIX if f["envelope"] == "persisted" and f["tool"] == "get_equity_historicals")
    fu = next(f for f in FIX if f["envelope"] == "persisted" and f["tool"] == "get_equity_fundamentals")
    calls = _fx_calls([hist, fu])
    calls[1]["required"] = False
    _plan(ctx, "2027-12-17_am", calls, now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    items = [(RH.full_name(f["tool"]), f["input"],                        # files named but never written
              {"__raw__": f["content"].replace(MF.PLACEHOLDER, str(proj / "s" / "tool-results" / f"m{i}.txt"))},
              None) for i, f in enumerate((hist, fu))]
    W.write_records(tr, items, now - pd.Timedelta(minutes=4), proj)
    rep = RH.finish(ctx, "2027-12-17_am", tr)
    k_h, k_f = calls[0]["k"], calls[1]["k"]
    assert rep["exit"] == C.RETRY and rep["missing"] == [k_h]
    assert [r["k"] for r in rep["retry"]] == [k_h]
    assert [x["k"] for x in rep["optional_lost"]] == [k_f] and "missing" in rep["optional_lost"][0]["reason"]
    assert any(w.startswith(f"{k_f}: optional call lost") for w in rep["warnings"])
    # the same with no attempt at all: still a warning
    _plan(ctx, "2027-12-17_pm", calls, now - pd.Timedelta(minutes=3))
    rep = RH.finish(ctx, "2027-12-17_pm", proj / "empty.jsonl", retry_allowed=False)
    assert rep["exit"] == C.DONE and rep["missing"] == [k_h]
    assert rep["optional_lost"] == [{"k": k_f, "tool": "get_equity_fundamentals",
                                     "reason": "no attempt in the transcript"}]


def test_decoder_refuses_saved_files_outside_the_project(tmp_path):
    fx = next(f for f in FIX if f["envelope"] == "saved")
    content = _with_saved(fx, tmp_path / "elsewhere")
    pay, reason, _ = RH.decode(content, root=tmp_path / "project")
    assert pay is None and "outside" in reason
    pay, reason, text = RH.decode(content, root=tmp_path)
    assert pay is not None and text == fx["saved_text"]


# --------------------------------------------------------------------------- the transcript, matching and saving

def _plan(ctx, run_id, calls, created):
    C.atomic_write_json(ctx.run_dir(run_id) / "plan.json",
                        {"run_id": run_id, "kind": "am", "T": T_FIX, "created_utc": C.iso(created), "calls": calls})


def _fx_calls(fxs):
    return [{"k": f"K{f['index']}", "tool": RH.full_name(f["tool"]), "input": f["input"], "purpose": "test",
             "required": True} for f in fxs]


def _items(fxs, tmp, root):
    out = []
    for f in fxs:
        if f["envelope"] == "error":
            out.append((RH.full_name(f["tool"]), f["input"], None, f["content"]))
        else:
            out.append((RH.full_name(f["tool"]), f["input"], {"__raw__": _with_saved(f, tmp, root)}, None))
    return out


@pytest.fixture
def env(tmp_path):
    now = pd.Timestamp("2027-12-17T13:00:00Z")
    ctx = W.bare_ctx(tmp_path / "w", lambda: now)
    proj = tmp_path / "proj"
    proj.mkdir()
    return ctx, proj, now


def test_parse_match_save_every_fixture(env, tmp_path):
    ctx, proj, now = env
    good = [f for f in FIX if f["envelope"] != "error"]
    _plan(ctx, "2027-12-17_am", _fx_calls(good), now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    W.write_records(tr, _items(good, tmp_path, proj), now - pd.Timedelta(minutes=4), proj / "s" / "tool-results")
    rep = RH.finish(ctx, "2027-12-17_am", tr)
    assert rep["exit"] == C.DONE and rep["missing"] == [] and rep["failed"] == [] and rep["mismatched"] == []
    assert set(rep["saved"]) == {f"K{f['index']}" for f in good}
    for k, v in rep["saved"].items():
        doc = json.loads(Path(v["path"]).read_text())
        assert set(doc) == {"tool", "k", "input", "tool_use_id", "requested_utc", "fetched_utc", "transcript",
                            "result_sha256", "data"}
        assert doc["k"] == k and doc["fetched_utc"].endswith("Z")
        assert "/2027-12-17/2027-12-17_am/" in v["path"]
    # the saved-file envelope keeps the saved file's exact text hash
    fx1 = next(f for f in good if f["envelope"] == "saved")
    doc = json.loads(Path(rep["saved"][f"K{fx1['index']}"]["path"]).read_text())
    assert doc["result_sha256"] == C.sha256_text(fx1["saved_text"])
    man = C.read_jsonl(ctx.rh_dir / "MANIFEST.jsonl")
    assert len(man) == len(good)
    assert set(man[0]) == {"file", "sha256", "run_id", "k", "tool_use_id", "fetched_utc"}
    # idempotent: a second finish writes nothing new
    rep2 = RH.finish(ctx, "2027-12-17_am", tr)
    assert {k: v["path"] for k, v in rep2["saved"].items()} == {k: v["path"] for k, v in rep["saved"].items()}
    assert len(C.read_jsonl(ctx.rh_dir / "MANIFEST.jsonl")) == len(good)


def test_newer_attempt_is_an_r_file_never_an_overwrite(env, tmp_path):
    ctx, proj, now = env
    fx = FIX[0]
    _plan(ctx, "2027-12-17_am", _fx_calls([fx]), now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    W.write_records(tr, _items([fx], tmp_path, proj), now - pd.Timedelta(minutes=4), proj)
    first = RH.finish(ctx, "2027-12-17_am", tr)["saved"]["K0"]
    before = Path(first["path"]).read_bytes()
    W.write_records(tr, _items([fx], tmp_path, proj), now - pd.Timedelta(minutes=2), proj)
    second = RH.finish(ctx, "2027-12-17_am", tr)["saved"]["K0"]
    assert second["path"] != first["path"] and "_r2027" in second["path"]
    assert Path(first["path"]).read_bytes() == before
    assert len(C.read_jsonl(ctx.rh_dir / "MANIFEST.jsonl")) == 2


def test_failed_attempts_reordered_mismatched_and_before_plan(env, tmp_path):
    ctx, proj, now = env
    q3 = next(f for f in FIX if f["tool"] == "get_equity_quotes" and len(f["input"]["symbols"]) == 3)
    hist = FIX[0]
    earn = next(f for f in FIX if f["tool"] == "get_earnings_calendar")
    _plan(ctx, "2027-12-17_am", _fx_calls([q3, hist, earn]), now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    # a call before the plan: ignored
    W.write_records(tr, _items([earn], tmp_path, proj), now - pd.Timedelta(minutes=30), proj)
    items = []
    rev = dict(q3["input"], symbols=list(reversed(q3["input"]["symbols"])))
    items.append((RH.full_name("get_equity_quotes"), rev, {"__raw__": q3["content"]}, None))     # reordered
    items.append((RH.full_name("get_equity_historicals"), hist["input"], None, "tool failed"))     # is_error
    items.append((RH.full_name("get_equity_historicals"), hist["input"], {"__raw__": '{"error": "x"}'}, None))
    items.append((RH.full_name("get_equity_historicals"), hist["input"], {"__raw__": hist["content"][:500]}, None))
    other = dict(earn["input"], symbols=earn["input"]["symbols"][:-1])
    items.append((RH.full_name("get_earnings_calendar"), other, {"__raw__": earn["content"]}, None))  # mismatched
    W.write_records(tr, items, now - pd.Timedelta(minutes=4), proj)
    rep = RH.finish(ctx, "2027-12-17_am", tr)
    assert "K5" in rep["saved"] and any("reordered" in w for w in rep["warnings"])
    reasons = [f["reason"] for f in rep["failed"] if f["k"] == "K0"]
    assert any(r.startswith("tool error") for r in reasons)
    assert any(r.startswith("error") for r in reasons)
    assert any("not JSON" in r for r in reasons)
    assert len(rep["mismatched"]) == 1 and "missing" in rep["mismatched"][0]["diff"]
    assert set(rep["missing"]) == {"K0", f"K{earn['index']}"}
    assert rep["exit"] == C.RETRY
    retry = C.read_json(ctx.run_dir("2027-12-17_am") / "retry.json")["calls"]
    assert {r["k"] for r in retry} == {"K0", f"K{earn['index']}"}
    # after the one retry, missing calls no longer ask for another
    rep2 = RH.finish(ctx, "2027-12-17_am", tr, retry_allowed=False)
    assert rep2["exit"] == C.DONE and rep2["missing"]


def test_two_runs_in_one_transcript(env, tmp_path):
    ctx, proj, now = env
    fx = FIX[0]
    tr = proj / "s.jsonl"
    _plan(ctx, "2027-12-17_am", _fx_calls([fx]), now - pd.Timedelta(hours=7))
    W.write_records(tr, _items([fx], tmp_path, proj), now - pd.Timedelta(hours=7) + pd.Timedelta(minutes=1), proj)
    assert RH.finish(ctx, "2027-12-17_am", tr)["exit"] == C.DONE
    C.atomic_write_json(ctx.run_dir("2027-12-17_pm") / "plan.json",
                        {"run_id": "2027-12-17_pm", "kind": "pm", "T": T_FIX, "created_utc": C.iso(now),
                         "calls": _fx_calls([fx])})
    rep = RH.finish(ctx, "2027-12-17_pm", tr)
    assert rep["missing"] == ["K0"] and not rep["saved"]          # the am's call is before the pm's plan


def test_subagent_and_compaction_files(env, tmp_path):
    ctx, proj, now = env
    a, b = FIX[0], FIX[5]
    _plan(ctx, "2027-12-17_am", _fx_calls([a, b]), now - pd.Timedelta(minutes=5))
    tr = proj / "main.jsonl"
    tr.write_text("")
    sub = proj / "main" / "subagents" / "workflows" / "wf_x" / "agent-1.jsonl"
    W.write_records(sub, _items([a], tmp_path, proj), now - pd.Timedelta(minutes=4), proj)
    # compaction: the tool_use in one file, its result in another
    comp_use, comp_res = proj / "c1.jsonl", proj / "c2.jsonl"
    W.write_records(comp_use, _items([b], tmp_path, proj), now - pd.Timedelta(minutes=3), proj)
    lines = comp_use.read_text().splitlines()
    comp_use.write_text(lines[0] + "\n")
    comp_res.write_text(lines[1] + "\n")
    for p in (comp_use, comp_res):
        W.touch(p, now - pd.Timedelta(minutes=1))
    rep = RH.finish(ctx, "2027-12-17_am", tr)
    assert set(rep["saved"]) == {"K0", "K5"} and rep["transcript_files"] >= 4


def test_non_allowlisted_tool_stops_with_20(env, tmp_path):
    ctx, proj, now = env
    fx = FIX[0]
    _plan(ctx, "2027-12-17_am", _fx_calls([fx]), now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    items = _items([fx], tmp_path, proj) + [("mcp__Robinhood__get_equity_positions", {}, {"__raw__": "{}"}, None)]
    W.write_records(tr, items, now - pd.Timedelta(minutes=4), proj)
    with pytest.raises(C.FylStop) as e:
        RH.finish(ctx, "2027-12-17_am", tr)
    assert e.value.code == C.STOP and "get_equity_positions" in e.value.reason
    # a forbidden call before the plan is outside the run's stretch
    tr2 = proj / "s2.jsonl"
    W.write_records(tr2, [("mcp__Robinhood__place_equity_order", {}, {"__raw__": "{}"}, None)],
                    now - pd.Timedelta(minutes=50), proj)
    (proj / "s.jsonl").unlink()
    W.write_records(proj / "s.jsonl", _items([fx], tmp_path, proj), now - pd.Timedelta(minutes=4), proj)
    assert RH.finish(ctx, "2027-12-17_am", proj / "s.jsonl")["exit"] == C.DONE


# A1 round 2 (HO-7): only the run's own threads can stop finish; other streams of the project folder cannot

SEARCH = ("mcp__Robinhood__search", {"query": "synthetic"}, {"__raw__": "{}"}, None)
TRADABILITY = ("mcp__Robinhood__get_equity_tradability", {"symbols": ["TQQQ"]}, {"__raw__": "{}"}, None)


def _spawn(path, t, proj):
    """An Agent tool call in ``path`` at ``t`` (the harness's async launch); returns its tool_use id."""
    return W.write_records(path, [("Agent", {"description": "synthetic helper", "prompt": "synthetic"},
                                   {"__raw__": "Async agent launched successfully.\nagentId: a0"}, None)],
                           t, proj / "main" / "tool-results")[0]


def _agent(proj, name, items, t, meta, workflow=None):
    """A subagent transcript of session "main" (under main/subagents/, or main/subagents/workflows/<workflow>/)
    with its <name>.meta.json (``meta`` None: no metadata file)."""
    d = proj / "main" / "subagents" / ("workflows/" + workflow if workflow else "")
    p = d / f"{name}.jsonl"
    W.write_records(p, items, t, proj / "main" / "tool-results")
    if meta is not None:
        (d / f"{name}.meta.json").write_text(meta if isinstance(meta, str) else json.dumps(meta))
    return p


def test_ho7_other_streams_never_stop_the_run(env, tmp_path):
    """Review HO-7: a non-allowlisted Robinhood tool used between the plan and finish by another stream of the project
    folder (another workflow's agent of the same session, a background agent the session started before the plan,
    another session and its agents, even one without metadata) does not stop the run: it is listed in the save report
    (outside_run), and the run's calls are matched and saved as before. Allowlisted calls of those streams with other
    inputs stay `mismatched`."""
    ctx, proj, now = env
    fx = FIX[0]
    _plan(ctx, "2027-12-17_am", _fx_calls([fx]), now - pd.Timedelta(minutes=5))
    tr = proj / "main.jsonl"
    early = _spawn(tr, now - pd.Timedelta(minutes=30), proj)                       # before the plan
    W.write_records(tr, _items([fx], tmp_path, proj), now - pd.Timedelta(minutes=4), proj / "main" / "tool-results")
    t = now - pd.Timedelta(minutes=3)
    _agent(proj, "agent-wf1", [SEARCH, TRADABILITY], t, {"agentType": "workflow-subagent", "inWorkflowRun": True},
           workflow="wf_other")
    _agent(proj, "agent-bg1", [SEARCH], t, {"agentType": "general-purpose", "toolUseId": early})
    other = dict(fx["input"], symbols=fx["input"]["symbols"][:1])
    W.write_records(proj / "other.jsonl", [SEARCH, (RH.full_name(fx["tool"]), other, {"__raw__": fx["content"]},
                                                     None)], t, proj / "other" / "tool-results")
    W.write_records(proj / "other" / "subagents" / "agent-o1.jsonl", [SEARCH], t, proj / "other" / "tool-results")
    rep = RH.finish(ctx, "2027-12-17_am", tr)
    assert rep["exit"] == C.DONE and set(rep["saved"]) == {"K0"} and rep["missing"] == [], rep
    assert sorted(x["tool"] for x in rep["outside_run"]) == sorted(
        ["mcp__Robinhood__search"] * 4 + ["mcp__Robinhood__get_equity_tradability"]), rep["outside_run"]
    assert rep["run_files"] == 1 and rep["transcript_files"] == 5
    assert len(rep["mismatched"]) == 1 and rep["mismatched"][0]["tool"] == fx["tool"]
    # the same stretch with the call in the run's own transcript stops it
    W.write_records(tr, [SEARCH], now - pd.Timedelta(minutes=2), proj / "main" / "tool-results")
    with pytest.raises(C.FylStop) as e:
        RH.finish(ctx, "2027-12-17_am", tr)
    assert e.value.code == C.STOP and "mcp__Robinhood__search" in e.value.reason


@pytest.mark.parametrize("case", ["started_by_the_run", "started_by_its_agent", "no_metadata", "bad_metadata",
                                  "metadata_names_no_starter", "made_the_planned_call",
                                  "workflow_made_the_planned_call"])
def test_ho7_the_runs_own_threads_still_stop_it(env, tmp_path, case):
    """Review HO-7: the run's own threads still stop finish (exit 20) on a non-allowlisted Robinhood tool: an agent
    the run's thread started after the plan (and one that agent started), a subagent transcript whose metadata is
    missing or unreadable, or names neither a starting call nor a workflow (who started it is unknown; review R2-1:
    the rule fails closed), and the file that made the run's planned calls when it is not the named transcript
    (another top-level file, or a workflow's agent)."""
    ctx, proj, now = env
    fx = FIX[0]
    _plan(ctx, "2027-12-17_am", _fx_calls([fx]), now - pd.Timedelta(minutes=5))
    tr = proj / "main.jsonl"
    tres = proj / "main" / "tool-results"
    t = now - pd.Timedelta(minutes=4)
    if case in ("made_the_planned_call", "workflow_made_the_planned_call"):
        W.write_records(tr, [], t, tres)                                            # the named file: no call
        if case == "made_the_planned_call":
            W.write_records(proj / "c1.jsonl", _items([fx], tmp_path, proj) + [SEARCH], t, tres)
        else:
            _agent(proj, "agent-wf2", _items([fx], tmp_path, proj) + [SEARCH], t,
                   {"agentType": "workflow-subagent", "inWorkflowRun": True}, workflow="wf_run")
    else:
        W.write_records(tr, _items([fx], tmp_path, proj), t, tres)
        t2 = now - pd.Timedelta(minutes=3)
        if case == "started_by_the_run":
            _agent(proj, "agent-r1", [SEARCH], t2, {"agentType": "general-purpose", "toolUseId": _spawn(tr, t2, proj)})
        elif case == "started_by_its_agent":
            mid = proj / "main" / "subagents" / "agent-r1.jsonl"
            first = _spawn(tr, t2, proj)
            second = _spawn(mid, t2 + pd.Timedelta(seconds=5), proj)
            (mid.parent / "agent-r1.meta.json").write_text(json.dumps({"toolUseId": first}))
            _agent(proj, "agent-r2", [SEARCH], t2 + pd.Timedelta(seconds=10), {"toolUseId": second})
        elif case == "no_metadata":
            _agent(proj, "agent-x", [SEARCH], t2, None)
        elif case == "metadata_names_no_starter":
            _agent(proj, "agent-x", [SEARCH], t2, {"agentType": "general-purpose", "description": "no toolUseId"})
        else:
            _agent(proj, "agent-x", [SEARCH], t2, "{not json")
    with pytest.raises(C.FylStop) as e:
        RH.finish(ctx, "2027-12-17_am", tr)
    assert e.value.code == C.STOP and "mcp__Robinhood__search" in e.value.reason, case


# --------------------------------------------------------------------------- validation per tool

def _pay(fx):
    return json.loads(fx["saved_text"] or fx["content"])


def test_validate_historicals_rules():
    fx = FIX[0]
    pay = _pay(fx)
    assert RH.validate("get_equity_historicals", fx["input"], pay, T_FIX)[0] is None
    bad = json.loads(json.dumps(pay))
    bad["data"]["results"][0]["symbol"] = "ZZZZ"
    assert "extra symbol" in RH.validate("get_equity_historicals", fx["input"], bad, T_FIX)[0]
    late = json.loads(json.dumps(pay))
    late["data"]["results"][0]["bars"][-1]["begins_at"] = "2027-12-17T00:00:00Z"       # = end_time: outside
    fatal, nod, warn, _ = RH.validate("get_equity_historicals", fx["input"], late, T_FIX)
    assert fatal is None and late["data"]["results"][0]["symbol"] in nod and warn
    interp = json.loads(json.dumps(pay))
    for b in interp["data"]["results"][1]["bars"]:
        b["interpolated"] = True
    fatal, nod, _, info = RH.validate("get_equity_historicals", fx["input"], interp, T_FIX)
    assert interp["data"]["results"][1]["symbol"] in nod                 # only interpolated bars: no data
    half = json.loads(json.dumps(pay))
    half["data"]["results"] = half["data"]["results"][:1]
    assert RH.validate("get_equity_historicals", fx["input"], half, T_FIX)[1] == [fx["input"]["symbols"][1]]


def test_validate_quotes_and_nanosecond_times():
    fx = next(f for f in FIX if f["tool"] == "get_equity_quotes" and len(f["input"]["symbols"]) == 3)
    pay = _pay(fx)
    pay["data"]["results"][0]["quote"]["venue_last_trade_time"] = "2027-12-16T20:59:59.921643977Z"
    fatal, nod, warn, info = RH.validate("get_equity_quotes", fx["input"], pay, T_FIX)
    assert fatal is None and nod == [] and not any("prev_close_date" in w for w in warn)
    fatal, _, warn, _ = RH.validate("get_equity_quotes", fx["input"], pay, "2027-12-20")
    assert any(w.startswith("prev_close_date:") for w in warn)
    big = next(f for f in FIX if f["tool"] == "get_equity_quotes" and len(f["input"]["symbols"]) == 75)
    fatal, nod, warn, info = RH.validate("get_equity_quotes", big["input"], _pay(big), T_FIX)
    assert fatal is None and len(nod) == 2 and "closes_error" in info        # not_found and the close cut


def test_validate_index_earnings_fundamentals_indexes():
    for fx in FIX:
        if fx["envelope"] == "error":
            continue
        fatal, nod, warn, info = RH.validate(fx["tool"], fx["input"], _pay(fx), T_FIX)
        assert fatal is None, (fx["tool"], fatal)
    ix = next(f for f in FIX if f["tool"] == "get_indexes")
    w = RH.validate("get_indexes", ix["input"], _pay(ix), T_FIX)[2]
    assert any(x.startswith("restricted:") for x in w)
    ex = next(f for f in FIX if f["tool"] == "get_earnings_calendar" and _pay(f)["data"]["results"])
    p = _pay(ex)
    p["data"]["results"][0]["symbol"] = "NOPE"
    assert "extra symbol" in RH.validate("get_earnings_calendar", ex["input"], p, T_FIX)[0]


def test_rejected_quote_call_retries_in_twenties(env, tmp_path):
    ctx, proj, now = env
    big = next(f for f in FIX if f["tool"] == "get_equity_quotes" and len(f["input"]["symbols"]) == 75)
    calls = [{"k": "Q1", "tool": RH.full_name("get_equity_quotes"), "input": big["input"], "purpose": "t",
              "required": True}]
    _plan(ctx, "2027-12-17_pm", calls, now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    W.write_records(tr, [(RH.full_name("get_equity_quotes"), big["input"], None, "too many symbols")],
                    now - pd.Timedelta(minutes=4), proj)
    rep = RH.finish(ctx, "2027-12-17_pm", tr)
    assert rep["exit"] == C.RETRY and [r["k"] for r in rep["retry"]] == ["Q1.1", "Q1.2", "Q1.3", "Q1.4"]
    assert all(len(r["input"]["symbols"]) <= 20 for r in rep["retry"])
    pay = _pay(big)
    items = []
    for r in rep["retry"]:
        sub = {"data": {"results": [x for x in pay["data"]["results"] if x["symbol"] in r["input"]["symbols"]]},
               "guide": pay["guide"]}
        items.append((r["tool"], r["input"], sub, None))
    W.write_records(tr, items, now - pd.Timedelta(minutes=2), proj)
    rep2 = RH.finish(ctx, "2027-12-17_pm", tr, retry_allowed=False)
    assert rep2["missing"] == [] and {"Q1.1", "Q1.2", "Q1.3", "Q1.4"} <= set(rep2["saved"])


def test_failed_index_call_adds_an_id_lookup(env, tmp_path):
    ctx, proj, now = env
    ixq = next(f for f in FIX if f["tool"] == "get_index_quotes" and f["envelope"] == "inline")
    calls = [{"k": "IQ", "tool": RH.full_name("get_index_quotes"), "input": ixq["input"], "purpose": "t",
              "required": True}]
    _plan(ctx, "2027-12-17_pm", calls, now - pd.Timedelta(minutes=5))
    tr = proj / "s.jsonl"
    W.write_records(tr, [(RH.full_name("get_index_quotes"), ixq["input"], None, "unavailable")],
                    now - pd.Timedelta(minutes=4), proj)
    rep = RH.finish(ctx, "2027-12-17_pm", tr)
    assert {r["k"] for r in rep["retry"]} == {"IQ", "IDX"}
    assert any("get_indexes lookup" in w for w in rep["warnings"])
