"""fyl_ctl (LIVE_LETF 18.4; test list 19.2 "cli"): am, pm, score and dry-run on the synthetic world; exit codes;
`--rehearsal` writes only outputs/fy_rehearsal/; the prompts name only allowlisted tools and say "never place, change,
review or cancel an order" and "never commit data/raw"; fyl_sessions.json equals livecal."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import fyl_common as C
import fyl_ctl as CTL
import fyl_fake_model as F
import fyl_world as W

T = "2026-12-18"
PROMPTS = C.CODE / "fyl_prompts"


def allowlist() -> set[str]:
    def find(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "allowlist" and isinstance(v, list) and all(str(x).startswith("get_") for x in v):
                    return set(v)
                r = find(v)
                if r:
                    return r
        return None
    return find(C.cfg())


def run(argv, ctx=None):
    buf = io.StringIO()
    code = CTL.main(argv, ctx=ctx, out=buf)
    lines = buf.getvalue().strip().splitlines()
    return code, json.loads(lines[-1]), lines


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("base"), T)


@pytest.fixture
def world(base, tmp_path):
    w = W.clone(base[0], tmp_path / "w")
    return w, W.make_ctx_factory(w)


def pm_t0(day=T):
    return C.close_utc(day) - pd.Timedelta(minutes=67)


# --------------------------------------------------------------------------- the commands on the synthetic world

def test_am_pm_score_and_status(world):
    w, mk = world
    tools = allowlist()
    code, js, lines = run(["am", "start", "--date", T], mk(C.at_ny(T, "07:31")))
    assert code == C.DONE and js["status"] == "go" and js["run_id"] == f"{T}_am" and len(lines) == 1
    assert js["calls"] and all(c["tool"].split("__")[-1] in tools for c in js["calls"])
    tr = w.answer_plan(mk(C.at_ny(T, "07:33")), js["run_id"], now=C.at_ny(T, "07:33"))
    code, js, _ = run(["am", "finish", "--date", T, "--transcript", str(tr)], mk(C.at_ny(T, "07:36")))
    assert code == C.DONE and js["status"] == "done" and js["run_id"] == f"{T}_am"
    msg = Path(js["message_path"])
    if not msg.is_absolute():
        msg = w.root / msg
    assert msg.read_text().rstrip("\n").split("\n")[-1] == C.cfg()["message"]["closer"]
    # a second start of a sealed run is quiet: one JSON line, no message
    code, js, lines = run(["am", "start", "--date", T], mk(C.at_ny(T, "07:40")))
    assert code == C.QUIET and js["status"] == "quiet" and len(lines) == 1

    code, js, _ = run(["pm", "start", "--date", T], mk(pm_t0()))
    assert code == C.DONE and js["status"] == "go" and js["run_id"] == f"{T}_pm"
    assert {c["tool"].split("__")[-1] for c in js["calls"]} <= tools
    tr = w.answer_plan(mk(pm_t0() + pd.Timedelta(minutes=2)), js["run_id"], now=pm_t0() + pd.Timedelta(minutes=2))
    code, js, _ = run(["pm", "finish", "--date", T, "--transcript", str(tr)], mk(pm_t0() + pd.Timedelta(minutes=3)))
    assert code == C.DONE and js["status"] == "done"

    code, js, _ = run(["score"], mk(C.at_ny("2026-12-21", "09:00")))
    assert code == C.DONE and js["status"] == "done" and js["through"] == "2026-12-18"
    code, js, _ = run(["status"], mk(C.at_ny("2026-12-21", "09:01")))
    assert code == C.DONE and js["last_sealed"] == [f"{T}_am", f"{T}_pm"] and js["unsealed"] == []


def test_exit_codes(world):
    w, mk = world
    xmas = "2026-12-25"
    code, js, lines = run(["am", "start", "--date", xmas], mk(C.at_ny(xmas, "07:31")))
    assert (code, js["status"], len(lines)) == (C.QUIET, "quiet", 1)
    code, js, lines = run(["pm", "start", "--date", T], mk(C.at_ny(T, "15:36")))
    assert code == C.LATE and len(lines) == 2 and lines[0].startswith("pm not written")
    code, js, _ = run(["am", "finish", "--date", T, "--transcript", str(w.root / "missing.jsonl")],
                      mk(C.at_ny(T, "07:36")))
    assert code == C.STOP and js["reason"] == "transcript not found"
    assert run(["publish"], mk(C.at_ny(T, "07:36")))[0] == C.STOP
    assert run(["am"], mk(C.at_ny(T, "07:36")))[0] == C.STOP
    # retry: a required call missing from the transcript
    code, js, _ = run(["am", "start", "--date", T], mk(C.at_ny(T, "07:31")))
    tr = w.answer_plan(mk(C.at_ny(T, "07:33")), js["run_id"], now=C.at_ny(T, "07:33"), drop=("H1",))
    code, js, _ = run(["am", "finish", "--date", T, "--transcript", str(tr)], mk(C.at_ny(T, "07:36")))
    assert code == C.RETRY and js["status"] == "retry" and [c["k"] for c in js["retry"]] == ["H1"]
    # hygiene: FINALISTS.json present -> 40
    fin = w.root / "research" / "fy" / "results" / "FINALISTS.json"
    fin.write_text("{}")
    try:
        code, js, lines = run(["pm", "start", "--date", T], mk(pm_t0()))
        assert code == C.HYGIENE and "FINALISTS.json" in lines[0]
    finally:
        fin.unlink()


def test_dry_run_command(tmp_path):
    root = tmp_path / "dr"
    code, js, _ = run(["dry-run", "--kind", "pm", "--dryrun-root", str(root)])
    assert code == C.DONE and js["status"] == "done" and js["run_id"] == f"{T}_pm"
    assert Path(js["world"]) == root and Path(js["message_path"]).exists()
    assert (root / "outputs" / "fy" / "runs" / f"{T}_am.csv").exists()


# --------------------------------------------------------------------------- --rehearsal

def snapshot(root: Path) -> dict[str, int]:
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and "claude" not in p.relative_to(root).parts[:1]:
            out[str(p.relative_to(root))] = hash(p.read_bytes())
    return out


def changed(a: dict, b: dict) -> set[str]:
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def test_rehearsal_writes_only_outputs_fy_rehearsal(world, monkeypatch):
    w, mk = world
    root = w.root
    W.write_test_params(root / "research" / "fy" / "results", synthetic=False)    # a rehearsal refuses synthetic
    monkeypatch.setattr(C, "REPO", root)
    orig = C.repo_ctx
    modes = []

    def repo_ctx(mode="live", now=None, **kw):
        modes.append(mode)
        ctx = orig(mode, now=now, **kw)
        ctx.model, ctx.scoring, ctx.sleep = F.model, F.scoring, (lambda s: None)
        ctx.yf = w.fake_yf(None, clock=ctx.now)
        return ctx
    monkeypatch.setattr(C, "repo_ctx", repo_ctx)
    reh = root / "outputs" / "fy_rehearsal"
    probe = repo_ctx("rehearsal")
    assert probe.out == reh / "fy" and probe.live == reh / "live"
    assert probe.state_log == reh / "live_state_reads.jsonl" and probe.resolution_log == reh / \
        "live_resolution_reads.jsonl"
    assert (probe.git, probe.yahoo_apply) == (False, False)
    lock = root / "data" / "raw" / "letf" / "live" / "fy_run.lock"
    before = snapshot(root)
    # a rehearsal reads only its own universe snapshot (A1, P2): the rehearsal weekly builds it first
    code, js, _ = run(["weekly", "start", "--rehearsal", "--date", "2026-12-12", "--now", C.iso(C.at_ny(T, "06:50"))])
    assert code == C.DONE and js["status"] == "go", js
    tr = w.answer_plan(repo_ctx("rehearsal", now=C.at_ny(T, "06:51")), js["run_id"], now=C.at_ny(T, "06:51"))
    code, js, _ = run(["weekly", "finish", "--rehearsal", "--date", "2026-12-12", "--now",
                       C.iso(C.at_ny(T, "06:52")), "--transcript", str(tr)])
    assert code == C.DONE and js["universe"].startswith("outputs/fy_rehearsal/fy/universe/"), js
    code, js, _ = run(["am", "start", "--rehearsal", "--date", T, "--now", C.iso(C.at_ny(T, "07:31"))])
    assert code == C.DONE and js["status"] == "go" and modes[-1] == "rehearsal", js
    tr = w.answer_plan(repo_ctx("rehearsal", now=C.at_ny(T, "07:33")), js["run_id"], now=C.at_ny(T, "07:33"))
    mid = snapshot(root)
    code, js, _ = run(["am", "finish", "--rehearsal", "--date", T, "--now", C.iso(C.at_ny(T, "07:36")),
                       "--transcript", str(tr)])
    assert code == C.DONE and js["status"] == "done", js
    after = snapshot(root)
    diff = changed(before, mid) | changed(mid, after)
    assert diff, "the rehearsal wrote nothing"
    outside = {k for k in diff if not k.startswith("outputs/fy_rehearsal/") and root / k != lock}
    assert outside == set()
    assert (reh / "fy" / "runs" / f"{T}_am.msg.txt").exists() and (reh / "fy" / "ledger.jsonl").exists()
    assert (reh / "live_state_reads.jsonl").exists()
    assert not (root / "outputs" / "fy" / "runs").exists()


# --------------------------------------------------------------------------- prompts and the sessions file

VERBS = ("get", "place", "cancel", "review", "exercise", "preview", "decline", "create", "update", "delete", "add",
         "remove", "follow", "unfollow", "mark")


@pytest.mark.parametrize("name", ["am", "pm", "score", "weekly", "watchdog"])
def test_prompts(name):
    text = (PROMPTS / f"{name}.md").read_text()
    low = text.lower()
    assert "never place, change, review or cancel an order" in low
    assert "never commit data/raw" in low
    tools = allowlist()
    toks = set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", text))
    named = {t for t in toks if t.split("_")[0] in VERBS}
    assert named <= tools, named - tools
    for m in re.findall(r"mcp__(\w+?)__(\w+)", text):
        assert m[0] == "Robinhood" and m[1] in tools
    assert "run_scan" not in text and "get_trigger" not in text
    assert "research/fy/live/" not in text                               # the paths of this build
    if name != "watchdog":
        assert "research/fy/code/fyl_ctl.py" in text and "/home/user/.venv-edge/bin/python -I" in text
        assert "FYL_ATTRIBUTION=" in text and "session_" not in text     # no session identifier in the file
    else:
        assert "fyl_sessions.json" in text and "git cat-file -e origin/main:outputs/fy/runs/<T>_pm.csv" in text
        assert ("FY pm file for <T> is not on the remote at 15:12 ET; the 3:25pm read has no file yet."
                in text)
    if name == "pm":
        assert "get_equity_historicals" in text and "get_equity_quotes" in text
    if name == "weekly":
        assert "get_equity_fundamentals" in text and "get_indexes" in text


def test_sessions_file_equals_livecal():
    doc = json.loads(C.SESSIONS_FILE.read_text())                       # standard library, as the watchdog reads it
    assert doc == C.sessions_doc()
    lc = C.livecal()
    days = pd.bdate_range(doc["first"], doc["last"])
    sess = [C.ds(d) for d, ok in zip(days, lc.is_session(days)) if ok]
    assert doc["sessions"] == sess and doc["n_sessions"] == len(sess)
    assert doc["half_days"] == sorted(C.ds(d) for d in lc.HALF_DAYS
                                      if pd.Timestamp(doc["first"]) <= d <= pd.Timestamp(doc["last"]))
    assert "2026-12-24" in doc["half_days"] and "2026-12-24" in doc["sessions"]
    assert "2026-12-25" not in doc["sessions"] and "2027-03-15" in doc["sessions"]
    assert doc["last"] == C.ds(C.calendar_horizon())


def test_default_transcript_is_the_newest_in_the_project_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("FYL_TRANSCRIPT", raising=False)
    repo = Path("/home/user/fear-signal")
    proj = tmp_path / ".claude" / "projects" / "-home-user-fear-signal"
    assert C.default_transcript(home=tmp_path, repo=repo) is None                  # no folder
    (proj / "x" / "subagents").mkdir(parents=True)
    old, new, sub = proj / "a.jsonl", proj / "b.jsonl", proj / "x" / "subagents" / "c.jsonl"
    for i, f in enumerate((new, old, sub)):
        f.write_text("{}\n")
    import os
    os.utime(old, (1_000, 1_000))
    os.utime(new, (2_000, 2_000))
    os.utime(sub, (3_000, 3_000))                                                  # subagents: read, never picked
    assert C.default_transcript(home=tmp_path, repo=repo) == new
    assert C.default_transcript(home=tmp_path, repo=Path("/home/user/other.repo")) is None
    monkeypatch.setenv("FYL_TRANSCRIPT", str(old))
    assert C.default_transcript(home=tmp_path, repo=repo) == old


def test_finish_without_a_transcript_stops_when_none_is_found(world, monkeypatch, tmp_path):
    w, mk = world
    monkeypatch.delenv("FYL_TRANSCRIPT", raising=False)
    monkeypatch.setattr(C.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
    code, js, _ = run(["am", "finish", "--date", T], mk(C.at_ny(T, "07:36")))
    assert code == C.STOP and js["reason"] == "transcript not found"


def _index_ids(d) -> set:
    if isinstance(d, dict):
        return set().union(*[set(v.values()) if k == "index_ids" else _index_ids(v) for k, v in d.items()])
    return set()


INDEX_IDS = _index_ids(C.cfg())               # Robinhood's public instrument ids of VIX, SPX and NDX (get_indexes)


def test_no_session_identifier_in_the_runners_files():
    """No session, account or harness identifier: the only UUIDs are the world's synthetic one and the public
    instrument ids of three indexes."""
    assert len(INDEX_IDS) == 3
    uuid = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    files = [*C.CODE.glob("fyl_*.py"), C.CODE / "fyl_config.json", C.CODE / "fyl_sessions.json",
             *PROMPTS.glob("*.md")]
    assert len(files) > 20
    for f in files:
        t = f.read_text()
        found = set(uuid.findall(t)) - {"00000000-0000-4000-8000-000000000000"} - INDEX_IDS
        assert not found, (f.name, sorted(found))
        assert "session_0" not in t and "claude.ai/code" not in t and "/root/" not in t, f.name
