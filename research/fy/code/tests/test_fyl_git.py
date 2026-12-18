"""Part B, 19.2 "git": in a temporary repository with a bare remote. Explicit paths only, stray staged files stay
uncommitted, data/raw never staged, index.lock retries without deleting, both branches pushed, non-fast-forward -> 20,
two failures then success; a dry run writes only under its own root, so model 1's scope stays unchanged (LIVE_LETF
14, D3 5.3)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import fyl_common as C
import fyl_git as G
import fyl_world as W

WORK = C.cfg()["git"]["branches"][1]
CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parents[2]


def git(repo, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise AssertionError(p.stderr)
    return p.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(remote))
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", WORK)
    git(r, "config", "user.email", "t@example.invalid")
    git(r, "config", "user.name", "t")
    (r / "README").write_text("x\n")
    git(r, "add", "README")
    git(r, "commit", "-q", "-m", "init")
    git(r, "branch", "main")
    git(r, "remote", "add", "origin", str(remote))
    git(r, "push", "-q", "origin", "main", WORK)
    git(r, "fetch", "-q", "origin")
    ctx = W.bare_ctx(r, C.at_ny("2026-12-18", "15:00"))
    ctx.git = True
    ctx.sleeps = []
    ctx.sleep = lambda s: ctx.sleeps.append(s)
    return ctx, r, remote


def _write(r, rel, text="a\n"):
    p = r / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_explicit_paths_only_and_stray_staged_file_stays(repo):
    ctx, r, _ = repo
    _write(r, "notes.txt")
    git(r, "add", "notes.txt")                              # someone else's staged file
    _write(r, "outputs/fy/runs/2026-12-18_pm.csv")
    _write(r, "outputs/fy/unrelated.csv")                   # untracked, not named
    res = G.commit(ctx, [r / "outputs/fy/runs/2026-12-18_pm.csv"], "FY 2026-12-18_pm: sealed abcd1234")
    assert res["committed"]
    files = git(r, "show", "--name-only", "--format=", "HEAD").split()
    assert files == ["outputs/fy/runs/2026-12-18_pm.csv"]
    assert git(r, "diff", "--cached", "--name-only") == "notes.txt"
    assert "outputs/fy/unrelated.csv" in git(r, "status", "--porcelain")
    msg = git(r, "log", "-1", "--format=%B")
    assert msg.startswith("FY 2026-12-18_pm: sealed abcd1234\n\n")
    assert "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" in msg
    again = G.commit(ctx, [r / "outputs/fy/runs/2026-12-18_pm.csv"], "FY again")
    assert again == {"committed": False, "sha": None, "note": "nothing to commit"}


def test_attribution_from_the_session(monkeypatch):
    monkeypatch.setenv("FYL_ATTRIBUTION", "Co-Authored-By: X <x@example.invalid> | Claude-Session: https://example.invalid/s")
    assert G.message("FY s").endswith("Co-Authored-By: X <x@example.invalid>\nClaude-Session: https://example.invalid/s\n")
    monkeypatch.delenv("FYL_ATTRIBUTION")
    assert G.attribution() == C.cfg()["git"]["attribution"]
    assert not any("session_" in x for x in C.cfg()["git"]["attribution"])


@pytest.mark.parametrize("rel", ["data/raw/letf/live/x.json", "research/live/livecal.py", "config/x.json",
                                 "src/fearsignal/universe.py", "outputs/edge/x.csv", "research/fy/results/trials.jsonl",
                                 "outputs/fy/../../data/raw/x"])
def test_never_outside_the_allowlist(repo, rel):
    ctx, r, _ = repo
    head = G.head(r)
    with pytest.raises(C.FylStop, match="commit refused"):
        G.commit(ctx, [rel], "FY x")
    assert G.head(r) == head and git(r, "diff", "--cached", "--name-only") == ""


def test_read_logs_are_allowed(repo):
    ctx, r, _ = repo
    _write(r, "research/fy/results/live_state_reads.jsonl", "{}\n")
    _write(r, "research/fy/results/live_resolution_reads.jsonl", "{}\n")
    res = G.commit(ctx, ["research/fy/results/live_state_reads.jsonl",
                         "research/fy/results/live_resolution_reads.jsonl"], "FY logs")
    assert res["committed"]


def test_index_lock_retries_without_deleting(repo):
    ctx, r, _ = repo
    _write(r, "outputs/fy/a.csv")
    lock = r / ".git" / "index.lock"
    lock.write_text("held by another process")
    res = G.commit(ctx, ["outputs/fy/a.csv"], "FY a")
    assert not res["committed"] and lock.exists() and lock.read_text() == "held by another process"
    assert ctx.sleeps == [10.0] * 6
    # the other process lets go after two waits
    ctx.sleeps.clear()

    def sleep(s):
        ctx.sleeps.append(s)
        if len(ctx.sleeps) == 2:
            lock.unlink()
    ctx.sleep = sleep
    res = G.commit(ctx, ["outputs/fy/a.csv"], "FY a")
    assert res["committed"] and len(ctx.sleeps) == 2


def test_both_branches_pushed(repo):
    ctx, r, remote = repo
    _write(r, "outputs/fy/a.csv")
    sha = G.commit(ctx, ["outputs/fy/a.csv"], "FY a")["sha"]
    out = G.push(ctx)
    assert out["pushed"] and out["attempts"] == 1
    assert git(remote, "rev-parse", "main") == sha and git(remote, "rev-parse", WORK) == sha
    assert git(r, "rev-parse", "main") == sha
    assert G.pushed(r, sha)


def test_non_fast_forward_stops(repo, tmp_path):
    ctx, r, remote = repo
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", "-b", WORK, str(remote), str(other))
    git(other, "config", "user.email", "o@example.invalid")
    git(other, "config", "user.name", "o")
    _write(other, "elsewhere.txt")
    git(other, "add", "elsewhere.txt")
    git(other, "commit", "-q", "-m", "elsewhere")
    git(other, "push", "-q", "origin", f"HEAD:{WORK}", "HEAD:main")
    _write(r, "outputs/fy/a.csv")
    G.commit(ctx, ["outputs/fy/a.csv"], "FY a")
    with pytest.raises(C.FylStop) as e:
        G.push(ctx)
    assert e.value.code == C.STOP and "non-fast-forward" in e.value.reason


def test_two_failures_then_success(repo, tmp_path):
    ctx, r, remote = repo
    git(r, "remote", "set-url", "origin", str(tmp_path / "missing.git"))

    def sleep(s):
        ctx.sleeps.append(s)
        if len(ctx.sleeps) == 2:
            git(r, "remote", "set-url", "origin", str(remote))
    ctx.sleep = sleep
    _write(r, "outputs/fy/a.csv")
    sha = G.commit(ctx, ["outputs/fy/a.csv"], "FY a")["sha"]
    out = G.push(ctx)
    assert out["pushed"] and out["attempts"] == 3 and ctx.sleeps == [15.0, 30.0]
    assert git(remote, "rev-parse", WORK) == sha


def test_push_gives_up_after_the_waits(repo, tmp_path):
    ctx, r, _ = repo
    git(r, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    out = G.push(ctx)
    assert not out["pushed"] and out["attempts"] == 5 and ctx.sleeps == [15.0, 30.0, 60.0, 120.0]


def test_dirty_lists_uncommitted_and_untracked(repo):
    ctx, r, _ = repo
    assert G.dirty(r, ["README"]) == []
    _write(r, "README", "changed\n")
    _write(r, "research/fy/code/new.py")
    assert set(G.dirty(r, ["README", "research/fy/code/new.py"])) == {"README", "research/fy/code/new.py"}


_AUDIT = r"""
import atexit, json, os, runpy, sys
OUT, CTL = sys.argv[1], sys.argv[2]
events, busy = [], [False]
WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
NAMES = {"os.rename", "os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.link", "os.symlink", "os.chmod",
         "os.utime", "shutil.move", "shutil.copyfile", "shutil.copytree", "shutil.rmtree", "subprocess.Popen",
         "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty"}


def _p(a):
    return os.path.abspath(os.fsdecode(os.fspath(a))) if isinstance(a, (str, bytes, os.PathLike)) else repr(a)[:120]


def hook(event, args):
    if busy[0]:
        return
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in "wxa+")) or \
                  (mode is None and isinstance(flags, int) and bool(flags & WRITE))
        if writing and not isinstance(path, int):
            events.append(["open", _p(path)])
    elif event in NAMES:
        events.append([event] + [_p(a) for a in args])


def dump():
    busy[0] = True
    with open(OUT, "w") as fh:
        json.dump(events, fh)


sys.addaudithook(hook)
atexit.register(dump)
sys.argv = [CTL] + sys.argv[3:]
runpy.run_path(CTL, run_name="__main__")
"""


def test_dry_run_writes_only_under_its_root(tmp_path):
    """Every file the dry run opens for writing, renames, removes or creates, as seen by a Python audit hook in the
    dry run's own process, lies under its --dryrun-root; it starts no process. So model 1's scope (research/live,
    config, src/fearsignal), outputs/, research/fy/results and data/raw stay untouched by it. (A before/after
    comparison of the working tree is not used: model 1's scheduled runs and other workstreams write there on
    their own schedules.)"""
    out, dry = tmp_path / "audit.json", tmp_path / "dry"
    p = subprocess.run([sys.executable, "-I", "-c", _AUDIT, str(out), str(CODE / "fyl_ctl.py"), "dry-run",
                        "--kind", "am", "--dryrun-root", str(dry)], capture_output=True, text=True, cwd=str(REPO),
                       timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    events = json.loads(out.read_text())
    assert not [e for e in events if e[0] in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
                                              "os.spawn", "os.fork", "os.forkpty")]
    paths = [Path(a) for e in events for a in e[1:] if a.startswith("/")]
    assert any(x.name == "2026-12-18_am.csv" for x in paths)                     # the hook saw the run's writes
    repo = REPO.resolve()
    inside = sorted({str(x) for x in paths if x.resolve().is_relative_to(repo)})
    assert inside == [], inside[:10]
    tmp = Path(tempfile.gettempdir()).resolve()
    assert all(x.resolve().is_relative_to(dry.resolve()) or x.resolve().is_relative_to(tmp)
               or str(x) == "/dev/null" for x in paths), sorted({str(x) for x in paths})[:10]
    assert (dry / "outputs" / "fy" / "runs" / "2026-12-18_am.csv").exists()
    for rel in ("outputs/fy_dryrun/x/a.csv", "outputs/fy_rehearsal/a.csv"):
        assert git(REPO, "check-ignore", rel) == rel


def test_the_audit_hook_sees_a_write_into_the_repository(tmp_path):
    """The hook of the test above is not blind: a script that writes one file is caught."""
    script, target, out = tmp_path / "w.py", tmp_path / "target.txt", tmp_path / "audit.json"
    script.write_text(f"import os\nfrom pathlib import Path\nPath({str(target)!r}).write_text('x')\n"
                      f"os.replace({str(target)!r}, {str(target) + '.2'!r})\n")
    p = subprocess.run([sys.executable, "-I", "-c", _AUDIT, str(out), str(script)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    events = json.loads(out.read_text())
    assert ["open", str(target)] in events
    assert any(e[0] == "os.rename" and e[1] == str(target) and e[2] == str(target) + ".2" for e in events)
