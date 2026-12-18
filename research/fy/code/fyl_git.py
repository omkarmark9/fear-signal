"""Explicit-path commits and the push (LIVE_LETF section 14, D3 5.3).

- `git add -- <paths>` then `git commit -m <msg> -- <paths>`: only the named paths go in; anything else that happens to
  be staged stays staged and uncommitted. Every path must sit under the allowlist (outputs/fy/ and the two read logs)
  and never under data/raw, research/live, config or src/fearsignal; otherwise the commit is refused.
- .git/index.lock: 6 retries 10 s apart; the lock is never deleted.
- Push as model 1 does: `git branch -f main HEAD`, then push main and claude/fear-index-ai-stocks-ist8aa together;
  retries after 15, 30, 60 and 120 s; a non-fast-forward rejection stops (exit 20). Never force, never rebase.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import fyl_common as C

G = C.cfg()["git"]


class GitError(Exception):
    pass


def _run(repo: Path, *args, check: bool = False) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, timeout=300)
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args[:2])}: {p.stderr.strip()[:300]}")
    return p


def rel_paths(repo: Path, paths) -> list[str]:
    out = []
    for p in paths:
        p = Path(p)
        r = p.resolve().relative_to(Path(repo).resolve()) if p.is_absolute() else p
        out.append(r.as_posix())
    return sorted(dict.fromkeys(out))


def allowed(rel: str) -> bool:
    if any(rel == n or rel.startswith(n.rstrip("/") + "/") for n in G["never"]):
        return False
    return any(rel.startswith(a) if a.endswith("/") else rel == a for a in G["commit_allowlist"])


def check_paths(repo: Path, paths) -> list[str]:
    rel = rel_paths(repo, paths)
    bad = [r for r in rel if not allowed(r) or ".." in r.split("/")]
    if bad:
        raise C.FylStop(C.STOP, f"commit refused: {bad[:3]} outside the allowlist")
    return rel


def _lock_retry(ctx: C.Ctx, repo: Path, args: list[str]) -> subprocess.CompletedProcess:
    n = int(G["commit_retries"])
    p = None
    for i in range(n + 1):
        p = _run(repo, *args)
        if p.returncode == 0 or "index.lock" not in (p.stderr + p.stdout):
            return p
        if i < n:
            ctx.sleep(float(G["commit_wait_s"]))
    return p


def attribution() -> list[str]:
    """The running session's attribution lines (FYL_ATTRIBUTION, newline- or ' | '-separated), else the default."""
    env = os.environ.get(G.get("attribution_env", "FYL_ATTRIBUTION"), "").replace("\\n", "\n").strip()
    if env:
        lines = [x.strip() for part in env.split("\n") for x in part.split(" | ")]
        lines = [x for x in lines if x]
        if lines:
            return lines
    return list(G["attribution"])


def message(subject: str) -> str:
    return subject + "\n\n" + "\n".join(attribution()) + "\n"


def commit(ctx: C.Ctx, paths, subject: str) -> dict:
    """Commit exactly ``paths``. Returns {committed, sha, note}. Nothing changed in them: committed False, note
    'nothing to commit'."""
    repo = ctx.repo
    rel = check_paths(repo, paths)
    rel = [r for r in rel if (Path(repo) / r).exists() or _tracked(repo, r)]
    if not rel:
        return {"committed": False, "sha": None, "note": "nothing to commit"}
    p = _lock_retry(ctx, repo, ["add", "--", *rel])
    if p.returncode != 0:
        return {"committed": False, "sha": None, "note": f"add failed: {p.stderr.strip()[:200]}"}
    st = _run(repo, "diff", "--cached", "--name-only", "--", *rel)
    if not st.stdout.strip():
        return {"committed": False, "sha": None, "note": "nothing to commit"}
    p = _lock_retry(ctx, repo, ["commit", "-q", "-m", message(subject), "--", *rel])
    if p.returncode != 0:
        return {"committed": False, "sha": None, "note": f"commit failed: {(p.stderr or p.stdout).strip()[:200]}"}
    sha = _run(repo, "rev-parse", "HEAD").stdout.strip()
    return {"committed": True, "sha": sha, "note": ""}


def _tracked(repo: Path, rel: str) -> bool:
    return _run(repo, "ls-files", "--error-unmatch", "--", rel).returncode == 0


def push(ctx: C.Ctx) -> dict:
    """`git branch -f main HEAD`, then push both branches with retries. Returns {pushed, attempts, note}; a
    non-fast-forward rejection raises FylStop(20)."""
    repo = ctx.repo
    main, work = G["branches"][0], G["branches"][1]
    cur = _run(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if cur != main:
        p = _run(repo, "branch", "-f", main, "HEAD")
        if p.returncode != 0:
            return {"pushed": False, "attempts": 0, "note": f"branch -f failed: {p.stderr.strip()[:200]}"}
    if cur != work and _run(repo, "merge-base", "--is-ancestor", work, "HEAD").returncode == 0:
        _run(repo, "branch", "-f", work, "HEAD")                  # fast-forward only: both branches move together
    waits = [0.0] + [float(x) for x in G["push_waits_s"]]
    note = ""
    for i, w in enumerate(waits):
        if w:
            ctx.sleep(w)
        p = _run(repo, "push", "--porcelain", G["remote"], f"refs/heads/{main}:refs/heads/{main}",
                 f"refs/heads/{work}:refs/heads/{work}")
        if p.returncode == 0:
            return {"pushed": True, "attempts": i + 1, "note": ""}
        text = (p.stderr + p.stdout).lower()
        if "non-fast-forward" in text or "fetch first" in text or "[rejected]" in text:
            raise C.FylStop(C.STOP, "push rejected (non-fast-forward): someone pushed from elsewhere")
        note = (p.stderr or p.stdout).strip()[:200]
    return {"pushed": False, "attempts": len(waits), "note": note}


def dirty(repo: Path, paths) -> list[str]:
    """Uncommitted or untracked changes among ``paths`` (relative or absolute)."""
    rel = rel_paths(repo, paths)
    if not rel:
        return []
    p = _run(repo, "status", "--porcelain", "--untracked-files=all", "--", *rel)
    if p.returncode != 0:
        return [f"git status failed: {p.stderr.strip()[:120]}"]
    return [ln[3:] for ln in p.stdout.splitlines() if ln.strip()]


def head(repo: Path) -> str | None:
    p = _run(repo, "rev-parse", "HEAD")
    return p.stdout.strip() if p.returncode == 0 else None


def pushed(repo: Path, sha: str | None) -> bool:
    """Whether ``sha`` is contained in the remote-tracking branch of the working branch (after the last push)."""
    if not sha:
        return False
    work = G["branches"][1]
    p = _run(repo, "merge-base", "--is-ancestor", sha, f"refs/remotes/{G['remote']}/{work}")
    return p.returncode == 0
