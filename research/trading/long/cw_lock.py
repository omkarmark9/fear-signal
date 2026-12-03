"""Git, lock and environment helpers for CW (research/trading/long/CW.md, 6.1 and 6.3).

The lock, config/trading_long_cw_lock.json, records each locked file's SHA-256, git's tree of
src/fearsignal at HEAD, src/fearsignal's git-free content hash (src_fearsignal_sha256, below) and the
Python, numpy, pandas, scipy and pyarrow versions. It takes effect at
the git author time of the commit that adds it (the layers lock's convention). The countable cohorts
are the first 21 CW1 schedule days whose open (09:30 New York) is later than both the declaration
commit and the first commit of the lock (fcf9855): the countable start is fixed by the first lock
commit and no later lock commit moves it (LOG.md). A replacement before the first countable day is
free; after it, an operational re-lock (the exchange's calendar tables, livecal.py) is neither an
amendment nor a move of the start, and any other change is an amendment (CW.md section 9, logged in
LOG.md), whose restart, if section 9 calls for one, the amendment itself states.

This file is locked with the rule (it is listed in the lock as well as the files CW.md names), and so is
research/live/livecal.py, which supplies the sessions, declared closures, finality and next sessions
that fix the tracker's and the read's dates (review finding VP-6).

Two checks use the lock. ``check_files`` is the tracker's, before every run (live, dry run and
rehearsal): each locked file's SHA-256 against the lock, the content hash of src/fearsignal
(``src_sha256``, the lock's "src_fearsignal_sha256") and the place the fearsignal package is imported from
(ROOT/src/fearsignal, not another checkout or a stale install); no git and no tree cleanliness, so the tests
and the rehearsal check the same things the live run does. The tracker refuses, writing nothing, when any
of them is not the locked code. ``verify_lock`` is the read's: the files, src/fearsignal's content hash and
its git tree at HEAD, the environment, the lock committed and the tree clean.

``src_sha256`` is git-free. Byte layout: every regular file under src/fearsignal, at any depth, except files
inside a ``__pycache__`` directory and files whose name ends in ``.pyc``, sorted by its path relative to
src/fearsignal in POSIX form (Python's string order, i.e. by code point); for each file in that order the
hash takes the relative path encoded as UTF-8, one NUL byte, the file's size as an 8-byte big-endian
unsigned integer, and the file's bytes. The SHA-256 of that stream, as 64 lowercase hex digits, is the
value. An added, removed, renamed or modified file (a .py or any other) changes it.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "config" / "trading_long_cw_lock.json"
DECLARATION = "research/trading/long/CW.md"
CONFIG = "config/trading_long_cw.json"
LIVECAL = "research/live/livecal.py"
LOCKED = (DECLARATION, CONFIG, "research/trading/long/cw.py", "research/trading/long/cw_lock.py",
          "research/trading/long/cw_dev.py", "research/trading/long/cw_paper.py",
          "research/trading/long/cw_read.py", "tests/test_long_cw.py", LIVECAL)
ENV_PACKAGES = ("numpy", "pandas", "scipy", "pyarrow")
CLEAN_PATHS = ("research/trading/long", "config", "src/fearsignal", "tests/test_long_cw.py", LIVECAL)
NY = "America/New_York"


class Refused(RuntimeError):
    """A declared refusal: nothing was computed or written."""


def git(*args: str, cwd=None) -> str:
    """git's output in ``cwd`` (the repository by default)."""
    r = subprocess.run(["git", *args], cwd=ROOT if cwd is None else cwd, capture_output=True, text=True)
    if r.returncode != 0:                 # a failed query never reads as a clean or empty answer
        raise Refused(f"git {' '.join(args)} failed: {r.stderr.strip()[:300]}")
    return r.stdout


def sha256(path) -> str | None:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def environment() -> dict:
    v = sys.version_info
    return {"python": f"{v[0]}.{v[1]}", "python_full": sys.version.split()[0],
            "packages": {n: md.version(n) for n in ENV_PACKAGES}}


def head() -> str:
    return git("rev-parse", "HEAD").strip()


SRC = ROOT / "src" / "fearsignal"


def src_files(root: Path | None = None) -> list[tuple[str, Path]]:
    """(relative POSIX path, path) of every file ``src_sha256`` covers, in its order."""
    root = SRC if root is None else Path(root)
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in p.relative_to(root).parts or p.name.endswith(".pyc") or not p.is_file():
            continue
        out.append((rel, p))
    return sorted(out, key=lambda x: x[0])


def src_sha256(root: Path | None = None) -> str:
    """The git-free content hash of src/fearsignal (the module docstring gives the byte layout)."""
    h = hashlib.sha256()
    for rel, p in src_files(root):
        b = p.read_bytes()
        h.update(rel.encode("utf-8") + b"\0" + len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def imported_src() -> Path:
    """Where the running process imported the fearsignal package from."""
    import fearsignal
    return Path(fearsignal.__file__).resolve().parent


def src_tree(rev: str = "HEAD") -> str:
    return git("rev-parse", f"{rev}:src/fearsignal").strip()


def dirty(paths=CLEAN_PATHS) -> list[str]:
    """Uncommitted changes and untracked files (ignored or not, bytecode caches excepted) under ``paths``."""
    out = [x for x in git("status", "--porcelain", "--untracked-files=all", "--", *paths).splitlines() if x]
    extra = [x for x in git("ls-files", "--others", "-z", "--", *paths).split("\0")
             if x and "__pycache__/" not in x and not x.endswith(".pyc")]
    return out + [f"?? (ignored) {x}" for x in extra if not any(x in o for o in out)]


def author_time(commit: str) -> pd.Timestamp:
    return pd.Timestamp(git("show", "-s", "--format=%aI", commit).strip()).tz_convert("UTC")


def commits_touching(path: str) -> list[str]:
    """Commits on HEAD's history that changed ``path``, oldest first."""
    return [c for c in git("log", "--format=%H", "--reverse", "--", path).split() if c]


def declaration_commit() -> str:
    c = commits_touching(DECLARATION)
    if not c:
        raise Refused(f"{DECLARATION} is not committed")
    return c[0]


def lock_commits() -> list[str]:
    return commits_touching(str(LOCK.relative_to(ROOT)))


def countable_after() -> pd.Timestamp | None:
    """The time a schedule day's open must follow to be countable: the later of the declaration
    commit's and the first lock commit's author times (fixed by the first lock commit; a later re-lock
    never moves it). None while no lock is committed."""
    locks = lock_commits()
    if not locks:
        return None
    return max(author_time(declaration_commit()), author_time(locks[0]))


def open_utc(day) -> pd.Timestamp:
    return pd.Timestamp(f"{pd.Timestamp(day).date()} 09:30").tz_localize(NY).tz_convert("UTC")


def make_lock(now=None) -> dict:
    """The lock's content, from the files on disk. Refuses on a dirty src/fearsignal. ``now``: an injected
    clock for made_utc (the wall clock by default)."""
    if [x for x in dirty(("src/fearsignal",))]:
        raise Refused("src/fearsignal has uncommitted changes")
    return {"what": "CW's lock (research/trading/long/CW.md 6.1): SHA-256 of each locked file, git's tree of "
                    "src/fearsignal at HEAD, src/fearsignal's git-free content hash (cw_lock.src_sha256), and the "
                    "environment. It takes effect at the git author time of the commit that adds it.",
            "files": {f: sha256(f) for f in LOCKED},
            "src_fearsignal_tree": src_tree(),
            "src_fearsignal_sha256": src_sha256(),
            "environment": environment(),
            "made_utc": (utc_now() if now is None else pd.Timestamp(now)).strftime("%Y-%m-%dT%H:%M:%SZ")}


def load_lock() -> dict:
    if not LOCK.exists():
        raise Refused(f"{LOCK.relative_to(ROOT)} does not exist: the code is not locked")
    return json.loads(LOCK.read_text())


RELOCK = ("replace the lock: free before the first countable schedule day (CW.md 6.1); after it, an operational "
          "re-lock as CW.md's builder record item 1 defines it (the exchange's calendar tables, or a livecal.py change "
          "that alters no session, closure, finality or session count for a date already covered; CW.md 10.8) is not "
          "an amendment, and any other change, src/fearsignal included, is an amendment (section 9, logged in LOG.md)")


def check_src(lock: dict) -> str:
    """The lock's src/fearsignal content hash against the files on disk, and the imported package's place."""
    want = lock.get("src_fearsignal_sha256")
    where, root = imported_src(), SRC.resolve()
    if where != root:
        raise Refused(f"the fearsignal package is imported from {where}, not {root} (a run from another checkout or a "
                      f"stale install): run with PYTHONPATH={ROOT / 'src'} from this checkout")
    if not want:
        raise Refused(f"{LOCK.name} has no src_fearsignal_sha256: {RELOCK}")
    have = src_sha256()
    if have != want:
        raise Refused(f"src/fearsignal ({have[:12]}...) is not the locked tree ({want[:12]}...): run the locked code, "
                      f"or {RELOCK}")
    return have


def check_files() -> dict:
    """The tracker's check before every run (live, dry run and rehearsal): every file CW locks is in the lock and
    its SHA-256 on disk equals the lock's; src/fearsignal's content hash equals the lock's src_fearsignal_sha256
    (``src_sha256``); and the fearsignal package is imported from this checkout's src/fearsignal. git and the
    tree's cleanliness are not consulted here (the read checks both with verify_lock). A mismatch refuses before
    anything is read or written."""
    lock = load_lock()
    files = lock.get("files") or {}
    missing = [f for f in LOCKED if f not in files]
    bad = sorted(f for f, h in files.items() if sha256(f) != h)
    if missing or bad:
        raise Refused(f"the locked files differ from {LOCK.name} (changed: {bad}; not in the lock: {missing}): run the "
                      f"locked code, or {RELOCK}")
    src = check_src(lock)
    return {"lock_sha256": sha256(LOCK), "files": len(files), "src_fearsignal_sha256": src}


def verify_lock(env_reason: str | None = None, require_clean: bool = True) -> dict:
    """Refuse unless the committed lock matches: every locked file's bytes, src/fearsignal's content hash (and
    the place fearsignal is imported from) and its tree at HEAD, and (unless ``env_reason`` is logged) the
    environment; and, with ``require_clean``, unless the tree under research/trading/long, config,
    src/fearsignal and the test is clean."""
    lock = load_lock()
    if not lock_commits():
        raise Refused("the lock is not committed")
    if require_clean:
        d = dirty()
        if d:
            raise Refused("uncommitted or untracked files: " + "; ".join(d[:8]))
    bad = {f: (h, sha256(f)) for f, h in lock["files"].items() if sha256(f) != h}
    if bad:
        raise Refused(f"locked files differ from the lock: {sorted(bad)}")
    src = check_src(lock)
    if src_tree() != lock["src_fearsignal_tree"]:
        raise Refused(f"src/fearsignal tree {src_tree()[:12]} is not the locked {lock['src_fearsignal_tree'][:12]}")
    env, want = environment(), lock["environment"]
    diff = {k: (env["packages"].get(k), want["packages"].get(k)) for k in ENV_PACKAGES
            if env["packages"].get(k) != want["packages"].get(k)}
    if env["python"] != want["python"]:
        diff["python"] = (env["python"], want["python"])
    if diff and not env_reason:
        raise Refused(f"environment differs from the lock {diff}; install the locked versions or log a reason "
                      f"(--env-reason)")
    return {"lock_sha256": sha256(LOCK), "lock_commit": lock_commits()[-1], "first_lock_commit": lock_commits()[0],
            "declaration_commit": declaration_commit(), "head": head(), "src_tree": src_tree(), "src_sha256": src,
            "environment": env, "environment_differs": diff, "env_reason": env_reason}


if __name__ == "__main__":                 # write the lock (then commit it): python cw_lock.py --write
    if "--write" in sys.argv:
        LOCK.write_text(json.dumps(make_lock(), indent=1) + "\n")
        print("wrote", LOCK)
    else:
        print(json.dumps(make_lock(), indent=1))
