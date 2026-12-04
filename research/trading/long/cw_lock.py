"""Git, lock and environment helpers for CW (research/trading/long/CW.md, 6.1 and 6.3).

The lock, config/trading_long_cw_lock.json, records each locked file's SHA-256, git's tree of
src/fearsignal at HEAD, src/fearsignal's git-free content hash (src_fearsignal_sha256, below), the SHA-256
of the static files CW's inputs depend on (config_files: CONFIG_LOCKED, the two config files and, since review
finding V4-3, the dev run's CW1 events the read pools) and the Python, numpy, pandas, scipy and pyarrow
versions. It takes effect at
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
rehearsal): each locked file's SHA-256 against the lock; the modules actually loaded (``check_modules``:
cw, cw_lock, cw_paper, cw_read, cw_dev and livecal each from its locked path under ROOT, and every loaded
fearsignal.* module from a .py file under ROOT/src/fearsignal: review findings V3-4, V3-5; and, for each of these
modules, a bytecode cache Python would run in place of the source must hold the code compiled from that source:
review finding V4-1, below); every file under src/fearsignal outside __pycache__/ a .py file (``src_foreign``);
the content hash of src/fearsignal (``src_sha256``, the lock's "src_fearsignal_sha256") and the place the
fearsignal package is imported from (ROOT/src/fearsignal, not another checkout or a stale install); and the
static files the inputs depend on (``check_config``: CONFIG_LOCKED, the lock's config_files); no git and no tree
cleanliness, so the tests and the rehearsal check the same things the live run does. The tracker refuses, writing
nothing, when any of them is not the locked code. On its live path (run and dry run, no injected plan) the tracker
also requires the lock on disk to be HEAD's committed lock, whose src hash a committed revision records
(``check_committed``, review finding VD4-1: a session recorded on a lock written and not yet committed could carry
a src hash that no committed lock ever records, which the read refuses). ``verify_lock`` is the read's: the same
as ``check_files``, plus src/fearsignal's git tree at HEAD, the environment, the lock committed and the tree clean.

Bytecode caches (review finding V4-1). ``check_modules`` judges a module by the source it names (``__spec__.origin``,
``__file__``), but Python runs a module's cache in __pycache__/ in place of its source whenever importlib's source
loader accepts that cache: an unchecked hash-based .pyc always; a checked hash-based .pyc whose recorded source hash
is the source's (unless check_hash_based_pycs is "never"); a timestamp .pyc whose recorded mtime and size are the
source's. For every loaded fearsignal module and every locked module, each cache file Python would consult for it
(``__spec__.cached`` and ``importlib.util.cache_from_source`` of its source under the running sys.pycache_prefix
and optimisation level) that exists and that the loader would accept must hold exactly the code compiled from the
source (``marshal.loads(cache[16:]) == compile(source, origin, "exec", dont_inherit=True)``, at the interpreter's
optimisation level); otherwise the run refuses, naming the module and the cache. A cache the loader would ignore
(a stale timestamp, a checked hash that is not the source's, a wrong magic number) is never run and passes. The
caches are checked, not avoided: sys.pycache_prefix is not set (a prefix set inside cw_paper.py or cw_read.py
takes effect only for imports after it, so the importing modules themselves, and modules a caller imported
before, would still come from the caches the prefix was meant to avoid).

``src_sha256`` is git-free. Byte layout: every regular file under src/fearsignal, at any depth, except files
inside a ``__pycache__`` directory, sorted by its path relative to src/fearsignal in POSIX form (Python's
string order, i.e. by code point); for each file in that order the hash takes the relative path encoded as
UTF-8, one NUL byte, the file's size as an 8-byte big-endian unsigned integer, and the file's bytes. The
SHA-256 of that stream, as 64 lowercase hex digits, is the value. An added, removed, renamed or modified file
(a .py or any other) changes it; a file that is not a .py file outside __pycache__/ (bytecode, an extension
module, anything else) is refused outright, since Python can import it in place of a source (V3-5).

Operational re-locks (review finding V3-1; CW.md's first builder's record, item 1). The exchange's calendar
tables live in src/fearsignal (TABLES: NYSE_HOLIDAYS in trading/calendar.py; HALF_DAYS and
HALF_DAYS_COVER_THROUGH in forecast.py), so extending them changes the src hash, and the tracker refuses until
the lock is replaced. ``table_changes`` tells such a change from any other: no file added, removed or changed
except those two, and in them the top-level statements (``ast.dump``; the module docstring dropped, comments
never seen) identical apart from the assignments to those names, whose values must be literal tables
(``pd.to_datetime([string, ...])`` or ``pd.Timestamp(string)``, each string a real calendar date written
YYYY-MM-DD, and each list strictly increasing: sorted, no duplicate; review finding VD4-2: a string such as "now",
"today", "NaT", a time or a time zone is computed or not a date, and passes no more). ``committed_src`` finds the
code a recorded src hash stood for among the committed revisions of the lock on HEAD's history (keyed on the src
hash, not on the lock file's bytes) and checks that the files of that revision's src_fearsignal_tree hash to it.
The read (cw_read.tracker_code) takes a countable session recorded on such code as an operational re-lock.

HEAD's history is read with ``git log --full-history`` (``commits_touching``, ``committed_src``; review round 5,
K): git's default history simplification follows only one parent of a merge whose result equals that parent's
file, so a lock revision committed on a side branch whose change the merge did not keep would vanish from the
lookup, and so could the first lock commit. With --full-history every commit on HEAD's history that changed the
file is listed (oldest first in ``--topo-order --reverse``): ``lock_commits``, ``countable_after`` (still the
first lock commit's author time, fcf9855) and ``committed_src`` see them all.

One run at a time (G). The tracker (live, dry run, rehearsal), the read and a correction (cw_paper.correct,
review finding V4C-2) hold ``run_lock`` for their whole run: an exclusive, non-blocking fcntl.flock on RUN_LOCK,
data/raw/cw_run.lock (git-ignored, like all of data/raw, so the commit step cannot pick it up; never under
outputs/). A second run while one holds it refuses, writing nothing; the kernel releases it when the holder's
process ends, a crash included. Any other failure to open or lock that file (its directory missing, a
permission, a file system without locks) is a declared refusal naming the file, writing nothing (round 5, K);
the lock's directory is never created here.

Round 6 (LOG.md, "sixth review's fixes"):
- ``check_committed`` (A-1) also requires HEAD to hold every file the lock records (its files and config_files) with
  the SHA-256 the lock records, and src/fearsignal at HEAD to hash (``tree_sha256``, the content hash
  ``committed_src`` uses) to the lock's src_fearsignal_sha256: a session then records code a commit holds. A git
  failure in its first step (``git show HEAD:config/trading_long_cw_lock.json``) is reported with git's own message
  and "fix git, then rerun" (VD5-2); a lock HEAD does not hold, or one that differs from the file on disk, keeps the
  "not HEAD's committed lock" refusal. ``make_lock`` (``cw_lock.py --write``) refuses while a locked file, a
  CONFIG_LOCKED file or src/fearsignal has an uncommitted change (modified, staged or untracked), so the re-lock
  procedure's order (commit the edit first) is enforced. CLEAN_PATHS includes the dev run's CW1 events.
- A shallow clone (``git rev-parse --is-shallow-repository``) shows its boundary commit as a root that adds every
  file, so the declaration and the first lock commit would be that commit: every history walk refuses in one
  (``check_not_shallow``: ``commits_touching``, hence ``lock_commits``, ``declaration_commit``, ``countable_after``
  and ``committed_src``; ``check_committed``; the declarations' history in cw_paper; the read's prior-read search),
  VD5-1.
- What the lock guards (B-1, narrowed). The lock guards against accidental drift and makes the record auditable.
  Code that runs inside the tracker's or the read's process before their checks (a monkeypatch, a fake sys.modules
  entry, a cache deleted after import, a .pth in the venv) is outside what any in-process check can see, since such
  code could equally write the record files. The accidental routes are covered: ``stray_modules`` (in
  ``check_modules``) refuses a loaded module whose top-level name is a standard-library module
  (sys.stdlib_module_names), sitecustomize or usercustomize, or the import name of an installed distribution
  (importlib.metadata.packages_distributions(), this project's fearsignal excepted) when its file is under ROOT and
  outside the interpreter's own installation (sys.prefix, sys.exec_prefix, their base prefixes and the site-packages
  directories: the venv may live inside the checkout); and ``src_strays`` (in ``check_src``, so in ``check_files``
  and ``verify_lock``; git-free) refuses an importable file (.py, .pyc or .pyo outside __pycache__/, .so, .pyd,
  .pth) anywhere under ROOT/src outside src/fearsignal (src/ is on PYTHONPATH: a src/sitecustomize.py would run at
  interpreter startup).

Round 7 (LOG.md, "seventh review's fixes"):
- "Committed" is decided by content (review finding B6-1). ``not_committed`` compares every locked file (LOCKED) and
  every CONFIG_LOCKED file on disk with its blob at HEAD as a checkout writes it (``committed_sha256``), and
  src/fearsignal's content hash (``src_sha256``) with HEAD's (``tree_sha256``): git's index flags (assume-unchanged,
  skip-worktree) hide an edit from ``git status``, never from this comparison. ``make_lock`` (``cw_lock.py --write``)
  refuses on a mismatch, and so does ``verify_lock(require_clean=True)``, the read's check (the read's preflight then
  also runs ``check_committed``); ``dirty`` also lists every index entry under CLEAN_PATHS (or the paths it is given)
  flagged assume-unchanged (a lowercase tag in ``git ls-files -v``) or skip-worktree (tag S), which refuses both,
  naming one ``git update-index`` command per flag (given together, git clears only the first). The
  lock records the bytes on disk (round 6's LOG.md entry B said "the committed bytes": these checks are what makes
  the two the same).
- What a checkout writes (review finding VD6-2). A committed file is hashed as a checkout writes it
  (``checkout_bytes``: ``git cat-file --filters`` with each blob's path, so the attributes in force in the working
  tree apply: end-of-line conversion, ident, smudge filters) in ``committed_sha256``, ``tree_contents`` and
  ``tree_sha256`` (hence ``committed_src``, ``check_committed`` and ``not_committed``), in ``check_committed``'s lock
  comparison and in the read's ``code_at_git_head``. A filter git cannot apply (a failing or missing filter program)
  refuses, naming the file and its attributes. Without attributes (this repository) the bytes are the blobs'.
- git missing (E). Every git call here, in cw_paper and in cw_read runs through ``_git_run``: no git binary on PATH is
  the declared refusal "git is not installed or not on PATH: install it, then rerun" (``GitMissing``, a Refused),
  never a traceback, and no caller reads it as an empty or negative answer. ``cw_lock.py --write`` prints a refusal
  ("refused: ...", exit 3) as the tracker's and the read's command lines do.

Round 8 (LOG.md, "eighth review's fixes"; review findings R7D-1, R7D-2, V7-1, V7-2):
- A file on disk is HEAD's when its bytes are the blob's or what a checkout writes now (``checkout_pairs``), and the
  two may differ by end-of-line conversion only. git's end-of-line settings outside the commit (core.autocrlf, the
  attribute files) no longer make byte-identical files refuse, and a filter that changes content otherwise (a smudge
  filter, ident on a file holding the keyword ident expands, a working-tree-encoding) refuses (``_EOL_ONLY``; from
  round 9, only for a file on disk that is not its blob), naming the file, the blob, its attributes and the step, so
  it can no longer hide an edit. Used by ``not_committed`` (``make_lock``, ``verify_lock``), ``committed_sha256s``
  and ``tree_sha256s`` (``check_committed``: the lock, the recorded hashes, the src/fearsignal tree),
  ``committed_src`` and the read's ``code_at_git_head``. src/fearsignal is judged as one tree (either form whole; a
  mix is refused). Each refusal names a step that works in its state (``RESTORE``: rm the file, then git checkout
  HEAD --; git checkout alone rewrites nothing while git sees the file unmodified).

Round 9 (LOG.md, "ninth review's fixes"; review findings R8V-1 and R8V-2, and round 8's unchecked git routes):
- What git is pointed at (A). Every git call of cw_lock, cw_paper and cw_read runs through ``_git_run``, as
  ``git --no-replace-objects ...`` with GIT_NO_REPLACE_OBJECTS=1 and without the variables that point git at another
  repository, work tree, index, object store, history or attribute source (GIT_REDIRECT: every variable git 2.43 lists
  as local to a repository, ``git rev-parse --local-env-vars``, but the configuration ones and GIT_NO_REPLACE_OBJECTS;
  plus GIT_NAMESPACE, GIT_QUARANTINE_PATH and GIT_ATTR_SOURCE); every other variable is kept (GIT_CONFIG_COUNT,
  GIT_CONFIG_KEY_<n> and GIT_CONFIG_VALUE_<n> included). git then reads the checkout's own repository and its real
  objects: a replace ref (refs/replace, ``git replace``, ``git replace --graft``) changes nothing any check sees, and
  no configuration turns replace refs back on. Importing cw_lock sets GIT_NO_REPLACE_OBJECTS=1 in os.environ and
  removes GIT_REDIRECT from it, for the git calls made outside ``_git_run`` in the tracker's and the read's processes
  (src/fearsignal/frozen.py's committed_spec_hash, which the live data load runs; livecal's own git calls are not made
  there). A grafts file (``<git common dir>/info/grafts``), which git honours even with --no-replace-objects, refuses
  every history walk (``check_not_shallow``), naming the file and the step: remove it.
- "HEAD's" when the file is its blob (B). A file whose bytes on disk are its blob's is HEAD's before its checkout form
  is looked at (``checkout_pairs``' and ``tree_sha256s``' accept: the hashes on disk, the lock's or a session's): only
  a file that differs from its blob is compared with what a checkout writes, and refused (``_EOL_ONLY``) when that
  differs from the blob beyond line endings. An ident attribute (or any filter) set after an LF checkout changes
  nothing; a checkout made under an ident attribute that expands a keyword in a locked file stays refused, as
  declared.
"""

from __future__ import annotations

import _imp
import ast
import errno
import fcntl
import hashlib
import importlib
import importlib.metadata as md
import importlib.util
import json
import marshal
import os
import re
import shutil
import site
import subprocess
import sys
import types
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LOCK_REL = "config/trading_long_cw_lock.json"
LOCK = ROOT / LOCK_REL
DECLARATION = "research/trading/long/CW.md"
CONFIG = "config/trading_long_cw.json"
LIVECAL = "research/live/livecal.py"
LOCKED = (DECLARATION, CONFIG, "research/trading/long/cw.py", "research/trading/long/cw_lock.py",
          "research/trading/long/cw_dev.py", "research/trading/long/cw_paper.py",
          "research/trading/long/cw_read.py", "tests/test_long_cw.py", LIVECAL)
# static files the tracker's and the read's inputs depend on (review item F; LOG.md lists the evidence):
# model 1's frozen v3 spec (the live features' M_pct and the fear signals ND1's block is computed from:
# pipeline._live_state), the dev inputs' hashes (cw_dev.input_hashes: the rehearsal's data; and the entries for
# data/raw/dev.parquet and holdout.parquet, which the tracker's live data load checks: review finding V4-2), and the
# dev run's CW1 events (written once by the single dev run, ca350c1), which the read pools with the sample's for the
# reported IR_post (review finding V4-3; the read also records the SHA-256 of the bytes it read). The lock's key is
# config_files, as before. Declaration and state files (config/live_closures.json, the exits and splits files) are
# not locked: every session file records their SHA-256.
CONFIG_LOCKED = ("config/frozen_v3.json", "config/trading_inputs.json", "outputs/trading/long/CW/dev/events_CW1.csv")
ENV_PACKAGES = ("numpy", "pandas", "scipy", "pyarrow")
# the read's clean-tree check (verify_lock); the dev run's CW1 events are a CONFIG_LOCKED file outside config/ (A-1)
CLEAN_PATHS = ("research/trading/long", "config", "src/fearsignal", "tests/test_long_cw.py", LIVECAL,
               "outputs/trading/long/CW/dev/events_CW1.csv")
NY = "America/New_York"
RUN_LOCK = ROOT / "data" / "raw" / "cw_run.lock"
# the locked modules and their locked paths (V3-4): each must be loaded from here
LOCKED_MODULES = {"cw": "research/trading/long/cw.py", "cw_lock": "research/trading/long/cw_lock.py",
                  "cw_paper": "research/trading/long/cw_paper.py", "cw_read": "research/trading/long/cw_read.py",
                  "cw_dev": "research/trading/long/cw_dev.py", "livecal": LIVECAL}
# the fearsignal modules the tracker and the read use (directly, or through trading/live.state, pipeline and
# signals); every loaded fearsignal.* module is checked, these are imported first so that they are loaded
FEARSIGNAL_USED = ("fearsignal", "fearsignal.universe", "fearsignal.data", "fearsignal.features", "fearsignal.frozen",
                   "fearsignal.forecast", "fearsignal.pipeline", "fearsignal.archive", "fearsignal.trading.calendar",
                   "fearsignal.trading.engine", "fearsignal.trading.gates", "fearsignal.trading.signals",
                   "fearsignal.trading.families", "fearsignal.trading.registry", "fearsignal.trading.backtest",
                   "fearsignal.trading.protocol", "fearsignal.trading.sizing", "fearsignal.trading.prospective",
                   "fearsignal.trading.live", "fearsignal.trading.market_data")


class Refused(RuntimeError):
    """A declared refusal: nothing was computed or written."""


GIT_MISSING = "git is not installed or not on PATH: install it, then rerun"


class GitMissing(Refused):
    """No git binary on PATH (round 7, E): every git call refuses with GIT_MISSING; no caller reads it as an answer."""


# The variables that point git at another repository, work tree, index, object store, history or attribute source
# (round 9, A; review finding R8V-1 and round 8's unchecked routes): every variable git 2.43 lists as local to a
# repository (git rev-parse --local-env-vars) except the configuration ones (GIT_CONFIG, GIT_CONFIG_PARAMETERS,
# GIT_CONFIG_COUNT, kept with GIT_CONFIG_KEY_<n> and GIT_CONFIG_VALUE_<n>) and GIT_NO_REPLACE_OBJECTS (set to 1); and
# GIT_NAMESPACE (the refs git reads), GIT_QUARANTINE_PATH (a quarantined object directory) and GIT_ATTR_SOURCE (the
# attributes read from a tree instead of the work tree). git's own run of a command in a repository it names clears the
# local ones the same way.
GIT_REDIRECT = ("GIT_DIR", "GIT_WORK_TREE", "GIT_IMPLICIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE", "GIT_REPLACE_REF_BASE",
                "GIT_GRAFT_FILE", "GIT_SHALLOW_FILE", "GIT_PREFIX", "GIT_QUARANTINE_PATH", "GIT_ATTR_SOURCE")
# for the git calls made outside _git_run in the tracker's and the read's processes (src/fearsignal/frozen.py's
# committed_spec_hash, which the live data load runs): the checkout's repository, its real objects
for _k in GIT_REDIRECT:
    os.environ.pop(_k, None)
os.environ["GIT_NO_REPLACE_OBJECTS"] = "1"


def _git_env() -> dict:
    """The environment of every git call (round 9, A): this process's, without GIT_REDIRECT, with
    GIT_NO_REPLACE_OBJECTS=1; every other variable kept (the GIT_CONFIG_* ones included)."""
    env = {k: v for k, v in os.environ.items() if k not in GIT_REDIRECT}
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return env


def _git_run(args, cwd=None, text: bool = False, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    """git ``args`` in ``cwd`` (the repository by default), output captured, ``stdin`` fed to it. git missing (no git
    binary on PATH) is the declared refusal GIT_MISSING (``GitMissing``, round 7, E), never a traceback; any other
    failure to start git (a directory that does not exist, a permission) is a declared refusal naming it. Every git
    call of cw_lock, cw_paper and cw_read runs through here. Round 9 (A; review finding R8V-1): as ``git
    --no-replace-objects``, in ``_git_env`` (no GIT_REDIRECT variable, GIT_NO_REPLACE_OBJECTS=1), so git reads the
    repository at ``cwd`` and its real objects: a replace ref, an inherited GIT_DIR, GIT_WORK_TREE or GIT_INDEX_FILE
    change nothing any check sees."""
    cwd = ROOT if cwd is None else cwd
    try:
        return subprocess.run(["git", "--no-replace-objects", *args], cwd=cwd, capture_output=True, text=text,
                              input=stdin, env=_git_env())
    except OSError as exc:
        if shutil.which("git") is None:
            raise GitMissing(GIT_MISSING) from None
        raise Refused(f"git {' '.join(args)} cannot be started in {cwd} ({exc.strerror or exc}): fix that, then "
                      f"rerun") from None


def git(*args: str, cwd=None) -> str:
    """git's output in ``cwd`` (the repository by default)."""
    r = _git_run(args, cwd, text=True)
    if r.returncode != 0:                 # a failed query never reads as a clean or empty answer
        raise Refused(f"git {' '.join(args)} failed: {r.stderr.strip()[:300]}: fix git, then rerun")
    return r.stdout


SHALLOW = ("a shallow clone cannot show the declaration or the first lock commit: git fetch --unshallow, then rerun")
GRAFTS = ("{p} is a grafts file: git rewrites the parents of the commits it names, even with --no-replace-objects, so "
          "HEAD's history, the declaration commit and the first lock commit (the countable start) could be ones the "
          "repository's commits do not hold: remove it (rm {p}; keep a copy elsewhere if it is wanted), then rerun")


def check_not_shallow(root=None) -> None:
    """Refuse in a shallow clone (review finding VD5-1): git shows its boundary commit as a root that adds every file,
    so the declaration commit, the first lock commit and the countable start would all be that commit. Every history
    walk calls it first. ``root``: the git repository (this one by default). Round 9 (A): refuse too when the
    repository has a grafts file (<git common dir>/info/grafts; GIT_GRAFT_FILE is never passed to git), which git
    honours even with --no-replace-objects (``GRAFTS``, naming the file and the step: remove it); grafts change
    parents only, never a tree, so the checks of HEAD's files need no such check."""
    root = ROOT if root is None else root
    if git("rev-parse", "--is-shallow-repository", cwd=root).strip() == "true":
        raise Refused(f"{root}: {SHALLOW}")
    common = Path(git("rev-parse", "--git-common-dir", cwd=root).strip())
    grafts = (common if common.is_absolute() else Path(root) / common) / "info" / "grafts"
    if grafts.exists():
        raise Refused(GRAFTS.format(p=grafts))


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
    """(relative POSIX path, path) of every file ``src_sha256`` covers, in its order (all but __pycache__/)."""
    root = SRC if root is None else Path(root)
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in p.relative_to(root).parts or not p.is_file():
            continue
        out.append((rel, p))
    return sorted(out, key=lambda x: x[0])


def src_foreign(root: Path | None = None) -> list[str]:
    """Files under src/fearsignal, outside __pycache__/, that are not .py files (bytecode, an extension module or
    anything else: Python can import a .pyc, .so or .pyd in place of the source; review finding V3-5)."""
    return [rel for rel, p in src_files(root) if p.suffix != ".py"]


def src_contents(root: Path | None = None) -> dict[str, bytes]:
    """{relative POSIX path: bytes} of every file ``src_sha256`` covers."""
    return {rel: p.read_bytes() for rel, p in src_files(root)}


def contents_sha256(contents: dict[str, bytes]) -> str:
    """``src_sha256`` of a {relative POSIX path: bytes} mapping (the module docstring gives the byte layout)."""
    h = hashlib.sha256()
    for rel in sorted(contents):
        b = contents[rel]
        h.update(rel.encode("utf-8") + b"\0" + len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def src_sha256(root: Path | None = None) -> str:
    """The git-free content hash of src/fearsignal (the module docstring gives the byte layout)."""
    return contents_sha256(src_contents(root))


# ------------------------------------------------------------------------------------------ operational re-locks

# The exchange's calendar tables (CW.md's first builder's record, item 1, and 10.8): the top-level assignments an
# operational re-lock may change. TABLES_FROM (where the tables start) is not one: extending them never moves it.
TABLES = {"trading/calendar.py": ("NYSE_HOLIDAYS",), "forecast.py": ("HALF_DAYS", "HALF_DAYS_COVER_THROUGH")}


_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _table_day(x) -> pd.Timestamp | None:
    """A table row: a str constant written YYYY-MM-DD (ASCII digits, nothing else) that pandas parses to a real
    calendar date, tz-naive and at midnight, whose own YYYY-MM-DD is that string; None otherwise (review finding
    VD4-2: "now" and "today" take the clock at import, "NaT" turns the coverage guard off, a time zone changes the
    table's dtype)."""
    if not (isinstance(x, ast.Constant) and isinstance(x.value, str) and _DAY.fullmatch(x.value)):
        return None
    try:
        t = pd.Timestamp(x.value)
    except (ValueError, TypeError, OverflowError):
        return None
    if pd.isna(t) or t.tzinfo is not None or t != t.normalize() or t.strftime("%Y-%m-%d") != x.value:
        return None
    return t


def _literal_table(v) -> bool:
    """A literal table, nothing computed: pd.to_datetime([string, ...]) whose strings are table rows (``_table_day``)
    in strictly increasing order (sorted, no duplicate), or pd.Timestamp(string) of one table row."""
    if not (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and isinstance(v.func.value, ast.Name)
            and v.func.value.id == "pd" and v.func.attr in ("to_datetime", "Timestamp") and len(v.args) == 1
            and not v.keywords):
        return False
    a = v.args[0]
    if v.func.attr == "to_datetime":
        if not isinstance(a, ast.List):
            return False
        days = [_table_day(x) for x in a.elts]
        return all(d is not None for d in days) and all(x < y for x, y in zip(days, days[1:]))
    return _table_day(a) is not None


def _statements(text: bytes, names) -> tuple[list[str], dict[str, str]] | None:
    """A module's top-level statements as ast dumps (the module docstring dropped; comments and layout never count),
    each table assignment (``names``, plain ``NAME = literal``) replaced by a placeholder, and the tables' values.
    None when it does not parse, or when a table name is assigned in any other way (a computed value, an augmented
    or annotated assignment, a second assignment)."""
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError):
        return None
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    out, tables = [], {}
    for n in body:
        t = n.targets[0] if isinstance(n, ast.Assign) and len(n.targets) == 1 else None
        if isinstance(t, ast.Name) and t.id in names:
            if not _literal_table(n.value) or t.id in tables:
                return None
            tables[t.id] = ast.dump(n.value)
            out.append(f"<table {t.id}>")
            continue
        touched = {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del))}
        if touched & set(names):                        # a table assigned by any other statement
            return None
        out.append(ast.dump(n))
    return out, tables


def table_changes(old: dict[str, bytes], new: dict[str, bytes]) -> tuple[list[str], dict[str, list[str]]]:
    """(files beyond the tables, {file: [table names changed]}) between two src/fearsignal trees ({relative path:
    bytes}). The first list is empty iff the difference, if any, is an operational re-lock's: no file added, removed
    or changed except trading/calendar.py and forecast.py, and in those the top-level statements identical apart
    from the literal tables' values (their module docstrings and comments may change)."""
    beyond, changed = [], {}
    for p in sorted(set(old) | set(new)):
        a, b = old.get(p), new.get(p)
        if a == b:
            continue
        if p in TABLES and a is not None and b is not None:
            x, y = _statements(a, TABLES[p]), _statements(b, TABLES[p])
            if x is not None and y is not None and x[0] == y[0]:
                changed[p] = [n for n in TABLES[p] if x[1].get(n) != y[1].get(n)]
                continue
        beyond.append(p)
    return beyond, changed


_TREES: dict = {}          # (repository, tree id, path prefix) -> {content hash: contents} (``tree_sha256s``)
_FILTER_ERROR = re.compile(r"^(error|fatal)\b", re.M)


def checkout_bytes(items, root: Path | None = None) -> dict[str, bytes]:
    """{path: the bytes a checkout writes for the blob ``obj`` at ``path``} for each (path, obj) of ``items``
    (round 7, D; review finding VD6-2): ``git cat-file --filters --path=<path> <blob>``, so the attributes in force in
    the working tree apply as a checkout applies them (end-of-line conversion, ident, smudge filters); a file a
    checkout wrote then hashes as its committed blob. Without attributes the bytes are the blob's. One call per file:
    git 2.43's batch mode (--batch --filters) gives the blob's size in its header, not the converted content's, so its
    output cannot be split. A filter git cannot apply (a failing filter program, or a missing one, which git reports
    and skips) refuses, naming the file and its attributes (``git check-attr -a``). ``root``: the git repository (this
    one by default)."""
    root = ROOT if root is None else Path(root)
    out = {}
    for p, obj in items:
        s = _git_run(["cat-file", "--filters", f"--path={p}", obj], root)
        e = s.stderr.decode(errors="replace")
        if s.returncode != 0 or _FILTER_ERROR.search(e):
            a = _git_run(["check-attr", "-a", "--", p], root, text=True)
            attrs = "; ".join(x.split(": ", 1)[-1] for x in a.stdout.splitlines()) if a.returncode == 0 else "?"
            raise Refused(f"git cannot write {p} as a checkout would (blob {obj[:12]}; attributes: {attrs or 'none'}): "
                          f"{' | '.join(e.strip().splitlines())[:300]}: fix git, or the filter its attributes name (its program, or the "
                          f"attribute), then rerun")
        out[p] = s.stdout
    return out


RESTORE = ("restore HEAD's file: rm <file>, then git checkout HEAD -- <file> (for src/fearsignal: rm -r "
           "src/fearsignal, then git checkout HEAD -- src/fearsignal); git checkout alone rewrites nothing while git "
           "sees a file as unmodified (review finding V7-2)")
_EOL_ONLY = ("git's filters change {p} beyond end-of-line conversion (blob {obj}; attributes: {attrs}): a smudge "
             "filter, ident or a working-tree-encoding makes what a checkout writes differ from the blob by more than "
             "line endings, so it can hide an edit from git status or make one no commit holds (review findings "
             "R7D-1, R7D-2, V7-1): remove that attribute where it is set (.gitattributes, committing the change; "
             ".git/info/attributes; or the file core.attributesFile names: git check-attr -a -- {p} lists it) and "
             "the filter's configuration (git config --unset filter.<name>.smudge, and .clean), then " +
             RESTORE.replace("<file>", "{p}") + ", and rerun (an edit to keep: commit it once git status shows it, "
             "then replace the lock)")


def _blobs(objs, root: Path) -> dict[str, bytes]:
    """{object name: its blob's raw bytes, no filter applied} for each of ``objs`` (one ``git cat-file --batch``)."""
    objs = list(dict.fromkeys(objs))
    if not objs:
        return {}
    r = _git_run(["cat-file", "--batch"], root, stdin=("\n".join(objs) + "\n").encode())
    if r.returncode != 0:
        raise Refused(f"git cat-file --batch failed in {root}: {r.stderr.decode(errors='replace').strip()[:300]}: "
                      f"fix git, then rerun")
    out, b, k = {}, r.stdout, 0
    for o in objs:
        nl = b.find(b"\n", k)
        head = b[k:nl].decode(errors="replace").split() if nl >= 0 else []
        if len(head) != 3 or head[1] != "blob" or not head[2].isdigit():
            raise Refused(f"git cat-file --batch gave no blob for {o} ({' '.join(head)[:120] or 'no output'}): fix "
                          f"git, then rerun")
        n = int(head[2])
        out[o] = b[nl + 1:nl + 1 + n]
        k = nl + 1 + n + 1
    return out


def _blob_is(b: bytes, hashes) -> bool:
    """Whether ``hashes`` (the SHA-256s of a file on disk, or of what a lock or a session recorded for it) are given and
    each is the SHA-256 of the blob's bytes ``b`` (round 9, B)."""
    hs = list(hashes or ())
    if not hs:
        return False
    h = hashlib.sha256(b).hexdigest()
    return all(x == h for x in hs)


def checkout_pairs(items, root: Path | None = None, accept=None) -> dict[str, tuple[bytes, bytes]]:
    """{path: (the blob's bytes, the bytes a checkout writes: ``checkout_bytes``)} for each (path, obj) of ``items``
    (round 8, B; review findings R7D-1, R7D-2, V7-1). A file on disk is HEAD's when its bytes are either: the blob's
    (git's end-of-line settings outside the commit, core.autocrlf and the attribute files, which no lock records, may
    have changed since the checkout, so a checkout would now write other bytes) or what a checkout writes now (an
    end-of-line attribute in force at the checkout, review finding VD6-2). The two may differ by end-of-line
    conversion only (equal once CRLF is replaced by LF in both): a filter that changes the content otherwise (a
    smudge filter, ident, a working-tree-encoding) refuses (``_EOL_ONLY``), naming the file, the blob, its attributes
    (git check-attr -a) and the operator's step: such a filter can hide an edit from git status (a clean filter that
    strips what the smudge filter adds). Round 9 (B; review finding R8V-2): a file whose bytes are its blob's is HEAD's
    before its checkout form is looked at. ``accept``: {path: the SHA-256s the caller compares, those of the file on
    disk, or the ones a lock or a session recorded}; where each is the blob's, the pair is (blob, blob), no filter
    runs and nothing is refused, so an ident attribute or any filter set after an LF checkout changes nothing. Only a
    file that differs from its blob (or one given no hashes) has its checkout form computed, and is refused when that
    differs from the blob beyond line endings. The blobs are read with one git cat-file --batch; the checkout bytes
    one file at a time (``checkout_bytes``). ``root``: the git repository (this one by default)."""
    root = ROOT if root is None else Path(root)
    items = list(items)
    raw = _blobs([obj for _, obj in items], root)
    accept = accept or {}
    filt = checkout_bytes([(p, obj) for p, obj in items if not _blob_is(raw[obj], accept.get(p))], root)
    out = {}
    for p, obj in items:
        b = raw[obj]
        if p not in filt:                   # its bytes are the blob's: HEAD's, whatever a checkout would write (B)
            out[p] = (b, b)
            continue
        f = filt[p]
        if f != b and f.replace(b"\r\n", b"\n") != b.replace(b"\r\n", b"\n"):
            a = _git_run(["check-attr", "-a", "--", p], root, text=True)
            attrs = "; ".join(x.split(": ", 1)[-1] for x in a.stdout.splitlines()) if a.returncode == 0 else "?"
            raise Refused(_EOL_ONLY.format(p=p, obj=obj[:12], attrs=attrs or "none"))
        out[p] = (b, f)
    return out


def _tree_blobs(tree: str, root: Path) -> dict[str, str]:
    """{relative POSIX path: blob id} of the files of a committed src/fearsignal tree that ``src_sha256`` covers."""
    out = {}
    for e in git("ls-tree", "-r", "-z", tree, cwd=root).split("\0"):
        if not e:
            continue
        meta, rel = e.split("\t", 1)
        _, kind, obj = meta.split()
        if kind != "blob" or "__pycache__" in rel.split("/"):
            continue
        out[rel] = obj
    return out


def tree_contents(tree: str, root: Path | None = None, prefix: str = "src/fearsignal") -> dict[str, bytes]:
    """{relative POSIX path: bytes} of a committed src/fearsignal tree (git), the files ``src_sha256`` covers, as a
    checkout writes them at ``prefix``/<path> (``checkout_bytes``, review finding VD6-2; ``tree_sha256s``: a filter
    beyond end-of-line conversion refuses, round 8, B)."""
    return next(iter(tree_sha256s(tree, root, prefix).values()))


def tree_sha256(tree: str, root: Path | None = None, prefix: str = "src/fearsignal") -> str:
    """``src_sha256`` of a committed src/fearsignal tree as a checkout writes it (``tree_sha256s``' first key)."""
    return next(iter(tree_sha256s(tree, root, prefix)))


_TREE_PAIRS = _TREES       # one cache (round 7's name and round 8's)


def tree_sha256s(tree: str, root: Path | None = None, prefix: str = "src/fearsignal",
                 accept=None) -> dict[str, dict[str, bytes]]:
    """{``src_sha256``: contents} of a committed src/fearsignal tree as a checkout writes it (first) and as its blobs
    are (``checkout_pairs``, round 8, B; review finding R7D-1; one entry when the two are the same, as without
    attributes; cached by repository, tree id and prefix). A tree on disk is HEAD's when its content hash is either
    one: each file judged alone would accept a mix (some files as a checkout writes them, some as their blobs), which
    neither hash covers and committed_src could not rebuild, so a mixed tree is refused (not HEAD's) and the step is
    to restore the tree (``RESTORE``). Round 9 (B; review finding R8V-2): ``accept``, the content hashes the caller
    compares (the tree on disk's, or the one a lock or a session recorded): when each is the blobs' tree's, that one
    entry is returned before any checkout form is looked at (no filter runs, nothing is refused)."""
    root = ROOT if root is None else Path(root)
    k = (str(root), tree, prefix)
    if k in _TREES:
        return _TREES[k]
    kb = k + ("blobs",)
    if kb not in _TREES:                    # the blobs' tree alone (round 9, B)
        blobs = _tree_blobs(tree, root)
        raw = _blobs(list(blobs.values()), root)
        c = {rel: raw[obj] for rel, obj in blobs.items()}
        _TREES[kb] = {contents_sha256(c): c}
    acc = list(accept or ())
    if acc and all(x in _TREES[kb] for x in acc):
        return _TREES[kb]
    blobs = _tree_blobs(tree, root)
    got = checkout_pairs([(f"{prefix}/{rel}", obj) for rel, obj in blobs.items()], root)
    out: dict = {}
    for i in (1, 0):
        c = {rel: got[f"{prefix}/{rel}"][i] for rel in blobs}
        out.setdefault(contents_sha256(c), c)
    _TREES[k] = out
    return out


def _blob_ids(paths, rev: str, root: Path) -> dict[str, str]:
    """{path: blob id} of the files of ``paths`` that ``rev`` holds."""
    objs = {}
    for e in git("ls-tree", "-r", "-z", rev, "--", *paths, cwd=root).split("\0"):
        if not e:
            continue
        meta, rel = e.split("\t", 1)
        _, kind, obj = meta.split()
        if kind == "blob" and rel in paths:
            objs[rel] = obj
    return objs


def committed_sha256(paths, rev: str = "HEAD", root: Path | None = None) -> dict[str, str | None]:
    """{path: SHA-256 of the file at ``rev`` as a checkout writes it} (``checkout_bytes``: git's filters applied,
    review finding VD6-2; without attributes, its committed blob's; a filter beyond end-of-line conversion refuses,
    ``checkout_pairs``); None where ``rev`` holds no such file. The checks use ``committed_sha256s``."""
    root = ROOT if root is None else Path(root)
    out = {p: None for p in paths}
    if not out:
        return out
    for rel, pair in checkout_pairs(_blob_ids(out, rev, root).items(), root).items():
        out[rel] = hashlib.sha256(pair[1]).hexdigest()
    return out


def committed_sha256s(paths, rev: str = "HEAD", root: Path | None = None, accept=None) -> dict[str, set[str] | None]:
    """{path: the SHA-256s a file on disk may have to be the file at ``rev``: its blob's, and what a checkout writes}
    (``checkout_pairs``, review finding R7D-1; ``accept``: round 9, B, a file whose hashes given are its blob's is its
    blob, no checkout form looked at); None where ``rev`` holds no such file."""
    root = ROOT if root is None else Path(root)
    out: dict = {p: None for p in paths}
    if not out:
        return out
    for rel, pair in checkout_pairs(_blob_ids(out, rev, root).items(), root, accept).items():
        out[rel] = {hashlib.sha256(b).hexdigest() for b in pair}
    return out


def not_committed(root: Path | None = None) -> list[str]:
    """The locked files (LOCKED), CONFIG_LOCKED files and src/fearsignal whose bytes on disk are not HEAD's, judged by
    content (round 7, C; review finding B6-1): each file's SHA-256 on disk against HEAD's as a checkout writes it
    (``committed_sha256``; a file HEAD does not hold, or one missing on disk, is listed), and src/fearsignal's content
    hash (``src_sha256``) against HEAD's src/fearsignal (``tree_sha256``). git's index flags (assume-unchanged,
    skip-worktree) hide an edit from ``git status`` (``dirty``), never from this. ``root``: the git repository (this
    one by default; its src/fearsignal is the one hashed)."""
    src = SRC if root is None else Path(root) / "src" / "fearsignal"
    root = ROOT if root is None else Path(root)
    paths = LOCKED + CONFIG_LOCKED
    disk = {p: sha256(root / p) for p in paths}
    have = committed_sha256s(paths, "HEAD", root, {p: [h] for p, h in disk.items()})   # blob first (R9 B), R7D-1
    bad = [p for p in paths if not have.get(p) or disk[p] not in have[p]]
    t = _git_run(["rev-parse", "--verify", "-q", "HEAD:src/fearsignal"], root, text=True)
    s = src_sha256(src)
    if t.returncode != 0 or s not in tree_sha256s(t.stdout.strip(), root, accept=[s]):
        bad.append("src/fearsignal")
    return bad


def committed_src(h: str, root: Path | None = None) -> dict[str, bytes] | None:
    """The src/fearsignal files whose content hash is ``h``, from a committed revision of the lock on HEAD's history
    that records it (keyed on the src hash; that revision's src_fearsignal_tree must hash to ``h``); None when no
    committed lock records it. Every commit on HEAD's history that changed the lock is searched, on a side branch
    too, whatever a merge kept (``commits_touching``: --full-history). ``root``: the git repository (this one by
    default)."""
    root = ROOT if root is None else Path(root)
    for c in reversed(commits_touching(LOCK_REL, root)):          # the latest first
        try:
            lk = json.loads(git("show", f"{c}:{LOCK_REL}", cwd=root))
        except GitMissing:
            raise
        except (Refused, ValueError):
            continue
        if isinstance(lk, dict) and lk.get("src_fearsignal_sha256") == h and lk.get("src_fearsignal_tree"):
            got = tree_sha256s(lk["src_fearsignal_tree"], root, accept=[h])   # its blobs first (R9 B), R7D-1
            if h in got:
                return got[h]
    return None


def check_committed(root: Path | None = None, lock: Path | None = None) -> dict:
    """The live tracker's check (run and dry run, no plan; review findings VD4-1, A-1, VD5-1, VD5-2), after
    ``check_files``, which has checked the files on disk against the lock:
    - the lock on disk is HEAD's committed lock, byte for byte (a lock takes effect at the commit that adds it, CW.md
      6.1). A failing ``git show HEAD:<lock>`` (git itself: a repository it cannot read; an inherited GIT_DIR is never
      passed to git since round 9, A) refuses
      with git's own message and "fix git, then rerun"; a lock HEAD does not hold, or one that differs from the file
      on disk, refuses as "not HEAD's committed lock";
    - the clone is not shallow (``check_not_shallow``: its history cannot show the declaration or the first lock
      commit);
    - a committed revision of the lock on HEAD's history records its src_fearsignal_sha256 with a src_fearsignal_tree
      that hashes to it (``committed_src``, the read's lookup for a recorded src hash other than its lock's): a session
      recorded on a lock written and not yet committed could carry a src hash that no committed lock ever records;
    - HEAD holds every file the lock records (its files and config_files) with the SHA-256 the lock records, and
      HEAD's src/fearsignal hashes (``tree_sha256``) to the lock's src_fearsignal_sha256 (review finding A-1: with an
      uncommitted edit to a locked file, a lock written over it and committed alone, every other check passes and the
      sessions would record code that no commit holds). It passes on a merge commit at HEAD and after LOG.md's
      re-lock procedure (the edit committed, then the lock written and committed alone).
    Refuses otherwise, writing nothing. ``root``, ``lock``: the git repository and the lock file (ROOT and LOCK by
    default)."""
    root = ROOT if root is None else Path(root)
    lock = LOCK if lock is None else Path(lock)
    r = _git_run(["show", f"HEAD:{LOCK_REL}"], root)
    if r.returncode != 0:
        held = _git_run(["ls-tree", "-r", "-z", "--name-only", "HEAD", "--", LOCK_REL], root)
        if held.returncode != 0 or held.stdout.strip(b"\0"):        # git itself failed (VD5-2)
            raise Refused(f"git show HEAD:{LOCK_REL} failed in {root}: "
                          f"{r.stderr.decode(errors='replace').strip()[:300]}: fix git, then rerun")
    else:                                   # its blob's bytes or a checkout's (round 7, D; R7D-1; blob first, R9 B)
        obj = git("rev-parse", f"HEAD:{LOCK_REL}", cwd=root).strip()
        disk = lock.read_bytes() if lock.exists() else None
        acc = {LOCK_REL: [hashlib.sha256(disk).hexdigest()]} if disk is not None else None
        pair = checkout_pairs([(LOCK_REL, obj)], root, acc)[LOCK_REL]
        r.stdout = disk if disk in pair else pair[1]
    if r.returncode != 0 or not lock.exists() or r.stdout != lock.read_bytes():
        raise Refused(f"{LOCK_REL} on disk is not HEAD's committed lock (written and not committed, staged, or changed "
                      f"since its commit): a lock takes effect at the commit that adds it (CW.md 6.1), and the read takes "
                      f"a session's src/fearsignal hash only from a committed lock: {CLEAR_FLAGS}; then commit the lock "
                      f"alone (once git status lists it), or {RESTORE.replace('<file>', LOCK_REL)}; then rerun")
    check_not_shallow(root)
    try:
        doc = json.loads(r.stdout)
        h = doc.get("src_fearsignal_sha256")
    except (ValueError, AttributeError):
        doc, h = {}, None
    if not h or committed_src(h, root) is None:
        raise Refused(f"no committed revision of {LOCK_REL} records src/fearsignal {str(h)[:12]}... with a "
                      f"src_fearsignal_tree that hashes to it, so the read could not rebuild this code: {RELOCK}")
    want = {**(doc.get("files") or {}), **(doc.get("config_files") or {})}
    acc = {p: [v, sha256(root / p)] for p, v in want.items()}   # the lock's and the disk's: blob first (round 9, B)
    have = committed_sha256s(sorted(want), "HEAD", root, acc)    # the blob's or a checkout's bytes (R7D-1)
    bad = sorted(p for p, v in want.items() if not have.get(p) or v not in have[p])
    disk_src = src_sha256(root / "src" / "fearsignal")
    if h not in tree_sha256s(git("rev-parse", "HEAD:src/fearsignal", cwd=root).strip(), root, accept=[h, disk_src]):
        bad.append("src/fearsignal")
    if bad:
        raise Refused(f"HEAD does not hold the files {LOCK_REL} records as it records them: {bad} (an edit not "
                      f"committed, or staged, when the lock was written: review finding A-1): every session records the "
                      f"code it ran, which a commit must hold: {CLEAR_FLAGS}; then commit them (once git status lists "
                      f"them), or {RESTORE} and replace the lock (cw_lock.py --write, then commit the lock alone); then "
                      f"rerun")
    return {"lock_commit": commits_touching(LOCK_REL, root)[-1], "src_fearsignal_sha256": h}


def imported_src() -> Path:
    """Where the running process imported the fearsignal package from."""
    import fearsignal
    return Path(fearsignal.__file__).resolve().parent


def src_tree(rev: str = "HEAD") -> str:
    return git("rev-parse", f"{rev}:src/fearsignal").strip()


def flagged(paths=CLEAN_PATHS, root: Path | None = None) -> list[str]:
    """Index entries under ``paths`` flagged assume-unchanged (a lowercase tag in ``git ls-files -v``) or
    skip-worktree (tag S): ``git status`` never compares such a file with HEAD, so an edit to it is invisible there
    (round 7, C; review finding B6-1)."""
    out = []
    for e in git("ls-files", "-v", "-z", "--", *paths, cwd=root).split("\0"):
        tag, _, rel = e.partition(" ")
        if rel and (tag.islower() or tag.upper() == "S"):
            how = [w for w, on in (("assume-unchanged", tag.islower()), ("skip-worktree", tag.upper() == "S")) if on]
            fix = "; ".join(f"git update-index --no-{w}" for w in how)    # one flag per command: given together,
            out.append(f"{tag} ({' and '.join(how)}: {fix}) {rel}")        # git clears only the first
    return out


def dirty(paths=CLEAN_PATHS) -> list[str]:
    """Uncommitted changes and untracked files (ignored or not, bytecode caches in __pycache__/ excepted) under
    ``paths``, and index entries there flagged assume-unchanged or skip-worktree (``flagged``, round 7, C)."""
    out = [x for x in git("status", "--porcelain", "--untracked-files=all", "--", *paths).splitlines() if x]
    extra = [x for x in git("ls-files", "--others", "-z", "--", *paths).split("\0")
             if x and "__pycache__/" not in x]
    return out + [f"?? (ignored) {x}" for x in extra if not any(x in o for o in out)] + flagged(paths)


def author_time(commit: str, root: Path | None = None) -> pd.Timestamp:
    return pd.Timestamp(git("show", "-s", "--format=%aI", commit, cwd=root).strip()).tz_convert("UTC")


def commits_touching(path: str, root: Path | None = None) -> list[str]:
    """Commits on HEAD's history that changed ``path``, oldest first (parents before children: --topo-order
    --reverse). --full-history: every such commit, on each side of a merge, whatever the merge kept (git's default
    simplification follows one parent of a merge whose result equals that parent's file, and drops the other side's
    commits; review round 5, K); a merge whose result differs from a parent's file is listed too. ``root``: the git
    repository (this one by default). Refuses in a shallow clone (``check_not_shallow``, review finding VD5-1)."""
    check_not_shallow(root)
    return [c for c in git("log", "--full-history", "--topo-order", "--reverse", "--format=%H", "--", path,
                           cwd=root).split() if c]


def declaration_commit(root: Path | None = None) -> str:
    c = commits_touching(DECLARATION, root)
    if not c:
        raise Refused(f"{DECLARATION} is not committed")
    return c[0]


def lock_commits(root: Path | None = None) -> list[str]:
    return commits_touching(LOCK_REL, root)


def countable_after(root: Path | None = None) -> pd.Timestamp | None:
    """The time a schedule day's open must follow to be countable: the later of the declaration
    commit's and the first lock commit's author times (fixed by the first lock commit, fcf9855; a later re-lock
    never moves it, and neither does a merge or a side branch: ``commits_touching``). None while no lock is
    committed. Refuses in a shallow clone (VD5-1: its boundary commit would read as both commits). ``root``: the git
    repository (this one by default)."""
    check_not_shallow(root)
    locks = lock_commits(root)
    if not locks:
        return None
    return max(author_time(declaration_commit(root), root), author_time(locks[0], root))


def open_utc(day) -> pd.Timestamp:
    return pd.Timestamp(f"{pd.Timestamp(day).date()} 09:30").tz_localize(NY).tz_convert("UTC")


def make_lock(now=None) -> dict:
    """The lock's content, from the files on disk. Refuses while a locked file (LOCKED), a CONFIG_LOCKED file or
    src/fearsignal has an uncommitted change (modified, staged or untracked; review finding A-1: the lock records the
    committed code, so the re-lock procedure's order, the edit committed first, is enforced). ``now``: an injected
    clock for made_utc (the wall clock by default). Round 7 (C, review finding B6-1): an index entry flagged
    assume-unchanged or skip-worktree is listed as such a change (``dirty``), and the files on disk must be HEAD's by
    content (``not_committed``), which git's index flags cannot hide."""
    d = dirty(LOCKED + CONFIG_LOCKED + ("src/fearsignal",))
    if d:
        raise Refused(f"locked files have uncommitted changes (modified, staged or untracked): {d[:8]}: the lock records "
                      f"the committed code (review finding A-1): {CLEAR_FLAGS}; then commit them first (LOG.md's re-lock "
                      f"procedure: the edit committed alone), or {RESTORE} (an untracked file: remove it); then rerun "
                      f"cw_lock.py --write and commit the lock alone")
    bad = not_committed()
    if bad:
        raise Refused(f"{NOT_HEADS}: {bad}: the lock records the committed code (review findings A-1, B6-1): {CLEAR_FLAGS}; "
                      f"then {RESTORE}, or commit the edit (once git status lists it: an attribute that hides it is "
                      f"listed by git check-attr -a -- <file>); then rerun cw_lock.py --write and commit the lock alone")
    return {"what": "CW's lock (research/trading/long/CW.md 6.1): SHA-256 of each locked file, git's tree of "
                    "src/fearsignal at HEAD, src/fearsignal's git-free content hash (cw_lock.src_sha256), the SHA-256 "
                    "of the static files CW's inputs depend on (cw_lock.CONFIG_LOCKED: config files and the dev run's "
                    "CW1 events), and the environment. It takes effect at the git author time of the commit that adds "
                    "it; commit it alone, before any tracker run (cw_lock.check_committed).",
            "files": {f: sha256(f) for f in LOCKED},
            "src_fearsignal_tree": src_tree(),
            "src_fearsignal_sha256": src_sha256(),
            "config_files": {f: sha256(f) for f in CONFIG_LOCKED},
            "environment": environment(),
            "made_utc": (utc_now() if now is None else pd.Timestamp(now)).strftime("%Y-%m-%dT%H:%M:%SZ")}


def load_lock() -> dict:
    if not LOCK.exists():
        raise Refused(f"{LOCK.relative_to(ROOT)} does not exist: the code is not locked")
    return json.loads(LOCK.read_text())


NOT_HEADS = ("the locked files (LOCKED, CONFIG_LOCKED, src/fearsignal) on disk are not HEAD's by content, neither its "
             "blobs' bytes nor what a checkout writes (an edit git status does not show: a file flagged "
             "assume-unchanged or skip-worktree, an edit a clean filter hides or one that kept the file's size and "
             "time; or an edit not committed)")
CLEAR_FLAGS = ("clear the flags (git update-index --no-assume-unchanged -- <file>, then git update-index "
               "--no-skip-worktree -- <file>: one flag per command, as git applies only the first of the two given "
               "together; git ls-files -v shows them: a lowercase tag or S)")
RELOCK = ("replace the lock: free before the first countable schedule day (CW.md 6.1); after it, an operational "
          "re-lock as CW.md's builder record item 1 defines it (the exchange's calendar tables, or a livecal.py change "
          "that alters no session, closure, finality or session count for a date already covered; CW.md 10.8) is not "
          "an amendment, and any other change, src/fearsignal included, is an amendment (section 9, logged in LOG.md)")
# round 9 (C; round 8's known limit 4): the lock records the bytes on disk, so a checkout in another line-ending form
# (a setting or an attribute changed, then the files written again) changes every locked hash
DIFFER_STEP = ("run the locked code; when the files' line endings changed since the lock was written (a line-ending "
               "setting or attribute changed, then the files checked out again), undo that change, then for each file "
               "listed rm <file> and git checkout HEAD -- <file>, which writes the locked form again; or " + RELOCK)


def fearsignal_origins() -> dict[str, str | None]:
    """{module name: the file it was loaded from} of every loaded fearsignal module."""
    out = {}
    for name, m in list(sys.modules.items()):
        if name == "fearsignal" or name.startswith("fearsignal."):
            spec = getattr(m, "__spec__", None)
            out[name] = getattr(spec, "origin", None) or getattr(m, "__file__", None)
    return out


def _cache_used(origin: Path, cache: Path) -> bytes | None:
    """The bytes of ``cache`` when importlib's source loader would run it in place of the source ``origin``
    (SourceLoader.get_code's rules): this interpreter's magic number, at least 16 bytes and no unknown flag; then a
    hash-based cache whenever it is unchecked, or check_hash_based_pycs is "never", and a checked one (or any, under
    "always") only when its recorded hash is the source's; a timestamp cache when its recorded mtime (int, low 32
    bits) and size (low 32 bits) are the source's. None when it does not exist or the loader would ignore it."""
    try:
        data = cache.read_bytes()
        st = origin.stat()
    except OSError:
        return None
    if data[:4] != importlib.util.MAGIC_NUMBER or len(data) < 16:
        return None
    flags = int.from_bytes(data[4:8], "little")
    if flags & ~0b11:
        return None
    if flags & 0b1:                                         # hash-based
        mode = _imp.check_hash_based_pycs
        if mode != "never" and (flags & 0b10 or mode == "always"):
            try:
                if data[8:16] != importlib.util.source_hash(origin.read_bytes()):
                    return None
            except OSError:
                return None
        return data
    if int.from_bytes(data[8:12], "little") != (int(st.st_mtime) & 0xFFFFFFFF) \
            or int.from_bytes(data[12:16], "little") != (st.st_size & 0xFFFFFFFF):
        return None
    return data


def stale_caches(modules=None) -> list[str]:
    """The bytecode caches Python would run in place of a checked module's source although they do not hold the code
    compiled from it (review finding V4-1). ``modules``: {name: module} (by default every loaded fearsignal module and
    every locked module). For each, the caches Python would consult (``__spec__.cached`` and
    ``importlib.util.cache_from_source`` of its source at the running sys.pycache_prefix and optimisation level) that
    exist and that the loader would accept (``_cache_used``) must unmarshal to a code object equal to
    compile(source, origin, "exec", dont_inherit=True) at the interpreter's optimisation level."""
    if modules is None:
        modules = {n: m for n, m in list(sys.modules.items())
                   if m is not None and (n in LOCKED_MODULES or n == "fearsignal" or n.startswith("fearsignal."))}
    bad = []
    for name, m in sorted(modules.items()):
        spec = getattr(m, "__spec__", None)
        origin = getattr(spec, "origin", None) or getattr(m, "__file__", None)
        if not origin or not str(origin).endswith(".py"):
            continue                                        # check_modules refuses a module not loaded from a .py
        src = Path(origin)
        caches = {str(getattr(spec, "cached", None) or "")}
        try:
            caches.add(importlib.util.cache_from_source(str(src)))
        except (NotImplementedError, ValueError):
            pass
        for c in sorted(x for x in caches if x):
            data = _cache_used(src, Path(c))
            if data is None:
                continue
            try:
                code = marshal.loads(data[16:])
                ok = code == compile(src.read_bytes(), str(src), "exec", dont_inherit=True)
            except Exception:                               # unreadable, not code, a source that does not compile
                ok = False
            if not ok:
                bad.append(f"{name}: {c} is a bytecode cache Python would run in place of {src}, and it does not hold "
                           f"that source's code")
    return bad


def protected_names() -> set[str]:
    """Top-level module names a file under ROOT must never provide (review finding B-1): the standard library's
    (sys.stdlib_module_names), sitecustomize and usercustomize, and the import names of the installed distributions
    (importlib.metadata.packages_distributions()), this project's own fearsignal excepted."""
    names = set(sys.stdlib_module_names) | {"sitecustomize", "usercustomize"}
    try:
        names |= set(md.packages_distributions())
    except Exception:                                       # a broken distribution's metadata: the rest still counts
        pass
    return names - {"fearsignal"}


def _installed_roots() -> list[Path]:
    """The interpreter's own installation: its prefixes and site-packages directories (the venv may live inside the
    checkout, as it does in production: .venv under ROOT)."""
    dirs = {sys.prefix, sys.exec_prefix, getattr(sys, "base_prefix", ""), getattr(sys, "base_exec_prefix", "")}
    try:
        dirs |= set(site.getsitepackages())
    except AttributeError:
        pass
    try:
        dirs.add(site.getusersitepackages())
    except AttributeError:
        pass
    return [Path(d).resolve() for d in dirs if d]


def _under(p: Path, d: Path) -> bool:
    return p == d or d in p.parents


def stray_modules(modules=None) -> list[str]:
    """Loaded modules that shadow the standard library or an installed package from this checkout (review finding
    B-1): a module whose top-level name is in ``protected_names`` and whose file is under ROOT but outside the
    interpreter's installation (``_installed_roots``), e.g. a stray research/trading/long/json.py (the script's
    directory comes first on sys.path) or an untracked src/sitecustomize.py (src/ is on PYTHONPATH, and Python imports
    sitecustomize at startup). ``modules``: {name: module} (sys.modules by default)."""
    root = ROOT.resolve()
    inst = _installed_roots()
    names = protected_names()
    bad = []
    for name, m in sorted((sys.modules if modules is None else modules).items()):
        if m is None or name.split(".")[0] not in names:
            continue
        f = getattr(getattr(m, "__spec__", None), "origin", None) or getattr(m, "__file__", None)
        if not isinstance(f, str) or f in ("built-in", "frozen"):
            continue
        try:
            p = Path(f).resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if _under(p, root) and not any(_under(p, d) for d in inst):
            bad.append(f"{name} from {p}")
    return bad


def check_modules() -> dict:
    """The modules the process runs (review findings V3-4, V3-5, V4-1): each of cw, cw_lock, cw_paper, cw_read, cw_dev
    and livecal (imported here if not yet loaded) from its locked path under ROOT, so is every reference one of them
    holds to another (e.g. cw_paper.cw) and the running script; every loaded fearsignal module (the ones the
    tracker and the read use are imported first) from a .py file under the directory the fearsignal package was
    imported from, which ``check_src`` requires to be ROOT/src/fearsignal; and no bytecode cache Python would run in
    place of any of those sources unless it holds the code compiled from it (``stale_caches``; a cache Python would
    ignore passes). Refuses otherwise."""
    bad = []

    def where(m) -> Path | None:
        f = getattr(m, "__file__", None)
        return Path(f).resolve() if f else None
    for name, rel in LOCKED_MODULES.items():
        try:
            m = importlib.import_module(name)
        except ImportError as exc:
            bad.append(f"{name} cannot be imported ({exc})")
            continue
        if where(m) != (ROOT / rel).resolve():
            bad.append(f"{name} is loaded from {where(m)}, not {ROOT / rel}")
    for name in LOCKED_MODULES:
        for k, v in list(vars(sys.modules.get(name) or types.ModuleType(name)).items()):
            if isinstance(v, types.ModuleType) and v.__name__ in LOCKED_MODULES \
                    and where(v) != (ROOT / LOCKED_MODULES[v.__name__]).resolve():
                bad.append(f"{name}.{k} is loaded from {where(v)}, not {ROOT / LOCKED_MODULES[v.__name__]}")
    main = sys.modules.get("__main__")
    mf = where(main) if main is not None else None
    if mf is not None and mf.stem in LOCKED_MODULES and mf.suffix == ".py" \
            and mf != (ROOT / LOCKED_MODULES[mf.stem]).resolve():
        bad.append(f"the running script is {mf}, not {ROOT / LOCKED_MODULES[mf.stem]}")
    for name in FEARSIGNAL_USED:
        try:
            importlib.import_module(name)
        except ImportError as exc:
            bad.append(f"{name} cannot be imported ({exc})")
    pkg = sys.modules.get("fearsignal")                 # check_src requires this directory to be ROOT/src/fearsignal
    root = Path(pkg.__file__).resolve().parent if getattr(pkg, "__file__", None) else SRC.resolve()
    for name, origin in sorted(fearsignal_origins().items()):
        p = Path(origin).resolve() if origin else None
        if p is None or p.suffix != ".py" or root not in p.parents:
            bad.append(f"{name} is loaded from {origin}, not a .py file under {root}")
    if bad:
        raise Refused(f"modules loaded from outside the locked tree (a shadowing file, a bytecode or extension module, "
                      f"another checkout): {bad[:6]}: remove the shadowing files and run the locked code from this "
                      f"checkout (PYTHONPATH={ROOT / 'src'})")
    stray = stray_modules()
    if stray:
        raise Refused(f"modules loaded from files under {ROOT} that shadow the standard library, sitecustomize or "
                      f"usercustomize, or an installed package (review finding B-1): {stray[:6]}: remove (or rename) "
                      f"those files, then rerun")
    stale = stale_caches()
    if stale:
        raise Refused(f"bytecode caches that do not hold their sources' code, which Python would run in place of the "
                      f"locked sources (review finding V4-1): {stale[:6]}: delete those cache files (or the __pycache__ "
                      f"directories holding them; Python writes them again from the sources), then rerun")
    return {"modules": len(LOCKED_MODULES), "fearsignal_modules": len(fearsignal_origins())}


IMPORTABLE = (".py", ".pyc", ".pyo", ".so", ".pyd", ".pth")


def src_strays(base: Path | None = None) -> list[str]:
    """Importable files under ROOT/src outside src/fearsignal (review finding B-1; git-free): a .py, a .pyc or .pyo
    outside __pycache__/ (a sourceless module), an extension module (.so, .pyd) or a .pth, at any depth. src/ is on
    PYTHONPATH, so Python can import such a file ahead of the standard library or an installed package (a
    src/sitecustomize.py runs at interpreter startup). Production holds only src/fear_signal.egg-info/ there (package
    metadata, none of these). ``base``: the src directory (ROOT/src by default)."""
    base = ROOT / "src" if base is None else Path(base)
    if not base.is_dir():
        return []
    out = []
    for p in base.rglob("*"):
        rel = p.relative_to(base)
        if rel.parts[0] == "fearsignal" or p.suffix not in IMPORTABLE or p.is_dir():
            continue
        if p.suffix in (".pyc", ".pyo") and "__pycache__" in rel.parts:
            continue                                        # a cache Python uses only beside its source
        out.append(rel.as_posix())
    return sorted(out)


def check_src(lock: dict) -> str:
    """The lock's src/fearsignal content hash against the files on disk, no file there but .py sources (outside
    __pycache__/), the imported package's place, and no importable file under ROOT/src outside src/fearsignal
    (``src_strays``, review finding B-1)."""
    want = lock.get("src_fearsignal_sha256")
    where, root = imported_src(), SRC.resolve()
    if where != root:
        raise Refused(f"the fearsignal package is imported from {where}, not {root} (a run from another checkout or a "
                      f"stale install): run with PYTHONPATH={ROOT / 'src'} from this checkout")
    strays = src_strays()
    if strays:
        raise Refused(f"importable files under {ROOT / 'src'} outside src/fearsignal: {strays[:8]} (src/ is on PYTHONPATH, "
                      f"so Python can import them ahead of the standard library or an installed package; review finding "
                      f"B-1): remove them, then rerun")
    foreign = src_foreign()
    if foreign:
        raise Refused(f"src/fearsignal holds files that are not .py sources outside __pycache__/: {foreign[:8]} (Python "
                      f"can import bytecode or an extension module in place of a source): remove them")
    if not want:
        raise Refused(f"{LOCK.name} has no src_fearsignal_sha256: {RELOCK}")
    have = src_sha256()
    if have != want:
        raise Refused(f"src/fearsignal ({have[:12]}...) is not the locked tree ({want[:12]}...): run the locked code, "
                      f"or {RELOCK}")
    return have


def check_config(lock: dict) -> dict:
    """The static files (CONFIG_LOCKED: the two config files and the dev run's CW1 events) against the lock's
    config_files."""
    want = lock.get("config_files")
    if not isinstance(want, dict):
        raise Refused(f"{LOCK.name} has no config_files: {RELOCK}")
    missing = [f for f in CONFIG_LOCKED if f not in want]
    bad = sorted(f for f, h in want.items() if sha256(f) != h)
    if missing or bad:
        raise Refused(f"the static config files differ from {LOCK.name} (changed: {bad}; not in the lock: {missing}): "
                      f"restore them, or {RELOCK}")
    return want


def check_files() -> dict:
    """The tracker's check before every run (live, dry run and rehearsal): every file CW locks is in the lock and
    its SHA-256 on disk equals the lock's; the modules loaded are the locked ones (``check_modules``); src/fearsignal
    holds .py sources only and its content hash equals the lock's src_fearsignal_sha256 (``src_sha256``); the
    fearsignal package is imported from this checkout's src/fearsignal; and the static config files equal the lock's
    (``check_config``). git and the tree's cleanliness are not consulted here (the read checks both with verify_lock).
    A mismatch refuses before anything is read or written."""
    lock = load_lock()
    files = lock.get("files") or {}
    missing = [f for f in LOCKED if f not in files]
    bad = sorted(f for f, h in files.items() if sha256(f) != h)
    if missing or bad:
        raise Refused(f"the locked files differ from {LOCK.name} (changed: {bad}; not in the lock: {missing}): "
                      f"{DIFFER_STEP}")
    mods = check_modules()
    src = check_src(lock)
    cfg = check_config(lock)
    return {"lock_sha256": sha256(LOCK), "files": len(files), "src_fearsignal_sha256": src,
            "config_files": len(cfg), **mods}


def verify_lock(env_reason: str | None = None, require_clean: bool = True) -> dict:
    """Refuse unless the committed lock matches: every locked file's bytes, the modules loaded, src/fearsignal's
    content hash (and the place fearsignal is imported from, and no file there but .py sources) and its tree at HEAD,
    the static config files, and (unless ``env_reason`` is logged) the environment; and, with ``require_clean``,
    unless the tree under research/trading/long, config, src/fearsignal and the test is clean (``dirty``: an index entry
    flagged assume-unchanged or skip-worktree included) and the locked files on disk are HEAD's by content
    (``not_committed``; round 7, C, review finding B6-1)."""
    lock = load_lock()
    if not lock_commits():
        raise Refused("the lock is not committed")
    if require_clean:
        d = dirty()
        if d:
            raise Refused("uncommitted or untracked files: " + "; ".join(d[:8]) + f" (flags: {CLEAR_FLAGS}): commit "
                          f"them (and replace the lock: {RELOCK}), or {RESTORE} (an untracked file: remove it); then "
                          f"rerun")
        bad = not_committed()
        if bad:
            raise Refused(f"{NOT_HEADS}: {bad}: {CLEAR_FLAGS}; then {RESTORE}, or commit the edit once git status "
                          f"lists it (and replace the lock: {RELOCK}); then rerun")
    bad = {f: (h, sha256(f)) for f, h in lock["files"].items() if sha256(f) != h}
    if bad:
        raise Refused(f"locked files differ from the lock: {sorted(bad)}: {DIFFER_STEP}")
    check_modules()
    src = check_src(lock)
    if src_tree() != lock["src_fearsignal_tree"]:
        raise Refused(f"src/fearsignal tree {src_tree()[:12]} is not the locked {lock['src_fearsignal_tree'][:12]}")
    cfg = check_config(lock)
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
            "config_files": cfg, "environment": env, "environment_differs": diff, "env_reason": env_reason}


# ------------------------------------------------------------------------------------------ one run at a time

_RUN = {"fd": None, "depth": 0, "what": None}


@contextmanager
def run_lock(what: str):
    """Hold the exclusive run lock (RUN_LOCK, fcntl.flock, non-blocking) for the body: one CW run at a time (the
    tracker live, its dry run, the rehearsal, the read, a correction: cw_paper.correct). Re-entrant within one process
    (main() calls run()). Refuses, writing nothing, when another run holds it. The kernel releases it when the process
    ends, a crash included. Any other failure to open or lock RUN_LOCK (its directory missing, a permission, a file
    system without locks) is a declared refusal naming the file (round 5, K): the directory is never created here."""
    if _RUN["depth"]:
        _RUN["depth"] += 1
        try:
            yield
        finally:
            _RUN["depth"] -= 1
        return
    p = Path(RUN_LOCK)
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        raise Refused(f"the run lock {p} cannot be opened ({exc.strerror or exc}; its directory must exist and be "
                      f"writable, and the lock must be a regular file): fix that, then rerun ({what} wrote "
                      f"nothing)") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise Refused(f"another CW run holds {p} (one run at a time: the tracker, its dry run, the rehearsal, the "
                          f"read and a correction): wait until it ends, then rerun ({what} wrote nothing)") from None
        raise Refused(f"the run lock {p} cannot be taken ({exc.strerror or exc}; a file system without flock?): run "
                      f"with data/raw on a local file system, then rerun ({what} wrote nothing)") from None
    _RUN.update(fd=fd, depth=1, what=what)
    try:
        yield
    finally:
        _RUN.update(fd=None, depth=0, what=None)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


if __name__ == "__main__":                 # write the lock (then commit it): python cw_lock.py --write
    try:
        doc = make_lock()                  # every refusal before anything is written
    except Refused as exc:
        print("refused:", exc)
        sys.exit(3)
    if "--write" in sys.argv:
        LOCK.write_text(json.dumps(doc, indent=1) + "\n")
        print("wrote", LOCK)
    else:
        print(json.dumps(doc, indent=1))
