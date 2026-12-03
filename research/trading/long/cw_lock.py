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
CLEAN_PATHS = ("research/trading/long", "config", "src/fearsignal", "tests/test_long_cw.py", LIVECAL)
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


def tree_contents(tree: str, root: Path | None = None) -> dict[str, bytes]:
    """{relative POSIX path: bytes} of a committed src/fearsignal tree (git), the files ``src_sha256`` covers."""
    root = ROOT if root is None else Path(root)
    out = {}
    for e in git("ls-tree", "-r", "-z", tree, cwd=root).split("\0"):
        if not e:
            continue
        meta, rel = e.split("\t", 1)
        _, kind, obj = meta.split()
        if kind != "blob" or "__pycache__" in rel.split("/"):
            continue
        r = subprocess.run(["git", "cat-file", "blob", obj], cwd=root, capture_output=True)
        if r.returncode != 0:
            raise Refused(f"git cat-file blob {obj} failed: {r.stderr.decode(errors='replace').strip()[:300]}")
        out[rel] = r.stdout
    return out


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
        except (Refused, ValueError):
            continue
        if isinstance(lk, dict) and lk.get("src_fearsignal_sha256") == h and lk.get("src_fearsignal_tree"):
            files = tree_contents(lk["src_fearsignal_tree"], root)
            if contents_sha256(files) == h:
                return files
    return None


def check_committed(root: Path | None = None, lock: Path | None = None) -> dict:
    """The live tracker's check (run and dry run, no plan; review finding VD4-1), after ``check_files``: the lock on
    disk is HEAD's committed lock, byte for byte (a lock takes effect at the commit that adds it, CW.md 6.1), and a
    committed revision of it on HEAD's history records its src_fearsignal_sha256 with a src_fearsignal_tree that
    hashes to it (``committed_src``, the read's lookup for a recorded src hash other than its lock's). A session
    recorded on a lock written and not yet committed could carry a src hash that no committed lock ever records (the
    lock written again before its commit, or never committed), and the read would refuse it. Refuses otherwise,
    writing nothing. ``root``, ``lock``: the git repository and the lock file (ROOT and LOCK by default)."""
    root = ROOT if root is None else Path(root)
    lock = LOCK if lock is None else Path(lock)
    r = subprocess.run(["git", "show", f"HEAD:{LOCK_REL}"], cwd=root, capture_output=True)
    if r.returncode != 0 or not lock.exists() or r.stdout != lock.read_bytes():
        raise Refused(f"{LOCK_REL} on disk is not HEAD's committed lock (written and not committed, staged, or changed "
                      f"since its commit): a lock takes effect at the commit that adds it (CW.md 6.1), and the read takes "
                      f"a session's src/fearsignal hash only from a committed lock: commit the lock alone (or restore "
                      f"HEAD's with git checkout -- {LOCK_REL}), then rerun")
    try:
        h = json.loads(r.stdout).get("src_fearsignal_sha256")
    except (ValueError, AttributeError):
        h = None
    if not h or committed_src(h, root) is None:
        raise Refused(f"no committed revision of {LOCK_REL} records src/fearsignal {str(h)[:12]}... with a "
                      f"src_fearsignal_tree that hashes to it, so the read could not rebuild this code: {RELOCK}")
    return {"lock_commit": commits_touching(LOCK_REL, root)[-1], "src_fearsignal_sha256": h}


def imported_src() -> Path:
    """Where the running process imported the fearsignal package from."""
    import fearsignal
    return Path(fearsignal.__file__).resolve().parent


def src_tree(rev: str = "HEAD") -> str:
    return git("rev-parse", f"{rev}:src/fearsignal").strip()


def dirty(paths=CLEAN_PATHS) -> list[str]:
    """Uncommitted changes and untracked files (ignored or not, bytecode caches in __pycache__/ excepted) under
    ``paths``."""
    out = [x for x in git("status", "--porcelain", "--untracked-files=all", "--", *paths).splitlines() if x]
    extra = [x for x in git("ls-files", "--others", "-z", "--", *paths).split("\0")
             if x and "__pycache__/" not in x]
    return out + [f"?? (ignored) {x}" for x in extra if not any(x in o for o in out)]


def author_time(commit: str, root: Path | None = None) -> pd.Timestamp:
    return pd.Timestamp(git("show", "-s", "--format=%aI", commit, cwd=root).strip()).tz_convert("UTC")


def commits_touching(path: str, root: Path | None = None) -> list[str]:
    """Commits on HEAD's history that changed ``path``, oldest first (parents before children: --topo-order
    --reverse). --full-history: every such commit, on each side of a merge, whatever the merge kept (git's default
    simplification follows one parent of a merge whose result equals that parent's file, and drops the other side's
    commits; review round 5, K); a merge whose result differs from a parent's file is listed too. ``root``: the git
    repository (this one by default)."""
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
    committed. ``root``: the git repository (this one by default)."""
    locks = lock_commits(root)
    if not locks:
        return None
    return max(author_time(declaration_commit(root), root), author_time(locks[0], root))


def open_utc(day) -> pd.Timestamp:
    return pd.Timestamp(f"{pd.Timestamp(day).date()} 09:30").tz_localize(NY).tz_convert("UTC")


def make_lock(now=None) -> dict:
    """The lock's content, from the files on disk. Refuses on a dirty src/fearsignal. ``now``: an injected
    clock for made_utc (the wall clock by default)."""
    if [x for x in dirty(("src/fearsignal",))]:
        raise Refused("src/fearsignal has uncommitted changes")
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


RELOCK = ("replace the lock: free before the first countable schedule day (CW.md 6.1); after it, an operational "
          "re-lock as CW.md's builder record item 1 defines it (the exchange's calendar tables, or a livecal.py change "
          "that alters no session, closure, finality or session count for a date already covered; CW.md 10.8) is not "
          "an amendment, and any other change, src/fearsignal included, is an amendment (section 9, logged in LOG.md)")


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
    stale = stale_caches()
    if stale:
        raise Refused(f"bytecode caches that do not hold their sources' code, which Python would run in place of the "
                      f"locked sources (review finding V4-1): {stale[:6]}: delete those cache files (or the __pycache__ "
                      f"directories holding them; Python writes them again from the sources), then rerun")
    return {"modules": len(LOCKED_MODULES), "fearsignal_modules": len(fearsignal_origins())}


def check_src(lock: dict) -> str:
    """The lock's src/fearsignal content hash against the files on disk, no file there but .py sources (outside
    __pycache__/), and the imported package's place."""
    want = lock.get("src_fearsignal_sha256")
    where, root = imported_src(), SRC.resolve()
    if where != root:
        raise Refused(f"the fearsignal package is imported from {where}, not {root} (a run from another checkout or a "
                      f"stale install): run with PYTHONPATH={ROOT / 'src'} from this checkout")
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
        raise Refused(f"the locked files differ from {LOCK.name} (changed: {bad}; not in the lock: {missing}): run the "
                      f"locked code, or {RELOCK}")
    mods = check_modules()
    src = check_src(lock)
    cfg = check_config(lock)
    return {"lock_sha256": sha256(LOCK), "files": len(files), "src_fearsignal_sha256": src,
            "config_files": len(cfg), **mods}


def verify_lock(env_reason: str | None = None, require_clean: bool = True) -> dict:
    """Refuse unless the committed lock matches: every locked file's bytes, the modules loaded, src/fearsignal's
    content hash (and the place fearsignal is imported from, and no file there but .py sources) and its tree at HEAD,
    the static config files, and (unless ``env_reason`` is logged) the environment; and, with ``require_clean``,
    unless the tree under research/trading/long, config, src/fearsignal and the test is clean."""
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
    if "--write" in sys.argv:
        LOCK.write_text(json.dumps(make_lock(), indent=1) + "\n")
        print("wrote", LOCK)
    else:
        print(json.dumps(make_lock(), indent=1))
