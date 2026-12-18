"""Shared plumbing of the fy runner (part B of research/fy/docs/LIVE_LETF.md, spec letf-live-1.0).

Config loader, paths (relocatable for tests, dry-runs and rehearsals), the injected clock, deadlines from livecal,
canonical JSON, sha helpers, atomic writes, the locked append of JSON lines, and the exit codes.

Research only: nothing here places, changes, reviews or cancels an order.
"""
from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

CODE = Path(__file__).resolve().parent                  # research/fy/code
REPO = CODE.parents[2]                                  # repository root
for _p in (str(CODE), str(REPO / "src"), str(REPO / "research" / "live"), str(REPO)):
    if _p not in sys.path:
        sys.path.append(_p)
sys.dont_write_bytecode = True                          # no caches next to imported modules (model 1's dirty scope)

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

CONFIG_PATH = CODE / "fyl_config.json"
NY = "America/New_York"

# exit codes of fyl_ctl.py (section 14)
DONE, RETRY, QUIET, STOP, LATE, HYGIENE = 0, 3, 10, 20, 30, 40


class FylStop(Exception):
    """Stops a command with an exit code and a one-line reason (status: quiet, stop, late or hygiene)."""

    def __init__(self, code: int, reason: str, status: str | None = None, **extra):
        super().__init__(reason)
        self.code, self.reason = code, reason
        self.status = status or {DONE: "done", RETRY: "retry", QUIET: "quiet", STOP: "stop", LATE: "late",
                                 HYGIENE: "stop"}.get(code, "stop")
        self.extra = extra


_CFG: dict | None = None


def cfg() -> dict:
    global _CFG
    if _CFG is None:
        _CFG = json.loads(CONFIG_PATH.read_text())
    return _CFG


# --------------------------------------------------------------------------- JSON, hashes, atomic files

def clean(obj):
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python, timestamps -> ISO strings, tuples -> lists."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return iso(obj) if obj.tzinfo is not None else str(obj.date()) if obj == obj.normalize() else obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if obj is pd.NaT:
        return None
    return obj


def canon_json(obj) -> str:
    """Canonical form (sorted keys, no spaces, ASCII, no NaN)."""
    return json.dumps(clean(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def pretty_json(obj) -> str:
    return json.dumps(clean(obj), sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False) + "\n"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha(path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path, data: bytes) -> str:
    """Temporary file in the same folder, flush, fsync, os.replace, fsync of the folder. Returns the sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:                                    # the old bytes stay; no temporary is left behind
            tmp.unlink()
        except OSError:
            pass
        raise
    _fsync_dir(path.parent)
    return sha256_bytes(data)


def atomic_write_text(path, text: str) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path, obj) -> str:
    return atomic_write_text(path, pretty_json(obj))


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def append_jsonl(path, obj) -> int:
    """One JSON line appended with O_APPEND under an exclusive flock, then fsync. Returns the new line's number
    (1-based)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(clean(obj), sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with open(path, "rb") as r:
            n = sum(1 for _ in r)
        os.write(fd, line)
        os.fsync(fd)
        return n + 1
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------- time

def utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def iso(t) -> str:
    return utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def compact(t) -> str:
    return utc(t).strftime("%Y%m%dT%H%M%SZ")


def ny(t) -> pd.Timestamp:
    return utc(t).tz_convert(NY)


def ny_hm(t) -> str:
    return ny(t).strftime("%H:%M")


def at_ny(day, hhmm: str) -> pd.Timestamp:
    """``day`` (a date) at New York clock time ``hhmm``, in UTC (daylight saving handled by the zone)."""
    return pd.Timestamp(f"{pd.Timestamp(day).date()} {hhmm}").tz_localize(NY).tz_convert("UTC")


def ds(d) -> str:
    return str(pd.Timestamp(d).date())


class Clock:
    """The injected clock. ``start`` pins the first reading; later readings advance with real elapsed time (so a
    test or a --now run still sees time pass). ``fn`` replaces the clock entirely."""

    def __init__(self, start=None, fn: Callable[[], pd.Timestamp] | None = None):
        self._fn = fn
        self._start = utc(start) if start is not None else None
        self._t0 = time.monotonic()

    def __call__(self) -> pd.Timestamp:
        if self._fn is not None:
            return utc(self._fn())
        if self._start is not None:
            return self._start + pd.Timedelta(seconds=time.monotonic() - self._t0)
        return pd.Timestamp.now(tz="UTC")


# --------------------------------------------------------------------------- calendar (livecal, read-only)

def livecal():
    import livecal as _lc                                # research/live/livecal.py, never edited here
    return _lc


def is_session(d) -> bool:
    return bool(livecal().is_session([pd.Timestamp(d)])[0])


def close_utc(d) -> pd.Timestamp:
    return utc(livecal().close_utc(pd.Timestamp(d)))


def open_utc(d) -> pd.Timestamp:
    return utc(livecal().open_utc(pd.Timestamp(d)))


def is_half_day(d) -> bool:
    return bool(livecal().is_half_day(pd.Timestamp(d)))


def sessions_from(first, n: int) -> list[str]:
    return [ds(x) for x in livecal().sessions_from(pd.Timestamp(first), n)]


def sessions_after(day, n: int) -> list[str]:
    return [ds(x) for x in livecal().sessions_after(pd.Timestamp(day), n)]


def sessions_before(day, n: int) -> list[str]:
    """The ``n`` live sessions strictly before ``day`` (oldest first). Valid from 2023 (livecal's tables)."""
    day = pd.Timestamp(day).normalize()
    span = int(n * 1.6) + 15
    while True:
        s = livecal().sessions_between(day - pd.Timedelta(days=span), day - pd.Timedelta(days=1))
        if len(s) >= n:
            return [ds(x) for x in s[-n:]]
        span *= 2


def session_before(day) -> str:
    return sessions_before(day, 1)[0]


def sessions_between(a, b) -> list[str]:
    return [ds(x) for x in livecal().sessions_between(pd.Timestamp(a), pd.Timestamp(b))]


def final(d, now) -> bool:
    return bool(livecal().final(pd.Timestamp(d), utc(now)))


def first_unfinal_day(now) -> str:
    """The first date a stored refresh must not include (model 1's calendar.end_exclusive_now rule): today (New York)
    while today's session is not final (its close plus the settle time), else tomorrow. A refresh run on a session
    day before its bars are final (a weekly run by hand) never stores that session's unfinished row (review R2)."""
    t = utc(now)
    today = ds(ny(t))
    done = is_session(today) and final(today, t)
    return ds(pd.Timestamp(today) + pd.Timedelta(days=1 if done else 0))


# --------------------------------------------------------------------------- Robinhood day bars: one rule for all

def _bar_num(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _bar_day(x) -> str | None:
    try:
        return str(pd.Timestamp(str(x)[:10]).date())
    except Exception:
        return None


def hist_symbol_problem(bars, start: str | None, end: str | None) -> tuple[str | None, int]:
    """The per-symbol rule of 13.3 step 5 for get_equity_historicals day bars: (the first problem or None, the number
    of real bars). Every bar begins at 00:00:00Z, dates strictly increase inside [start, end) (a missing bound is
    open), and every bar that is not interpolated has positive open, high, low and close in the regular session. A
    symbol with a problem is unused by every reader: fyl_rh's validation, the state (fyl_state) and the outcomes
    (fyl_resolve) apply this one function (review R1, R5)."""
    prev, good = None, 0
    for b in bars or []:
        if not isinstance(b, dict):
            return "bar is not an object", good
        ba = str(b.get("begins_at", ""))
        d = _bar_day(ba)
        if not ba.endswith("T00:00:00Z") or d is None or (prev is not None and d <= prev):
            return f"bar time {ba}", good
        if (start is not None and d < start) or (end is not None and d >= end):
            return f"bar {d} outside [{start}, {end or '9999-12-31'})", good
        prev = d
        if b.get("interpolated"):
            continue
        px = [_bar_num(b.get(k)) for k in ("open_price", "high_price", "low_price", "close_price")]
        if any(p is None or p <= 0 for p in px) or b.get("session", "reg") != "reg":
            return f"bar {d} prices or session", good
        good += 1
    return None, good


def calendar_horizon() -> pd.Timestamp:
    """The last day livecal's holiday and early-close tables cover (livecal._covered's bound)."""
    lc = livecal()
    return min(pd.Timestamp(lc.HALF_DAYS_COVER_THROUGH),
               pd.Timestamp(lc.calendar.NYSE_HOLIDAYS.max()) + pd.offsets.YearEnd(0)).normalize()


SESSIONS_FILE = CODE / "fyl_sessions.json"
SESSIONS_FIRST = "2026-11-30"


def sessions_doc() -> dict:
    """research/fy/code/fyl_sessions.json: livecal's sessions and half days from the first live day through the
    calendar horizon, for the watchdog (standard library only there). Deterministic: no time stamp."""
    last = calendar_horizon()
    lc = livecal()
    sess = sessions_between(SESSIONS_FIRST, last)
    half = sorted(ds(d) for d in lc.HALF_DAYS if pd.Timestamp(SESSIONS_FIRST) <= pd.Timestamp(d) <= last)
    return {"source": "research/live/livecal.py (is_session, HALF_DAYS); regenerate with "
                      "fyl_common.write_sessions_file() when livecal is extended",
            "first": SESSIONS_FIRST, "last": ds(last), "n_sessions": len(sess), "sessions": sess,
            "half_days": half}


def write_sessions_file(path=None) -> str:
    return atomic_write_json(path or SESSIONS_FILE, sessions_doc())


def calendar_frame(entry_session, n: int = 31) -> pd.DataFrame:
    """Schema C: k 0..30 (k = 0 is the entry), session, d (calendar days to the next session / 360, forward accrual),
    half_day."""
    s = sessions_from(entry_session, n + 1)
    days = [(pd.Timestamp(s[i + 1]) - pd.Timestamp(s[i])).days / 360.0 for i in range(n)]
    return pd.DataFrame({"k": np.arange(n, dtype=np.int64), "session": s[:n], "d": np.asarray(days, float),
                         "half_day": np.asarray([is_half_day(x) for x in s[:n]], bool)})


# --------------------------------------------------------------------------- deadlines

def deadlines(kind: str, T) -> dict[str, pd.Timestamp]:
    """am: fixed New York clock times; pm: offsets from livecal.close_utc(T); weekly: none binding."""
    t = cfg()["times"]
    if kind == "am":
        a = t["am"]
        return {"start": at_ny(T, a["start"]), "land": at_ny(T, a["land"]),
                "no_start_after": at_ny(T, a["no_start_after"]),
                "no_new_phase_after": at_ny(T, a["no_new_phase_after"]),
                "nothing_written_after": at_ny(T, a["nothing_written_after"]),
                "decision": at_ny(T, "15:25") if not is_half_day(T) else close_utc(T) - pd.Timedelta(minutes=35),
                "degrade_n10k_after": at_ny(T, a["degrade_n10k_after"]),
                "degrade_partial_after": at_ny(T, a["degrade_partial_after"])}
    if kind == "pm":
        c, o = close_utc(T), t["pm_offsets_min"]
        m = {k: c + pd.Timedelta(minutes=v) for k, v in o.items()}
        return {"start": m["start"], "land": m["land"], "decision": m["decision"],
                "no_start_after": m["no_start_after"], "no_new_phase_after": m["nothing_written_at"],
                "nothing_written_after": m["nothing_written_at"], "degrade_n10k_after": m["degrade_n10k_after"],
                "degrade_partial_after": m["degrade_partial_after"]}
    if kind == "weekly":
        far = at_ny(pd.Timestamp(T) + pd.Timedelta(days=1), "23:59")
        return {"start": at_ny(T, t["weekly"]["start"]), "no_start_after": far, "no_new_phase_after": far,
                "nothing_written_after": far}
    raise ValueError(kind)


def writable(kind: str, T, now) -> bool:
    """True while outputs may still be written (pm: strictly before close - 10 min; am: through 09:25)."""
    dl = deadlines(kind, T)["nothing_written_after"]
    return utc(now) < dl if kind == "pm" else utc(now) <= dl


# --------------------------------------------------------------------------- run ids

def make_run_id(T, kind: str, rerun: int = 0) -> str:
    base = f"{ds(T)}_{kind}"
    return base if not rerun else f"{base}_r{rerun}"


def parse_run_id(run_id: str) -> tuple[str, str, int]:
    parts = run_id.split("_")
    T, kind = parts[0], parts[1]
    n = int(parts[2][1:]) if len(parts) > 2 and parts[2].startswith("r") else 0
    pd.Timestamp(T)
    if kind not in ("am", "pm", "weekly"):
        raise ValueError(f"bad run id {run_id}")
    return T, kind, n


def base_run_id(run_id: str) -> str:
    T, kind, _ = parse_run_id(run_id)
    return make_run_id(T, kind)


# --------------------------------------------------------------------------- context

@dataclasses.dataclass
class Ctx:
    """Where a command reads and writes, and what it may touch. Live runs use the repository; tests, dry-runs and
    rehearsals relocate outputs (and, for tests and dry-runs, the data tree too)."""
    repo: Path
    raw: Path                       # data/raw/letf (bars, rates.parquet, vix.parquet, manifest.json)
    live: Path                      # data/raw/letf/live (runs, rh saves, yahoo, outcomes, lock)
    out: Path                       # outputs/fy
    state_log: Path                 # research/fy/results/live_state_reads.jsonl
    resolution_log: Path            # research/fy/results/live_resolution_reads.jsonl
    universe_csv: Path
    costs_csv: Path
    members_csv: Path
    finalists: Path
    params_paths: tuple             # (json, npz, sha) of the frozen parameter file
    mode: str = "live"              # live | rehearsal | dryrun | test
    git: bool = True
    yahoo: bool = True              # Yahoo requests allowed at all
    yahoo_apply: bool = True        # refreshed rows written into the data set (rehearsals only download)
    now: Callable[[], pd.Timestamp] = dataclasses.field(default_factory=Clock)
    sleep: Callable[[float], None] = time.sleep
    yf: Any = None                  # the yfinance module (a fake in tests and dry-runs)
    model: Any = None               # fy_model (or the test fake)
    scoring: Any = None             # fy_scoring (or the test fake)
    params: Any = None
    workers: int | None = None
    extra: dict = dataclasses.field(default_factory=dict)
    read_out: Path | None = None    # unused since A1 (P2): kept None; a rehearsal reads only its own tree

    @property
    def universe_dir(self) -> Path:
        """Where the weekly universe snapshots are read and written: <out>/universe. A rehearsal reads and writes its
        own (outputs/fy_rehearsal/fy/universe, built by a rehearsal weekly), never the live ones (A1, P2)."""
        return (self.read_out or self.out) / "universe"

    @property
    def runs_dir(self) -> Path:
        return self.live / "runs"

    def run_dir(self, run_id: str) -> Path:
        return self.live / "runs" / run_id

    @property
    def rh_dir(self) -> Path:
        return self.live / "rh"

    @property
    def outcomes_dir(self) -> Path:
        return self.live / "outcomes"

    @property
    def lock_path(self) -> Path:
        return self.live / "fy_run.lock"

    @property
    def bars(self) -> Path:
        return self.raw / "bars"

    @property
    def out_runs(self) -> Path:
        return self.out / "runs"

    def rel(self, p) -> str:
        """A path relative to the repository (or the world root) for logs and manifests; never an absolute path."""
        p = Path(p)
        for base in (self.repo, self.raw.parent.parent.parent):
            try:
                return str(p.resolve().relative_to(base.resolve()))
            except ValueError:
                continue
        return p.name

    def get_model(self):
        if self.model is None:
            import fy_model                              # part A
            self.model = fy_model
        return self.model

    def get_scoring(self):
        if self.scoring is None:
            import fy_scoring                            # part A
            self.scoring = fy_scoring
        return self.scoring

    def get_yf(self):
        if self.yf is None:
            import yfinance                              # only in /home/user/.venv-edge
            self.yf = yfinance
        return self.yf


def default_transcript(home=None, repo=None) -> Path | None:
    """The transcript when --transcript is not given: FYL_TRANSCRIPT, else the newest *.jsonl directly in this
    repository's Claude Code project folder (~/.claude/projects/<the repository path with every character other than
    a letter, digit or '-' as '-'>), else None. finish reads every *.jsonl of that folder and of its subagents
    folders modified since the run's plan (fyl_rh.transcript_files). The pick names the folder and also the run's own
    top-level thread (fyl_rh.run_threads: a non-allowlisted Robinhood tool there stops finish), so pass --transcript
    when the folder holds more than one session."""
    t = cfg()["transcript"]
    env = os.environ.get(t.get("env", "FYL_TRANSCRIPT"), "").strip()
    if env:
        return Path(env)
    slug = "".join(ch if (ch.isascii() and ch.isalnum()) or ch == "-" else "-" for ch in str(Path(repo or REPO)))
    proj = Path(home or Path.home()) / t["projects_dir"] / slug
    try:
        files = [p for p in proj.glob("*.jsonl") if p.is_file()]
        return max(files, key=lambda p: (p.stat().st_mtime, p.name)) if files else None
    except OSError:
        return None


def repo_ctx(mode: str = "live", now=None, **kw) -> Ctx:
    """The context of a real command: the repository's data tree; rehearsals write outputs/fy_rehearsal/ only (and
    take the shared run lock), and read their own universe snapshot there, never outputs/fy/ (A1, P2)."""
    p = cfg()["paths"]
    raw = REPO / p["raw"]
    live = REPO / p["live"]
    out = REPO / p["outputs"]
    state_log, resolution_log = REPO / p["state_log"], REPO / p["resolution_log"]
    read_out = None
    if mode == "rehearsal":                              # a rehearsal writes only outputs/fy_rehearsal/
        out = REPO / p["rehearsal"] / "fy"
        live = REPO / p["rehearsal"] / "live"
        state_log = REPO / p["rehearsal"] / "live_state_reads.jsonl"
        resolution_log = REPO / p["rehearsal"] / "live_resolution_reads.jsonl"
    ctx = Ctx(repo=REPO, raw=raw, live=live, out=out, state_log=state_log,
              resolution_log=resolution_log, universe_csv=REPO / p["universe_csv"],
              costs_csv=REPO / p["costs_csv"], members_csv=REPO / p["members_csv"], finalists=REPO / p["finalists"],
              params_paths=(REPO / p["params_json"], REPO / p["params_npz"], REPO / p["params_sha"]), mode=mode,
              git=(mode == "live"), yahoo=True, yahoo_apply=(mode == "live"),
              now=now if callable(now) else Clock(now), read_out=read_out)
    ctx.lock_path.parent.mkdir(parents=True, exist_ok=True)
    for k, v in kw.items():
        setattr(ctx, k, v)
    return ctx


def run_lock_path_for(ctx: Ctx) -> Path:
    """Rehearsals share the live lock so they never overlap a scheduled run."""
    if ctx.mode == "rehearsal":
        return REPO / cfg()["paths"]["live"] / "fy_run.lock"
    return ctx.lock_path


def fmt_float(x, nd: int):
    """Round for committed files; empty for NaN."""
    if x is None:
        return np.nan
    try:
        f = float(x)
    except (TypeError, ValueError):
        return np.nan
    if math.isnan(f) or math.isinf(f):
        return np.nan
    return round(f, nd)


def free_gb(path) -> float:
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 1e9
