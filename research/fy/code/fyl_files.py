"""Staging, seal, ledger, append-only logs, recovery, the run lock and the lease (LIVE_LETF 9.1-9.7, section 14).

Every output of a run is staged under data/raw/letf/live/runs/<run_id>/staging/ (temporary file, flush, fsync,
os.replace) with a staged manifest. seal: (a) re-hashes every staged file against the staged manifest, (b) os.replaces
each into outputs/fy/runs/, (c) appends the forecast log, the market log and the selloff log by the verified-prefix
atomic rewrite (the forecast log's sha256 must equal `log_sha256_after` of the last ledger line), (d) appends the
ledger line, which is the commit point, then (e) the ops row. A sealed file is never edited. A crash at any step is
recovered by the next command: staged files that match the staged manifest roll forward from (b); anything else goes
to quarantine and the command stops.

The ledger line carries, besides the keys of 9.7, `logs_after` (the sha256 of each appended log after the seal) so that
the market and selloff logs are chained like the forecast log (declared, additive).
"""
from __future__ import annotations

import fcntl
import io
import json
import os
import shutil
from pathlib import Path

import pandas as pd

import fyl_common as C

FORECAST_LOG, MARKET_LOG, SELLOFF_LOG = "letf_forecasts.csv", "market_log.csv", "selloff_log.csv"
SCORES_LOG, OPS_LOG, LEDGER = "letf_scores.csv", "ops_log.csv", "ledger.jsonl"

FORECAST_COLUMNS = ["forecast_id", "run_id", "kind", "entry_session", "sealed_utc", "ticker", "pair_id", "pair_rank",
                    "group", "underlying_key", "leverage", "exit_id", "tp", "stop", "max_hold", "hold_eff", "earn_cut",
                    "earn_react", "px_ref", "px_ref_src", "p_tp_m", "p_stop_m", "p_time_m", "p_tp_c", "p_stop_c",
                    "p_time_c", "e_xlr_m", "e_xlr_c", "r_q05_m", "r_q50_m", "r_q95_m", "informative", "model_version",
                    "param_hash", "cmp_version", "run_file_sha8", "supersedes", "flags"]
MARKET_COLUMNS = ["run_id", "kind", "entry_session", "written_utc", "vix", "vix_time", "vix_src", "vix_band",
                  "vix_ratio50", "selloff_state", "vix3m", "vix_vix3m", "vix3m_asof", "vxn", "vxn_asof", "rf",
                  "rf_date", "half_day", "n_funds", "n_pairs"]
SELLOFF_COLUMNS = ["session", "vix_close", "vix_ratio50", "selloff_day", "vix_src", "recorded_by", "recorded_utc",
                   "supersedes"]
SCORE_COLUMNS = ["score_id", "run_id", "kind", "entry_session", "record", "fallback_am", "late", "after_decision",
                 "scope", "n_logged", "n_scored", "n_void", "n_informative", "n_pairs", "model_mean", "comp_mean",
                 "d_run", "resolved_through", "sources", "n_bar_conflict", "n_split_in_window",
                 "n_distribution_in_window", "selloff_day", "episode_id", "cluster_id", "cluster_first", "eligible",
                 "ineligible_reason", "model_version", "scorer_version", "written_utc", "supersedes"]
OPS_COLUMNS = ["run_id", "kind", "command", "started_utc", "ended_utc", "exit_code", "phase_reached", "sealed_utc",
               "committed_utc", "pushed_utc", "degrade_steps", "n_warnings", "note"]
LOG_COLUMNS = {FORECAST_LOG: FORECAST_COLUMNS, MARKET_LOG: MARKET_COLUMNS, SELLOFF_LOG: SELLOFF_COLUMNS,
               SCORES_LOG: SCORE_COLUMNS, OPS_LOG: OPS_COLUMNS}
LOG_KEY = {FORECAST_LOG: ["forecast_id"], MARKET_LOG: ["run_id"], SELLOFF_LOG: ["session", "recorded_by"],
           SCORES_LOG: ["score_id"], OPS_LOG: None}
SEALED_LOGS = (FORECAST_LOG, MARKET_LOG, SELLOFF_LOG)


# --------------------------------------------------------------------------- CSV helpers

def csv_bytes(df: pd.DataFrame, columns: list[str], header: bool = True) -> bytes:
    if list(df.columns) != list(columns):
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns {missing}")
        df = df[columns]
    return df.to_csv(index=False, header=header, lineterminator="\n").encode("utf-8")


def read_csv_text(path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str, keep_default_na=False)


# --------------------------------------------------------------------------- ledger

def ledger_lines(ctx: C.Ctx) -> list[dict]:
    return C.read_jsonl(ctx.out / LEDGER)


def last_ledger(ctx: C.Ctx) -> dict | None:
    lines = ledger_lines(ctx)
    return lines[-1] if lines else None


def _last_line_sha(ctx: C.Ctx) -> str | None:
    p = ctx.out / LEDGER
    if not p.exists():
        return None
    raw = [x for x in p.read_bytes().split(b"\n") if x.strip()]
    return C.sha256_bytes(raw[-1]) if raw else None


def sealed_entry(ctx: C.Ctx, run_id: str) -> dict | None:
    for x in ledger_lines(ctx):
        if x["run_id"] == run_id:
            return x
    return None


def verify_ledger_chain(ctx: C.Ctx) -> None:
    p = ctx.out / LEDGER
    if not p.exists():
        return
    prev = None
    for raw in [x for x in p.read_bytes().split(b"\n") if x.strip()]:
        line = json.loads(raw)
        if line.get("prev") != prev:
            raise C.FylStop(C.STOP, f"ledger chain broken at {line.get('run_id')}")
        prev = C.sha256_bytes(raw)


# --------------------------------------------------------------------------- append-only logs (verified prefix)

def append_rows(ctx: C.Ctx, name: str, rows: pd.DataFrame, expect_sha: str | None = None,
                check_expect: bool = False) -> dict:
    """Append ``rows`` to outputs/fy/<name> as old bytes + new rows (atomic). An existing key with an identical row
    is skipped; with a different row it is refused (FylStop 20). With ``check_expect``, the file's sha256 must equal
    ``expect_sha`` (None = the file must be absent or empty). Returns {added, skipped, sha_after, first, last}."""
    cols = LOG_COLUMNS[name]
    p = ctx.out / name
    old = p.read_bytes() if p.exists() else b""
    if check_expect:
        cur = C.sha256_bytes(old) if old else None
        if cur != expect_sha:
            raise C.FylStop(C.STOP, f"{name}: sha256 {str(cur)[:12]} differs from the ledger's {str(expect_sha)[:12]}"
                                    " (append-only check)")
    header = (",".join(cols) + "\n").encode()
    if old and not old.startswith(header):
        raise C.FylStop(C.STOP, f"{name}: header differs from the specification")
    if old and not old.endswith(b"\n"):
        raise C.FylStop(C.STOP, f"{name}: torn last line")
    new = rows[cols].copy() if len(rows) else pd.DataFrame(columns=cols)
    body = csv_bytes(new, cols, header=False) if len(new) else b""
    have = read_csv_text(p) if old else pd.DataFrame(columns=cols)
    key = LOG_KEY[name]
    skipped = 0
    if key and len(have) and len(new):
        new_txt = pd.read_csv(io.BytesIO(header + body), dtype=str, keep_default_na=False)
        idx = {tuple(r[k] for k in key): r for r in have.to_dict("records")}
        keep = []
        for i, r in enumerate(new_txt.to_dict("records")):
            k = tuple(r[c] for c in key)
            if k in idx:
                if idx[k] != r:
                    raise C.FylStop(C.STOP, f"{name}: existing id {k} differs (refused)")
                skipped += 1
            else:
                keep.append(i)
        new = new.iloc[keep]
        body = csv_bytes(new, cols, header=False) if len(new) else b""
    if not body and old:
        return {"added": 0, "skipped": skipped, "sha_after": C.sha256_bytes(old), "first": None, "last": None,
                "block_sha256": None}
    data = (old if old else header) + body
    sha = C.atomic_write_bytes(p, data)
    first = last = None
    if len(new) and key:
        first = ":".join(str(x) for x in new.iloc[0][key]) if len(key) > 1 else str(new.iloc[0][key[0]])
        last = ":".join(str(x) for x in new.iloc[-1][key]) if len(key) > 1 else str(new.iloc[-1][key[0]])
    return {"added": int(len(new)), "skipped": skipped, "sha_after": sha, "first": first, "last": last,
            "block_sha256": C.sha256_bytes(body) if body else None}


# --------------------------------------------------------------------------- staging and seal

def staging_dir(ctx: C.Ctx, run_id: str) -> Path:
    return ctx.run_dir(run_id) / "staging"


def stage(ctx: C.Ctx, run_id: str, files: dict[str, bytes], appends: dict[str, pd.DataFrame], meta: dict) -> dict:
    """Write every output of the run under staging/ and the staged manifest (written last)."""
    d = staging_dir(ctx, run_id)
    d.mkdir(parents=True, exist_ok=True)
    man = {"run_id": run_id, "created_utc": C.iso(ctx.now()), "files": {}, "appends": {}, "meta": meta}
    for name, data in files.items():
        sha = C.atomic_write_bytes(d / name, data)
        man["files"][name] = {"sha256": sha, "bytes": len(data)}
    for name, df in appends.items():
        cols = LOG_COLUMNS[name]
        data = csv_bytes(df, cols, header=True)
        sha = C.atomic_write_bytes(d / f"append__{name}", data)
        man["appends"][name] = {"sha256": sha, "rows": int(len(df))}
    C.atomic_write_json(d / "MANIFEST.json", man)
    return man


def _check_staged(ctx: C.Ctx, run_id: str, man: dict) -> tuple[bool, list[str]]:
    """Every staged file is either in staging/ or already in outputs/fy/runs with the staged sha256."""
    d = staging_dir(ctx, run_id)
    bad = []
    for name, rec in man["files"].items():
        a, b = d / name, ctx.out_runs / name
        if a.exists() and C.sha256_file(a) == rec["sha256"]:
            continue
        if b.exists() and C.sha256_file(b) == rec["sha256"]:
            continue
        bad.append(name)
    for name, rec in man["appends"].items():
        a = d / f"append__{name}"
        if not (a.exists() and C.sha256_file(a) == rec["sha256"]):
            bad.append(f"append__{name}")
    return (not bad), bad


def _append_one(ctx: C.Ctx, run_id: str, man: dict, last: dict | None, name: str) -> dict:
    """Step (c) for one sealed log, checked against the last ledger line; a rewrite already done before a crash is
    recognised (the file is the expected prefix plus exactly this run's block) and not repeated."""
    d = staging_dir(ctx, run_id)
    p = ctx.out / name
    if last is None:
        expect = None
    elif name == FORECAST_LOG:
        expect = last.get("log_sha256_after")
    else:
        expect = (last.get("logs_after") or {}).get(name)
    rec = man["appends"].get(name)
    rows = pd.read_csv(d / f"append__{name}", dtype=str, keep_default_na=False) if rec else None
    cur_bytes = p.read_bytes() if p.exists() else b""
    cur = C.sha256_bytes(cur_bytes) if cur_bytes else None
    if rows is None or not len(rows):
        if cur != expect:
            raise C.FylStop(C.STOP, f"{name}: changed since the last seal (append-only check)")
        return {"added": 0, "skipped": 0, "sha_after": cur, "first": None, "last": None, "block_sha256": None}
    cols = LOG_COLUMNS[name]
    body = csv_bytes(rows, cols, header=False)
    header = (",".join(cols) + "\n").encode()
    if cur != expect and cur_bytes.endswith(body):
        prefix = cur_bytes[: len(cur_bytes) - len(body)]
        done = (bool(prefix) and C.sha256_bytes(prefix) == expect) or (expect is None and prefix in (b"", header))
        if done:
            key = LOG_KEY[name]
            return {"added": int(len(rows)), "skipped": 0, "sha_after": cur,
                    "first": ":".join(str(rows.iloc[0][k]) for k in key) if key else None,
                    "last": ":".join(str(rows.iloc[-1][k]) for k in key) if key else None,
                    "block_sha256": C.sha256_bytes(body)}
    return append_rows(ctx, name, rows, expect_sha=expect, check_expect=True)


def _untouched(ctx: C.Ctx, man: dict) -> bool:
    """Nothing of this staged run has reached outputs/fy: none of its files is in outputs/fy/runs and every sealed log
    still has the sha256 the last ledger line recorded (no block of this run appended)."""
    if any((ctx.out_runs / name).exists() for name in man["files"]):
        return False
    last = last_ledger(ctx)
    for name in SEALED_LOGS:
        p = ctx.out / name
        cur = C.sha256_bytes(p.read_bytes()) if p.exists() and p.stat().st_size else None
        if last is None:
            expect = None
        elif name == FORECAST_LOG:
            expect = last.get("log_sha256_after")
        else:
            expect = (last.get("logs_after") or {}).get(name)
        if cur != expect:
            return False
    return True


def _past_deadline(ctx: C.Ctx, run_id: str) -> str | None:
    """The run's nothing-written time when it has passed (am and pm runs), else None."""
    try:
        T, kind, _ = C.parse_run_id(run_id)
    except (ValueError, IndexError):
        return None
    if kind not in ("am", "pm"):
        return None
    if C.writable(kind, T, ctx.now()):
        return None
    return C.ny_hm(C.deadlines(kind, T)["nothing_written_after"])


def seal(ctx: C.Ctx, run_id: str, crash_at: str | None = None, enforce_deadline: bool = False) -> dict:
    """Seal a staged run (steps a-d of section 14). Returns the ledger line. ``crash_at`` (tests) raises after the
    named step: "a", "b1" (after the first file), "b", "c1" (after the first log), "c", "d".

    With ``enforce_deadline`` (every production caller: Run.go and recover) nothing is written at or after the run's
    nothing-written time (review R6): a run none of whose outputs has been written yet is refused (FylStop 30) just
    before the first write; a run a crash left half-sealed is completed, because the append-only chain needs its
    ledger line, and the ledger's sealed_utc records the late time."""
    done = sealed_entry(ctx, run_id)
    if done:
        return done
    d = staging_dir(ctx, run_id)
    man = C.read_json(d / "MANIFEST.json")
    if man is None:
        raise C.FylStop(C.STOP, f"{run_id}: nothing staged")
    verify_ledger_chain(ctx)
    if enforce_deadline:
        late = _past_deadline(ctx, run_id)
        if late and _untouched(ctx, man):
            raise C.FylStop(C.LATE, f"{run_id} not sealed: past its nothing-written time ({late} ET)")
    ok, bad = _check_staged(ctx, run_id, man)                       # (a)
    if not ok:
        quarantine(ctx, run_id, f"staged files differ from the staged manifest: {bad}")
    _crash(crash_at, "a")
    ctx.out_runs.mkdir(parents=True, exist_ok=True)
    for i, (name, rec) in enumerate(man["files"].items()):         # (b)
        src, dst = d / name, ctx.out_runs / name
        if dst.exists():
            if C.sha256_file(dst) != rec["sha256"]:
                raise C.FylStop(C.STOP, f"{name} exists in outputs/fy/runs with other content (sealed files are "
                                        "never edited)")
            continue
        os.replace(src, dst)
        C._fsync_dir(dst.parent)
        if i == 0:
            _crash(crash_at, "b1")
    _crash(crash_at, "b")
    last = last_ledger(ctx)
    logs = {}
    for i, name in enumerate(SEALED_LOGS):                         # (c), one log at a time
        logs[name] = _append_one(ctx, run_id, man, last, name)
        if i == 0:
            _crash(crash_at, "c1")
    _crash(crash_at, "c")
    sealed_utc = C.iso(ctx.now())
    fl = logs[FORECAST_LOG]
    line = {"run_id": run_id, "sealed_utc": sealed_utc,
            "files": {name: rec["sha256"] for name, rec in man["files"].items()},
            "log_rows": [fl.get("first"), fl.get("last")], "log_sha256_after": fl.get("sha_after"),
            "prev": _last_line_sha(ctx), "logs_after": {n: logs[n].get("sha_after") for n in SEALED_LOGS}}
    C.append_jsonl(ctx.out / LEDGER, line)                          # (d) the commit point
    _crash(crash_at, "d")
    C.atomic_write_json(ctx.run_dir(run_id) / "sealed.json", {"sealed_utc": sealed_utc, "ledger": line,
                                                              "appended": logs})
    return line


def _crash(crash_at, step):
    if crash_at == step:
        raise RuntimeError(f"injected crash after step {step}")


def quarantine(ctx: C.Ctx, run_id: str, why: str) -> None:
    q = ctx.live / "quarantine" / f"{run_id}_{C.compact(ctx.now())}"
    q.mkdir(parents=True, exist_ok=True)
    d = staging_dir(ctx, run_id)
    if d.exists():
        shutil.move(str(d), str(q / "staging"))
    C.atomic_write_json(q / "why.json", {"run_id": run_id, "why": why, "utc": C.iso(ctx.now())})
    raise C.FylStop(C.STOP, f"{run_id}: quarantined ({why})")


def recover(ctx: C.Ctx) -> list[str]:
    """At every command start: roll forward runs whose staged files match the staged manifest; quarantine anything
    else and stop; a ledger line whose files are missing stops."""
    notes = []
    verify_ledger_chain(ctx)
    for x in ledger_lines(ctx):
        for name, sha in x["files"].items():
            p = ctx.out_runs / name
            if not p.exists():
                raise C.FylStop(C.STOP, f"ledger line {x['run_id']}: {name} is missing from outputs/fy/runs")
    runs = ctx.runs_dir
    if not runs.exists():
        return notes
    for man_p in sorted(runs.glob("*/staging/MANIFEST.json")):
        run_id = man_p.parent.parent.name
        if sealed_entry(ctx, run_id):
            if not (ctx.run_dir(run_id) / "sealed.json").exists():
                C.atomic_write_json(ctx.run_dir(run_id) / "sealed.json", {"sealed_utc": sealed_entry(ctx, run_id)[
                    "sealed_utc"], "ledger": sealed_entry(ctx, run_id), "recovered": True})
            continue
        man = C.read_json(man_p)
        if not man.get("meta", {}).get("ready_to_seal"):
            continue                                                  # staged but never asked to seal
        ok, bad = _check_staged(ctx, run_id, man)
        if not ok:
            quarantine(ctx, run_id, f"recovery: staged files differ from the staged manifest: {bad}")
        try:
            seal(ctx, run_id, enforce_deadline=True)
        except C.FylStop as e:
            if e.code != C.LATE:
                raise
            shelve(ctx, run_id, e.reason)
            notes.append(f"{run_id}: past its nothing-written time; not sealed, staging moved to quarantine")
            continue
        notes.append(f"{run_id}: rolled forward and sealed")
    return notes


def shelve(ctx: C.Ctx, run_id: str, why: str) -> Path:
    """Move a staged run that may no longer be sealed out of staging (to data/raw/letf/live/quarantine/), without
    stopping: recovery then never sees it again (review R6)."""
    q = ctx.live / "quarantine" / f"{run_id}_{C.compact(ctx.now())}"
    q.mkdir(parents=True, exist_ok=True)
    d = staging_dir(ctx, run_id)
    if d.exists():
        shutil.move(str(d), str(q / "staging"))
    C.atomic_write_json(q / "why.json", {"run_id": run_id, "why": why, "utc": C.iso(ctx.now()), "stopped": False})
    return q


def mark_ready(ctx: C.Ctx, run_id: str) -> None:
    """The run decided to seal: recovery may roll it forward from here on."""
    p = staging_dir(ctx, run_id) / "MANIFEST.json"
    man = C.read_json(p)
    man.setdefault("meta", {})["ready_to_seal"] = True
    C.atomic_write_json(p, man)


# --------------------------------------------------------------------------- ops log (pending when past a deadline)

def ops_row(ctx: C.Ctx, row: dict, writable: bool) -> None:
    rd = ctx.run_dir(row.get("run_id") or "_none")
    if not writable:
        C.append_jsonl(rd / "ops_pending.jsonl", row)
        return
    flush_ops(ctx)
    append_rows(ctx, OPS_LOG, pd.DataFrame([{c: row.get(c, "") for c in OPS_COLUMNS}]))


def flush_ops(ctx: C.Ctx) -> int:
    n = 0
    if not ctx.runs_dir.exists():
        return 0
    for p in sorted(ctx.runs_dir.glob("*/ops_pending.jsonl")):
        rows = C.read_jsonl(p)
        if rows:
            append_rows(ctx, OPS_LOG, pd.DataFrame([{c: r.get(c, "") for c in OPS_COLUMNS} for r in rows]))
            n += len(rows)
        done = p.with_name("ops_flushed.jsonl")
        with open(done, "a") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        p.unlink()
    return n


# --------------------------------------------------------------------------- the run lock and the lease

class RunLock:
    """Exclusive non-blocking flock on data/raw/letf/live/fy_run.lock for the whole command."""

    def __init__(self, path: Path, command: str):
        self.path, self.command, self.fd = Path(path), command, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = ""
            try:
                holder = os.pread(fd, 200, 0).decode(errors="replace").strip()
            except OSError:
                pass
            os.close(fd)
            raise C.FylStop(C.STOP, f"locked by {holder or 'another process'}")
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()} {self.command}\n".encode(), 0)
        self.fd = fd
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
        return False


def state_path(ctx: C.Ctx, run_id: str) -> Path:
    return ctx.run_dir(run_id) / "state.json"


def take_lease(ctx: C.Ctx, run_id: str, phase: str) -> list[str]:
    """Stop on another run's live lease; take over an expired one (recorded as abandoned). Returns notes."""
    now = C.utc(ctx.now())
    notes = []
    if ctx.runs_dir.exists():
        for p in ctx.runs_dir.glob("*/state.json"):
            other = p.parent.name
            if other == run_id:
                continue
            st = C.read_json(p, {}) or {}
            lease = st.get("lease")
            if not lease:
                continue
            if C.utc(lease["expiry"]) > now:
                raise C.FylStop(C.STOP, f"run {other} holds a live lease (phase {lease.get('phase')}, until "
                                        f"{C.ny_hm(lease['expiry'])} ET)")
            st.setdefault("history", []).append({"utc": C.iso(now), "event": f"abandoned at phase {lease.get('phase')}",
                                                 "taken_over_by": run_id})
            st["lease"] = None
            C.atomic_write_json(p, st)
            notes.append(f"{other}: lease expired, abandoned at phase {lease.get('phase')}")
    set_phase(ctx, run_id, phase, new=True)
    return notes


def set_phase(ctx: C.Ctx, run_id: str, phase: str, new: bool = False) -> None:
    p = state_path(ctx, run_id)
    st = C.read_json(p, {}) or {}
    now = C.utc(ctx.now())
    lease = st.get("lease") or {}
    if new or not lease:
        lease = {"owner": run_id, "start": C.iso(now),
                 "expiry": C.iso(now + pd.Timedelta(minutes=C.cfg()["times"]["lease_minutes"]))}
    lease["phase"] = phase
    st["lease"] = lease
    st.setdefault("phases", []).append({"phase": phase, "utc": C.iso(now)})
    C.atomic_write_json(p, st)


def release(ctx: C.Ctx, run_id: str, outcome: str) -> None:
    p = state_path(ctx, run_id)
    st = C.read_json(p, {}) or {}
    st["lease"] = None
    st.setdefault("history", []).append({"utc": C.iso(ctx.now()), "event": outcome})
    C.atomic_write_json(p, st)
