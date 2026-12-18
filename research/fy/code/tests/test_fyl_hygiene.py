"""The ten hygiene proofs (LIVE_LETF section 3 and 12; D3 2.6; test list 19.2 "hygiene").

 1. tripwire: two synthetic worlds, one whose data files also hold every bar through 2027-03-31; an am and a pm on
    2026-12-18, the weekly build of 2026-12-19 and a score on 2027-04-01 make no guarded call (so none past DEV_END),
    never pass live_forward, never grow a holdout log, never create FINALISTS.json and never touch the repository's
    own read logs;
 2. the import graph of 12.4 (AST);
 3. the raw-read lint: which module names which raw path (AST) and which module opened which file at run time;
 4. caps: 2,000 sessions in, exactly 1,260 read and logged; beyond a cap raises and logs nothing; every logged read
    within its cap;
 5. one log line per read call, each file entry with its true first and last dates, row count and sha8; every file
    a state or outcome read opened is in its log; no state read reaches the entry session;
 6. output whitelist: every committed file is a declared kind with its declared header; no forbidden fragment in any
    column name or JSON key; the am snapshot (never committed) holds scalars only;
 7. canary returns planted in the world appear in no committed file, message or command output;
 8. no look-ahead: bars after the cutoff change no forecast, log row or message;
 9. guard.check_window's signature and meaning, DEV_END and HO_END pinned;
10. fyl_resolve refuses entries on or before 2026-11-27 and rows not due, before it reads anything.
"""
from __future__ import annotations

import ast
import functools
import gzip
import inspect
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_files as FF
import fyl_resolve as RS
import fyl_run as RUN
import fyl_state as S
import fyl_universe as UV
import fyl_world as W
import guard
import letf_data

T = "2026-12-18"
SAT = "2026-12-19"
FUTURE = "2027-03-31"
SCORE_AT = C.at_ny("2027-04-01", "09:00")
CODE = C.CODE
REPO = C.REPO
HY = C.cfg()["hygiene"]
CAPS = C.cfg()["caps"]
SIG = ("(end, *, purpose: 'str' = '', start=None, finalists_path: 'str | None' = None, "
       "log_path: 'str | None' = None, live_forward: 'bool' = False) -> 'dict'")
FORBIDDEN = ["pnl", "cagr", "sharpe", "hit_rate", "win", "equity", "cum_ret", "perf", "realized"]
EXACT_ONLY = {"win"}                    # "window" is not a win; every other fragment also bans its longer forms

_READ_PARQUET, _READ_CSV = pd.read_parquet, pd.read_csv
_READ_TEXT, _READ_BYTES = Path.read_text, Path.read_bytes


# --------------------------------------------------------------------------- recorders

def _who(frame) -> str:
    """The innermost runner or model module on the stack (fyl_common's helpers count for their caller)."""
    f = frame
    while f is not None:
        m = f.f_globals.get("__name__", "")
        if m.startswith(("fyl_", "fy_")) and m != "fyl_common":
            return m
        f = f.f_back
    return "harness"


def _lines(p) -> list[bytes]:
    try:
        with open(p, "rb") as fh:
            return fh.read().splitlines()
    except FileNotFoundError:
        return []


class Rec:
    """Every guarded call, every letf_data call, every file opened under a world and every Reader call."""

    def __init__(self, roots: dict[str, Path]):
        self.roots = {k: Path(v).resolve() for k, v in roots.items()}
        self.guard: list = []
        self.letf: list = []
        self.reads: list = []           # (world, rel, reader module, function)
        self.calls: list = []           # Reader calls
        self.problems: list = []        # log entries that disagree with the file as it was at the call
        self.res_lines: list = []       # (world, lines added by one fyl_resolve Log.line call)

    def where(self, p):
        if not isinstance(p, (str, Path)):
            return None
        try:
            p = Path(p).resolve()
        except (OSError, RuntimeError):
            return None
        for name, r in self.roots.items():
            try:
                return name, p.relative_to(r).as_posix()
            except ValueError:
                continue
        return None

    def note(self, fn, path, frame):
        w = self.where(path)
        if w is not None:
            self.reads.append((w[0], w[1], _who(frame), fn))

    def wrap_call(self, sink, name, f):
        @functools.wraps(f)
        def w(*a, **k):
            sink.append((name, a, k, _who(sys._getframe(1))))
            return f(*a, **k)
        return w

    def install(self, mp):
        rec = self

        def read_parquet(path, *a, **k):
            rec.note("read_parquet", path, sys._getframe(1))
            return _READ_PARQUET(path, *a, **k)

        def read_csv(path, *a, **k):
            rec.note("read_csv", path, sys._getframe(1))
            return _READ_CSV(path, *a, **k)

        def read_text(self_, *a, **k):
            rec.note("read_text", self_, sys._getframe(1))
            return _READ_TEXT(self_, *a, **k)

        def read_bytes(self_):
            rec.note("read_bytes", self_, sys._getframe(1))
            return _READ_BYTES(self_)

        mp.setattr(pd, "read_parquet", read_parquet)
        mp.setattr(pd, "read_csv", read_csv)
        mp.setattr(Path, "read_text", read_text)
        mp.setattr(Path, "read_bytes", read_bytes)
        for name in ("check_window", "window_allowed", "holdout_unlocked"):
            mp.setattr(guard, name, self.wrap_call(self.guard, name, getattr(guard, name)))
        for name, f in list(vars(letf_data).items()):
            if inspect.isfunction(f) and f.__module__ == letf_data.__name__:
                mp.setattr(letf_data, name, self.wrap_call(self.letf, name, f))
        for method in ("bars", "table", "docs", "csvs"):
            mp.setattr(S.Reader, method, self.wrap_reader(method, getattr(S.Reader, method)))
        line = RS.Log.line

        def log_line(self_, files):
            n0 = len(_lines(self_.ctx.resolution_log))
            out = line(self_, files)
            rec.res_lines.append((rec.where(self_.ctx.repo)[0], len(_lines(self_.ctx.resolution_log)) - n0))
            return out
        mp.setattr(RS.Log, "line", log_line)

    def wrap_reader(self, method, fn):
        rec = self
        sig = inspect.signature(fn)

        def wrapped(self_, *a, **k):
            args = sig.bind(self_, *a, **k)
            args.apply_defaults()
            args = dict(args.arguments)
            n0 = len(_lines(self_.ctx.state_log))
            out = fn(self_, *a, **k)
            ls = _lines(self_.ctx.state_log)
            last = json.loads(ls[-1]) if len(ls) > n0 else None
            rec.calls.append({"world": rec.where(self_.ctx.repo)[0], "run_id": self_.run_id, "method": method,
                              "purpose": args["purpose"], "added": len(ls) - n0, "n": args.get("n"),
                              "cap_key": args.get("cap_key"), "line": last})
            if last is not None:
                rec.check(self_, method, args, last)
            return out
        return wrapped

    def check(self, rd, method, args, line):
        """The log line against an independent reading of the same files at the same moment."""
        if (line["reader"], line["run_id"], line["purpose"]) != ("fyl_state", rd.run_id, args["purpose"]):
            self.problems.append(("header", args["purpose"], line))
        got = {f[0]: f for f in line["files"]}

        def entry(p, df):
            return [rd.ctx.rel(p), C.ds(df["date"].iloc[0]) if len(df) else None,
                    C.ds(df["date"].iloc[-1]) if len(df) else None, int(len(df)), C.sha256_file(p)[:8]]

        def frame(p, before, n):
            df = _READ_PARQUET(p)
            df["date"] = pd.to_datetime(df["date"])
            if before is not None:
                df = df[df["date"] < pd.Timestamp(before)]
            if "close" in df:
                df = df.dropna(subset=["close"])
            return df.sort_values("date").tail(int(n))

        if method == "bars":
            for s in dict.fromkeys(args["symbols"]):
                p = rd.ctx.bars / f"{s}.parquet"
                rel = rd.ctx.rel(p)
                if not p.exists():
                    if rel in got:
                        self.problems.append(("bars: a missing file logged", rel))
                    continue
                want = entry(p, frame(p, args["before"], args["n"]))
                if got.get(rel) != want:
                    self.problems.append(("bars", args["purpose"], want, got.get(rel)))
        elif method == "table":
            p = Path(args["path"])
            want = entry(p, frame(p, args["before"], args["cap"]))
            if got.get(want[0]) != want:
                self.problems.append(("table", args["purpose"], want, got.get(want[0])))
        elif method == "docs":
            for p in map(Path, args["paths"]):
                rel = rd.ctx.rel(p)
                if not p.exists():
                    continue
                if rel not in got or got[rel][4] != C.sha256_file(p)[:8]:
                    self.problems.append(("docs: not logged", rel))
                    continue
                with open(p, "rb") as fh:
                    text = fh.read().decode()
                if '"get_equity_historicals"' in text or '"get_index_historicals"' in text:
                    days = re.findall(r'"begins_at"\s*:\s*"(\d{4}-\d{2}-\d{2})', text)
                    if got[rel][1:3] != [min(days), max(days)]:
                        self.problems.append(("docs dates", rel, got[rel], min(days), max(days)))
        elif method == "csvs":
            for p in map(Path, args["paths"]):
                rel = rd.ctx.rel(p)
                if p.exists() and (rel not in got or got[rel][3] != len(_READ_CSV(p))):
                    self.problems.append(("csvs", rel, got.get(rel)))


REAL_RES = CODE.parent / "results"
REAL_LOCKS = (REAL_RES / "FINALISTS.json", REAL_RES / "holdout_reads.log", Path(guard.RESULTS) / "holdout_reads.log")
REAL_READ_LOGS = (REAL_RES / "live_state_reads.jsonl", REAL_RES / "live_resolution_reads.jsonl")


def _real_state() -> dict:
    """The repository's own lock files (existence, size, sha256) and read logs (their bytes: another process, such
    as a production run, may append to them while the suite runs, so they are compared as prefixes)."""
    out = {str(p): (p.stat().st_size, C.sha256_file(p)) if p.exists() else None for p in REAL_LOCKS}
    out.update({str(p): (p.read_bytes() if p.exists() else b"") for p in REAL_READ_LOGS})
    return out


def _extend(w: W.World, through: str) -> None:
    """Append the world's rows dated T..through to every stored data file; the stored rows stay byte for byte."""
    raw = w.root / "data" / "raw" / "letf"
    cut = pd.Timestamp(T)
    for p in sorted((raw / "bars").glob("*.parquet")):
        old = _READ_PARQUET(p)
        new = w.yahoo_view(p.stem, through)
        add = new[new["date"] >= cut]
        if len(add):
            C.atomic_write_bytes(p, W._parquet_bytes(pd.concat([old, add[old.columns]], ignore_index=True)))
    irx = w.yahoo_view("^IRX", through)
    irx = irx[irx["date"] >= cut]
    rates = _READ_PARQUET(raw / "rates.parquet")
    add = pd.DataFrame({"date": irx["date"], "rf": irx["close"] / 100.0, "source": "yahoo:^IRX"})
    C.atomic_write_bytes(raw / "rates.parquet", W._parquet_bytes(pd.concat([rates, add], ignore_index=True)))
    v, v3, vn = (w.yahoo_view(s, through) for s in ("^VIX", "^VIX3M", "^VXN"))
    m = v["date"] >= cut
    add = pd.DataFrame({"date": v["date"][m].to_numpy(), "vix": v["close"][m].to_numpy(), "vix_src": "yahoo:^VIX",
                        "vix3m": v3["close"][m].to_numpy(), "vix3m_src": "yahoo:^VIX3M",
                        "vxn": vn["close"][m].to_numpy(), "vxn_src": "yahoo:^VXN"})
    vix = _READ_PARQUET(raw / "vix.parquet")
    vix = pd.concat([vix, add[vix.columns]], ignore_index=True)
    C.atomic_write_bytes(raw / "vix.parquet", W._parquet_bytes(vix))


def _weekly(w: W.World, mk, saturday: str) -> dict:
    ctx = mk(C.at_ny(saturday, "12:41"))
    st = RUN.weekly_start(ctx, saturday)
    out = {"start": st}
    if st["exit"] == C.DONE and st["status"] == "go":
        tr = w.answer_plan(mk(C.at_ny(saturday, "12:43")), st["run_id"], now=C.at_ny(saturday, "12:43"))
        out["finish"] = RUN.weekly_finish(mk(C.at_ny(saturday, "12:46")), saturday, tr)
    return out


@pytest.fixture(scope="module")
def trip(tmp_path_factory):
    root = tmp_path_factory.mktemp("hyg")
    rec = Rec({"base": root / "base", "fut": root / "fut"})
    real0 = _real_state()
    gdir = root / "guard"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(guard, "FINALISTS_PATH", str(gdir / "FINALISTS.json"))
        mp.setattr(guard, "HOLDOUT_LOG", str(gdir / "holdout_reads.log"))
        rec.install(mp)
        appended = []                                   # every log line this process appends, by path
        append0 = C.append_jsonl

        def append_jsonl(path, obj):
            appended.append(str(Path(path).resolve()))
            return append0(path, obj)
        mp.setattr(C, "append_jsonl", append_jsonl)
        base, mk = W.prepare(root / "base", T)
        fut = W.clone(base, root / "fut")
        skip = {"base": 0, "fut": len(_state_lines(fut))}
        _extend(fut, FUTURE)
        mkf0 = W.make_ctx_factory(fut)

        def mkf(now):                                   # Yahoo also "knows" the bars after the cutoff
            c = mkf0(now)
            c.yf = fut.fake_yf(FUTURE, clock=c.now)
            return c
        out = {}
        for name, w, m in (("base", base, mk), ("fut", fut, mkf)):
            a, p = W.am(w, m, T), W.pm(w, m, T)
            out[name] = {"am_start": a["start"], "am": a.get("finish"), "pm_start": p["start"],
                         "pm": p.get("finish")}
        out["fut"]["weekly"] = _weekly(fut, mkf, SAT)
        out["fut"]["score"] = RUN.score(mkf(SCORE_AT))
    return {"root": root, "base": base, "fut": fut, "rec": rec, "out": out, "real0": real0,
            "real1": _real_state(), "gdir": gdir, "skip": skip, "appended": appended}


def _state_lines(w: W.World) -> list[dict]:
    return C.read_jsonl(w.root / "research" / "fy" / "results" / "live_state_reads.jsonl")


def _res_lines(w: W.World) -> list[dict]:
    return C.read_jsonl(w.root / "research" / "fy" / "results" / "live_resolution_reads.jsonl")


# --------------------------------------------------------------------------- 1. the tripwire

def test_the_recorders_see_what_they_watch(tmp_path):
    rec = Rec({"w": tmp_path})
    p = tmp_path / "data" / "raw" / "letf" / "bars" / "X.parquet"
    p.parent.mkdir(parents=True)
    pd.DataFrame({"date": pd.to_datetime(["2026-12-17"]), "close": [1.0]}).to_parquet(p)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(guard, "HOLDOUT_LOG", str(tmp_path / "h.log"))
        rec.install(mp)
        guard.check_window("2018-12-31")
        letf_data.bar_path("QQQ")
        pd.read_parquet(p)
        assert RUN.guard_self_check()["ok"]                  # the wrapper keeps the pinned signature
    assert [g[0] for g in rec.guard] == ["check_window"] and [x[0] for x in rec.letf] == ["bar_path"]
    assert rec.reads == [("w", "data/raw/letf/bars/X.parquet", "harness", "read_parquet")]
    assert not hasattr(guard.check_window, "__wrapped__")


def test_runs_complete_on_both_worlds(trip):
    for name in ("base", "fut"):
        o = trip["out"][name]
        for k in ("am_start", "pm_start"):
            assert (o[k]["exit"], o[k]["status"]) == (C.DONE, "go"), (name, k, o[k])
        for k in ("am", "pm"):
            assert (o[k]["exit"], o[k]["status"]) == (C.DONE, "done"), (name, k, o[k])
    wk = trip["out"]["fut"]["weekly"]
    assert wk["start"]["status"] == "go" and wk["finish"]["status"] == "done", wk
    sc = trip["out"]["fut"]["score"]
    assert sc["status"] == "done" and sc["n_resolved"] > 0 and sc["n_scores"] > 0, sc


def test_tripwire_no_guarded_call_no_live_forward_no_holdout_log_no_finalists(trip):
    rec = trip["rec"]
    dev_end = pd.Timestamp("2018-12-31")
    for name, a, k, who in rec.guard:                       # none at all is expected; never one past DEV_END
        assert pd.Timestamp(a[0] if a else k["end"]) <= dev_end, (name, a, k, who)
        assert not k.get("live_forward"), (name, a, k, who)
    assert rec.guard == [], f"guarded calls during live runs: {[(g[0], g[3]) for g in rec.guard]}"
    assert rec.letf == [], f"letf_data called during live runs: {sorted({x[0] for x in rec.letf})}"
    assert not (trip["gdir"] / "holdout_reads.log").exists()
    assert not (trip["gdir"] / "FINALISTS.json").exists()
    for w in (trip["base"], trip["fut"]):
        assert not (w.root / "research" / "fy" / "results" / "FINALISTS.json").exists()
        assert not list(w.root.rglob("holdout_reads.log"))
    for p in REAL_LOCKS:                                     # the repository's own lock and holdout logs untouched
        assert trip["real1"][str(p)] == trip["real0"][str(p)], p
    for p in REAL_READ_LOGS:                                 # its read logs: nothing appended by these runs
        assert trip["real1"][str(p)].startswith(trip["real0"][str(p)]), p
    real = {str(p.resolve()) for p in REAL_READ_LOGS}
    assert trip["appended"] and not real & set(trip["appended"])
    roots = (str(trip["base"].root.resolve()), str(trip["fut"].root.resolve()))
    assert all(a.startswith(roots) for a in trip["appended"]), sorted(set(trip["appended"]))[:5]
    assert guard.check_window.__module__ == "guard" and not hasattr(guard.check_window, "__wrapped__")


# --------------------------------------------------------------------------- 2. the import graph (12.4)

def _imports(path: Path) -> list[tuple[str, list[str]]]:
    out = []
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out += [(a.name, []) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.append((n.module, [a.name for a in n.names]))
    return out


def _modules() -> dict[str, Path]:
    return {p.stem: p for p in sorted(CODE.glob("*.py"))}


def test_import_graph():
    mods = _modules()
    graph = {m: _imports(p) for m, p in mods.items()}
    importers = {}
    for m, imps in graph.items():
        for name, _ in imps:
            importers.setdefault(name.split(".")[0], set()).add(m)
    assert importers.get("fyl_state", set()) <= {"fyl_run", "fyl_universe"}
    assert importers.get("fyl_resolve", set()) <= {"fyl_score"}
    for m in mods:                                          # part A never imports the runner
        if m.startswith("fy_"):
            assert not [n for n, _ in graph[m] if n.startswith("fyl_")], m
    allowed_letf = {"fyl_state": {"BAR_COLS"}, "fyl_resolve": {"BAR_COLS"},
                    "fyl_yahoo": {"BAR_COLS", "frame_from_yahoo"}}
    model1 = {p.stem for p in (REPO / "research" / "live").glob("*.py")} - {"guard"}
    for m, imps in graph.items():
        if not m.startswith("fyl_"):
            continue
        for name, names in imps:
            top = name.split(".")[0]
            if top == "letf_data":
                assert names and set(names) <= allowed_letf.get(m, set()), (m, names)
            assert top != "letf_engine" and not top.startswith(("thesis_", "theory_")), (m, name)
            if top in model1:
                assert (m, top) == ("fyl_common", "livecal"), (m, name)
            if top == "fearsignal":
                assert (m, name, names) == ("fyl_universe", "fearsignal", ["universe"]), (m, name, names)
            if top == "guard":
                assert m == "fyl_run", m


GUARDED = {"check_window", "window_allowed", "holdout_unlocked", "load_bars", "load_synth", "load_rates", "load_vix",
           "load_underlying", "underlying_frame", "track_fund", "master_sessions", "build_synth_one"}


def test_no_runner_module_calls_a_guarded_loader_or_check_window():
    for m, p in _modules().items():
        if not m.startswith("fyl_"):
            continue
        tree = ast.parse(p.read_text())
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for n in ast.walk(tree):
            name = n.attr if isinstance(n, ast.Attribute) else (n.id if isinstance(n, ast.Name) else None)
            if name in GUARDED:
                par = parents.get(n)
                ok = (m == "fyl_run" and name == "check_window" and isinstance(n, ast.Attribute)
                      and isinstance(n.value, ast.Name) and n.value.id == "guard" and isinstance(par, ast.Call)
                      and ast.unparse(par.func) == "inspect.signature")
                assert ok, f"{m}:{n.lineno} names {name}"
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "guard":
                assert m == "fyl_run" and n.attr in {"check_window", "DEV_END", "HO_END"}, (m, n.attr, n.lineno)
            if isinstance(n, ast.keyword) and n.arg == "live_forward":
                raise AssertionError(f"{m}:{n.value.lineno} passes live_forward")
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert "outputs/live" not in n.value, (m, n.lineno)


# --------------------------------------------------------------------------- 3. the raw-read lint

RAW_ATTRS = {"raw", "live", "bars", "rh_dir", "outcomes_dir", "runs_dir", "run_dir", "lock_path"}
ALLOWED_ATTRS = {
    "fyl_state": {"bars", "raw", "live", "rh_dir", "run_dir"},          # the forecast-only state read
    "fyl_resolve": {"bars", "rh_dir", "outcomes_dir"},                 # the outcome read
    "fyl_yahoo": {"bars", "raw", "live"},                              # its own refresh
    "fyl_rh": {"rh_dir", "run_dir"},                                   # its own saves
    "fyl_score": {"outcomes_dir"},                                     # the outcome store
    "fyl_run": {"bars", "raw", "live", "runs_dir", "run_dir"},         # see the next test
    "fyl_files": {"live", "runs_dir", "run_dir"},                      # runs/<run_id>/ and quarantine
    "fyl_plan": {"run_dir"},
    "fyl_common": {"raw", "live", "lock_path"},                        # the Ctx properties themselves
}
READERS_OF_TABLES = {"fyl_state", "fyl_resolve", "fyl_score", "fyl_yahoo"}


def _enclosing(tree):
    out = {}

    def visit(node, fn):
        for c in ast.iter_child_nodes(node):
            name = c.name if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            out[c] = name
            visit(c, name)
    visit(tree, None)
    return out


def test_raw_read_lint_static():
    for m, p in _modules().items():
        if not m.startswith("fyl_") or m == "fyl_world":                 # fyl_world builds the synthetic tree
            continue
        tree = ast.parse(p.read_text())
        fn_of = _enclosing(tree)
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in RAW_ATTRS}
        assert used <= ALLOWED_ATTRS.get(m, set()), (m, used - ALLOWED_ATTRS.get(m, set()))
        calls = {(n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None))
                 for n in ast.walk(tree) if isinstance(n, ast.Call)}
        if calls & {"read_parquet", "ParquetFile", "read_table"}:
            assert m in READERS_OF_TABLES, m
        if m == "fyl_run":                  # the data set: an existence check only; live: disk space and a path
            for n in ast.walk(tree):
                if isinstance(n, ast.Attribute) and n.attr in ("bars", "raw"):
                    assert fn_of[n] == "checks", (n.attr, n.lineno, fn_of[n])
                if isinstance(n, ast.Attribute) and n.attr == "live":
                    assert fn_of[n] in {"checks", "_ops_report", "_pm_state"}, (n.lineno, fn_of[n])
        if m in ("fyl_ctl", "fyl_files", "fyl_run", "fyl_git", "fyl_hook", "fyl_message", "fyl_plan", "fyl_universe",
                 "fyl_score"):
            text = p.read_text()
            assert '"bars"' not in text and "'bars'" not in text, m


ALLOWED_READERS = {                      # 12.4, by what is read under data/raw/letf
    "market": {"fyl_state", "fyl_resolve", "fyl_yahoo"},
    "rh": {"fyl_state", "fyl_resolve", "fyl_rh"},
    "outcomes": {"fyl_resolve", "fyl_score"},
    "yahoo": {"fyl_state", "fyl_yahoo"},
    "runs": {"fyl_run", "fyl_files", "fyl_ctl", "fyl_rh", "fyl_plan", "fyl_state"},
    "manifest": {"fyl_yahoo"},
    "lock": {"fyl_run", "fyl_files"},
}


def _kind(rel: str) -> str | None:
    if not rel.startswith("data/raw/letf/"):
        return None
    r = rel[len("data/raw/letf/"):]
    if r.startswith("bars/") or r in ("rates.parquet", "vix.parquet"):
        return "market"
    for k in ("rh", "outcomes", "yahoo", "runs"):
        if r.startswith(f"live/{k}/"):
            return k
    if r == "manifest.json":
        return "manifest"
    if r == "live/fy_run.lock":
        return "lock"
    return "other"


def test_raw_reads_at_run_time(trip):
    seen = {}
    for world, rel, who, fn in trip["rec"].reads:
        k = _kind(rel)
        if k is None or who in ("harness", "fyl_world"):
            continue
        seen.setdefault((k, who), set()).add(rel)
        assert k != "other", (world, rel, who, fn)
        assert who in ALLOWED_READERS[k], (world, rel, who, fn)
        if k == "runs" and who == "fyl_state":
            assert rel.endswith("_am/state_snapshot.json"), rel
    assert {"market", "rh", "outcomes", "runs"} <= {k for k, _ in seen}     # the proof saw real reads


# --------------------------------------------------------------------------- 4. caps

def test_caps_2000_in_exactly_1260_read_and_logged_and_beyond_raises(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    days = C.sessions_before(T, 2000)
    df = pd.DataFrame({"date": pd.to_datetime(days), "open": 1.0, "high": 1.0, "low": 1.0,
                       "close": 1.0 + np.arange(2000), "adj_close": 1.0, "volume": 1.0, "dividend": 0.0, "split": 1.0})
    ctx.bars.mkdir(parents=True)
    df.to_parquet(ctx.bars / "QQQ.parquet", index=False)
    rd = S.Reader(ctx, f"{T}_am")
    got = rd.bars("u_hist", ["QQQ"], CAPS["u_hist"], "u_hist", T, ["close"])["QQQ"]
    assert len(got) == 1260 and C.ds(got["date"].iloc[0]) == days[-1260] and C.ds(got["date"].iloc[-1]) == days[-1]
    (line,) = C.read_jsonl(ctx.state_log)
    assert line["cap_sessions"] == 1260 and line["files"][0][1:4] == [days[-1260], days[-1], 1260]
    for purpose, n in (("u_hist", 1261), ("f_state", 64), ("universe", 64)):
        with pytest.raises(S.CapError):
            rd.bars(purpose, ["QQQ"], n, purpose, T, ["close"])
    assert len(C.read_jsonl(ctx.state_log)) == 1             # a refused read reads and logs nothing
    assert CAPS == {"u_hist": 1260, "f_state": 63, "rates": 10, "vix": 60, "rh_hist": 100, "universe": 63}


CAP_OF = {"u_hist": "u_hist", "f_state": "f_state", "rates": "rates", "vix": "vix", "rh_hist": "rh_hist",
          "rh_index_hist": "rh_hist", "universe": "universe"}


def test_every_logged_read_within_its_cap(trip):
    n_u = 0
    for w in (trip["base"], trip["fut"]):
        for line in _state_lines(w):
            if line["reader"] != "fyl_state":
                continue
            cap = line["cap_sessions"]
            if line["purpose"] in CAP_OF and cap is not None:
                assert cap == CAPS[CAP_OF[line["purpose"]]], line
            for f in line["files"]:
                if cap is not None:
                    assert f[3] <= cap, (line["purpose"], f)
                if line["purpose"] == "u_hist":
                    n_u += 1
                    assert f[3] == 1260, f                  # every proxy holds about 1,900 sessions before T
    assert n_u >= 10
    for c in trip["rec"].calls:                              # the runs ask for exactly the caps
        if c["method"] == "bars":
            assert c["n"] == CAPS[c["cap_key"]], c


# --------------------------------------------------------------------------- 5. the read log

def test_one_line_per_read_call_with_true_dates(trip):
    rec = trip["rec"]
    assert rec.problems == []
    assert rec.calls and all(c["added"] == 1 for c in rec.calls), [c for c in rec.calls if c["added"] != 1][:3]
    for name in ("base", "fut"):
        w = trip[name]
        n_calls = sum(1 for c in rec.calls if c["world"] == name)
        own = _state_lines(w)[trip["skip"][name]:]           # the clone inherited the base world's earlier lines
        assert n_calls == sum(1 for x in own if x["reader"] == "fyl_state")
        res = [n for wn, n in rec.res_lines if wn == name]
        assert all(n == 1 for n in res) and len(res) == len(_res_lines(w))
    assert len(_res_lines(trip["fut"])) >= 2 and len(_res_lines(trip["base"])) == 0
    for x in _state_lines(trip["fut"]) + _res_lines(trip["fut"]):
        assert set(x) == {"utc", "run_id", "reader", "code_sha", "purpose", "cap_sessions", "files"}, x
        assert x["utc"].endswith("Z") and len(x["code_sha"]) == 8
        for f in x["files"]:
            assert len(f) == 5 and not Path(f[0]).is_absolute() and len(f[4]) == 8, f


def test_every_opened_file_is_in_its_log(trip):
    logged = {}
    for name in ("base", "fut"):
        w = trip[name]
        logged[(name, "fyl_state")] = {f[0] for x in _state_lines(w) if x["reader"] == "fyl_state" for f in x["files"]}
        logged[(name, "fyl_resolve")] = {f[0] for x in _res_lines(w) for f in x["files"]}
    n = 0
    for world, rel, who, fn in trip["rec"].reads:
        if who == "fyl_state" or (who == "fyl_resolve" and _kind(rel) != "outcomes"):
            n += 1
            assert rel in logged[(world, who)], (world, who, rel, fn)
    assert n > 50


def test_no_state_read_reaches_the_entry_session(trip):
    """State through T-1 for the runs on T (quotes and the am snapshot carry T itself); the weekly build reads
    through the Friday; outcome reads start after 2026-11-27, on or after the entry session."""
    series = {"u_hist", "f_state", "rates", "vix", "rh_hist", "rh_index_hist"}
    n = 0
    for x in _state_lines(trip["fut"]):
        if x["reader"] != "fyl_state":
            continue
        rid = x["run_id"]
        if rid.startswith(f"{T}_") and x["purpose"] in series:
            for f in x["files"]:
                n += 1
                assert f[2] is None or f[2] < T, (rid, x["purpose"], f)
        if rid == f"{SAT}_weekly" and x["purpose"] == "universe":
            for f in x["files"]:
                if f[0].startswith("data/raw/letf/bars/"):
                    assert f[2] is None or f[2] <= T, (rid, f)
    assert n > 20
    for x in _res_lines(trip["fut"]):
        for f in x["files"]:
            assert f[1] is None or (f[1] > "2026-11-27" and f[1] >= T), f


# --------------------------------------------------------------------------- 6. whitelist and forbidden fragments

KINDS = [
    (r"runs/\d{4}-\d{2}-\d{2}_(am|pm)(_r\d+)?\.csv", "wide"),
    (r"runs/\d{4}-\d{2}-\d{2}_pm(_r\d+)?\.grid\.csv\.gz", "grid"),
    (r"runs/\d{4}-\d{2}-\d{2}_(am|pm)(_r\d+)?\.run\.json", "json"),
    (r"runs/\d{4}-\d{2}-\d{2}_(am|pm)(_r\d+)?\.msg\.txt", "msg"),
    (r"(letf_forecasts|market_log|selloff_log|letf_scores|ops_log)\.csv", "log"),
    (r"ledger\.jsonl", "jsonl"),
    (r"promotion\.json", "json"),
    (r"universe/\d{4}-\d{2}-\d{2}\.csv", "universe"),
    (r"universe/\d{4}-\d{2}-\d{2}\.json", "json"),
    (r"ops/\d{4}-\d{2}-\d{2}\.json", "json"),
]


def _tokens(name) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name)).lower()
    return [t for t in re.split(r"[^a-z0-9]+", s) if t]


def _hits(name) -> list[str]:
    toks, out = _tokens(name), []
    for frag in FORBIDDEN:
        parts = frag.split("_")
        for i in range(len(toks) - len(parts) + 1):
            seg = toks[i:i + len(parts)]
            head = seg[:-1] == parts[:-1]
            tail = seg[-1] == parts[-1] or (parts[-1] not in EXACT_ONLY and seg[-1].startswith(parts[-1]))
            if head and tail:
                out.append(frag)
    return out


def test_forbidden_fragment_check_itself():
    assert FORBIDDEN == HY["forbidden_fragments"]
    for bad in ("pnl", "trade_pnl", "cagr_5y", "sharpe", "SharpeRatio", "hit_rate", "hit_rates", "win", "win_rate",
                "equity_curve", "cum_ret", "cum_return", "perf", "performance", "realized", "realized_ret"):
        assert _hits(bad), bad
    for ok in ("window", "windows", "hit", "rate", "return", "cum", "earn_window", "p_tp_m", "e_xlr_m", "wins_tp"):
        assert not _hits(ok), ok


def _keys(x, out):
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(str(k))
            _keys(v, out)
    elif isinstance(x, list):
        for v in x:
            _keys(v, out)
    return out


def _header(p: Path) -> list[str]:
    b = p.read_bytes()
    if p.suffix == ".gz":
        b = gzip.decompress(b)
    return b.decode().split("\n", 1)[0].split(",")


def test_output_whitelist_headers_and_forbidden_fragments(trip):
    names, keys = set(), set()
    kinds_seen = set()
    for w in (trip["base"], trip["fut"]):
        out = w.root / "outputs" / "fy"
        for p in sorted(x for x in out.rglob("*") if x.is_file()):
            rel = p.relative_to(out).as_posix()
            kind = next((k for pat, k in KINDS if re.fullmatch(pat, rel)), None)
            assert kind is not None, f"undeclared committed file {rel}"
            kinds_seen.add(kind)
            if kind == "wide":
                assert _header(p) == RUN.WIDE_COLUMNS, rel
            elif kind == "grid":
                assert _header(p) == RUN.GRID_COLUMNS, rel
            elif kind == "log":
                assert _header(p) == FF.LOG_COLUMNS[p.name], rel
            elif kind == "universe":
                assert _header(p) == UV.COLUMNS, rel
            elif kind == "json":
                _keys(json.loads(p.read_text()), keys)
            elif kind == "jsonl":
                for x in C.read_jsonl(p):
                    _keys(x, keys)
            if kind in ("wide", "grid", "log", "universe"):
                names |= set(_header(p))
        for x in _state_lines(w) + _res_lines(w):
            _keys(x, keys)
    assert kinds_seen == {"wide", "grid", "json", "msg", "log", "jsonl", "universe"}
    assert (trip["fut"].root / "outputs" / "fy" / "letf_scores.csv").exists()
    assert (trip["fut"].root / "outputs" / "fy" / "ops" / f"{SAT}.json").exists()
    paths = {k for k in keys if "/" in k}                   # provenance maps keyed by input file (sha256 per file)
    assert all(re.fullmatch(r"[\w.\-/]+\.(py|json|csv|parquet|npz|sha256|gz)", k) for k in paths), paths
    bad = {n: _hits(n) for n in names | (keys - paths) if _hits(n)}
    assert bad == {}


SNAP_KEYS = {"T", "asof", "created_utc", "earnings", "funds", "market", "no_rh", "rf", "rf_date", "rf_stale", "run_id",
             "selloff_rows", "skipped", "spec", "underlyings", "warnings"}
SNAP_U = {"U", "agree", "earn", "error", "n_used", "overlap", "params_src", "proxy", "src_last", "start_rule",
          "u_close", "u_close_date", "u_dd252", "u_trend200"}
SNAP_F = {"dists", "flags", "key", "last_close", "last_close_date", "leverage", "splits", "src", "suspect_jump",
          "u_proxy"}
SNAP_E = {"earn_status", "flags", "next", "react_date", "react_k", "react_today", "src", "timing", "verified"}


def _lists(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _lists(v, f"{path}/{k}")
    elif isinstance(x, list):
        yield path, x
        for i, v in enumerate(x):
            yield from _lists(v, f"{path}[{i}]")


def test_am_snapshot_holds_scalars_only(trip):
    for w in (trip["base"], trip["fut"]):
        snap = C.read_json(w.root / "data" / "raw" / "letf" / "live" / "runs" / f"{T}_am" / "state_snapshot.json")
        assert set(snap) == SNAP_KEYS
        assert snap["underlyings"] and all(set(u) == SNAP_U for u in snap["underlyings"].values())
        assert snap["funds"] and all(set(f) == SNAP_F for f in snap["funds"].values())
        assert all(set(e) == SNAP_E for e in snap["earnings"].values())
        for u in snap["underlyings"].values():
            assert set(u["U"]) <= set(W_U_COLUMNS()) and not any(isinstance(v, (list, dict)) for v in u["U"].values())
        for path, lst in _lists(snap):
            nums = [v for v in lst if isinstance(v, (int, float)) and not isinstance(v, bool)]
            assert len(lst) <= 10 and len(nums) <= 2, (path, len(lst))
        assert len(snap["selloff_rows"]) == 10
        assert all(set(r) == {"session", "vix_close", "vix_ratio50", "selloff_day", "vix_src"}
                   for r in snap["selloff_rows"])


def W_U_COLUMNS():
    import fyl_fake_model as F
    import fy_model as M
    return set(F.U_COLUMNS) | set(M.U_COLUMNS)


# --------------------------------------------------------------------------- 7. canary

def _canary_values(w: W.World) -> dict[str, float]:
    vals = {}
    for sym, (day, planted) in W.CANARY.items():
        y = w.yahoo_view(sym, C.session_before(T))
        c, d = y["close"].to_numpy(), y["dividend"].to_numpy()
        tr = (c[1:] + d[1:]) / c[:-1]
        days = [C.ds(x) for x in y["date"].iloc[1:]]
        r1 = float(tr[days.index(day)] - 1.0)
        assert abs(r1 - planted) < (1e-9 if sym == "QQQ" else 1e-3), (sym, r1, planted)   # the plant is there
        vals[f"{sym} {day}"] = r1
        for n in (21, 63, 252):
            vals[f"{sym} {n}"] = float(np.prod(tr[-n:]) - 1.0)
            vals[f"{sym} {n} price"] = float(c[-1] / c[-1 - n] - 1.0)
    return vals


def _forms(v: float) -> set[str]:
    lv = math.log1p(v)
    return {f"{v:.5f}", f"{v:.6f}", f"{v:.7f}", f"{100 * v:.3f}%", f"{100 * v:.4f}", f"{lv:.5f}", f"{lv:.6f}"}


def _texts(trip) -> dict[str, str]:
    out = {}
    for name in ("base", "fut"):
        w = trip[name]
        for p in sorted(x for x in (w.root / "outputs" / "fy").rglob("*") if x.is_file()):
            b = p.read_bytes()
            out[f"{name}:{p.relative_to(w.root)}"] = (gzip.decompress(b) if p.suffix == ".gz" else b).decode()
        for p in (w.root / "research" / "fy" / "results").glob("live_*_reads.jsonl"):
            out[f"{name}:{p.relative_to(w.root)}"] = p.read_text()
        out[f"{name}:command output"] = json.dumps(trip["out"][name], default=str)
    return out


def _scan(vals: dict[str, float], texts: dict[str, str]) -> list[tuple]:
    found = []
    for label, v in vals.items():
        for form in _forms(v):
            pat = re.compile(r"(?<![0-9.])" + re.escape(form) + r"(?![0-9])")
            found += [(label, form, k) for k, t in texts.items() if pat.search(t)]
    return found


def test_canary_returns_appear_nowhere(trip):
    vals = _canary_values(trip["base"])
    texts = _texts(trip)
    assert any(k.endswith(".msg.txt") for k in texts) and any(k.endswith(".grid.csv.gz") for k in texts)
    assert _scan(vals, texts) == []


def test_the_canary_scan_finds_a_planted_leak(trip):
    vals = _canary_values(trip["base"])
    q, s = vals[f"QQQ {W.CANARY['QQQ'][0]}"], vals["SOXL 21"]
    texts = {"wide": f"ticker,u_ret_1d\nQLD,{q:.5f}\n", "msg": f"SOXL 21-session {100 * s:.3f}% then",
             "clean": f"p_tp_m,{q:.4f}\n{q:.5f}9\n"}
    found = {(k, lab) for lab, _, k in _scan(vals, texts)}
    assert {k for k, _ in found} == {"wide", "msg"}              # a 4-decimal or longer number is no hit
    assert {("wide", f"QQQ {W.CANARY['QQQ'][0]}"), ("msg", "SOXL 21")} <= found


# --------------------------------------------------------------------------- 8. no look-ahead

def _csv(p: Path) -> pd.DataFrame:
    b = p.read_bytes()
    if p.suffix == ".gz":
        b = gzip.decompress(b)
    return pd.read_csv(io.BytesIO(b), dtype=str, keep_default_na=False)


def _drop(df: pd.DataFrame, extra=()) -> pd.DataFrame:
    return df[[c for c in df.columns if not c.endswith("_utc") and c not in extra]].reset_index(drop=True)


def _msg(p: Path) -> str:
    t = re.sub(r"sha256 [0-9a-f]{8}", "sha256 x", p.read_text())
    return re.sub(r"sealed \d\d:\d\d ET", "sealed x", t)


def test_bars_after_the_cutoff_change_nothing(trip):
    a, b = (trip[n].root / "outputs" / "fy" for n in ("base", "fut"))
    for name in (f"runs/{T}_am.csv", f"runs/{T}_pm.csv", f"runs/{T}_pm.grid.csv.gz", "market_log.csv",
                 "selloff_log.csv"):
        x, y = _csv(a / name), _csv(b / name)
        if name == "market_log.csv":
            y = y[y["run_id"].isin(x["run_id"])]
        if name == "selloff_log.csv":
            y = y[y["recorded_by"].isin(x["recorded_by"])]
        pd.testing.assert_frame_equal(_drop(x), _drop(y), obj=name)
    x, y = _csv(a / "letf_forecasts.csv"), _csv(b / "letf_forecasts.csv")
    assert len(x) > 50
    pd.testing.assert_frame_equal(_drop(x, ("run_file_sha8",)), _drop(y, ("run_file_sha8",)), obj="letf_forecasts")
    for k in ("am", "pm"):
        assert _msg(a / "runs" / f"{T}_{k}.msg.txt") == _msg(b / "runs" / f"{T}_{k}.msg.txt")
    sa, sb = (C.read_json(trip[n].root / "data" / "raw" / "letf" / "live" / "runs" / f"{T}_am" / "state_snapshot.json")
              for n in ("base", "fut"))
    for k in ("underlyings", "funds", "earnings", "market", "selloff_rows", "rf", "rf_date", "skipped"):
        assert sa[k] == sb[k], k


# --------------------------------------------------------------------------- 9. the guard pinned

def test_check_window_signature_and_windows_pinned(tmp_path):
    assert str(inspect.signature(guard.check_window)) == SIG == HY["check_window_signature"]
    assert guard.DEV_END == pd.Timestamp("2018-12-31") and guard.HO_END == pd.Timestamp("2026-11-27")
    assert (HY["dev_end"], HY["ho_end"]) == ("2018-12-31", "2026-11-27")
    assert RUN.guard_self_check()["ok"]
    fin, log = str(tmp_path / "FINALISTS.json"), str(tmp_path / "holdout_reads.log")
    assert guard.check_window("2018-12-31", finalists_path=fin, log_path=log)["window"] == "DEV"
    for end, kw in (("2019-01-02", {}), ("2026-11-27", {}), ("2026-12-01", {}), ("2026-12-01", {"live_forward": True})):
        with pytest.raises(guard.HoldoutLocked):
            guard.check_window(end, finalists_path=fin, log_path=log, **kw)
    assert not Path(log).exists() and not Path(fin).exists()


# --------------------------------------------------------------------------- 10. resolver refusals

def test_resolver_refuses_before_reading(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny("2026-12-21", "09:00"))
    row = {"forecast_id": "x", "run_id": "r", "ticker": "QLD", "entry_session": "2026-11-27", "hold_eff": 30,
           "group": "broad", "tp": 0.1, "stop": 0.15, "max_hold": 30}
    for entry, msg in (("2026-11-27", "on or before 2026-11-27"), ("2026-11-02", "on or before 2026-11-27"),
                       ("2026-12-21", "not due")):
        rows = pd.DataFrame([dict(row, entry_session=entry)])
        with pytest.raises(RS.Refused, match=msg):
            RS.resolve(ctx, rows, now=C.at_ny("2026-12-21", "09:00"))
        with pytest.raises(RS.Refused):
            RS.check_rows(rows, C.at_ny("2026-12-21", "09:00"))
    assert not ctx.resolution_log.exists() and not ctx.outcomes_dir.exists()
    RS.check_rows(pd.DataFrame([dict(row, entry_session="2026-11-30")]), C.at_ny("2026-12-21", "09:00"))
    assert RS.HO_END == "2026-11-27"
