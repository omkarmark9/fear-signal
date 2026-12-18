"""Part B, 19.2 "files": columns, order and types of every output; unique forecast ids; crash injection at each seal
step (roll forward or quarantine, nothing lost or doubled); append-only refusal on a changed byte; the ledger chain;
idempotent finish; reruns with supersedes; reruns after the deadline refused; the two-process lock; lease takeover;
the 80% seal floor; atomic writes (LIVE_LETF 9.1-9.7, 14)."""
from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
import textwrap
import types

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_files as FF
import fyl_run as RUN
import fyl_world as W

T = "2026-12-18"


# --------------------------------------------------------------------------- unit: staging, seal, crash recovery

def _rows(run_id, n=3):
    fc = pd.DataFrame([{c: "" for c in FF.FORECAST_COLUMNS} for _ in range(n)])
    fc["forecast_id"] = [f"{run_id}:F{i}:tp20_s15_h30" for i in range(n)]
    fc["run_id"] = run_id
    fc["p_tp_m"] = [0.1 * (i + 1) for i in range(n)]
    mk = pd.DataFrame([{c: "" for c in FF.MARKET_COLUMNS}])
    mk["run_id"] = run_id
    so = pd.DataFrame([{c: "" for c in FF.SELLOFF_COLUMNS}])
    so["session"], so["recorded_by"], so["vix_close"] = "2026-12-17", run_id, 18.5
    return {FF.FORECAST_LOG: fc, FF.MARKET_LOG: mk, FF.SELLOFF_LOG: so}


def _stage(ctx, run_id, ready=True):
    files = {f"{run_id}.csv": f"a,b\n1,{run_id}\n".encode(), f"{run_id}.run.json": b'{"x": 1}\n',
             f"{run_id}.msg.txt": b"line\n"}
    man = FF.stage(ctx, run_id, files, _rows(run_id), {"kind": "am"})
    if ready:
        FF.mark_ready(ctx, run_id)
    return man


def _count(ctx, name):
    p = ctx.out / name
    return len(FF.read_csv_text(p)) if p.exists() else 0


@pytest.mark.parametrize("step", ["a", "b1", "b", "c1", "c", "d"])
def test_crash_at_each_seal_step_rolls_forward_once(tmp_path, step):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    _stage(ctx, "2026-12-17_am")
    FF.seal(ctx, "2026-12-17_am")
    _stage(ctx, f"{T}_am")
    with pytest.raises(RuntimeError, match="injected crash"):
        FF.seal(ctx, f"{T}_am", crash_at=step)
    notes = FF.recover(ctx)
    assert notes == ([] if step == "d" else [f"{T}_am: rolled forward and sealed"])
    lines = FF.ledger_lines(ctx)
    assert [x["run_id"] for x in lines] == ["2026-12-17_am", f"{T}_am"]
    FF.verify_ledger_chain(ctx)
    assert _count(ctx, FF.FORECAST_LOG) == 6 and _count(ctx, FF.MARKET_LOG) == 2 and _count(ctx, FF.SELLOFF_LOG) == 2
    for name, sha in lines[-1]["files"].items():
        assert C.sha256_file(ctx.out_runs / name) == sha
    assert lines[-1]["log_sha256_after"] == C.sha256_file(ctx.out / FF.FORECAST_LOG)
    assert lines[-1]["logs_after"][FF.MARKET_LOG] == C.sha256_file(ctx.out / FF.MARKET_LOG)
    assert (ctx.run_dir(f"{T}_am") / "sealed.json").exists()
    # a second recovery and a second seal change nothing
    assert FF.recover(ctx) == []
    assert FF.seal(ctx, f"{T}_am") == lines[-1]
    assert len(FF.ledger_lines(ctx)) == 2 and _count(ctx, FF.FORECAST_LOG) == 6


def test_changed_staged_file_is_quarantined(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    _stage(ctx, f"{T}_am")
    p = FF.staging_dir(ctx, f"{T}_am") / f"{T}_am.csv"
    p.write_bytes(p.read_bytes().replace(b"1", b"2"))
    with pytest.raises(C.FylStop, match="quarantined"):
        FF.recover(ctx)
    q = list((ctx.live / "quarantine").glob(f"{T}_am_*"))
    assert len(q) == 1 and (q[0] / "staging" / "MANIFEST.json").exists() and (q[0] / "why.json").exists()
    assert not FF.staging_dir(ctx, f"{T}_am").exists()
    assert not (ctx.out / FF.LEDGER).exists() and not ctx.out_runs.exists()


def test_staged_but_not_ready_is_left_alone(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    _stage(ctx, f"{T}_am", ready=False)
    assert FF.recover(ctx) == []
    assert not (ctx.out / FF.LEDGER).exists()


def test_append_only_refusal_on_a_changed_byte(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    _stage(ctx, "2026-12-17_am")
    FF.seal(ctx, "2026-12-17_am")
    p = ctx.out / FF.FORECAST_LOG
    b = bytearray(p.read_bytes())
    i = b.rindex(b"0.1")
    b[i + 2:i + 3] = b"7"                                       # one byte of a sealed probability
    p.write_bytes(bytes(b))
    _stage(ctx, f"{T}_am")
    with pytest.raises(C.FylStop, match="append-only"):
        FF.seal(ctx, f"{T}_am")
    assert len(FF.ledger_lines(ctx)) == 1


def test_existing_id_identical_skipped_different_refused(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    rows = _rows("r1")[FF.FORECAST_LOG]
    a = FF.append_rows(ctx, FF.FORECAST_LOG, rows)
    assert a["added"] == 3
    b = FF.append_rows(ctx, FF.FORECAST_LOG, rows)
    assert b["added"] == 0 and b["skipped"] == 3 and b["sha_after"] == a["sha_after"]
    changed = rows.copy()
    changed.loc[0, "p_tp_m"] = 0.9
    with pytest.raises(C.FylStop, match="differs"):
        FF.append_rows(ctx, FF.FORECAST_LOG, changed)
    assert C.sha256_file(ctx.out / FF.FORECAST_LOG) == a["sha_after"]


def test_ledger_chain_and_missing_file(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny(T, "07:40"))
    for r in ("2026-12-16_am", "2026-12-17_am", f"{T}_am"):
        _stage(ctx, r)
        FF.seal(ctx, r)
    raw = [x for x in (ctx.out / FF.LEDGER).read_bytes().split(b"\n") if x]
    lines = [json.loads(x) for x in raw]
    assert lines[0]["prev"] is None
    assert lines[1]["prev"] == C.sha256_bytes(raw[0]) and lines[2]["prev"] == C.sha256_bytes(raw[1])
    assert set(lines[0]) >= {"run_id", "sealed_utc", "files", "log_rows", "log_sha256_after", "prev"}
    assert lines[0]["log_rows"] == ["2026-12-16_am:F0:tp20_s15_h30", "2026-12-16_am:F2:tp20_s15_h30"]
    # an edited ledger line breaks the chain
    bad = raw[:]
    bad[1] = bad[1].replace(b"2026-12-17_am.msg.txt", b"2026-12-17_am.msg.txx")
    (ctx.out / FF.LEDGER).write_bytes(b"\n".join(bad) + b"\n")
    with pytest.raises(C.FylStop, match="chain broken"):
        FF.verify_ledger_chain(ctx)
    (ctx.out / FF.LEDGER).write_bytes(b"\n".join(raw) + b"\n")
    (ctx.out_runs / f"{T}_am.msg.txt").unlink()
    with pytest.raises(C.FylStop, match="missing"):
        FF.recover(ctx)


def test_atomic_writes_leave_no_temporary_and_keep_old_bytes_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "x" / "f.csv"
    C.atomic_write_bytes(p, b"old\n")
    real = os.replace

    def boom(a, b):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        C.atomic_write_bytes(p, b"new\n")
    monkeypatch.setattr(os, "replace", real)
    assert p.read_bytes() == b"old\n"
    assert [x.name for x in p.parent.iterdir()] == ["f.csv"]
    n1 = C.append_jsonl(tmp_path / "l.jsonl", {"a": 1})
    n2 = C.append_jsonl(tmp_path / "l.jsonl", {"a": 2})
    assert (n1, n2) == (1, 2) and C.read_jsonl(tmp_path / "l.jsonl") == [{"a": 1}, {"a": 2}]


def test_two_process_lock(tmp_path):
    lock = tmp_path / "fy_run.lock"
    code = textwrap.dedent(f"""
        import fcntl, os, sys, time
        fd = os.open({str(lock)!r}, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.ftruncate(fd, 0); os.pwrite(fd, b"4242 pm finish\\n", 0)
        print("held", flush=True)
        sys.stdin.readline()
    """)
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        with pytest.raises(C.FylStop, match="locked by 4242 pm finish"):
            with FF.RunLock(lock, "am start"):
                pass
    finally:
        p.stdin.write("\n")
        p.stdin.flush()
        p.wait(10)
    with FF.RunLock(lock, "am start"):
        assert lock.read_text().split()[1:] == ["am", "start"]


def test_lease_takeover(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny("2026-12-17", "14:56"))
    FF.take_lease(ctx, "2026-12-17_pm", "forecast")
    ctx.now = C.Clock(fn=lambda: C.at_ny(T, "07:41"))
    FF.take_lease(ctx, f"{T}_am", "plan")                          # yesterday's lease expired long ago
    st = C.read_json(FF.state_path(ctx, "2026-12-17_pm"))
    assert st["lease"] is None and st["history"][-1]["event"] == "abandoned at phase forecast"
    ctx2 = W.bare_ctx(tmp_path, C.at_ny(T, "07:45"))
    with pytest.raises(C.FylStop, match="live lease"):
        FF.take_lease(ctx2, f"{T}_pm", "plan")
    FF.release(ctx, f"{T}_am", "sealed")
    FF.take_lease(ctx2, f"{T}_pm", "plan")


# --------------------------------------------------------------------------- integration on the synthetic world

@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("base"), T)


@pytest.fixture
def world(base, tmp_path):
    w = W.clone(base[0], tmp_path / "w")
    return w, W.make_ctx_factory(w)


def test_outputs_columns_order_types_and_unique_ids(world):
    w, mk = world
    a = W.am(w, mk, T)
    p = W.pm(w, mk, T)
    assert a["finish"]["exit"] == 0 and p["finish"]["exit"] == 0
    out = w.root / "outputs" / "fy"
    for rid in (f"{T}_am", f"{T}_pm"):
        wide = pd.read_csv(out / "runs" / f"{rid}.csv")
        assert list(wide.columns) == RUN.WIDE_COLUMNS
        assert wide["ticker"].is_unique and (wide["exit_id"] == "tp20_s15_h30").all()
        for c in RUN.PROB_COLS:
            if c in wide:
                v = wide[c].dropna()
                assert ((v >= 0) & (v <= 1)).all() and (v.round(4) == v).all(), c
    grid = pd.read_csv(out / "runs" / f"{T}_pm.grid.csv.gz")
    assert list(grid.columns) == RUN.GRID_COLUMNS
    assert not grid.duplicated(["ticker", "exit_id"]).any()
    singles = set(pd.read_csv(out / "runs" / f"{T}_pm.csv").query("model_group == 'single'")["ticker"])
    per = grid.groupby("ticker").size()
    assert all(per[t] == (55 if t in singles else 54) for t in per.index)
    assert (out / "runs" / f"{T}_pm.grid.csv.gz").stat().st_size <= 400_000
    assert not (out / "runs" / f"{T}_am.grid.csv.gz").exists()
    for name, cols in ((FF.FORECAST_LOG, FF.FORECAST_COLUMNS), (FF.MARKET_LOG, FF.MARKET_COLUMNS),
                       (FF.SELLOFF_LOG, FF.SELLOFF_COLUMNS), (FF.OPS_LOG, FF.OPS_COLUMNS)):
        assert (out / name).read_text().split("\n")[0] == ",".join(cols), name
    log = pd.read_csv(out / FF.FORECAST_LOG)
    assert log["forecast_id"].is_unique
    assert set(log["exit_id"]) == {"tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30"}
    assert (log["pair_rank"] == 1).all()
    assert len(log) == 2 * 3 * 14
    ok = log.dropna(subset=["p_tp_m"])
    s = ok[["p_tp_m", "p_stop_m", "p_time_m"]].sum(axis=1)
    assert np.allclose(s, 1.0, atol=3e-6)
    assert (log["sealed_utc"] != "").all() and log["run_file_sha8"].str.len().eq(8).all()
    man = json.loads((out / "runs" / f"{T}_pm.run.json").read_text())
    assert man["identity"]["run_id"] == f"{T}_pm" and man["hygiene"]["finalists_absent"] is True
    ledger = FF.ledger_lines(types.SimpleNamespace(out=out))
    assert [x["run_id"] for x in ledger] == [f"{T}_am", f"{T}_pm"]
    assert ledger[1]["files"][f"{T}_pm.csv"] == C.sha256_file(out / "runs" / f"{T}_pm.csv")


def test_idempotent_finish_and_start_after_seal(world):
    w, mk = world
    a = W.am(w, mk, T)
    assert a["finish"]["exit"] == 0
    ctx = a["ctx"]
    before = (w.root / "outputs/fy/ledger.jsonl").read_bytes()
    again = RUN.finish(ctx, "am", T, w.transcript())
    assert again["exit"] == 0 and again["reason"] == "already sealed"
    s = RUN.start(mk(C.at_ny(T, "07:50")), "am", T)
    assert s["exit"] == C.QUIET and s["reason"] == "already sealed and pushed"
    assert (w.root / "outputs/fy/ledger.jsonl").read_bytes() == before


def test_rerun_supersedes_and_refusals(world):
    w, mk0 = world

    def mk(now):                                  # Yahoo off: the run seals with a warning (a transient failure)
        c = mk0(now)
        c.yahoo = False
        return c
    a = W.am(w, mk, T)
    assert a["finish"]["exit"] == 0 and "yahoo_off" in a["finish"]["warnings"]
    ctx = mk(C.at_ny(T, "07:50"))
    s = RUN.start(ctx, "am", T, rerun="yahoo was off")
    assert s["status"] == "go" and s["run_id"] == f"{T}_am_r1"
    tr = w.answer_plan(ctx, s["run_id"], now=C.at_ny(T, "07:51"))
    ctx.now = C.Clock(start=C.at_ny(T, "07:53"))
    f = RUN.finish(ctx, "am", T, tr)
    assert f["exit"] == 0 and f["run_id"] == f"{T}_am_r1"
    log = pd.read_csv(w.root / "outputs/fy/letf_forecasts.csv", keep_default_na=False)
    r1 = log[log["run_id"] == f"{T}_am_r1"]
    assert len(r1) == 42
    assert (r1["supersedes"] == r1["forecast_id"].str.replace("_am_r1:", "_am:", regex=False)).all()
    # past the no-start time a rerun is refused (exit 30), and nothing is written
    with pytest.raises(C.FylStop) as e:
        RUN.start(mk(C.at_ny(T, "08:21")), "am", T, rerun="again")
    assert e.value.code == C.LATE and "rerun refused" in e.value.reason


def test_rerun_refused_after_a_clean_seal(world):
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == 0
    with pytest.raises(C.FylStop, match="sealed without a transient failure"):
        RUN.start(mk(C.at_ny(T, "07:50")), "am", T, rerun="no reason")


def test_seal_floor_stops_without_writing(world):
    w, mk0 = world
    import fyl_fake_model as F
    bad = {"NVDA", "COHR", "MU"}

    class Model(types.SimpleNamespace):
        pass

    def forecast(params, U, F_, cal, **kw):
        if set(U["underlying_key"]) & bad:
            raise RuntimeError("synthetic model failure")
        return F.model.forecast(params, U, F_, cal, **kw)

    def mk(now):
        c = mk0(now)
        c.model = Model(**{k: getattr(F.model, k) for k in dir(F.model) if not k.startswith("__")})
        c.model.forecast = forecast
        return c
    ctx = mk(C.at_ny(T, "07:31"))
    s = RUN.start(ctx, "am", T)
    tr = w.answer_plan(ctx, s["run_id"], now=C.at_ny(T, "07:33"))
    ctx.now = C.Clock(start=C.at_ny(T, "07:36"))
    with pytest.raises(C.FylStop) as e:
        RUN.finish(ctx, "am", T, tr)
    assert e.value.code == C.STOP and "10 of 14 pair leaders" in e.value.reason
    assert e.value.extra["run_id"] == f"{T}_am"
    assert not (w.root / "outputs/fy/ledger.jsonl").exists()
    assert not (w.root / "outputs/fy/runs").exists() or not any((w.root / "outputs/fy/runs").iterdir())
