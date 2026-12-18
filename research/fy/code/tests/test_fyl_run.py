"""Part B, 19.2 "deadlines" (and the degrade ladder of section 15): a pm at 15:36 writes nothing; compute crossing
15:50 stops before writing; an am at 08:21 is a quiet one-line stop; 2026-12-24 (12:15, 12:35, 12:50; the 14:53
start); 2026-12-25 quiet; UTC times on 2027-03-15 and 2027-11-08 (LIVE_LETF 5.1-5.3, 15)."""
from __future__ import annotations

import io
import json

import pandas as pd
import pytest

import fyl_common as C
import fyl_ctl as CTL
import fyl_files as FF
import fyl_run as RUN
import fyl_world as W

T = "2026-12-18"


def et(d, hm):
    return C.at_ny(d, hm)


class Manual:
    """A clock the test moves by hand."""

    def __init__(self, t):
        self.t = C.utc(t)

    def __call__(self):
        return self.t


# --------------------------------------------------------------------------- the deadline table

def _hm(x):
    return C.ny_hm(x)


def test_deadlines_full_day_half_day_and_am():
    pm = C.deadlines("pm", T)
    assert {k: _hm(v) for k, v in pm.items()} == {
        "start": "14:53", "land": "15:15", "decision": "15:25", "no_start_after": "15:35",
        "no_new_phase_after": "15:50", "nothing_written_after": "15:50", "degrade_n10k_after": "15:13",
        "degrade_partial_after": "15:20"}
    hd = C.deadlines("pm", "2026-12-24")
    assert (_hm(hd["start"]), _hm(hd["land"]), _hm(hd["decision"]), _hm(hd["no_start_after"]),
            _hm(hd["nothing_written_after"]), _hm(hd["degrade_n10k_after"]), _hm(hd["degrade_partial_after"])) == \
        ("11:53", "12:15", "12:25", "12:35", "12:50", "12:13", "12:20")
    am = C.deadlines("am", T)
    assert (_hm(am["start"]), _hm(am["land"]), _hm(am["no_start_after"]), _hm(am["no_new_phase_after"]),
            _hm(am["nothing_written_after"])) == ("07:31", "08:15", "08:20", "08:25", "09:25")
    assert C.writable("pm", T, et(T, "15:49")) and not C.writable("pm", T, et(T, "15:50"))
    assert C.writable("am", T, et(T, "09:25")) and not C.writable("am", T, et(T, "09:26"))


@pytest.mark.parametrize("day,am_utc,pm_utc,close_utc", [
    ("2027-03-15", "2027-03-15T11:31:00Z", "2027-03-15T18:53:00Z", "2027-03-15T20:00:00Z"),   # EDT from 03-14
    ("2027-11-08", "2027-11-08T12:31:00Z", "2027-11-08T19:53:00Z", "2027-11-08T21:00:00Z"),   # EST from 11-07
    ("2026-12-24", "2026-12-24T12:31:00Z", "2026-12-24T16:53:00Z", "2026-12-24T18:00:00Z"),   # half day
])
def test_utc_times_across_daylight_saving(day, am_utc, pm_utc, close_utc):
    assert C.iso(C.deadlines("am", day)["start"]) == am_utc
    assert C.iso(C.deadlines("pm", day)["start"]) == pm_utc
    assert C.iso(C.close_utc(day)) == close_utc


def test_run_ids():
    assert C.make_run_id(T, "pm") == "2026-12-18_pm" and C.make_run_id(T, "am", 2) == "2026-12-18_am_r2"
    assert C.parse_run_id("2026-12-18_am_r2") == ("2026-12-18", "am", 2)
    assert C.base_run_id("2026-12-18_pm_r1") == "2026-12-18_pm"


# --------------------------------------------------------------------------- runs on the synthetic world

@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("base"), T)


@pytest.fixture
def world(base, tmp_path):
    w = W.clone(base[0], tmp_path / "w")
    return w, W.make_ctx_factory(w)


def _nothing_for(w, run_id):
    runs = w.root / "outputs" / "fy" / "runs"
    return not runs.exists() or not any(p.name.startswith(run_id) for p in runs.iterdir())


def test_pm_at_1536_writes_nothing(world):
    w, mk = world
    ctx = mk(et(T, "15:36"))
    r = RUN.start(ctx, "pm", T)
    assert r["exit"] == C.LATE and r["reason"] == "pm not written: started 15:36 ET"
    assert _nothing_for(w, f"{T}_pm") and not (w.root / "outputs/fy/ledger.jsonl").exists()
    stub = json.loads((ctx.run_dir(f"{T}_pm") / "stub_manifest.json").read_text())
    assert stub["reason"] == "started after the no-start time"


def test_compute_crossing_1550_stops_before_writing(world, monkeypatch):
    w, mk = world
    out = W.am(w, mk, T)
    assert out["finish"]["exit"] == 0
    orig = RUN.Run.compute

    def slow(self):
        res = orig(self)
        self.ctx.now = Manual(et(T, "15:51"))
        return res
    monkeypatch.setattr(RUN.Run, "compute", slow)
    with pytest.raises(C.FylStop) as e:
        W.pm(w, mk, T)
    assert e.value.code == C.LATE and "past the nothing-written time" in e.value.reason
    assert _nothing_for(w, f"{T}_pm")
    assert [x["run_id"] for x in FF.ledger_lines(out["ctx"])] == [f"{T}_am"]
    log = pd.read_csv(w.root / "outputs/fy/letf_forecasts.csv")
    assert set(log["run_id"]) == {f"{T}_am"}


def test_pm_compute_does_not_start_after_1535(world):
    w, mk = world
    W.am(w, mk, T)
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    ctx = mk(t0)
    s = RUN.start(ctx, "pm", T)
    tr = w.answer_plan(ctx, s["run_id"], now=t0 + pd.Timedelta(minutes=2))
    ctx.now = Manual(et(T, "15:36"))
    with pytest.raises(C.FylStop) as e:
        RUN.finish(ctx, "pm", T, tr)
    assert e.value.code == C.LATE
    assert _nothing_for(w, f"{T}_pm")


def test_am_at_0821_is_a_quiet_one_line_stop(world):
    w, mk = world
    ctx = mk(et(T, "08:21"))
    buf = io.StringIO()
    code = CTL.main(["am", "start", "--date", T], ctx=ctx, out=buf)
    lines = buf.getvalue().strip().split("\n")
    assert code == C.LATE and len(lines) == 2
    assert lines[0] == "am not written: started 08:21 ET"
    assert json.loads(lines[1])["exit"] == C.LATE
    assert _nothing_for(w, f"{T}_am")


def test_am_no_new_phase_after_0825(world):
    w, mk = world
    ctx = mk(et(T, "08:10"))
    s = RUN.start(ctx, "am", T)
    tr = w.answer_plan(ctx, s["run_id"], now=et(T, "08:11"))
    ctx.now = Manual(et(T, "08:26"))
    r = RUN.finish(ctx, "am", T, tr)
    assert r["exit"] == C.LATE and "08:26" in r["reason"]
    assert _nothing_for(w, f"{T}_am")


def test_christmas_is_quiet(world):
    w, mk = world
    for kind, hm in (("am", "07:31"), ("pm", "14:53")):
        r = RUN.start(mk(et("2026-12-25", hm)), kind, "2026-12-25")
        assert r["exit"] == C.QUIET and r["status"] == "quiet" and r["reason"] == "not a session"
    buf = io.StringIO()
    assert CTL.main(["pm", "start", "--date", "2026-12-25"], ctx=mk(et("2026-12-25", "14:53")), out=buf) == C.QUIET
    assert len(buf.getvalue().strip().split("\n")) == 1                     # quiet: the JSON line only


# --------------------------------------------------------------------------- the half day 2026-12-24

@pytest.fixture(scope="module")
def eve(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("eve"), "2026-12-24")


def test_half_day_1215_seals_late_1235_refused_1250_nothing(eve, tmp_path):
    D = "2026-12-24"
    w = W.clone(eve[0], tmp_path / "w1")
    mk = W.make_ctx_factory(w)
    # 12:15 start: the run goes on (after the land time it is labelled late, still before 12:35)
    ctx = mk(et(D, "12:15"))
    s = RUN.start(ctx, "pm", D)
    assert s["status"] == "go" and s["run_id"] == f"{D}_pm"
    calls = {c["k"] for c in s["calls"]}
    assert {"Q1", "IQ", "H1"} <= calls                                # no am that day: the pm reads history too
    tr = w.answer_plan(ctx, s["run_id"], now=et(D, "12:16"))
    ctx.now = C.Clock(start=et(D, "12:17"))
    f = RUN.finish(ctx, "pm", D, tr)
    assert f["exit"] == 0
    man = json.loads((w.root / f"outputs/fy/runs/{D}_pm.run.json").read_text())
    assert man["identity"]["half_day"] is True
    assert C.iso(C.close_utc(D)) == "2026-12-24T18:00:00Z"
    # the 14:53 start on a half day is quiet once the pm is sealed (and pushed; no git here)
    r = RUN.start(mk(et(D, "14:53")), "pm", D)
    assert r["exit"] == C.QUIET

    w2 = W.clone(eve[0], tmp_path / "w2")
    mk2 = W.make_ctx_factory(w2)
    r = RUN.start(mk2(et(D, "12:36")), "pm", D)                      # after the 12:35 no-start time
    assert r["exit"] == C.LATE and r["reason"] == "pm not written: started 12:36 ET"
    ctx = mk2(et(D, "12:30"))
    s = RUN.start(ctx, "pm", D)
    tr = w2.answer_plan(ctx, s["run_id"], now=et(D, "12:31"))
    ctx.now = Manual(et(D, "12:50"))                                  # finish at 12:50: nothing written
    f = RUN.finish(ctx, "pm", D, tr)
    assert f["exit"] == C.LATE and _nothing_for(w2, f"{D}_pm")
    r = RUN.start(mk2(et(D, "14:53")), "pm", D)                      # no pm was made that day
    assert r["exit"] == C.LATE and r["reason"] == f"half day {D}: no pm run was made"


# --------------------------------------------------------------------------- the degrade ladder

def _stepping(monkeypatch, minutes):
    orig = RUN.Run._forecast_chunk
    n = []

    def wrapped(self, *a, **k):
        out = orig(self, *a, **k)
        self.ctx.now.t += pd.Timedelta(minutes=minutes[min(len(n), len(minutes) - 1)])
        n.append(1)
        return out
    monkeypatch.setattr(RUN.Run, "_forecast_chunk", wrapped)
    return n


def _pm_with_clock(w, mk, start_hm="14:56"):
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    ctx = mk(t0)
    s = RUN.start(ctx, "pm", T)
    tr = w.answer_plan(ctx, s["run_id"], now=t0 + pd.Timedelta(minutes=2))
    ctx.now = Manual(et(T, start_hm))
    return RUN.finish(ctx, "pm", T, tr)


def test_degrade_to_10k_paths(world, monkeypatch):
    w, mk = world
    W.am(w, mk, T)
    n = _stepping(monkeypatch, [3.0])
    f = _pm_with_clock(w, mk)
    assert f["exit"] == 0 and len(n) == 7
    man = json.loads((w.root / f"outputs/fy/runs/{T}_pm.run.json").read_text())
    steps = [d["step"] for d in man["timings"]["degrade"]]
    assert steps == ["n_10k"]
    grid = pd.read_csv(w.root / f"outputs/fy/runs/{T}_pm.grid.csv.gz")
    assert grid["exit_id"].nunique() == 55                            # the full grid
    wide = pd.read_csv(w.root / f"outputs/fy/runs/{T}_pm.csv", keep_default_na=False)
    assert (wide["n_paths"] == 10000).sum() >= len(wide) - 4 and (wide["n_paths"] == 20000).any()
    assert all(("n_10k" in fl) == (np_ == 10000) for fl, np_ in zip(wide["flags"], wide["n_paths"]))


def test_degrade_to_the_partial_grid(world, monkeypatch):
    w, mk = world
    W.am(w, mk, T)
    _stepping(monkeypatch, [8.0, 1.0])
    f = _pm_with_clock(w, mk)
    assert f["exit"] == 0
    man = json.loads((w.root / f"outputs/fy/runs/{T}_pm.run.json").read_text())
    assert [d["step"] for d in man["timings"]["degrade"]] == ["n_10k", "grid_partial"]
    assert man["outputs"]["grid_partial"] is True
    grid = pd.read_csv(w.root / f"outputs/fy/runs/{T}_pm.grid.csv.gz")
    wide = pd.read_csv(w.root / f"outputs/fy/runs/{T}_pm.csv")
    first = set(wide.loc[wide["underlying_key"] == "NDX", "ticker"])      # computed before the decision
    assert grid[grid["ticker"].isin(first)]["exit_id"].nunique() == 54
    rest = grid[~grid["ticker"].isin(first)]
    assert set(rest["exit_id"]) <= {"tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30", "tp20_s15_h30_thru"}
    log = pd.read_csv(w.root / "outputs/fy/letf_forecasts.csv")
    assert len(log[log["run_id"] == f"{T}_pm"]) == 42                 # the scored set is always there


def test_no_compute_after_the_no_start_time_floor_stops(world, monkeypatch):
    w, mk = world
    W.am(w, mk, T)
    # underlyings NDX, SPX, NVDA, SOX by 15:36; FANG, COHR and MU would start after 15:35: no forecast, and with
    # three pair leaders missing (11 of 14) the floor stops the seal
    _stepping(monkeypatch, [2.0, 2.0, 30.0, 2.0])
    with pytest.raises(C.FylStop) as e:
        _pm_with_clock(w, mk, start_hm="15:00")
    assert e.value.code == C.STOP and "11 of 14 pair leaders" in e.value.reason
    assert _nothing_for(w, f"{T}_pm")


def test_no_compute_after_the_no_start_time_seals_the_rest(world, monkeypatch):
    w, mk = world
    W.am(w, mk, T)
    _stepping(monkeypatch, [2.0, 2.0, 2.0, 2.0, 2.0, 30.0])            # MU would start at 15:40
    f = _pm_with_clock(w, mk, start_hm="15:00")
    assert f["exit"] == 0 and "compute_stopped" in f["warnings"]
    wide = pd.read_csv(w.root / f"outputs/fy/runs/{T}_pm.csv", keep_default_na=False)
    muu = wide.loc[wide["ticker"] == "MUU"].iloc[0]
    assert "no_forecast:deadline" in muu["flags"] and muu["p_tp_m"] == ""
    man = json.loads((w.root / f"outputs/fy/runs/{T}_pm.run.json").read_text())
    assert man["timings"]["compute_stopped"] is not None
    assert man["labels"]["late"] is True and man["labels"]["after_decision"] is True
