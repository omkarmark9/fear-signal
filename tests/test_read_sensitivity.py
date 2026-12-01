"""research/trading/read_sensitivity.py on synthetic inputs: no read exists, and none is made here."""
import hashlib
import importlib.util
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RS = _load("read_sensitivity", "research/trading/read_sensitivity.py")

from fearsignal import data, evaluate, features, frozen, pipeline, stats  # noqa: E402
from fearsignal.config import PREREGISTERED_SHA256 as PRE  # noqa: E402
from fearsignal.data import Panel  # noqa: E402
from fearsignal.trading import calendar, engine, live, prospective as P, protocol, signals  # noqa: E402

T = "20280705T213000Z"
THANKSGIVING = pd.Timestamp("2026-11-26")
SPEC3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
UNIVERSE = list(SPEC3["universe"])
BEFORE_THE_READ = {rel: {"commit": "c" * 40, "committed_utc": "2026-12-01T15:00:00+00:00"}
                   for rel in (*RS.PINNED_FILES, "config/read_sensitivity_pins.json")}
# inspect.getsource of research/live/guard.py's functions as committed in 509f702
GUARD_509F702 = {"gap_mask": "5e9c605c0f82941b330a43e00b4a3b1f8dfa4c525a60ba842206e14bd99cbf1b",
                 "drop_non_sessions": "b27fa42442933bc53f0267a00ea8e4fb19ea745a51f03b8369d60cf05090bef4",
                 "masked": "6d05e5098b37966b5ecf66ffd8fdece2fafad59d682ca9ed703c94ee6e1940d2"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sessions(drop=()):
    """NYSE sessions from April 2026 (enough history for sigma's 126-return window) to 2026-12-11."""
    out = pd.bdate_range("2026-04-01", "2026-12-11")
    out = out[calendar.scheduled(out)]
    return [d for d in out if d not in pd.to_datetime(list(drop))]


def _panel(dates, names=("S0", "S1", "S2"), holes=(), only=None):
    """A bar for every name on every date, less ``holes`` (date, name); on a date in ``only``, bars for
    the listed names only."""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(list(dates))))
    names = list(names)
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), len(names))), axis=0))
    lo = c * np.exp(-np.abs(rng.normal(0, 0.01, c.shape)))
    gone = np.zeros(c.shape, bool)
    for d, n in holes:
        gone[dates.get_loc(pd.Timestamp(d)), names.index(n)] = True
    for d, keep in (only or {}).items():
        gone[dates.get_loc(pd.Timestamp(d))] = [n not in keep for n in names]
    c[gone] = np.nan
    lo[gone] = np.nan
    return Panel(dates, names, c.copy(), c.copy(), lo)


def _fast_filter(monkeypatch):
    """pipeline.apply with two of the spec's bootstrap replicates: the point filter, which gives the state
    probabilities, is the frozen one; the replicates only set bands."""
    real = pipeline.apply
    monkeypatch.setattr(pipeline, "apply", lambda spec, feat: real(
        {**spec, "bootstrap": {**spec["bootstrap"], "replicates": spec["bootstrap"]["replicates"][:2]}}, feat))


# ----------------------------------------------------------------------------- the rule

def test_the_rule_is_the_live_paths_as_committed_in_509f702():
    for fn, want in GUARD_509F702.items():
        assert _sha(inspect.getsource(getattr(RS, fn)).encode()) == want, fn
    assert (RS.MIN_COVERAGE, RS.LISTED_LOOKBACK) == (0.90, 5)


def test_stray_rows_and_declared_closures_are_dropped_before_the_mask():
    dates = _sessions() + [THANKSGIVING, pd.Timestamp("2026-12-05")]          # a holiday and a Saturday
    p = _panel(dates, holes=[("2026-12-08", "S2")],
               only={"2026-11-26": ["S0"], "2026-12-05": ["S1"], "2026-12-02": ["S0", "S1"]})
    # left in, the stray rows' bars are masked themselves (and before 509f702 they counted as sessions)
    raw_mask, _ = RS.gap_mask(p, closed=["2026-12-02"])
    feat, mask, info, dropped = RS.gap_masked_features(p, closed=["2026-12-02"])
    assert raw_mask.sum() > mask.sum() == 1
    assert [(r["date"], r["why"], r["names"]) for r in dropped] == [
        ("2026-11-26", "not an NYSE session", ["S0"]), ("2026-12-02", "declared closed", ["S0", "S1"]),
        ("2026-12-05", "not an NYSE session", ["S1"])]
    assert [(m["ticker"], m["date"], m["sessions_spanned"]) for m in info["masked"]] == [("S2", "2026-12-09", 2)]
    assert info["sessions_without_any_bar"] == [] and info["unscheduled_panel_dates"] == [] and mask.sum() == 1
    d = list(feat.obs.dates)
    assert not {THANKSGIVING, pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-05")} & set(d)
    i = d.index(pd.Timestamp("2026-12-09"))
    assert feat.obs.kind[i, 2] == features.MISSING and feat.obs.kind[i, 0] != features.MISSING


def test_rows_on_or_before_the_freeze_are_never_dropped():
    dates = _sessions() + [pd.Timestamp("2026-11-22")]                        # a Sunday before 11-23
    p, dropped = RS.drop_rows(_panel(dates), closed=["2026-11-20"])
    assert dropped == [] and len(p.dates) == len(dates)


# ----------------------------------------------------------------------------- v3's declarations

def test_v3_refuses_an_undeclared_session_without_any_bar():
    p = _panel(_sessions(drop=["2026-12-02"]))
    with pytest.raises(RS.Refused, match="2026-12-02.*--closed DATE"):
        RS.v3_gap(p)
    with pytest.raises(RS.Refused, match="--reason"):
        RS.v3_gap(p, closed=["2026-12-02"])
    with pytest.raises(RS.Refused, match=r"does not name \['2026-12-02'\]"):
        RS.v3_gap(p, closed=["2026-12-02"], reason="NYSE closed that day (exchange notice)")
    _, mask, info, _ = RS.v3_gap(p, closed=["2026-12-02"], reason="NYSE closed on 2026-12-02 (exchange notice)")
    assert info["masked"] == [] and mask.sum() == 0                          # no session, so no gap
    _, mask, info, _ = RS.v3_gap(p, held=["2026-12-02"], reason="NYSE open on 2026-12-02; the vendor dropped it")
    assert {(m["ticker"], m["date"], m["sessions_spanned"]) for m in info["masked"]} == \
        {(n, "2026-12-03", 2) for n in ("S0", "S1", "S2")}


def test_v3_declarations_are_checked():
    p = _panel(_sessions(drop=["2026-12-02"]))
    for kw, msg in ((dict(closed=["2026-12-02"], held=["2026-12-02"]), "both closed and held"),
                    (dict(closed=["2026-12-02"], held=["2026-12-01"]), "--held dates must be sessions without any bar"),
                    (dict(closed=["2026-12-02", "2026-12-05"]), "scheduled NYSE sessions"),
                    (dict(closed=["2026-12-02", "2026-11-20"]), "after 2026-11-23"),
                    (dict(closed=["2026-12-02", "2026-12-31"]), "panel's last date"),
                    (dict(closed=["12/02/2026"]), "YYYY-MM-DD")):
        named = "; ".join(f"{d}: the exchange's record" for d in (*kw.get("closed", ()), *kw.get("held", ())))
        with pytest.raises(RS.Refused, match=msg):
            RS.v3_gap(p, reason=named, **kw)


def test_v3_takes_one_reason_for_every_declared_date(capsys):
    argv = ["v3", "--closed", "2027-03-05", "--reason", "NYSE closed 2027-03-05 (notice A)",
            "--held", "2027-08-02", "--reason", "NYSE open 2027-08-02; the vendor dropped it (record B)"]
    assert RS.main(argv) == 2
    assert "give --reason once" in capsys.readouterr().err


def test_v3_drops_a_stray_weekend_row_without_a_declaration():
    p = _panel(_sessions() + [pd.Timestamp("2026-12-05")], only={"2026-12-05": ["S1"]})
    feat, mask, info, dropped = RS.v3_gap(p)
    assert [(r["date"], r["why"]) for r in dropped] == [("2026-12-05", "not an NYSE session")]
    assert info["masked"] == [] and mask.sum() == 0


# ----------------------------------------------------------------------------- v3

def _v3_runlog(path, started="2028-06-28 21:30 UTC", completed="2028-06-28 21:41 UTC"):
    path.write_text("# Prospective read log\n\n| when | event | frozen v3 sha256 | reason |\n|---|---|---|---|\n"
                    f"| {started} | started | `c3804d1ffe9822eb…` | the single pre-registered read |\n"
                    f"| {completed} | completed | `c3804d1ffe9822eb…` | 2028-06-28 |\n")


def test_v3_runs_only_after_the_read_on_its_pull_and_reproduces_it(tmp_path, monkeypatch):
    panel = _panel(_sessions(), names=UNIVERSE, holes=[("2026-12-08", UNIVERSE[5])])
    monkeypatch.setattr(RS, "check_pins", lambda: {"pins": "match"})
    monkeypatch.setattr(RS, "check_code", lambda: {"head": "h", "src_tree": "t"})
    monkeypatch.setattr(RS, "last_commits", lambda: BEFORE_THE_READ)
    for k, f in (("V3_RESULTS", "prospective_results.json"), ("V3_SENSITIVITY", "sensitivity_gap.json"),
                 ("V3_RUNLOG", "RUNLOG.md"), ("V3_VXN", "vxn_prospective.csv")):
        monkeypatch.setattr(RS, k, tmp_path / f)
    monkeypatch.setattr(RS, "V3_MANIFESTS", {n: tmp_path / f"manifest_{n}.json" for n in ("dev", "holdout", "prospective")})
    with pytest.raises(RS.Refused, match="has not been made"):
        RS.v3()
    hashes = {frozen.FROZEN_V3_PATH: PRE["frozen_v3.json"], frozen.FROZEN_PATH: PRE["frozen.json"],
              pipeline.CHALLENGER_F5_PATH: PRE["frozen_v3_challenger_F5.json"]}
    monkeypatch.setattr(frozen, "committed_spec_hash", lambda path=frozen.FROZEN_PATH: hashes[path])
    verified = {"dev", "holdout", "prospective"}
    monkeypatch.setattr(data, "verify", lambda name: name in verified)
    monkeypatch.setattr(data, "load_prospective_panel", lambda sha: panel)
    monkeypatch.setattr(evaluate, "load_vxn", lambda path, dev_only=False: pd.Series(20.0, index=panel.dates))
    seen = []

    def statistics(feat, vxn, spec3, spec2, chal):                       # a stand-in for every statistic
        seen.append(feat)
        return {k: {"days": len(feat.obs.dates), "missing": int((feat.obs.kind == features.MISSING).sum())}
                for k in RS.V3_STATISTICS}
    monkeypatch.setattr(RS, "v3_statistics", statistics)
    (tmp_path / "vxn_prospective.csv").write_text("date,close\n")
    mans = {"dev": "d1", "holdout": "h1", "prospective": "p1"}
    for n, h in mans.items():
        (tmp_path / f"manifest_{n}.json").write_text(json.dumps({"sha256_csv_6dp": h}))
    unmasked = statistics(features.compute(panel), None, None, None, None)
    res = tmp_path / "prospective_results.json"
    read = {**unmasked, "frozen_v3_sha256": PRE["frozen_v3.json"], "data_manifest_sha256": mans}
    res.write_text(json.dumps(read))
    with pytest.raises(RS.Refused, match="RUNLOG.md is missing"):
        RS.v3()
    _v3_runlog(tmp_path / "RUNLOG.md")
    verified.discard("holdout")
    with pytest.raises(RS.Refused, match="holdout.parquet does not match"):
        RS.v3()
    verified.add("holdout")
    res.write_text(json.dumps({**read, "data_manifest_sha256": {**mans, "dev": "d0"}}))
    with pytest.raises(RS.Refused, match="not the ones the read recorded"):
        RS.v3()
    res.write_text(json.dumps({**read, "P_H1": {**read["P_H1"], "missing": read["P_H1"]["missing"] + 1}}))
    with pytest.raises(RS.Refused, match="not the read's: \\['/P_H1/missing'\\]"):
        RS.v3()
    res.write_text(json.dumps(read))
    seen.clear()
    out = RS.v3()
    doc = json.loads(out.read_text())
    assert out == tmp_path / "sensitivity_gap.json" and set(doc["gap_masked"]) == set(RS.V3_STATISTICS)
    assert doc["reproduces_the_read"]["statistics"] == list(RS.V3_STATISTICS)
    assert [(m["ticker"], m["date"]) for m in doc["masked_stock_days"]] == [(UNIVERSE[5], "2026-12-09")]
    assert doc["gap_masked"]["v3"]["missing"] == unmasked["v3"]["missing"] + 1
    i = list(seen[-1].obs.dates).index(pd.Timestamp("2026-12-09"))
    assert seen[-1].obs.kind[i, 5] == features.MISSING                     # one Features object, masked
    assert doc["pins_committed"]["read_started_utc"] == "2028-06-28T21:30:00+00:00"
    first = out.read_bytes()
    with pytest.raises(RS.Refused, match="rerun-reason"):
        RS.v3()
    again = RS.v3(rerun_reason="checked")
    assert again == tmp_path / "sensitivity_gap_r2.json" and out.read_bytes() == first        # the first stands
    doc2 = json.loads(again.read_text())
    assert doc2["rerun_reason"] == "checked" and doc2["earlier_outputs"] == [
        {"file": str(out), "sha256": _sha(first), "declared": {"closed": [], "held": [], "reason": None},
         "rerun_reason": None, "computed_utc": doc["computed_utc"]}]
    _v3_runlog(tmp_path / "RUNLOG.md", started="2026-12-01 09:00 UTC", completed="2026-12-01 09:10 UTC")
    with pytest.raises(RS.Refused, match="committed after the read started"):
        RS.v3(rerun_reason="pins moved")
    doc3 = json.loads(RS.v3(rerun_reason="pins moved", repin_reason="a crash fixed in the output writer").read_text())
    assert doc3["pins_committed"]["repin_reason"] == "a crash fixed in the output writer"
    assert len(doc3["earlier_outputs"]) == 2


def test_v3_read_started_is_the_start_of_the_completed_read(tmp_path, monkeypatch):
    log = tmp_path / "RUNLOG.md"
    monkeypatch.setattr(RS, "V3_RUNLOG", log)
    with pytest.raises(RS.Refused, match="missing"):
        RS.v3_read_started()
    rows = [("2028-06-28 20:00 UTC", "started"), ("2028-06-28 21:30 UTC", "started"),
            ("2028-06-28 21:41 UTC", "completed"), ("2028-06-29 08:00 UTC", "started")]
    log.write_text("| when | event | frozen v3 sha256 | reason |\n|---|---|---|---|\n" +
                   "".join(f"| {w} | {e} | `x…` | r |\n" for w, e in rows))
    assert RS.v3_read_started() == pd.Timestamp("2028-06-28 21:30", tz="UTC")
    log.write_text("| 2028-06-28 21:30 UTC | started | `x…` | r |\n")
    with pytest.raises(RS.Refused, match="no started and completed read"):
        RS.v3_read_started()


def test_v3_statistics_are_every_statistic_pipeline_prospective_writes():
    src = inspect.getsource(pipeline.prospective)
    keys = [re.search(r'res = \{"(\w+)"', src).group(1)] + re.findall(r'res\["(\w+)"\]\s*=', src)
    assert tuple(k for k in keys if k not in ("frozen_v3_sha256", "data_manifest_sha256")) == RS.V3_STATISTICS
    mine = inspect.getsource(RS.v3_statistics)
    for call in ("_metrics(", "mask_from=PROSPECTIVE_START, vxn=vxn, applied=a3", "applied=a2",
                 "feat.obs.eligible.any(axis=1) & (feat.obs.dates >= PROSPECTIVE_START)", "validate._d5(a3.sig.M",
                 "validate._d5(a2.sig.M", "stats.corr_diff_ci(", 'stats.corr_ci(a["s"], a["v"], "spearman", n_boot=2000, level=0.975)',
                 'ci975["lo"] > 0.30', 'res["v3"]["vxn"]["H1b_d5_spearman_v2M_minus_v1legacy"]',
                 "validate.tail_calibration_detail(a3.sig, feat, mask)",
                 "validate.har_recursive(a3.sig, validate.basket_returns(feat), mask)",
                 "challenger_comparison(", "feat, mask, vxn)"):
        assert call in src and call in mine, call


def test_v3_statistics_equal_pipeline_prospective_on_a_synthetic_pull(tmp_path, monkeypatch):
    """pipeline.prospective on a synthetic pull (its loaders monkeypatched, its outputs in tmp_path) and
    v3_statistics give the same statistics after the read's JSON round trip. The bootstraps run with a
    fiftieth of their draws on both sides, which keeps any difference in n_boot visible."""
    days = pd.bdate_range("2026-04-01", "2027-01-29")
    days = days[calendar.scheduled(days)]
    rng = np.random.default_rng(5)
    regime = 1.0 + 1.5 * (np.sin(np.arange(len(days)) / 17.0) > 0.6)[:, None]
    lr = rng.standard_t(5, (len(days), 1)) * 0.01 * regime + \
        rng.standard_t(5, (len(days), len(UNIVERSE))) * (0.015 + 0.02 * rng.random(len(UNIVERSE))) * regime / np.sqrt(5 / 3)
    ac = 100 * np.exp(np.cumsum(lr, axis=0))
    panel = Panel(days, UNIVERSE, ac.copy(), ac.copy(), ac * np.exp(-np.abs(rng.normal(0, 0.015, ac.shape)) * regime))
    vxn = pd.Series(20 * np.exp(np.cumsum(rng.normal(0, .04, len(days))) + 0.3 * (regime[:, 0] - 1)), index=days)
    _fast_filter(monkeypatch)
    for fn in ("corr_ci", "corr_diff_ci"):
        real = getattr(stats, fn)
        monkeypatch.setattr(stats, fn, lambda *a, n_boot=2000, _f=real, **k: _f(*a, n_boot=max(10, n_boot // 50), **k))
    chal = json.loads(pipeline.CHALLENGER_F5_PATH.read_text())
    mine = RS.v3_statistics(features.compute(panel), vxn, SPEC3, frozen.load(), chal)
    real_out = ROOT / "outputs" / "prospective"
    before = real_out.exists()
    monkeypatch.setattr(pipeline, "OUT", tmp_path / "outputs")
    (tmp_path / "root" / "data").mkdir(parents=True)
    for n in ("dev", "holdout"):
        shutil.copyfile(ROOT / "data" / f"manifest_{n}.json", tmp_path / "root" / "data" / f"manifest_{n}.json")
    (tmp_path / "root" / "data" / "manifest_prospective.json").write_text('{"sha256_csv_6dp": "synthetic"}')
    monkeypatch.setattr(pipeline, "ROOT", tmp_path / "root")
    monkeypatch.setattr(data, "verify", lambda name: True)
    monkeypatch.setattr(data, "load_prospective_panel", lambda sha: panel)
    monkeypatch.setattr(evaluate, "load_vxn", lambda path, dev_only=False: vxn)
    assert pipeline.OUT == tmp_path / "outputs"                          # the real read's log is never touched
    pipeline.prospective(PRE["frozen_v3.json"])
    assert real_out.exists() == before
    written = json.loads((tmp_path / "outputs" / "prospective" / "prospective_results.json").read_text())
    assert RS._as_written({k: mine[k] for k in RS.V3_STATISTICS}) == {k: written[k] for k in RS.V3_STATISTICS}
    assert RS.v3_reproduces(written, mine)["statistics"] == list(RS.V3_STATISTICS)
    moved = json.loads(json.dumps(written))
    moved["H4_recursive"]["n"] += 1
    with pytest.raises(RS.Refused, match="H4_recursive/n"):
        RS.v3_reproduces(moved, mine)


def test_differences_are_numbers_beyond_the_tolerance_and_anything_else():
    a = {"x": 1.0, "y": [float("nan"), 2.0], "z": "s", "b": True, "big": 1e6}
    assert RS._differences(a, json.loads(json.dumps(a))) == []
    assert RS._differences(a, {**a, "x": 1.0 + 1e-13, "big": 1e6 * (1 + 1e-13)}) == []
    assert RS._differences(a, {**a, "x": 1.0 + 1e-11}) == ["/x"]
    assert RS._differences(a, {**a, "b": 1.0}) == ["/b"] and RS._differences(a, {**a, "y": [1.0, 2.0]}) == ["/y[0]"]
    assert RS._differences(a, {k: v for k, v in a.items() if k != "z"}) == [". (keys)"]


# ----------------------------------------------------------------------------- model 2

def test_read_times():
    assert RS._time(f"read_{T}.json") == RS._time(T) == T
    with pytest.raises(RS.Refused, match="e.g."):
        RS._time("2028-07-05")


def test_verified_read_follows_the_completion_record(tmp_path, monkeypatch):
    out, copy = tmp_path / "out", tmp_path / "reads" / T / "read_result.json"
    out.mkdir()
    copy.parent.mkdir(parents=True)
    monkeypatch.setattr(P, "OUT", out)
    monkeypatch.setattr(P, "MARKER", tmp_path / "marker.jsonl")
    res = {"window": ["2026-11-30", "2028-07-03"], "closed": []}
    body = json.dumps(res).encode()
    (out / f"read_{T}.json").write_bytes(body)
    copy.write_bytes(body)
    with pytest.raises(RS.Refused, match="no completion record"):
        RS.verified_read(T)
    sha = _sha(body)
    P.MARKER.write_text(json.dumps({"event": "read started"}) + "\n" + json.dumps(
        {"event": "read completed", "when_utc": "2028-07-05T21:30:00+00:00", "file": f"read_{T}.json",
         "sha256": sha, "copy": str(copy)}) + "\n")
    got, prov = RS.verified_read(T)
    assert got == res and prov["file"].endswith(f"read_{T}.json") and prov["sha256"] == sha
    assert RS.read_started(got, prov) == "2028-07-05T21:30:00+00:00"
    (out / f"read_{T}.json").write_bytes(body + b" ")                       # changed since: its copy is used
    got, prov = RS.verified_read(T)
    assert got == res and prov["file"].endswith("read_result.json")
    copy.write_bytes(body + b" ")
    with pytest.raises(RS.Refused, match="SHA-256"):
        RS.verified_read(T)
    with pytest.raises(RS.Refused, match="no start time"):
        RS.read_started(res, {"record": {}})


def test_inputs_in_place_and_the_byte_copies(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    files = {"live.parquet": raw / "live.parquet", "archive/live/AAA.parquet": raw / "archive/live/AAA.parquet",
             "nd_monitor_firings.jsonl": raw / "nd_monitor_firings.jsonl"}       # absent at the read
    for k in ("live.parquet", "archive/live/AAA.parquet"):
        files[k].parent.mkdir(parents=True, exist_ok=True)
        files[k].write_bytes(k.encode())
    monkeypatch.setattr(P, "live_inputs", lambda: files)
    read = {"live_inputs_sha256": P.live_inputs_sha256()}
    assert read["live_inputs_sha256"]["nd_monitor_firings.jsonl"] is None and RS.inputs_in_place(read)
    files["live.parquet"].write_bytes(b"refreshed since the read")
    assert not RS.inputs_in_place(read)
    copies = tmp_path / "copies"
    assert RS.copy_problems(read, copies) == [f"{copies} does not exist"]
    for k in ("live.parquet", "archive/live/AAA.parquet"):
        (copies / k).parent.mkdir(parents=True, exist_ok=True)
        (copies / k).write_bytes(k.encode())
    assert RS.copy_problems(read, copies) == []
    (copies / "live.parquet").write_bytes(b"x")
    (copies / "archive/live/AAA.parquet").unlink()
    assert RS.copy_problems(read, copies) == ["archive/live/AAA.parquet: no copy",
                                              "live.parquet: the copy's SHA-256 is not the read's"]


def test_stage_inputs_places_each_copy_where_the_read_loaded_it(tmp_path):
    copies, raw, locked_from = tmp_path / "copies", tmp_path / "co" / "data" / "raw", tmp_path / "raw"
    keys = ["live.parquet", "trade_ohlcv_live.parquet", "nd_monitor_firings.jsonl", "archive/live/AAPL.parquet",
            "archive/trade/AAPL.parquet", "archive/live/log.jsonl"]
    for k in keys:
        (copies / k).parent.mkdir(parents=True, exist_ok=True)
        (copies / k).write_bytes(k.encode())
    read = {"live_inputs_sha256": {**{k: _sha(k.encode()) for k in keys}, "earnings_calendar_prospective.json": None}}
    locked_from.mkdir()
    (locked_from / "dev.parquet").write_bytes(b"dev bars")
    placed = RS.stage_inputs(read, copies, raw, {"dev.parquet": _sha(b"dev bars")}, locked_from)
    assert sorted(placed) == sorted(keys)
    assert sorted(str(p.relative_to(raw)) for p in raw.rglob("*") if p.is_file()) == sorted(keys + ["dev.parquet"])
    assert all((raw / k).read_bytes() == k.encode() for k in keys)
    (copies / "live.parquet").write_bytes(b"not the read's")
    with pytest.raises(RS.Refused, match="SHA-256"):
        RS.stage_inputs(read, copies, tmp_path / "co2", {}, locked_from)
    for bad in ("../x.parquet", "archive/bogus/x.parquet", "archive/live", "other.json"):
        with pytest.raises(RS.Refused):
            RS._raw_rel(bad)


def _numbers():
    return {"P2_1_ND1": {"gate_series": {"n_days": 400, "mean_daily": 1.2e-4, "se_daily": 6e-5, "t": 2.0}},
            "P2_2_risk": {"diff_mean": -0.05, "diff_se": 0.02, "t": -2.5, "n_days": 380}}


def test_reproduces_refuses_a_state_that_is_not_the_reads():
    read = _numbers()
    r1, r2 = {"gate_series": dict(read["P2_1_ND1"]["gate_series"])}, dict(read["P2_2_risk"])
    line = {"mean": -0.05, "se_sb20": 0.02, "t_sb20": -2.5, "n_days": 380}
    ok = RS.reproduces(read, r1, r2, line)
    assert max(ok["abs_gap"].values()) == 0.0 and ok["tolerance"] == 1e-12
    for bad in ({**line, "t_sb20": -2.5 + 1e-9}, {**line, "n_days": 379}, {**line, "mean": float("nan")}):
        with pytest.raises(RS.Refused, match="does not reproduce"):
            RS.reproduces(read, r1, r2, bad)
    with pytest.raises(RS.Refused, match="P2_1 t"):
        RS.reproduces(read, {"gate_series": {**r1["gate_series"], "t": 2.0 + 1e-6}}, r2, line)
    nan = {"P2_1_ND1": {"gate_series": {**read["P2_1_ND1"]["gate_series"], "t": None}}, "P2_2_risk": read["P2_2_risk"]}
    RS.reproduces(nan, {"gate_series": {**r1["gate_series"], "t": float("nan")}}, r2, line)   # NaN = null in JSON


def _model2_stand_ins(monkeypatch, tmp_path, read, prov=None):
    monkeypatch.setattr(RS, "check_pins", lambda: {"pins": "match"})
    monkeypatch.setattr(RS, "check_code", lambda: {"head": "0123456789abcdef", "src_tree": "t"})
    monkeypatch.setattr(RS, "last_commits", lambda: BEFORE_THE_READ)
    monkeypatch.setattr(P, "OUT", tmp_path / "out")
    monkeypatch.setattr(P, "READ_INPUTS", tmp_path / "reads")
    prov = prov or {"file": f"outputs/trading/prospective/read_{T}.json", "sha256": "ab" * 32,
                    "record": {"when_utc": "2028-07-05T21:30:00+00:00"}}
    monkeypatch.setattr(RS, "verified_read", lambda t: (read, prov))


def test_model2_writes_its_own_file_from_the_reads_inputs(tmp_path, monkeypatch):
    read = {"window": ["2026-11-30", "2028-07-03"], "closed": [], "held": [], "live_inputs_sha256": {}}
    _model2_stand_ins(monkeypatch, tmp_path, read)
    lines = {"reproduces_the_read": {"abs_gap": {}}, "companions_P2_2": {}, "gap_masked": {"masked_stock_days": []}}
    monkeypatch.setattr(RS, "inputs_in_place", lambda r: True)
    monkeypatch.setattr(RS, "model2_lines", lambda r: lines)
    out = RS.model2(T)
    assert out == tmp_path / "out" / f"sensitivity_{T}.json"
    assert [p.name for p in (tmp_path / "out").iterdir()] == [out.name]       # never read.json
    doc = json.loads(out.read_text())
    assert doc["inputs"].startswith("data/raw") and doc["read"]["window"] == read["window"]
    assert doc["gap_masked"] == lines["gap_masked"] and doc["pins_sha256"] == {"pins": "match"}
    assert doc["pins_committed"]["committed_after_the_read"] == [] and doc["earlier_outputs"] == []
    first = out.read_bytes()
    with pytest.raises(RS.Refused, match="rerun-reason"):
        RS.model2(T)
    # refreshed since the read: the byte copies, in a scratch clone, or a refusal
    monkeypatch.setattr(RS, "inputs_in_place", lambda r: False)
    monkeypatch.setattr(RS, "copy_problems", lambda r, d: ["live.parquet: the copy's SHA-256 is not the read's"])
    with pytest.raises(RS.Refused, match="neither are the byte copies"):
        RS.model2(T, rerun_reason="again")
    monkeypatch.setattr(RS, "copy_problems", lambda r, d: [])
    bases = []

    def clone(r, t, base):
        bases.append(base)
        (base / "checkout").mkdir()
        return base / "checkout"

    def run_in(co, args):
        assert args[0] == "model2-here" and args[args.index("--sha256") + 1] == "ab" * 32
        Path(args[args.index("--out") + 1]).write_text(json.dumps(lines))
    monkeypatch.setattr(RS, "scratch_checkout", clone)
    monkeypatch.setattr(RS, "run_in", run_in)
    again = RS.model2(T, rerun_reason="again")
    doc = json.loads(again.read_text())
    assert again.name == f"sensitivity_{T}_r2.json" and out.read_bytes() == first       # the first stands
    assert "byte copies" in doc["inputs"] and doc["rerun_reason"] == "again" and not bases[0].exists()
    assert [e["sha256"] for e in doc["earlier_outputs"]] == [_sha(first)]
    with pytest.raises(RS.Refused, match="e.g."):
        RS.model2("latest")
    monkeypatch.setattr(RS, "last_commits", lambda: {**BEFORE_THE_READ, "research/trading/read_sensitivity.py": {
        "commit": "d" * 40, "committed_utc": "2028-07-06T09:00:00+00:00"}})
    with pytest.raises(RS.Refused, match="committed after the read started"):
        RS.model2(T, rerun_reason="a third time")


def _world():
    """A synthetic model-1 panel and price cache for the frozen v3 universe, 2026-03-02..2027-06-30: one
    scheduled session (2027-03-03) the exchange did not hold, and one name the vendor missed for five
    sessions (2027-01-11..01-15) whose price fell 30% across the gap."""
    closure, gapped = pd.Timestamp("2027-03-03"), UNIVERSE[5]
    days = pd.bdate_range("2026-03-02", "2027-06-30")
    days = days[calendar.scheduled(days) & (days != closure)]
    n_t, n = len(days), len(UNIVERSE)
    rng = np.random.default_rng(11)
    regime = 1.0 + 1.5 * (np.sin(np.arange(n_t) / 17.0) > 0.6)[:, None]
    lr = rng.standard_t(5, (n_t, n)) * (0.015 + 0.02 * rng.random(n)) * regime / np.sqrt(5 / 3)
    gap_open = rng.normal(0, 0.004, (n_t, n)) - 0.05 * (rng.random((n_t, n)) < 0.004)
    ac = 100 * np.exp(np.cumsum(lr, axis=0))
    ao = np.vstack([ac[:1], ac[:-1]]) * np.exp(gap_open)
    lo = np.minimum(ao, ac) * np.exp(-np.abs(rng.normal(0, 0.012, (n_t, n))))
    gone = np.flatnonzero((days >= pd.Timestamp("2027-01-11")) & (days <= pd.Timestamp("2027-01-15")))
    j = UNIVERSE.index(gapped)
    for a in (ac, ao, lo):
        a[gone[-1] + 1:, j] *= 0.70
    lo[gone[-1] + 1, j] = ac[gone[-1] + 1, j] * 0.95
    pc, pl = ac.copy(), lo.copy()
    pc[gone, j] = pl[gone, j] = np.nan
    frame = lambda a: pd.DataFrame(a, index=days, columns=UNIVERSE)
    prices = engine.Prices(frame(ao), frame(ac), frame(ac * 1e6), frame(ac), frame(np.full((n_t, n), 1e6)), None)
    return Panel(days, UNIVERSE, pc.copy(), pc.copy(), pl), prices, closure, (gapped, days[gone[-1] + 1])


def _state(feat, prices):
    ap = pipeline.apply(SPEC3, feat)
    mk, st = pipeline.signal_frames(ap.sig, ap.M_band, ap.Z_band, feat.obs, SPEC3["state_names"], ap.Mpct_band)
    return mk, st, signals.rule_features(signals.from_live(mk, st, feat, prices), feat)


def test_model2_lines_on_a_synthetic_read(tmp_path, monkeypatch):
    """Amendments 1 and 2 end to end on a stand-in read whose window holds a declared closure and a
    vendor gap: the read is reproduced, nothing is masked across the closure, and the masked P2-2 is
    P2-2 on the masked state, which the gap moves. The in-place run and model2-here (the computation the
    scratch clone runs) write the same lines."""
    panel, prices, closure, (gapped, after_gap) = _world()
    _fast_filter(monkeypatch)
    calls = {"state": [], "panel": [], "levels": 0}

    def state(source="yahoo", full=False, closed=None):
        calls["state"].append(list(closed))
        feat = features.compute(panel)
        mk, st, rf = _state(feat, prices)
        return mk, st, rf, prices, {}, feat

    def live_panel(source="yahoo", live_path=None, closed=None):
        calls["panel"].append((source, list(closed)))
        return panel, {}
    C = RS.companions_module()
    levels = json.loads(C.LEVELS.read_text())

    def check_levels(C=None):
        calls["levels"] += 1
        return levels
    monkeypatch.setattr(live, "state", state)
    monkeypatch.setattr(data, "live_panel", live_panel)
    monkeypatch.setattr(RS, "check_levels", check_levels)
    start, end = pd.Timestamp("2026-11-30"), pd.Timestamp("2027-06-30")
    a3, s3 = SPEC3["stock_model"]["A"], SPEC3["stock_model"]["s"]
    kappa, kappa_ewma = C.committed_kappas()
    _, _, rf = _state(features.compute(panel), prices)
    read = {"window": [str(start.date()), str(end.date())], "closed": [str(closure.date())], "held": [],
            "P2_1_ND1": P.p21(rf, prices, start, end), "P2_2_risk": P.p22(rf, a3, s3, kappa, kappa_ewma, start, end),
            "live_inputs_sha256": {}}
    read = json.loads(json.dumps(protocol.jsonable(read)))                 # as the read's file holds it
    _model2_stand_ins(monkeypatch, tmp_path, read)
    monkeypatch.setattr(RS, "inputs_in_place", lambda r: True)
    doc = json.loads(RS.model2(T).read_text())
    assert calls["state"] == [[closure]] and calls["panel"] == [("yahoo", [closure])]   # the read's closures
    assert calls["levels"] == 1 and doc["companions_P2_2"]["levels"] == levels
    assert max(doc["reproduces_the_read"]["abs_gap"].values()) <= 1e-12
    g = doc["gap_masked"]
    assert g["closed"] == [str(closure.date())] and g["dropped_rows"] == []
    assert [(m["ticker"], m["date"], m["sessions_spanned"]) for m in g["masked_stock_days"]] == \
        [(gapped, str(after_gap.date()), 6)]                              # nothing across the closure
    want_mask = np.zeros((len(panel.dates), len(UNIVERSE)), bool)
    want_mask[list(panel.dates).index(after_gap), UNIVERSE.index(gapped)] = True
    _, _, rfm = _state(RS.masked(features.compute(panel), want_mask), prices)
    want = P.p22(rfm, a3, s3, kappa, kappa_ewma, start, end)
    assert g["P2_2_risk"]["diff_mean"] == pytest.approx(want["diff_mean"], abs=1e-15)
    assert g["P2_2_risk"]["t"] == pytest.approx(want["t"], abs=1e-12)
    assert abs(g["P2_2_risk"]["diff_mean"] - read["P2_2_risk"]["diff_mean"]) > 1e-5      # the gap moves P2-2
    # model2-here: the same computation on a result file with its SHA-256
    res = tmp_path / "read.json"
    res.write_text(json.dumps(read))
    here = json.loads(RS.model2_here(res, _sha(res.read_bytes()), tmp_path / "lines.json").read_text())
    assert here == {k: doc[k] for k in here}
    assert set(here) == {"reproduces_the_read", "companions_P2_2", "levels_refit_on_dev", "gap_masked"}


# ----------------------------------------------------------------------------- pins, levels and outputs

def test_pins_cover_the_script_the_companions_and_the_levels(tmp_path, monkeypatch):
    now = RS.pin_values()
    assert set(now) == {"research/trading/read_sensitivity.py", "research/trading/p22_companions.py",
                        "config/p22_companions.json"}
    assert now["research/trading/read_sensitivity.py"] == _sha(Path(RS.__file__).read_bytes())
    assert now["config/p22_companions.json"] == _sha((ROOT / "config" / "p22_companions.json").read_bytes())
    monkeypatch.setattr(RS, "PINS", tmp_path / "pins.json")
    with pytest.raises(RS.Refused, match="missing"):
        RS.check_pins()
    RS.write_pins()
    assert RS.check_pins() == now
    doc = json.loads(RS.PINS.read_text())
    doc["sha256"]["config/p22_companions.json"] = "0" * 64
    RS.PINS.write_text(json.dumps(doc))
    with pytest.raises(RS.Refused, match="p22_companions.json"):
        RS.check_pins()
    RS.write_pins()
    lv = json.loads((ROOT / RS.LEVELS_FILE).read_text())
    (tmp_path / "levels.json").write_text(json.dumps({**lv, "fit_script_sha256": "0" * 64}))
    monkeypatch.setattr(RS, "LEVELS_FILE", str(tmp_path / "levels.json"))
    with pytest.raises(RS.Refused, match="not written by the pinned p22_companions.py"):
        RS.check_pins()


def test_the_committed_pins_match_the_code():
    """Re-pin (`read_sensitivity.py pin`) and commit whenever this script, p22_companions.py or its levels
    change, before the read."""
    committed = json.loads((ROOT / "config" / "read_sensitivity_pins.json").read_text())["sha256"]
    assert committed == RS.pin_values()


def test_check_levels_refuses_levels_that_do_not_refit(monkeypatch):
    C = RS.companions_module()
    committed = json.loads(C.LEVELS.read_text())
    monkeypatch.setattr(C, "fit_levels", lambda: dict(committed))
    assert RS.check_levels(C) == committed
    monkeypatch.setattr(C, "fit_levels", lambda: {**committed, "k2_null": 1.5})
    with pytest.raises(RS.Refused, match=r"differ from .*\['k2_null'\]"):
        RS.check_levels(C)


def test_repins_after_the_read_need_a_reason(monkeypatch):
    late = {**BEFORE_THE_READ, "research/trading/read_sensitivity.py": {"commit": "d" * 40,
                                                                       "committed_utc": "2028-07-06T09:00:00+00:00"}}
    monkeypatch.setattr(RS, "last_commits", lambda: late)
    with pytest.raises(RS.Refused, match=r"committed after the read started .*read_sensitivity.py"):
        RS.check_repins("2028-07-05T21:30:00+00:00")
    rec = RS.check_repins("2028-07-05T21:30:00+00:00", "a crash fixed in the output writer")
    assert rec["committed_after_the_read"] == ["research/trading/read_sensitivity.py"]
    assert rec["repin_reason"] == "a crash fixed in the output writer"
    rec = RS.check_repins(pd.Timestamp("2028-07-06 10:00", tz="UTC"), "not needed")
    assert rec["committed_after_the_read"] == [] and rec["repin_reason"] is None
    for bad in ("not a time", None, ""):
        with pytest.raises(RS.Refused, match="not readable"):
            RS.check_repins(bad)


def test_last_commits_name_each_pinned_file():
    c = RS.last_commits()
    assert set(c) == set(RS.PINNED_FILES) | {"config/read_sensitivity_pins.json"}
    assert all(re.fullmatch(r"[0-9a-f]{40}", v["commit"]) and v["committed_utc"].endswith("+00:00") for v in c.values())


def test_reruns_write_new_files_and_the_first_stands(tmp_path):
    first = tmp_path / "sensitivity_gap.json"
    assert RS.next_output(first, None) == (first, [])
    first.write_text(json.dumps({"declared": {"closed": ["2027-03-03"]}, "rerun_reason": None}))
    with pytest.raises(RS.Refused, match="rerun-reason"):
        RS.next_output(first, None)
    out, earlier = RS.next_output(first, "why")
    assert out == tmp_path / "sensitivity_gap_r2.json"
    assert earlier == [{"file": str(first), "sha256": _sha(first.read_bytes()),
                        "declared": {"closed": ["2027-03-03"]}, "rerun_reason": None}]
    RS._write_new(out, {"rerun_reason": "why"})
    with pytest.raises(RS.Refused, match="appeared"):
        RS._write_new(out, {})
    out3, earlier = RS.next_output(first, "again")
    assert out3 == tmp_path / "sensitivity_gap_r3.json" and [e["rerun_reason"] for e in earlier] == [None, "why"]
    first.unlink()
    with pytest.raises(RS.Refused, match="missing"):
        RS.next_output(first, "again")
