"""Amendment A10 checks for what the integration added on top of the three implementers' parts (research/edge/
scoreedge.py, edgerun.py, supply.py). Synthetic inputs only; no network, nothing written outside a temporary
directory.

  python -m research.edge.tests_a10_integration

1. callres wired into the scorer: the real research/edge/callres.py gets the logged call rows, its own archive
   directory (callres.ARCHIVE) and the scorer's date; the summary counts forecasts by status and calls only target and
   time resolved (void_pre_A10, void and pending are not).
2. R7: the drop:x3_next_session block of summary.json carries 'Q approximate (section 9)'; scores unchanged.
3. R5/PS-2: the pressure quote rule re-applied to logged rows (spread above 0.10, interpolated value, the losing venue
   of a duplicated event and a row without its book leave the clean set; option-implied rows stay); the comparison on
   resolved rows all versus clean.
4. M3: confirmed report dates from the recorded Robinhood snapshots (verified or reported; a date a later snapshot no
   longer lists is dropped; unconfirmed rows ignored); exits whose window (origin, exit_day] holds the reaction are
   marked; the tracker shows d_e with and without them and leaves d_e itself unchanged.
5. R8/R9: edgerun.market_coverage_detail; the spy_snapshot_not_ok warning only when an A10 snapshot recorded that SPY
   was not archived (a snapshot from before A10 has no spy_ok and warns nothing).
6. Engine versions: every part whose output changed under A10 names a new engine, and run.json lists each part's
   model_version as its rows logged it.
7. End to end: scoreedge.main on a synthetic run (VIX stubbed, a recorded calendar marking one name): the x3 label, the
   marks, the call-row hook and the pressure sensitivity land in summary.json; the episode's d_e is unchanged.
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import callres, edgerun, scoreedge, snapshot
from .tests_a10_live import ENTRY, _archive, _quote, _rows
from .tests_edge import _bar_frame, _exit_rows, _run_csv, _stub_vix_sources, _vix


# ------------------------------------------------------------------ 1. callres wired into the scorer

def test_callres_wired():
    root = Path(tempfile.mkdtemp())
    old = (scoreedge.SCORES, getattr(callres, "ARCHIVE"))
    try:
        arch, scores = root / "chains", root / "scores"
        scores.mkdir(parents=True)
        C = {"TGT": "SMH270319C00410000", "TIME": "SMH270319C00411000", "PRE": "SMH270319C00412000"}
        _archive(arch, "2026-12-14", {}, [(C["TGT"], "2026-12-14", 10.0, 11.0, 9.5, 10.5, 30),
                                          (C["TIME"], "2026-12-14", 10.0, 11.0, 9.5, 10.5, 30)])
        _archive(arch, "2026-12-15", {}, [(C["TGT"], "2026-12-15", 12.5, 13.0, 12.1, 12.8, 50),
                                          (C["TIME"], "2026-12-15", 10.0, 11.0, 9.5, 10.5, 30)])
        _archive(arch, "2026-12-16", {}, [(C["TGT"], "2026-12-16", 12.0, 12.5, 11.5, 12.2, 40),
                                          (C["TIME"], "2026-12-16", 10.0, 11.0, 9.5, 10.5, 30)])
        # A10 fixer: a row is decided only from its complete record (every session's OHLC and the sell-by quote)
        _archive(arch, "2026-12-17", {C["TGT"]: _quote(11.0), C["TIME"]: _quote(9.0)},
                 [(C["TGT"], "2026-12-17", 11.5, 12.0, 10.8, 11.2, 30), (C["TIME"], "2026-12-17", 9.0, 9.5, 8.5, 9.0, 20)])
        rows = (_rows("SMH_C_20270319_410_TGT", C["TGT"]) + _rows("SMH_C_20270319_411_TIME", C["TIME"])
                + _rows("SMH_C_20270319_412_PRE", C["PRE"], version="edge-live-1.3|exit:P=B1", marker=False))
        fn = root / "2026-12-11_am.csv"
        pd.DataFrame(rows).to_csv(fn, index=False)
        callres.ARCHIVE = arch
        scoreedge.SCORES = scores
        out = scoreedge.call_rows_informational([fn], asof=pd.Timestamp("2026-12-18"))
        assert out["archive_dir"] == str(arch) and out["asof"] == "2026-12-18", out
        assert out["by_status"] == {"target": 1, "time": 1, "void_pre_A10": 1}, out
        assert out["n_forecasts"] == 3 and out["n_resolved_rows"] == 2 and out["scored_for_promotion"] is False, out
        got = pd.read_csv(scores / "rows_call_informational.csv").set_index("key")
        assert abs(got.loc["SMH_C_20270319_410_TGT", "realized_return"] - (12.5 / ENTRY - 1)) < 1e-12
        assert abs(got.loc["SMH_C_20270319_411_TIME", "realized_return"] - (9.0 / ENTRY - 1)) < 1e-12
        # the scorer's date bounds the archives read: as of 2026-12-14 nothing is decided yet
        out2 = scoreedge.call_rows_informational([fn], asof=pd.Timestamp("2026-12-14"))
        assert out2["n_resolved_rows"] == 0 and out2["by_status"] == {"pending": 2, "void_pre_A10": 1}, out2
    finally:
        scoreedge.SCORES, callres.ARCHIVE = old
        shutil.rmtree(root, ignore_errors=True)
    return out["by_status"]


# ------------------------------------------------------------------ 3. pressure quote rule on logged rows

def _press_rows(run="2026-12-10_am"):
    base = {"run": run, "origin": run[:10], "section": "pressure", "horizon_sessions": 14, "flags": np.nan}
    r = [
        dict(base, key="ust2y_par", event="touch_ge_5.00_by_2026-12-31", model=0.30, market=0.11,
             market_method="polymarket_1116514", detail="yes bid/ask 0.08/0.14"),                  # clean
        dict(base, key="ust2y_par", event="ge_4.90", model=0.50, market=0.355,
             market_method="kalshi_KX2YRDIRHM", detail="yes bid/ask 0.28/0.43"),                   # 0.15 wide
        dict(base, key="ust2y_par", event="touch_ge_5.06_by_2026-12-31", model=0.20, market=0.0596,
             market_method="polymarket_logit_interp", detail="interpolated between 5.00 and 5.10"),
        dict(base, key="ust30y_par", event="ge_5.50", model=0.40, market=0.33,
             market_method="polymarket_956929", detail="yes bid/ask 0.30/0.36"),                   # loses the venue
        dict(base, key="ust30y_par", event="ge_5.50", model=0.40, market=0.33,
             market_method="kalshi_KX30YRDIRHM", detail="yes bid/ask 0.31/0.35"),                  # tighter: kept
        dict(base, key="credit", event="oracle_one_junk_by_2026-12-31", model=0.10, market=0.05,
             market_method="polymarket_1219847", detail="judgmental; no book recorded"),          # unchecked
        dict(base, key="spy", event="close_le_700", model=0.30, market=0.25,
             market_method="rnfhs", detail="SPY options"),                                         # option-implied
        dict(base, key="ust2y_par", event="touch_ge_5.50_by_2026-12-31", model=0.01, market=np.nan,
             market_method="none", detail="no market"),
    ]
    return pd.DataFrame(r)


def test_pressure_clean_sets():
    root = Path(tempfile.mkdtemp())
    try:
        p = _press_rows()
        ex = pd.DataFrame(_exit_rows("A", "2026-12-11")).assign(run="2026-12-10_am", origin="2026-12-10")
        fn = root / "2026-12-10_am.csv"
        pd.concat([ex, p], ignore_index=True).to_csv(fn, index=False)
        ids, counts = scoreedge.pressure_clean_sets([fn])
        c = counts["2026-12-10_am"]
        assert c["n_with_market"] == 7 and c["n_clean"] == 3, c
        assert c["n_blank_by_reason"] == {"interpolated": 1, "wide_book": 1}, c
        assert (c["n_duplicate_venue_dropped"], c["n_unchecked_no_book"], c["n_rate_ladder_rows"]) == (1, 1, 5), c
        assert c["n_liquidity_unknown"] == 2, c                         # both Polymarket rows with a book
        gaps = [0.30 - 0.11, 0.50 - 0.355, 0.20 - 0.0596, 0.40 - 0.33, 0.40 - 0.33, 0.10 - 0.05, 0.30 - 0.25]
        assert abs(c["mean_gap_all"] - np.mean(gaps)) < 1e-12, c
        assert abs(c["mean_gap_clean"] - np.mean([0.30 - 0.11, 0.40 - 0.33, 0.30 - 0.25])) < 1e-12, c
        want = {scoreedge.row_id("pressure", k, e, 14, m) for k, e, m in (
            ("ust2y_par", "touch_ge_5.00_by_2026-12-31", "polymarket_1116514"),
            ("ust30y_par", "ge_5.50", "kalshi_KX30YRDIRHM"), ("spy", "close_le_700", "rnfhs"))}
        assert ids == {("2026-12-10_am", "pressure"): want}, ids
        # the comparison on resolved rows: all as logged versus the clean set (same logged scores, fewer rows)
        rec = p[p["market"].notna()].rename(columns={"horizon_sessions": "h"}).copy()
        rec["origin"] = pd.Timestamp("2026-12-10")
        rec["ls_model"] = np.log(rec["model"])
        rec["ls_market"] = np.log(rec["market"])
        rec["br_model"], rec["br_market"] = (1 - rec["model"]) ** 2, (1 - rec["market"]) ** 2
        s = scoreedge.pressure_clean_summary(rec, ids, counts)
        assert s["all"]["model_minus_market_logscore"]["n"] == 7 and s["clean"]["model_minus_market_logscore"]["n"] == 3
        keep = rec[[scoreedge.row_id("pressure", k, e, h, m) in want for k, e, h, m in
                    zip(rec["key"], rec["event"], rec["h"], rec["market_method"])]]
        assert abs(s["clean"]["model_minus_market_logscore"]["mean"] - (keep["ls_model"] - keep["ls_market"]).mean()) < 1e-12
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return c


# ------------------------------------------------------------------ 4. reports inside exit windows (M3)

def _pit(root: Path, stamp: str, start: str, results: list, symbols=("A", "B", "C", "D", "E")) -> None:
    root.mkdir(parents=True, exist_ok=True)
    doc = {"input": {"symbols": list(symbols), "start_date": start, "days": 14}, "fetched_utc": stamp,
           "payload": {"data": {"results": [
               {"symbol": s, "eps": {"estimate": "1.0", "actual": act},
                "report": {"date": d, "timing": tm, "verified": ver}} for s, d, tm, ver, act in results]}}}
    json.dump(doc, open(root / f"{stamp.replace('-', '').replace(':', '')}_x.json", "w"))


SESS_M3 = pd.bdate_range("2026-12-01", "2027-01-29")


def test_react_inside_marks():
    root = Path(tempfile.mkdtemp())
    old = scoreedge.EARNINGS_PIT
    try:
        pit = root / "pit"
        _pit(pit, "2026-12-10T21:47:58Z", "2026-12-10", [
            ("A", "2026-12-14", "pm", True, None),           # reaction 12-15, inside (12-10, 12-16]
            ("B", "2026-12-15", "am", True, None),           # moved by the next snapshot: dropped
            ("C", "2026-12-16", None, False, None),          # unconfirmed: ignored
            ("D", "2026-12-11", "am", True, "1.2"),          # reported on 12-11 (am): reaction 12-11, inside
            ("E", "2026-12-14", None, True, None)])          # unknown timing: 12-14 (am) inside, 12-15 (pm) outside
        _pit(pit, "2026-12-11T21:47:58Z", "2026-12-11", [
            ("A", "2026-12-14", "pm", True, None),
            ("B", "2026-12-22", "am", True, None),           # B's new date, after its exit day
            ("C", "2026-12-16", None, False, None),
            ("D", "2026-12-11", "am", True, "1.2"),
            ("E", "2026-12-14", None, True, None)])
        rep = scoreedge.confirmed_reports(pit)
        got = {(r.ticker, f"{r.report_date:%Y-%m-%d}") for r in rep.itertuples()}
        assert got == {("A", "2026-12-14"), ("B", "2026-12-22"), ("D", "2026-12-11"), ("E", "2026-12-14")}, got
        assert rep.set_index("ticker").loc["A", "recorded_utc"] == "2026-12-11T21:47:58Z"
        rows = (_exit_rows("A", "2026-12-16") + _exit_rows("B", "2026-12-17") + _exit_rows("C", "2026-12-17")
                + _exit_rows("D", "2026-12-11") + _exit_rows("E", "2026-12-14"))
        fn = _run_csv(root / "2026-12-10_am.csv", "2026-12-10_am", rows)
        marks, mrows = scoreedge.react_inside_marks([fn], rep, SESS_M3)
        assert marks == {("2026-12-10_am", "exit"): {"A", "D", "E"}}, marks
        byk = {r["key"]: r for r in mrows}
        assert (byk["A"]["reaction_session"], byk["D"]["reaction_session"], byk["E"]["reaction_session"]) == \
            ("2026-12-15", "2026-12-11", "2026-12-14"), mrows
        # the tracker: d_e unchanged, shown with and without the marked names
        names = ["A", "B", "C", "D", "E"]
        ls_m, ls_q = np.array([-0.5, -1.0, -0.7, -0.2, -0.9]), np.array([-0.6, -0.8, -0.9, -0.4, -1.0])
        df = pd.DataFrame({"run": "2026-12-10_am", "origin": pd.Timestamp("2026-12-10"), "key": names,
                           "section": "exit", "event": "exit3", "ls_model": ls_m, "ls_market": ls_q})
        vix = _vix("2026-12-11")
        elig = {("2026-12-10_am", "exit"): set(names)}
        base = scoreedge.promotion(df, vix, pd.Timestamp("2026-12-10"), runs={"2026-12-10_am"}, eligible=elig)
        withm = scoreedge.promotion(df, vix, pd.Timestamp("2026-12-10"), runs={"2026-12-10_am"}, eligible=elig,
                                    marks=marks)
        e0, e1 = base["episodes"][0], withm["episodes"][0]
        assert e0["d"] == e1["d"] and abs(e1["d"] - float(np.mean(ls_m - ls_q))) < 1e-15
        assert "n_react_inside" not in e0 and "without_react_inside" not in base       # unchanged without marks
        assert e1["n_react_inside"] == 3
        assert abs(e1["d_without_react_inside"] - float(np.mean((ls_m - ls_q)[[1, 2]]))) < 1e-15
        assert {k: v for k, v in withm.items() if k not in ("episodes", "without_react_inside")} == \
            {k: v for k, v in base.items() if k != "episodes"}
        # a pending episode shows the count only
        pend = scoreedge.promotion(df[df["key"] != "C"], vix, pd.Timestamp("2026-12-10"), runs={"2026-12-10_am"},
                                   eligible=elig, marks=marks)
        assert pend["pending"][0]["n_react_inside"] == 3 and "d" not in pend["pending"][0], pend
        # default reader: the module's recorded calendar directory
        scoreedge.EARNINGS_PIT = pit
        assert len(scoreedge.confirmed_reports()) == 4
    finally:
        scoreedge.EARNINGS_PIT = old
        shutil.rmtree(root, ignore_errors=True)
    return sorted(marks[("2026-12-10_am", "exit")])


# ------------------------------------------------------------------ 5. run manifest: coverage detail, SPY snapshot

def test_coverage_detail_and_spy_snapshot():
    df = pd.DataFrame([
        {"section": "exit", "key": "X1", "event": "target", "market": 0.3, "market_method": "rnfhs", "flags": ""},
        {"section": "exit", "key": "X2", "event": "target", "market": np.nan, "market_method": "none",
         "flags": "date_estimated;no_pre_event_expiry"},
        {"section": "exit", "key": "X3", "event": "target", "market": np.nan, "market_method": "none",
         "flags": "pre_event_quotes_unusable;report_date_estimated"},
        {"section": "exit", "key": "X4", "event": "target", "market": np.nan, "market_method": "none",
         "flags": "q_suppressed:few_quotes"},
        {"section": "exit", "key": "X5", "event": "target", "market": np.nan, "market_method": "none", "flags": np.nan},
        {"section": "exit", "key": "X5", "event": "stop", "market": np.nan, "market_method": "none", "flags": ""},
        {"section": "supply_gpu", "key": "g1", "event": "e", "market": 0.4, "market_method": "polymarket_1", "flags": ""},
        {"section": "supply_gpu", "key": "g2", "event": "e", "market": np.nan, "market_method": "polymarket_2",
         "flags": ""},
        {"section": "supply_gpu", "key": "g3", "event": "e", "market": np.nan, "market_method": "none", "flags": ""},
        {"section": "pressure", "key": "spy", "event": "close_le_700", "market": np.nan, "market_method": "rnfhs",
         "flags": ""},
        {"section": "pressure", "key": "c9", "event": "fires", "market": 0.7, "market_method": "rnfhs", "flags": ""},
        {"section": "pressure", "key": "ust2y_par", "event": "ge_5", "market": 0.1, "market_method": "kalshi_X",
         "flags": ""}])
    d = edgerun.market_coverage_detail(df)
    assert d == {"supply_contract_rows_with_market": "1/2", "pressure_contract_rows_with_market": "2/3",
                 "pressure_spy_c9_with_market": "1/2",
                 "exits_without_market_by_cause": {"no_pre_event_expiry": 1, "other": 1, "pre_event_quotes_unusable": 1,
                                                   "q_suppressed:few_quotes": 1}}, d
    assert edgerun.market_coverage(df) == {"exits_target": "1/5", "supply_rows_with_market": "1/3"}   # unchanged
    root = Path(tempfile.mkdtemp())
    old = snapshot.snapshot_dir
    try:
        snapshot.snapshot_dir = lambda t0, tag="": root / f"{pd.Timestamp(t0):%Y-%m-%d}_close"
        t0 = pd.Timestamp("2026-12-14")
        assert edgerun.spy_snapshot_record(t0)["recorded"] is False                 # no snapshot
        (root / "2026-12-14_close").mkdir()
        cf = root / "2026-12-14_close" / "_complete.json"
        json.dump({"ok_share": 1.0}, open(cf, "w"))                                 # before A10: no spy_ok
        pre = edgerun.spy_snapshot_record(t0)
        assert pre["recorded"] is False and pre["ok"] is False, pre
        json.dump({"ok_share": 1.0, "spy_ok": False, "spy_reason": "error: timeout"}, open(cf, "w"))
        bad = edgerun.spy_snapshot_record(t0)
        assert bad == {"ok": False, "reason": "error: timeout", "recorded": True}, bad
        json.dump({"ok_share": 1.0, "spy_ok": True, "spy_reason": "ok: 4 expiries"}, open(cf, "w"))
        good = edgerun.spy_snapshot_record(t0)
        assert good["ok"] is True and good["recorded"] is True
        parts = ("pressure",)
        man = {"parts": {"pressure": {"included": True}}, "spy_snapshot": bad}
        codes, det = edgerun.run_warnings(man, parts, {}, None)
        assert codes == ["spy_snapshot_not_ok"] and det["spy_snapshot_not_ok"] == "error: timeout", (codes, det)
        for ss in (pre, good, None):
            man = {"parts": {"pressure": {"included": True}}, "spy_snapshot": ss}
            assert edgerun.run_warnings(man, parts, {}, None)[0] == [], ss
        man = {"parts": {"live": {"included": True}}, "spy_snapshot": bad}           # no pressure part: no C9 rows
        assert edgerun.run_warnings(man, ("live",), {}, None)[0] == []
    finally:
        snapshot.snapshot_dir = old
        shutil.rmtree(root, ignore_errors=True)
    return d["exits_without_market_by_cause"]


# ------------------------------------------------------------------ 6. engine versions

def test_engine_versions():
    from . import events, live, pressure, supply
    assert live.ENGINE == "edge-live-1.4" and events.ENGINE == "edge-events-1.6"    # A11 (gov-events)
    assert pressure.ENGINE == "pressure-1.3" and supply.ENGINE == "edge-supply-1.2"     # A11 (supply-pressure)
    assert events.MODEL_VERSION.startswith("events-1.6|")
    return {"live": live.ENGINE, "events": events.ENGINE, "pressure": pressure.ENGINE, "supply": supply.ENGINE}


def test_run_manifest_model_versions():
    """run.json names each part's model_version as its rows logged it (parts stubbed: no subprocess, no network); the
    run file is the parts' rows as before."""
    from . import live
    tmp = Path(tempfile.mkdtemp())
    old = (edgerun.ROOT, edgerun.RUNS, edgerun.LOGS, edgerun._start, live.run_origin, snapshot.usable,
           scoreedge.vix_closes)
    t0 = pd.Timestamp("2026-12-14")
    mv = {"pressure": "pressure-1.2|rates,oas=rw63fhs", "supply": "edge-supply-1.1+0123456789"}

    class Done:
        def poll(self):
            return 0
    try:
        edgerun.ROOT, edgerun.RUNS, edgerun.LOGS = tmp, tmp / "runs", tmp / "logs"
        edgerun.RUNS.mkdir()
        edgerun.LOGS.mkdir()

        def fake_start(part, args, run_id):
            pd.DataFrame([{"section": part if part == "pressure" else "supply_gpu", "key": "k", "event": "e",
                           "horizon_sessions": 1, "model": 0.25, "market": np.nan, "model_version": mv[part]}] * 2
                         ).to_csv(edgerun.RUNS / f"{run_id}.{part}.csv", index=False)
            lf = edgerun.LOGS / f"{run_id}_{part}.log"
            lf.write_text("")
            return Done(), lf
        edgerun._start = fake_start
        live.run_origin = lambda run, now: t0
        snapshot.usable = lambda d: (False, "test")
        scoreedge.vix_closes = lambda cutoff=None, refresh=True: (_vix("2026-12-11"), {"stale": False})
        out = edgerun.run("pm", tag="t", parts=("pressure", "supply"))
        man = json.load(open(edgerun.RUNS / "2026-12-14_pm_t.run.json"))
        assert man["model_versions"] == {"pressure": [mv["pressure"]], "supply": [mv["supply"]]}, man["model_versions"]
        t = pd.read_csv(out)
        assert len(t) == 4 and sorted(t["model_version"].unique()) == sorted(mv.values())
    finally:
        (edgerun.ROOT, edgerun.RUNS, edgerun.LOGS, edgerun._start, live.run_origin, snapshot.usable,
         scoreedge.vix_closes) = old
        shutil.rmtree(tmp, ignore_errors=True)
    return man["model_versions"]


# ------------------------------------------------------------------ 2 and 7. end to end

def test_scoreedge_main_a10_integration():
    from . import pressdata as pdx, pressres, scorex
    tmp = Path(tempfile.mkdtemp())
    runs, scores, pit, arch = tmp / "runs", tmp / "scores", tmp / "pit", tmp / "chains"
    runs.mkdir()
    arch.mkdir()
    rows = []
    for nm in ("A", "B", "C"):
        rows += _exit_rows(nm, "2026-12-11")
    for nm, p, q in (("A", 0.05, 0.04), ("B", 0.10, 0.20)):
        rows.append({"section": "drop", "key": nm, "event": "x3_next_session", "exit_day": "2026-12-11", "model": p,
                     "market": q, "other": 0.06, "flags": "approximate"})
    _run_csv(runs / "2026-12-10_am.csv", "2026-12-10_am", rows)
    pd.DataFrame([{"name": nm, "sig_mad": 0.02, "S0": 100.0} for nm in ("A", "B", "C")]).to_csv(
        runs / "2026-12-10_am.wide.csv", index=False)
    bars = _bar_frame([("2026-12-10", "A", 100, 101, 99, 100), ("2026-12-11", "A", 101, 121, 100, 118),
                       ("2026-12-10", "B", 100, 101, 99, 100), ("2026-12-11", "B", 99, 99, 83, 84),
                       ("2026-12-10", "C", 100, 101, 99, 100), ("2026-12-11", "C", 100, 102, 99, 101)])
    b_all = tmp / "bars.parquet"
    bars.to_parquet(b_all, index=False)
    # the recorded calendar confirms C's report on 12-11 before the open: C's window (12-10, 12-11] holds it
    _pit(pit, "2026-12-10T21:47:58Z", "2026-12-10", [("C", "2026-12-11", "am", True, None)], symbols=("A", "B", "C"))
    old = (pdx.cboe, pdx.fred, pressres.complete_through, scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES,
           scoreedge.EARNINGS_PIT, callres.ARCHIVE)
    try:
        _stub_vix_sources(_vix("2026-12-11"), _vix("2026-12-11"))
        pressres.complete_through = lambda now=None: pd.Timestamp("2026-12-11")
        scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES = scores, runs, scores
        scoreedge.EARNINGS_PIT, callres.ARCHIVE = pit, arch
        scoreedge.main(["--bars", str(b_all)])
        s = json.load(open(scores / "summary.json"))
        x3 = s["drop:x3_next_session"]
        assert x3["label"] == "Q approximate (section 9)" and x3["n"] == 2 and abs(x3["event_rate"] - 0.5) < 1e-12, x3
        assert "label" not in s["exit:exit3"]
        assert s["react_inside_window"]["n"] == 1 and s["react_inside_window"]["rows"][0]["key"] == "C", s["react_inside_window"]
        ep = s["promotion"]["episodes"][0]
        want = np.mean([scoreedge.cat_scores(np.array([0.3, 0.3, 0.4]), y)[0]
                        - scoreedge.cat_scores(np.array([0.25, 0.35, 0.40]), y)[0] for y in (0, 1, 2)])
        assert abs(ep["d"] - want) < 1e-12 and ep["n_react_inside"] == 1, ep              # d_e unchanged
        want_wo = np.mean([scoreedge.cat_scores(np.array([0.3, 0.3, 0.4]), y)[0]
                           - scoreedge.cat_scores(np.array([0.25, 0.35, 0.40]), y)[0] for y in (0, 1)])
        assert abs(ep["d_without_react_inside"] - want_wo) < 1e-12, ep
        r = pd.read_csv(scores / "rows.csv")
        ex = r[r["section"] == "exit"].set_index("key")["react_inside_window"]
        assert ex.to_dict() == {"A": False, "B": False, "C": True}, ex
        assert s["call_rows_informational"]["n_call_rows"] == 0 and "error" not in s["call_rows_informational"]
        assert s["pressure_market_clean"]["runs"] == {} and "error" not in s["pressure_market_clean"]
        assert s["pressure_market_clean"]["promotion_informational"]["n_resolved"] == 0
    finally:
        (pdx.cboe, pdx.fred, pressres.complete_through, scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES,
         scoreedge.EARNINGS_PIT, callres.ARCHIVE) = old
        shutil.rmtree(tmp, ignore_errors=True)
    return {"d": round(ep["d"], 6), "d_without": round(ep["d_without_react_inside"], 6)}


TESTS = (test_callres_wired, test_pressure_clean_sets, test_react_inside_marks, test_coverage_detail_and_spy_snapshot,
         test_engine_versions, test_run_manifest_model_versions, test_scoreedge_main_a10_integration)

if __name__ == "__main__":
    for t in TESTS:
        print(f"{t.__name__}: {t()}")
    print(f"all {len(TESTS)} A10 integration tests passed")
