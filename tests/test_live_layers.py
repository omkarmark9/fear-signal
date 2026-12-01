import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "live"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


EP = _load("earnings_pit", "research/live/earnings_pit.py")
L = _load("layers", "research/live/layers.py")

from fearsignal import frozen, universe  # noqa: E402
from fearsignal.trading import explore  # noqa: E402

CAL = ROOT / "data/raw/earnings_calendar.json"
needs_cal = pytest.mark.skipif(not CAL.exists(), reason="vendor calendar not present")


@needs_cal
def test_the_live_reaction_rule_matches_the_repos_rule_on_every_verified_report(tmp_path):
    rows = [r for r in json.loads(CAL.read_text())["rows"] if r["report"].get("verified")]
    last = max(pd.Timestamp(r["report"]["date"]) for r in rows)           # through the calendar's last report
    sess = pd.bdate_range("2023-10-02", last + pd.Timedelta(days=14))
    from fearsignal.trading import calendar
    sess = sess[calendar.scheduled(sess)]
    tick = universe.tickers()
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"rows": rows}))
    prices = types.SimpleNamespace(dates=sess, adj_close=pd.DataFrame(columns=tick))
    ref = explore.earnings_sessions(types.SimpleNamespace(earnings=None, earnings_path=path, prices=prices))
    by_date = {}
    for r in rows:
        by_date.setdefault(pd.Timestamp(r["report"]["date"]), []).append(r)
    n = 0
    for k in range(5, len(sess) - 1):
        o, t = sess[k], sess[k + 1]
        near = [r for d, rs in by_date.items() if o - pd.Timedelta(days=10) <= d <= o + pd.Timedelta(days=12) for r in rs]
        fl = EP.flags(near, o, horizon=1)
        got = {tk for tk, v in fl["verified"].items() if str(t.date()) in v}
        want = set(ref.columns[ref.loc[t].to_numpy(bool)])
        assert got == want, (str(t.date()), got ^ want)
        n += len(want)
    assert n > 1500


def test_unverified_dates_leave_the_name_on_raw_q_and_a_missing_timing_takes_the_habit(monkeypatch):
    monkeypatch.setattr(EP, "habitual_timing", lambda: {"MDB": "pm"})
    rows = [{"symbol": "MDB", "report": {"date": "2026-12-01", "timing": None, "verified": True}},
            {"symbol": "SNOW", "report": {"date": "2026-12-02", "timing": "am", "verified": False}},
            {"symbol": "ZZZZ", "report": {"date": "2026-12-02", "timing": "am", "verified": True}}]
    fl = EP.flags(rows, "2026-12-01")
    assert fl["verified"] == {"MDB": ["2026-12-02"]}                   # pm by habit: reacts the next session
    assert fl["uncertain"] == {"SNOW": ["2026-12-02", "2026-12-03"]}    # within one session of 12-02
    assert fl["timing_filled"] == {"MDB": "pm"}
    sp = {"params": {"p_E": 0.3352, "d_N": -0.1409}}
    q = pd.Series({"MDB": 0.04, "SNOW": 0.05, "NVDA": 0.03})
    df = L.f2_q(q, fl, "2026-12-02", sp)
    assert df.loc["MDB", "q_F2"] == 0.3352 and df.loc["MDB", "reaction"]
    assert df.loc["SNOW", "q_F2"] == 0.05 and df.loc["SNOW", "uncertain"]
    z = np.log(0.03 / 0.97) - 0.1409
    assert df.loc["NVDA", "q_F2"] == pytest.approx(1 / (1 + np.exp(-z)))


def test_half_day_layer_at_c_one_is_v3s_own_q_next():
    sp3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
    A = np.asarray(sp3["stock_model"]["A"], float)
    A = A / A.sum(axis=1, keepdims=True)
    s = np.asarray(sp3["stock_model"]["s"], float)
    alpha = np.random.default_rng(0).dirichlet(np.ones(3), 20)
    v3 = (alpha @ A) @ ((1 - sp3["dev_zero_rate"]) * 2 * norm.sf(3 / s))
    assert np.allclose(L.h_q(alpha, sp3, 1.0), v3)
    assert np.all(L.h_q(alpha, sp3, 0.39) < 0.25 * v3)


def test_thinning_keeps_the_counts_at_r_one_and_empties_them_at_r_zero():
    c = np.array([0, 0, 1, 2, 3, 5, 8, 13, 21, 34] * 4)
    full = L.thinned_counts(c, 1.0)
    assert full["mean"] == pytest.approx(c.mean()) and full["p_zero"] == pytest.approx(0.2)
    assert L.thinned_counts(c, 0.0)["q95"] == 0
    small = L.thinned_counts(c, 0.05)
    assert small["mean"] == pytest.approx(0.05 * c.mean()) and small["q95"] <= 2


def test_vol_layer_with_identity_parameters_is_the_yardstick():
    sp3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
    tk = ["A", "B", "C"]
    sigma = pd.Series([0.02, 0.03, 0.05], index=tk)
    P = pd.DataFrame({"P_calm": [0.9, 0.5, 0.1], "P_stressed": [0.08, 0.4, 0.3], "P_panic": [0.02, 0.1, 0.6]}, index=tk)
    ident = {"kappa": {"5": 0.95, "20": 0.95}, "params": {"5": {"c": 0.0, "b": 1.0, "g_E5": 0.0},
                                                         "20": {"c": 0.0, "b": 1.0, "g_E5": 0.0}}}
    no = pd.Series(False, index=tk)
    vf = L.v1_forecast(sigma, P, no, no, sp3, ident)
    assert np.allclose(vf.F_5, vf.Fv1_5) and np.allclose(vf.F_20, vf.Fv1_20)
    earn = {"kappa": ident["kappa"], "params": {**ident["params"], "5": {"c": 0.0, "b": 1.0, "g_E5": 1.0}}}
    vf2 = L.v1_forecast(sigma, P, pd.Series([True, False, False], index=tk), pd.Series([False, False, True], index=tk),
                        sp3, earn)
    assert vf2.Fv1_5["A"] == pytest.approx(np.e * vf2.F_5["A"]) and np.isnan(vf2.Fv1_5["C"])
    assert vf2.Fv1_5["B"] == pytest.approx(vf2.F_5["B"])


def test_ewc_matches_its_definition_and_the_read_waits_for_the_sample():
    d = np.random.default_rng(1).normal(0.1, 1, 252)
    e = L.ewc(d)
    T, u = len(d), (np.arange(1, 253) - 0.5) / 252
    lam = [np.sqrt(2 / T) * np.sum(np.cos(np.pi * j * u) * (d - d.mean())) for j in range(1, 9)]
    assert e["se"] == pytest.approx(np.sqrt(np.mean(np.square(lam)) / T))
    assert L.p_one_sided(1.8595) == pytest.approx(0.05, abs=1e-3)       # t(8) one-sided 5% critical value
    with pytest.raises(SystemExit, match="waits"):
        L.read(now="2027-01-04T00:00:00Z")


def _transcript(path, calls):
    lines = []
    for k, (inp, payload) in enumerate(calls):
        lines.append({"timestamp": f"2026-12-01T21:{k:02d}:00Z", "message": {"content": [
            {"type": "tool_use", "id": f"toolu_{k:08d}", "name": EP.TOOL, "input": inp}]}})
        lines.append({"timestamp": f"2026-12-01T21:{k:02d}:05Z", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"toolu_{k:08d}",
             "content": [{"type": "text", "text": json.dumps(payload)}]}]}})
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_snapshots_are_collected_verbatim_once_and_chosen_point_in_time(tmp_path, monkeypatch):
    monkeypatch.setattr(EP, "DIR", tmp_path / "pit")
    monkeypatch.setattr(EP, "MANIFEST", tmp_path / "pit" / "MANIFEST.jsonl")
    names = universe.tickers()
    pay = {"data": {"results": [{"symbol": "MRVL", "report": {"date": "2026-12-01", "timing": "pm", "verified": True}}]}}
    tr = tmp_path / "t.jsonl"
    _transcript(tr, [({"symbols": names, "start_date": "2026-12-01", "days": 14}, pay),
                     ({"symbols": ["MRVL"], "start_date": "2026-12-01", "days": 14}, pay),     # not universe-wide
                     ({"symbols": names, "start_date": "2026-11-20", "days": 7}, pay)])
    new = EP.collect([tr])
    assert [n["start_date"] for n in new] == ["2026-12-01", "2026-11-20"]
    assert EP.collect([tr]) == []                                       # already saved: nothing new
    s = EP.snapshot_for("2026-12-01", "2026-12-01T22:00:00Z")
    assert s["start_date"] == "2026-12-01" and s["rows_data"] == pay["data"]["results"]
    assert EP.snapshot_for("2026-12-01", "2026-12-01T20:00:00Z") is None    # written before any snapshot
    assert EP.snapshot_for("2026-12-03", "2026-12-03T22:00:00Z") is None    # fetched before the origin's date
    f = EP.DIR / s["file"]
    f.write_text(f.read_text().replace("MRVL", "MRVX"))
    with pytest.raises(SystemExit, match="SHA-256"):
        EP.snapshot_for("2026-12-01", "2026-12-01T22:00:00Z")


def test_a_result_the_harness_saved_to_a_file_is_read_in_both_formats(tmp_path):
    pay = {"data": {"results": [{"symbol": "NVDA", "bars": []}]}, "guide": "g"}
    whole = tmp_path / "whole.txt"
    whole.write_text(json.dumps(pay))                                  # the payload itself
    parts = tmp_path / "parts.txt"
    parts.write_text(json.dumps([{"type": "text", "text": json.dumps(pay)}]))   # a list of content parts
    for f in (whole, parts):
        got, why = EP._results(f"Error: result exceeds maximum allowed tokens. Output has been saved to {f}.\nFormat: ...")
        assert why is None and got == pay
    assert EP._results("Output has been saved to /nonexistent/x.txt.")[0] is None


def test_rh_bars_saves_only_the_two_standard_batches_from_the_fixed_start(tmp_path, monkeypatch):
    RB = _load("rh_bars", "research/live/rh_bars.py")
    monkeypatch.setattr(RB, "DIR", tmp_path / "rh")
    U = universe.tickers()
    def res(syms):
        return {"data": {"results": [{"symbol": s, "bars": [{"begins_at": "2026-11-30T00:00:00Z", "close_price": "1",
                                                              "low_price": "1"}]} for s in syms]}, "guide": "g"}
    base = {"interval": "day", "adjustment_type": "all", "bounds": "regular", "end_time": "2026-12-01"}
    lines = []
    calls = [({**base, "symbols": U[:75], "start_time": "2026-11-13"}, res(U[:75])),
             ({**base, "symbols": U[75:], "start_time": "2026-11-13"}, res(U[75:])),
             ({**base, "symbols": U[:2], "start_time": "2026-11-13"}, res(U[:2])),          # not a standard batch
             ({**base, "symbols": U[:75], "start_time": "2026-11-19"}, res(U[:75]))]         # not the fixed start
    for k, (inp, pay) in enumerate(calls):
        lines.append({"timestamp": f"2026-12-02T00:1{k}:00Z", "message": {"content": [
            {"type": "tool_use", "id": f"toolu_rh{k}", "name": RB.TOOL, "input": inp}]}})
        lines.append({"timestamp": f"2026-12-02T00:1{k}:05Z", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"toolu_rh{k}", "content": [{"type": "text", "text": json.dumps(pay)}]}]}})
    tr = tmp_path / "t.jsonl"
    tr.write_text("".join(json.dumps(x) + "\n" for x in lines))
    out = RB.save([tr])
    assert out["written"] == ["bars_batch1_20261113_20261130.json", "bars_batch2_20261113_20261130.json"]
    assert RB.save([tr])["kept_existing_identical"] == out["written"]


# --------------------------------------------------------------------------- review fixes (2026-12-01)

import live_synth as SY  # noqa: E402

LC = L.livecal
G = L.guard


def _calls(path, calls):
    """A transcript with tool calls: each call is (input, payload or None for a failed call, timestamp, content)."""
    lines = []
    for k, (inp, pay, ts, how) in enumerate(calls):
        lines.append({"timestamp": ts, "message": {"content": [
            {"type": "tool_use", "id": f"toolu_x{k:07d}", "name": EP.TOOL, "input": inp}]}})
        if pay is None:
            res = {"type": "tool_result", "tool_use_id": f"toolu_x{k:07d}", "is_error": True, "content": "boom"}
        else:
            text = json.dumps(pay)
            res = {"type": "tool_result", "tool_use_id": f"toolu_x{k:07d}",
                   "content": text if how == "string" else [{"type": "text", "text": text}]}
        lines.append({"timestamp": ts, "message": {"content": [res]}})
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def _pit(monkeypatch, tmp_path):
    monkeypatch.setattr(EP, "DIR", tmp_path / "pit")
    monkeypatch.setattr(EP, "MANIFEST", tmp_path / "pit" / "MANIFEST.jsonl")
    monkeypatch.setattr(EP, "habitual_timing", lambda: {})


PAY = {"data": {"results": [{"symbol": "NTAP", "year": 2027, "quarter": 2, "eps": {"actual": None},
                             "report": {"date": "2026-12-01", "timing": "pm", "verified": True}},
                            {"symbol": "SNOW", "year": 2027, "quarter": 3, "eps": {"actual": None},
                             "report": {"date": "2026-12-03", "timing": "am", "verified": False}}]}}


def test_collect_saves_only_the_declared_call_shape_and_reports_the_rest(tmp_path, monkeypatch, capsys):
    _pit(monkeypatch, tmp_path)
    names = universe.tickers()
    ok = {"symbols": names, "start_date": "2026-12-01", "days": 14}
    tr = tmp_path / "t.jsonl"
    _calls(tr, [({"symbols": names, "start_date": "2026-12-01", "end_date": "2026-12-15"}, PAY, "2026-12-01T21:00:00Z", "list"),
                ({"symbols": names, "start_date": "2026-12-01"}, PAY, "2026-12-01T21:01:00Z", "list"),
                ({**ok, "filter": "high_market_cap"}, PAY, "2026-12-01T21:02:00Z", "list"),
                ({**ok, "days": True}, PAY, "2026-12-01T21:03:00Z", "list"),
                (ok, None, "2026-12-01T21:04:00Z", "list"),
                (ok, PAY, "2026-12-01T21:05:00Z", "string")])
    new = EP.collect([tr])
    assert [(n["start_date"], n["days"]) for n in new] == [("2026-12-01", 14)]
    err = capsys.readouterr().err
    assert err.count("skipped universe-wide call") == 5 and "end_date" in err and "failed" in err
    with open(EP.MANIFEST, "a") as fh:                                 # a malformed entry never blocks the others
        fh.write(json.dumps({"file": "x.json", "sha256": "0", "fetched_utc": "2026-12-01T21:30:00Z",
                             "start_date": "2026-12-01", "days": None}) + "\n")
    s = EP.snapshot_for("2026-12-01", "2026-12-01T22:00:00Z", "2026-12-02")
    assert s is not None and s["rows_data"] == PAY["data"]["results"]


def test_a_snapshot_fetched_at_or_after_the_targets_open_is_never_used(tmp_path, monkeypatch):
    _pit(monkeypatch, tmp_path)
    ok = {"symbols": universe.tickers(), "start_date": "2026-12-01", "days": 14}
    late = {"data": {"results": PAY["data"]["results"][:1]}}
    tr = tmp_path / "t.jsonl"
    _calls(tr, [(ok, PAY, "2026-12-01T21:30:00Z", "list"), (ok, late, "2026-12-02T15:00:00Z", "list")])
    EP.collect([tr])
    assert EP.snapshot_for("2026-12-01", "2026-12-02T16:00:00Z")["fetched_utc"] == "2026-12-02T15:00:00Z"
    s = EP.snapshot_for("2026-12-01", "2026-12-02T16:00:00Z", "2026-12-02")
    assert s["fetched_utc"] == "2026-12-01T21:30:00Z"


def test_results_reads_string_content_and_every_saved_file_shape(tmp_path):
    pay = {"data": {"results": []}}
    assert EP._results(json.dumps(pay)) == (pay, None)
    bad = tmp_path / "bad.txt"
    bad.write_text("not json")
    got, why = EP._results(f"Output has been saved to {bad}.")
    assert got is None and "not JSON" in why
    whole = tmp_path / "whole.txt"
    whole.write_text(json.dumps(pay))
    assert EP._results([{"type": "text", "text": f"Output has been saved to {whole}."}]) == (pay, None)


def test_flags_handle_tentative_dates_on_the_origin_stale_rows_and_missing_reports(monkeypatch):
    monkeypatch.setattr(EP, "habitual_timing", lambda: {})
    rows = [{"symbol": "SNOW", "report": {"date": "2026-12-01", "timing": "am", "verified": False}},
            {"symbol": "CRM", "report": {"date": "2026-11-30", "timing": "pm", "verified": False}},
            {"symbol": "NVDA", "report": {"date": "2026-11-20", "timing": "am", "verified": False}},
            {"symbol": "ANET", "year": 2027, "quarter": 1, "report": {"date": "2026-12-03", "timing": "am", "verified": True}},
            {"symbol": "ANET", "year": 2027, "quarter": 1, "report": {"date": "2026-12-08", "timing": "am", "verified": False}},
            {"symbol": "MDB", "report": None}, {"symbol": "CRWD"}]
    fl = EP.flags(rows, "2026-12-01")
    assert fl["uncertain"] == {"SNOW": ["2026-12-02"], "CRM": ["2026-12-02"]}     # tentative on the origin itself
    assert fl["verified"] == {"ANET": ["2026-12-03"]}                              # its stale tentative row dropped
    assert fl["rows_skipped"] == ["MDB", "CRWD"]


def test_layers_are_refused_at_or_after_the_targets_open(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 14:30", tz="UTC"))
    with pytest.raises(SystemExit, match="opened"):
        L.make("2026-12-02")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 01:00", tz="UTC"))
    with pytest.raises(ValueError, match="later than the clock"):
        L.make("2026-12-02", written_utc="2026-12-02T02:00:00Z")


def test_the_samples_skip_half_days_for_f2_and_declared_closures_for_both(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    f2, v1 = L.f2_sample(), L.v1_sample()
    assert len(f2) == 252 and len(v1) == 252 and f2[0] == v1[0] == pd.Timestamp("2026-12-02")
    assert not f2.isin(forecast_half_days()).any() and pd.Timestamp("2026-12-24") in v1
    SY.declare(monkeypatch, LC, tmp_path, ["2027-01-13"])
    f2c, v1c = L.f2_sample(), L.v1_sample()
    assert pd.Timestamp("2027-01-13") not in f2c and pd.Timestamp("2027-01-13") not in v1c
    assert len(f2c) == len(v1c) == 252 and f2c[-1] > f2[-1] and v1c[-1] > v1[-1]


def forecast_half_days():
    from fearsignal.forecast import HALF_DAYS
    return HALF_DAYS


def _committed(monkeypatch, at=None):
    """Treat every version in the lock file as committed at its declared time (or at ``at``)."""
    monkeypatch.setattr(LC, "lock_history", lambda: ({LC._key(v["code_sha256"]): LC.utc(at or v["declared_utc"])
                                                      for v in (LC.lock_doc() or {"versions": []})["versions"]}, []))


def _lockdir(tmp_path, monkeypatch, versions=(("A", "2026-12-01T20:00:00Z"),)):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(LC, "LAYERS_LOCK", tmp_path / "lock.json")
    _committed(monkeypatch)
    (tmp_path / "ls").mkdir(exist_ok=True)
    (tmp_path / "lock.json").write_text(json.dumps({"specs_sha256": L.spec_sha(), "versions": [
        {"code_sha256": {"f": c}, "declared_utc": t} for c, t in versions]}))


def _tail(tmp_path, d, gain=0.01, code="A", written=None, fetched=None, specs=None, hits=1, gcode=None):
    ds, o = str(d.date()), LC.open_utc(d)
    (tmp_path / f"layers_{ds}.json").write_text("{}")
    doc = {"target_session": ds, "scoreable": True, "scored_at_utc": LC.iso(o + pd.Timedelta(hours=8)),
           "code": {"sha256": {"f": code}, "dirty": False},
           "guarded_score": {"scoreable": True, "code": {"sha256": {"f": gcode or code}, "dirty": False},
                             "scored_at_utc": LC.iso(o + pd.Timedelta(hours=7))},
           "F2": {"log_loss_gain": gain, "brier_gain": gain / 10, "reaction_rows": 2, "reaction_hits": hits},
           "layers_file": {"written_utc": written or LC.iso(o - pd.Timedelta(hours=10)),
                           "earnings_snapshot": {"fetched_utc": fetched or LC.iso(o - pd.Timedelta(hours=12))},
                           "provenance": {"specs_sha256": specs or L.spec_sha(), "code": {"sha256": {"f": code}, "dirty": False}}}}
    (tmp_path / "ls" / f"tail_{ds}.json").write_text(json.dumps(doc))


def _vol(tmp_path, o, h, diff=-0.01, code="A"):
    t = LC.next_session(o)
    (tmp_path / f"layers_{t.date()}.json").write_text("{}")
    doc = {"origin": str(o.date()), "h": h, "diff_layer_minus_yardstick": diff,
           "scored_at_utc": LC.iso(LC.open_utc(t) + pd.Timedelta(days=40)), "code": {"sha256": {"f": code}, "dirty": False},
           "layers": {"target_session": str(t.date()), "written_utc": LC.iso(LC.open_utc(t) - pd.Timedelta(hours=10)),
                      "earnings_snapshot": None,
                      "provenance": {"specs_sha256": L.spec_sha(), "code": {"sha256": {"f": code}, "dirty": False}}}}
    (tmp_path / "ls" / f"vol_h{h}_{o.date()}.json").write_text(json.dumps(doc))


def test_the_read_counts_only_files_written_on_time_by_declared_code(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    _lockdir(tmp_path, monkeypatch, versions=(("A", "2026-12-01T20:00:00Z"), ("C", "2030-01-01T00:00:00Z")))
    monkeypatch.setattr(LC, "code_info", lambda: {"sha256": {"f": "A"}, "git_head": "h", "dirty": False})
    rng = np.random.default_rng(0)
    tg, org = L.f2_sample(), L.v1_sample()
    for d in tg:
        _tail(tmp_path, d, gain=0.01 + 0.01 * rng.normal())
    for o in org:
        for h in (5, 20):
            _vol(tmp_path, o, h, diff=-0.01 + 0.01 * rng.normal())
    now = "2029-06-01T00:00:00Z"
    r = L.read(now=now)
    assert r["F2"]["missing_sessions"] == {} and r["F2"]["passed"] and r["V1"][5]["missing_origins"] == {}
    assert r["F2"]["reaction_hit_rate"]["rate"] == 0.5 and r["V1"][20]["passed_holm"]
    o0 = LC.open_utc(tg[0])
    _tail(tmp_path, tg[0], written=LC.iso(o0 + pd.Timedelta(minutes=1)))
    _tail(tmp_path, tg[1], code="B")
    _tail(tmp_path, tg[2], fetched=LC.iso(LC.open_utc(tg[2])))
    _tail(tmp_path, tg[3], specs={"config/x.json": "0"})
    _tail(tmp_path, tg[4], code="C")                                   # declared, but only after it was used
    (tmp_path / f"layers_{tg[5].date()}.json").unlink()
    _tail(tmp_path, tg[6], gcode="B")                                  # its guarded score came from undeclared code
    (tmp_path / "ls" / f"tail_{tg[7].date()}.json").write_text("{not json")
    miss = L.read(now=now)["F2"]["missing_sessions"]
    assert set(miss) == {str(d.date()) for d in tg[:8]}
    assert "its guarded score" in miss[str(tg[6].date())] and miss[str(tg[7].date())] == "unreadable tail file"
    assert "not written before" in miss[str(tg[0].date())] and "snapshot" in miss[str(tg[2].date())]
    assert "not declared" in miss[str(tg[1].date())] and "not declared" in miss[str(tg[4].date())]
    assert "specs" in miss[str(tg[3].date())] and miss[str(tg[5].date())] == "no layers file"
    monkeypatch.setattr(LC, "code_info", lambda: {"sha256": {"f": "Z"}, "git_head": "h", "dirty": False})
    with pytest.raises(SystemExit, match="refuses"):
        L.read(now=now)
    assert L.read(now=now, reason="test")["problems"] == ["the code running the read is not a declared version"]


def _insample(hits_every=10, hit_first=6):
    dates = LC.sessions_between("2025-06-02", "2026-11-23")
    rows = []
    for k, d in enumerate(dates):
        rows.append((d, True, 1.0 if k % hits_every < hit_first else 0.0, 0.3352))
        rows.append((d, True, 0.0, 0.3352))
        rows += [(d, False, 0.0, 0.03)] * 8
    return pd.DataFrame(rows, columns=["date", "e", "y", "q2"])


def test_the_harm_stop_and_the_drift_label(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    _lockdir(tmp_path, monkeypatch)
    monkeypatch.setattr(L, "_insample_f2", lambda: _insample())
    tg = L.f2_sample()
    for d in tg[:125]:
        _tail(tmp_path, d, gain=-0.05 + 0.001 * (hash(str(d)) % 7))
    m = L.f2_monitor(tg[124], tg[125])
    assert m["harm_stop"]["t"] is None and m["displayed"] and m["drift"]["sessions"] == 252
    ins = _insample()
    k_ins = 252 - len(LC.sessions_between("2026-11-24", tg[124]))       # in-sample sessions inside the window
    sub = ins[ins.date.isin(sorted(ins.date.unique())[-k_ins:]) & ins.e]
    assert m["drift"]["rate"] == pytest.approx((sub.y.sum() + 125) / (len(sub) + 2 * 125)) and m["label"] is None
    _tail(tmp_path, tg[125], gain=-0.05)
    m = L.f2_monitor(tg[125], tg[126])
    assert m["harm_stop"]["t"] < -2 and m["harm_stop"]["triggered"] and not m["displayed"]
    for d in tg[:126]:
        (tmp_path / "ls" / f"tail_{d.date()}.json").unlink()
    (tmp_path / f"layers_{tg[126].date()}.json").write_text(json.dumps({"F2": {"harm_stop": {"triggered": True}}}))
    assert L.f2_monitor(tg[127], tg[128])["harm_stop"]["triggered"]           # once stopped, stopped
    monkeypatch.setattr(L, "_insample_f2", lambda: _insample(hit_first=0))
    assert L.f2_monitor(tg[0] - pd.Timedelta(days=1), tg[0])["label"] == "outside validated range"


def test_lock_declares_versions_from_committed_code_only(tmp_path, monkeypatch):
    monkeypatch.setattr(LC, "LAYERS_LOCK", tmp_path / "lock.json")
    _committed(monkeypatch)
    monkeypatch.setattr(LC, "code_info", lambda: {"sha256": {"f": "A"}, "git_head": "h", "dirty": False})
    monkeypatch.setattr(L, "subprocess", types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(stdout=" M x\n")))
    with pytest.raises(SystemExit, match="commit"):
        L.lock("first")
    monkeypatch.setattr(L, "subprocess", types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(stdout="")))
    v = L.lock("first")
    assert v["number"] == 1 and json.loads((tmp_path / "lock.json").read_text())["specs_sha256"] == L.spec_sha()
    with pytest.raises(SystemExit, match="declared already"):
        L.lock("again")


def test_make_writes_provenance_and_isolates_a_failing_layer(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    _pit(monkeypatch, tmp_path)
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    monkeypatch.setattr(LC, "LAYERS_LOCK", tmp_path / "lock.json")
    monkeypatch.setattr(L, "_insample_f2", lambda: _insample())
    s = SY.state(monkeypatch, G, SY.panel(end="2026-12-01"))
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s)
    (tmp_path / "forecast_2026-12-02.json").write_text(json.dumps({**G.make(s, "2026-12-02"),
                                                                    "made_at_utc": "2026-12-02T00:20:00Z"}, default=float))
    tr = tmp_path / "t.jsonl"
    _calls(tr, [({"symbols": universe.tickers(), "start_date": "2026-12-01", "days": 14}, PAY, "2026-12-01T22:00:00Z", "list")])
    EP.collect([tr])
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 00:30", tz="UTC"))
    lay = L.make("2026-12-02")
    assert lay["F2"]["computed"] and lay["F2"]["reaction_names"] == ["NTAP"] and lay["F2"]["uncertain_names"] == ["SNOW"]
    assert lay["F2"]["displayed"] and lay["F2"]["drift"]["sessions"] == 252 and lay["H"]["computed"] is False
    assert lay["V1"]["computed"] and lay["V1"]["earnings_in_next_5"] == ["NTAP"]
    assert lay["target_open_utc"] == "2026-12-02T14:30:00Z" and lay["provenance"]["specs_sha256"] == L.spec_sha()
    assert lay["earnings_snapshot"]["fetched_utc"] == "2026-12-01T22:00:00Z"

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(L, "_f2_part", boom)
    lay2 = L.make("2026-12-02")
    assert lay2["F2"] == {"computed": False, "error": "RuntimeError: boom"} and lay2["V1"]["computed"]


def test_a_v1_window_over_a_declared_closure_is_scored_on_live_sessions(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    s = SY.state(monkeypatch, G, SY.panel(end="2026-12-11", drop=["2026-12-02"]))
    assert G.broken(s.guard) == [] and s.guard["masked"] == []
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(L, "SCORES", tmp_path / "ls")
    (tmp_path / "forecast_2026-12-01.json").write_text(json.dumps({"data": {"source": "yahoo"}}))
    st = {t: {"F_5": 0.002, "Fv1_5": 0.0018, "F_20": 0.008, "Fv1_20": 0.007} for t in SY.UNIVERSE}
    (tmp_path / "layers_2026-12-01.json").write_text(json.dumps({
        "made_from_close_of": "2026-11-30", "target_session": "2026-12-01", "written_utc": "2026-12-01T00:30:00Z",
        "V1": {"computed": True, "stocks": st}}))
    monkeypatch.setattr(LC, "write_problems", lambda now=None: [])
    done = L.score_vol(states={"yahoo": s}, now="2026-12-12T00:00:00Z")
    assert [p.name for p in done] == ["vol_h5_2026-11-30.json"]                  # h = 20 is not complete yet
    doc = json.loads(done[0].read_text())
    assert doc["window"] == ["2026-12-01", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]
    assert doc["stocks"] == len(SY.UNIVERSE) and doc["target_bars"]["bars"] == "yahoo"
