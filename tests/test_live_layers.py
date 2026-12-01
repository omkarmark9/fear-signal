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
    sess = pd.bdate_range("2023-10-02", "2026-11-27")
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
    for k in range(5, len(sess) - 8):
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
