import importlib.util
import json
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


G = _load("guard", "research/live/guard.py")
AL = _load("alarm", "research/live/alarm.py")

from fearsignal import features, forecast  # noqa: E402
from fearsignal.data import Panel  # noqa: E402


def _panel(dates, n=3, holes=()):
    T = len(dates)
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, n)), axis=0))
    lo = c * np.exp(-np.abs(rng.normal(0, 0.01, (T, n))))
    for (t, j) in holes:
        c[t, j] = np.nan
        lo[t, j] = np.nan
    return Panel(pd.DatetimeIndex(dates), [f"S{j}" for j in range(n)], c.copy(), c.copy(), lo)


def test_gap_mask_marks_only_post_freeze_bars_that_follow_a_missing_session():
    dates = pd.bdate_range("2026-11-16", "2026-12-04")
    dates = dates[dates != pd.Timestamp("2026-11-26")]               # Thanksgiving: not a session
    i = {d: k for k, d in enumerate(dates)}
    p = _panel(dates, holes=[(i[pd.Timestamp("2026-11-18")], 0),     # in sample: reported, not masked
                             (i[pd.Timestamp("2026-11-24")], 1), (i[pd.Timestamp("2026-11-25")], 1),
                             (i[pd.Timestamp("2026-12-01")], 2)])
    m, info = G.gap_mask(p)
    got = {(r["ticker"], r["date"], r["sessions_spanned"]) for r in info["masked"]}
    assert got == {("S1", "2026-11-27", 3), ("S2", "2026-12-02", 2)}
    assert m.sum() == 2 and m[i[pd.Timestamp("2026-11-27")], 1] and m[i[pd.Timestamp("2026-12-02")], 2]
    assert [(r["ticker"], r["date"]) for r in info["in_sample_gaps"]] == [("S0", "2026-11-19")]
    # the Thanksgiving holiday itself is not a gap: 11-25 -> 11-27 is one session for S0 and S2
    assert not m[i[pd.Timestamp("2026-11-27")], 0] and not m[i[pd.Timestamp("2026-11-27")], 2]
    assert info["sessions_without_any_bar"] == [] and info["unscheduled_panel_dates"] == []


def test_a_session_missing_for_every_name_and_a_stray_date_are_reported():
    dates = pd.bdate_range("2026-11-30", "2026-12-04")
    p = _panel(dates.delete(2))                                      # 12-02 absent from every name
    _, info = G.gap_mask(p)
    assert info["sessions_without_any_bar"] == ["2026-12-02"]
    assert {r["date"] for r in info["masked"]} == {"2026-12-03"}
    _, info = G.gap_mask(p, closed=["2026-12-02"])                   # declared closed: no gap at all
    assert info["sessions_without_any_bar"] == [] and info["masked"] == []
    q = _panel(pd.DatetimeIndex(["2026-12-24", "2026-12-25", "2026-12-28"]))
    assert G.gap_mask(q)[1]["unscheduled_panel_dates"] == ["2026-12-25"]


def test_masked_sets_the_stock_day_missing_and_leaves_the_rest():
    dates = pd.bdate_range("2023-01-03", periods=200)
    p = _panel(dates, n=2)
    f = features.compute(p)
    m = np.zeros(f.obs.x.shape, bool)
    m[150, 0] = True
    g = G.masked(f, m)
    assert g.obs.kind[150, 0] == features.MISSING and np.isnan(g.obs.x[150, 0]) and np.isnan(g.r[150, 0])
    keep = ~m
    assert np.array_equal(g.obs.kind[keep], f.obs.kind[keep])
    assert np.allclose(np.nan_to_num(g.obs.x[keep]), np.nan_to_num(f.obs.x[keep]))
    assert f.obs.kind[150, 0] != features.MISSING                     # the input is not modified


def _counts(n=300, seed=1):
    rng = np.random.default_rng(seed)
    pred = np.exp(rng.uniform(np.log(2), np.log(15), n))
    real = rng.poisson(pred).astype(float)
    return pd.DataFrame({"pred": pred, "real": real}, index=pd.bdate_range("2023-07-10", periods=n))


def test_count_guard_is_the_frozen_function_on_dense_windows_and_scales_beyond_the_history():
    c = _counts()
    out = G.count_forecast(6.0, c, 134)
    ref = forecast.count_forecast(6.0, c)
    assert out["guard"]["fallback"] is False
    assert {k: v for k, v in out.items() if k != "guard"} == ref
    with pytest.raises(IndexError):
        forecast.count_forecast(30.0, c)                             # the frozen function's empty window
    hi = G.count_forecast(30.0, c, 134)
    assert hi["guard"]["fallback"] and hi["similar_days"] == 40
    assert hi["realized_on_similar_days"]["q50"] > 15                # scaled up, not the history's levels
    assert G.count_forecast(400.0, c, 134)["realized_on_similar_days"]["q95"] <= 134


def test_market_guard_is_the_frozen_function_on_dense_windows_and_recentres_beyond_the_history():
    rng = np.random.default_rng(2)
    m = pd.Series(np.clip(np.cumsum(rng.normal(0, 0.15, 800)) * 0.2 + 1.0, -1, 3.0),
                  index=pd.bdate_range("2023-07-07", periods=800))
    v = float(m.median())
    assert {k: x for k, x in G.market_forecast(v, m).items() if k != "guard"} == forecast.market_forecast(v, m)
    with pytest.raises(IndexError):
        forecast.market_forecast(4.0, m)
    out = G.market_forecast(4.0, m)
    assert out["guard"]["fallback"] and out["similar_days"] == 40
    assert 3.0 < out["next_m_pct"]["q50"] < 5.0                     # re-centred on today's level
    assert out["p_calm_within_5_sessions"] == 0.0


def _write(d, name, obj):
    (d / name).write_text(json.dumps(obj))


def test_scores_are_written_once_and_a_rerun_is_a_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "OUT", tmp_path)
    fake = lambda target: {"target_session": target, "flagged": False, "scoreable": True, "source": "robinhood",
                           "realized_count_ge_3sigma": 2, "count_range_90": [0.0, 21.0], "realized_m_pct": 1.5,
                           "m_pct_range_90": [1.1, 2.4], "brier_model": 0.01, "brier_climatology": 0.02}
    monkeypatch.setattr(G, "score", fake)
    p = G.write_score("2026-12-01")
    assert p.name == "score_2026-12-01_guarded.json"
    with pytest.raises(SystemExit, match="first score stands"):
        G.write_score("2026-12-01")
    r = G.write_score("2026-12-01", reason="Robinhood published the final bar")
    assert r.name == "score_2026-12-01_guarded_r2.json"
    assert json.loads(r.read_text())["revision"]["reason"] == "Robinhood published the final bar"
    rows = [x for x in (tmp_path / "SCOREBOARD.md").read_text().splitlines() if x.startswith("| 2026-12-01")]
    assert rows == ["| 2026-12-01 | 2 (0.0-21.0) | 1.50 (1.10-2.40) | 0.0100 / 0.0200 | no | robinhood |"]


def test_the_alarm_skips_unscoreable_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(AL, "OUT", tmp_path)
    g = {"rule": G.RULE}
    _write(tmp_path, "score_2026-12-01_guarded.json", {"flagged": None, "scoreable": False})
    _write(tmp_path, "score_2026-12-02_guarded.json", {"flagged": True, "scoreable": True, "guard": g})
    _write(tmp_path, "score_2026-12-02_guarded_r2.json", {"flagged": False, "scoreable": True, "guard": g})
    _write(tmp_path, "score_2026-12-03_guarded.json", {"flagged": None, "scoreable": False, "void": True, "guard": g})
    assert AL.flags() == [("2026-12-02", True)]
    _write(tmp_path, "score_2026-12-04_guarded.json", {"flagged": False, "stocks_hit": []})   # an old-format writer
    with pytest.raises(SystemExit, match="not a first score written by"):
        AL.flags()


# --------------------------------------------------------------------------- sessions, closures, stray bars

import live_synth as SY  # noqa: E402

LC = G.livecal


def test_a_stray_bar_is_dropped_masked_and_does_not_shift_the_other_names():
    dates = pd.DatetimeIndex(["2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28", "2026-12-29"])
    p = _panel(dates, n=3, holes=[(3, 1), (3, 2)])                    # only S0 holds a bar on Christmas
    m, info = G.gap_mask(p)
    assert info["unscheduled_panel_dates"] == ["2026-12-25"]
    assert info["masked"] == [] and m.sum() == 1 and m[3, 0]          # nobody's 12-28 bar spans two sessions
    assert G.broken(info) == ["panel dates that are no live session: ['2026-12-25']"]
    q, dropped = G.drop_non_sessions(p)
    assert pd.Timestamp("2026-12-25") not in q.dates and len(q.dates) == 5
    assert [{k: r[k] for k in ("date", "names_with_bar", "names", "declared_closure")} for r in dropped] == [
        {"date": "2026-12-25", "names_with_bar": 1, "names": ["S0"], "declared_closure": False}]
    m2, info2 = G.gap_mask(q)
    assert m2.sum() == 0 and G.broken(info2) == []
    early = _panel(pd.DatetimeIndex(["2026-11-20", "2026-11-22", "2026-11-23"]), n=2)   # a Sunday, in v3's window
    assert G.drop_non_sessions(early)[1] == []                        # v3's estimation window is never touched


def test_thin_and_empty_sessions_break_the_panel_up_to_their_date():
    dates = pd.bdate_range("2026-11-30", "2026-12-04")
    _, info = G.gap_mask(_panel(dates, n=20, holes=[(2, j) for j in range(3)]))      # 17 of 20 on 12-02
    assert info["thin_sessions"] == [{"date": "2026-12-02", "names_with_bar": 17, "names_listed": 20}]
    assert G.broken(info, through="2026-12-01") == [] and len(G.broken(info, through="2026-12-02")) == 1
    _, info = G.gap_mask(_panel(dates, n=20, holes=[(2, j) for j in range(2)]))      # 18 of 20: fine
    assert info["thin_sessions"] == [] and G.broken(info) == []
    _, info = G.gap_mask(_panel(dates, n=20, holes=[(4, j) for j in range(20)]))     # an empty last row
    assert info["sessions_without_any_bar"] == ["2026-12-04"]


def test_closure_declarations_are_validated_and_skipped_by_the_sessions(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, ["2027-01-13"])
    assert list(LC.closures()) == [pd.Timestamp("2027-01-13")]
    assert LC.next_session("2027-01-12") == pd.Timestamp("2027-01-14")
    assert list(LC.sessions_after("2027-01-11", 3)) == list(pd.to_datetime(["2027-01-12", "2027-01-14", "2027-01-15"]))
    assert not LC.is_session(["2027-01-13"])[0]
    for bad in (["2026-11-26"], ["2027-01-13", "2027-01-13"]):          # a holiday; a duplicate
        SY.declare(monkeypatch, LC, tmp_path, bad)
        with pytest.raises(ValueError):
            LC.closures()
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"closures": [{"date": "2027-01-13", "reason": "x"}]}))
    monkeypatch.setattr(LC, "CLOSURES", f)
    with pytest.raises(ValueError, match="exactly"):
        LC.closures()


def test_open_times_and_robinhoods_final_bars(tmp_path):
    assert LC.open_utc("2026-12-02") == pd.Timestamp("2026-12-02 14:30", tz="UTC")
    assert LC.open_utc("2027-07-01") == pd.Timestamp("2027-07-01 13:30", tz="UTC")
    assert LC.close_utc("2026-12-24") == pd.Timestamp("2026-12-24 18:00", tz="UTC")       # an early close
    bar = lambda d: {"begins_at": f"{d}T00:00:00Z", "close_price": "1", "low_price": "1"}
    rec = lambda f, res, end, at: f.write_text(json.dumps({"data": {"results": res}, "fetched_utc": at,
                                                           "input": {"symbols": [r["symbol"] for r in res], "end_time": end}}))
    f1 = tmp_path / "a.json"            # fetched during 11-27 with end_time 11-28; its latest bar is 11-25
    rec(f1, [{"symbol": "A", "bars": [bar("2026-11-25")]}], "2026-11-28", "2026-11-27T20:01:23Z")
    f2 = tmp_path / "b.json"            # no input recorded: through its latest bar
    f2.write_text(json.dumps({"data": {"results": [{"symbol": "B", "bars": [bar("2026-11-24"), bar("2026-11-25")]}]}}))
    assert LC.rh_served_through([f1, f2]) == {"A": pd.Timestamp("2026-11-25"), "B": pd.Timestamp("2026-11-25")}
    gap = lambda d: {**bar(d), "interpolated": True}
    f3 = tmp_path / "c.json"            # after 00:00 UTC of 12-02, end_time 12-02: A's 12-01 bar is published,
    rec(f3, [{"symbol": "A", "bars": [bar("2026-11-30"), bar("2026-12-01")]},          # G's is still a gap-fill bar
             {"symbol": "G", "bars": [bar("2026-11-30"), gap("2026-12-01")]},
             {"symbol": "H", "bars": []}], "2026-12-02", "2026-12-02T00:25:00Z")       # and H (halted) has none
    assert LC.rh_served_through([f1, f2, f3]) == {"A": pd.Timestamp("2026-12-01"), "B": pd.Timestamp("2026-11-25"),
                                                  "G": pd.Timestamp("2026-11-30"), "H": pd.Timestamp("2026-11-30")}
    f3b = tmp_path / "c2.json"          # the next night: 12-02 is published, so 12-01 is complete for every name
    rec(f3b, [{"symbol": "A", "bars": [bar("2026-12-01"), bar("2026-12-02")]},
              {"symbol": "G", "bars": [bar("2026-12-01"), gap("2026-12-02")]},
              {"symbol": "H", "bars": []}], "2026-12-03", "2026-12-03T00:25:00Z")
    assert LC.rh_served_through([f3, f3b]) == {"A": pd.Timestamp("2026-12-02"), "G": pd.Timestamp("2026-12-01"),
                                               "H": pd.Timestamp("2026-12-01")}
    f4 = tmp_path / "d.json"            # the same call made before Robinhood published 12-01: nothing of 12-01
    rec(f4, [{"symbol": "A", "bars": [bar("2026-11-30")]}, {"symbol": "H", "bars": []}], "2026-12-02",
        "2026-12-02T00:05:00Z")
    assert LC.rh_served_through([f4]) == {"A": pd.Timestamp("2026-11-30"), "H": pd.Timestamp("2026-11-27")}
    f5 = tmp_path / "e.json"            # a recorded call with no bar at all serves nothing
    rec(f5, [{"symbol": "A", "bars": []}], "2026-12-02", "2026-12-02T00:25:00Z")
    assert LC.rh_served_through([f5]) == {}


def test_robinhood_bars_are_waited_for_then_yahoos_count(monkeypatch):
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: {"A": pd.Timestamp("2026-12-01"),
                                                                       "B": pd.Timestamp("2026-12-02")})
    assert LC.bars_source("robinhood", "2026-12-01", ["A", "B"], now="2026-12-02T01:00:00Z")[0] == "robinhood"
    with pytest.raises(SystemExit, match="not final through 2026-12-02"):
        LC.bars_source("robinhood", "2026-12-02", ["A", "B"], now="2026-12-04T21:00:00Z")
    use, info = LC.bars_source("robinhood", "2026-12-02", ["A", "B"], now="2026-12-04T21:31:00Z")   # 12-04 final
    assert use == "yahoo" and info["names_not_served"] == ["A"] and "fallback" in info
    assert LC.bars_source("yahoo", "2026-12-02", ["A"])[0] == "yahoo"


@pytest.fixture
def no_closures(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])


def test_a_declared_closure_is_skipped_by_the_mask_the_forecast_and_the_score(tmp_path, monkeypatch, no_closures):
    p = SY.panel(end="2026-11-30", drop=["2026-11-25"])               # nothing traded on 11-25
    s = SY.state(monkeypatch, G, p)
    assert s.guard["sessions_without_any_bar"] == ["2026-11-25"] and len(G.broken(s.guard)) == 1
    assert len(s.guard["masked"]) == len(SY.UNIVERSE)                 # every name's 11-27 bar spans two sessions
    SY.declare(monkeypatch, LC, tmp_path, ["2026-11-25"])
    s = SY.state(monkeypatch, G, SY.truncate(p, "2026-11-24"))
    assert s.guard["masked"] == [] and G.broken(s.guard) == []
    with pytest.raises(ValueError, match="next live session is 2026-11-27"):
        G.make(s, "2026-11-25")
    fc = G.make(s, "2026-11-27")                                      # from 11-24's close, over the closure
    assert fc["made_from_close_of"] == "2026-11-24" and fc["guards"]["closures"]["dates"] == ["2026-11-25"]
    s2 = SY.state(monkeypatch, G, p)
    assert s2.guard["masked"] == [] and G.broken(s2.guard) == []
    res = G.score("2026-11-27", state=s2, fc=fc)
    assert res["scoreable"] and res["guard"]["stocks_scored"] == len(SY.UNIVERSE)
    void = G.score("2026-11-25", fc={**fc, "target_session": "2026-11-25", "made_from_close_of": "2026-11-24"})
    assert void["void"] and void["scoreable"] is False and void["flagged"] is None
    assert G.board_row(void).endswith("| void (declared closure) | yahoo |\n")


def test_score_on_a_real_state_five_percent_rule_errored_sections_and_a_broken_panel(tmp_path, monkeypatch, no_closures):
    import dataclasses
    p = SY.panel(end="2026-12-08", holes=[("2026-12-03", t) for t in SY.UNIVERSE[:6]])
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-02")), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}
    assert "error" not in fc["count_ge_3sigma"] and "error" not in fc["market"]
    s = SY.state(monkeypatch, G, p)
    with pytest.raises(SystemExit, match="waits: 2026-12-03's bars are final from 2026-12-03T21:30:00Z"):
        G.score("2026-12-03", state=s, fc=fc, now="2026-12-03T21:29:00Z")
    res = G.score("2026-12-03", state=s, fc=fc, now="2026-12-03T21:30:00Z")
    assert res["scoreable"] and len(res["guard"]["left_out"]) == 6          # 6 of 134 = 4.5%
    assert res["code"]["sha256"] and "late" not in res
    st = s.st[~((s.st["date"] == "2026-12-03") & (s.st["ticker"] == SY.UNIVERSE[6]))]
    s7 = dataclasses.replace(s, st=st)
    with pytest.raises(SystemExit, match="waits: 7 of 134 .* unscoreable once 2026-12-07's bars are final"):
        G.score("2026-12-03", state=s7, fc=fc, now="2026-12-07T21:29:00Z")    # 7 of 134 = 5.2%: refetch first
    res7 = G.score("2026-12-03", state=s7, fc=fc, now="2026-12-07T21:30:00Z")
    assert not res7["scoreable"] and res7["flagged"] is None and "still when 2026-12-07" in res7["why_not_scored"]
    bad = G.score("2026-12-03", state=s, fc={**fc, "market": {"error": "ValueError: x"}}, now="2026-12-04T00:00:00Z")
    assert bad["scoreable"] is False and "errored" in bad["why_not_scored"] and bad["realized_m_pct"] is None
    assert G.board_row(bad).split("|")[5].strip() == "unscoreable"
    late = G.score("2026-12-03", state=s, fc={**fc, "late": {"reason": "r"}}, now="2026-12-04T00:00:00Z")
    assert late["late"] == {"reason": "r"} and G.board_row(late).split("|")[5].strip() == "no (late forecast)"
    thin = SY.panel(end="2026-12-04", holes=[("2026-12-03", t) for t in SY.UNIVERSE[:20]])
    with pytest.raises(SystemExit, match="broken"):
        G.score("2026-12-03", state=SY.state(monkeypatch, G, thin), fc=fc, now="2026-12-04T00:00:00Z")


def test_a_robinhood_score_waits_for_robinhoods_bars_and_records_its_bars(tmp_path, monkeypatch, no_closures):
    p = SY.panel(end="2026-12-04")
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-02")), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}
    fc["data"] = {"source": "robinhood"}
    s = SY.state(monkeypatch, G, p, source="robinhood")
    s2 = SY.state(monkeypatch, G, p, source="robinhood", rh_last="2026-12-02")     # its own bars end before the target
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s)
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: {t: pd.Timestamp("2026-12-02") for t in SY.UNIVERSE})
    with pytest.raises(SystemExit, match="not final through 2026-12-03"):
        G.score("2026-12-03", fc=fc, now="2026-12-04T01:00:00Z")
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: {t: pd.Timestamp("2026-12-03") for t in SY.UNIVERSE})
    res = G.score("2026-12-03", fc=fc, now="2026-12-04T01:00:00Z")
    assert res["target_bars"]["bars"] == "robinhood" and res["source"] == "robinhood" and res["data"]["source"] == "robinhood"
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s2)
    with pytest.raises(SystemExit, match="Robinhood's own bars end 2026-12-02"):
        G.score("2026-12-03", fc=fc, now="2026-12-04T01:00:00Z")


def test_a_forecast_is_written_before_the_open_and_robinhood_needs_its_own_close(tmp_path, monkeypatch, no_closures):
    monkeypatch.setattr(G, "OUT", tmp_path)
    s = SY.state(monkeypatch, G, SY.panel(end="2026-12-01"))
    s_rh = SY.state(monkeypatch, G, SY.panel(end="2026-12-01"), source="robinhood", rh_last="2026-11-30")
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s)
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 14:31", tz="UTC"))
    with pytest.raises(SystemExit, match="opened"):
        G.write_forecast("2026-12-02", "yahoo")
    late = json.loads(G.write_forecast("2026-12-02", "yahoo", late_reason="test").read_text())
    assert late["late"]["reason"] == "test" and late["made_at_utc"] == "2026-12-02T14:31:00Z"
    monkeypatch.setattr(G, "OUT", tmp_path / "c")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 21:00", tz="UTC"))
    with pytest.raises(SystemExit, match="closed at 2026-12-02T21:00:00Z"):
        G.write_forecast("2026-12-02", "yahoo", late_reason="test")             # its outcome is known
    clock = iter([pd.Timestamp("2026-12-02 14:29:50", tz="UTC"), pd.Timestamp("2026-12-02 14:30:20", tz="UTC")])
    monkeypatch.setattr(LC, "now_utc", lambda: next(clock))
    with pytest.raises(SystemExit, match="opened"):
        G.write_forecast("2026-12-02", "yahoo")                                  # started before, written after the open
    monkeypatch.setattr(G, "OUT", tmp_path / "b")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 00:30", tz="UTC"))
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: {t: pd.Timestamp("2026-11-30") for t in SY.UNIVERSE})
    with pytest.raises(SystemExit, match="not final through the forecast's close 2026-12-01"):
        G.write_forecast("2026-12-02", "robinhood")
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: {t: pd.Timestamp("2026-12-01") for t in SY.UNIVERSE})
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s_rh)    # 12-01 is Yahoo's provisional row
    with pytest.raises(SystemExit, match="its own bars end 2026-11-30"):
        G.write_forecast("2026-12-02", "robinhood")
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s)
    ok = json.loads(G.write_forecast("2026-12-02", "yahoo").read_text())
    assert ok["made_at_utc"] == "2026-12-02T00:30:00Z" and "late" not in ok


def test_the_market_fallback_stays_inside_m_pcts_range():
    rng = np.random.default_rng(3)
    m = pd.Series(np.clip(0.5 + np.cumsum(rng.normal(0, 0.4, 600)) * 0.1, -1.0, 2.0) + rng.normal(0, 0.4, 600),
                  index=pd.bdate_range("2023-07-07", periods=600))
    for level in (-3.2, 5.95):
        out = G.market_forecast(level, m)
        assert out["guard"]["fallback"]
        assert G.M_FLOOR <= out["next_m_pct"]["q05"] and out["next_m_pct"]["q95"] <= G.M_CAP
        unclipped = level + (m.to_numpy()[1:] - m.to_numpy()[:-1])
        assert (unclipped < G.M_FLOOR).any() or (unclipped > G.M_CAP).any()     # the clip had work to do
