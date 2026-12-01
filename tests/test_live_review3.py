"""Tests for the fixes from the completeness critic of the review of b723854, and from the check of
fc3344a and d9d813c before the layers lock (research/trading/v2/LOG.md, 2026-12-01, late evening): a late
forecast's scoreboard row without numbers, the read's wait, a declared closure that Robinhood has
published for a few names, the names a Robinhood forecast waits for, origin bars on the fallback, the
lock's messages, legacy Robinhood files, and forecasts across a retracted closure in the extra scores."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "live"))
sys.path.insert(0, str(ROOT / "tests"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load("layers", "research/live/layers.py")
LC = L.livecal
G = L.guard

import live_synth as SY  # noqa: E402
from fearsignal import data, universe  # noqa: E402


def test_a_late_forecasts_row_says_so_with_or_without_numbers():
    base = {"target_session": "2026-12-03", "source": "robinhood", "late": {"reason": "r"},
            "realized_count_ge_3sigma": None}
    void = dict(base, void=True)
    assert G.board_row(void) == "| 2026-12-03 | - | - | - | void (declared closure) (late forecast) | robinhood |\n"
    bad = dict(base, scoreable=False, target_bars={"bars": "yahoo"})
    assert G.board_row(bad) == "| 2026-12-03 | - | - | - | unscoreable (late forecast) | robinhood; bars: yahoo |\n"
    on_time = {k: v for k, v in void.items() if k != "late"}
    assert G.board_row(on_time) == "| 2026-12-03 | - | - | - | void (declared closure) | robinhood |\n"
    nums = dict(base, realized_count_ge_3sigma=2, count_range_90=[1.0, 9.0], realized_m_pct=1.5,
                m_pct_range_90=[0.5, 2.5], brier_model=0.01, brier_climatology=0.02, flagged=False)
    assert G.board_row(nums).split("|")[5].strip() == "no (late forecast)"


def _at(d, minutes):
    return LC.iso(LC.close_utc(pd.Timestamp(d)) + pd.Timedelta(minutes=minutes))


def test_the_read_waits_until_every_file_of_the_sample_can_exist(monkeypatch):
    monkeypatch.setattr(LC, "lock_view", lambda: None)                # past the waits, the read stops here
    tg, org = L.f2_sample(), L.v1_sample()
    f2_ready = LC.sessions_after(tg[-1], LC.FALLBACK_SESSIONS + 1)[-1]
    with pytest.raises(SystemExit, match="F2's sample ends .* the read waits"):
        L.read(now=_at(tg[-1], 60))                                   # its bars are final; its score may not be
    last = LC.sessions_after(org[-1], 20)[-1]                         # V1's last window, 2027-12-31
    assert L.READ_GRACE == 3 and last > f2_ready
    with pytest.raises(SystemExit, match="V1 h=20: the last window ends .* the read waits"):
        L.read(now=_at(last, 60))
    ready = LC.sessions_after(last, L.READ_GRACE)[-1]
    with pytest.raises(SystemExit, match="the read waits"):
        L.read(now=_at(ready, 10))                                    # closed, not settled
    with pytest.raises(SystemExit, match="layers_lock.json is missing"):
        L.read(now=_at(ready, 31))


# --------------------------------------------------------------------------- the check of fc3344a and d9d813c

def _only(p, d, keep):
    """``p`` with the bars on ``d`` removed except for the names in ``keep`` (a Robinhood save made before it
    published every name; its gap-fill bars are dropped on reading)."""
    i = p.dates.get_loc(pd.Timestamp(d))
    a, c, lo = p.adj_close.copy(), p.close.copy(), p.low.copy()
    drop = [j for j, t in enumerate(p.tickers) if t not in keep]
    for arr in (a, c, lo):
        arr[i, drop] = np.nan
    return data.Panel(p.dates, list(p.tickers), a, c, lo)


def _rh_forecast(monkeypatch, p):
    return {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-01"), "robinhood"), "2026-12-02"),
            "made_at_utc": "2026-12-02T10:10:00Z"}


def test_a_date_declared_in_error_and_published_for_a_few_names_is_caught(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    p = SY.panel(end="2026-12-04")                                     # 12-02 traded
    fc = _rh_forecast(monkeypatch, p)
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])               # declared by mistake, after the forecast
    ten = set(SY.UNIVERSE[:10])
    s = SY.state(monkeypatch, G, _only(SY.truncate(p, "2026-12-02"), "2026-12-02", ten), "robinhood")
    row = [r for r in s.guard["dropped_rows_on_non_sessions"] if r["date"] == "2026-12-02"][0]
    assert row["names_with_bar"] == 10 and row["names_moved"] == 10 and row["robinhood_latest"]
    assert any("declared closures with traded bars" in b for b in G.broken(s.guard))
    with pytest.raises(SystemExit, match="does not reach"):                  # its own bars end on 12-02
        G.score("2026-12-02", state=s, fc=fc, now="2026-12-04T00:00:00Z")
    s3 = SY.state(monkeypatch, G, SY.truncate(p, "2026-12-03"), "robinhood")   # published in order: 12-02 complete
    row3 = [r for r in s3.guard["dropped_rows_on_non_sessions"] if r["date"] == "2026-12-02"][0]
    assert not row3["robinhood_latest"] and row3["names_moved"] == len(SY.UNIVERSE)
    with pytest.raises(SystemExit, match="traded on it"):
        G.score("2026-12-02", state=s3, fc=fc, now="2026-12-04T00:00:00Z")
    sy = SY.state(monkeypatch, G, _only(SY.truncate(p, "2026-12-02"), "2026-12-02", ten))   # Yahoo: the 10% rule
    assert not any("declared closures with traded bars" in b for b in G.broken(sy.guard))
    one = SY.state(monkeypatch, G, _only(SY.truncate(p, "2026-12-02"), "2026-12-02", {SY.UNIVERSE[0]}), "robinhood")
    assert any("declared closures with traded bars" in b for b in G.broken(one.guard))


def test_one_stray_robinhood_bar_on_a_real_closure_blocks_only_while_the_date_is_its_latest(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])               # a real closure
    p = SY.panel(end="2026-12-04")
    i = p.dates.get_loc(pd.Timestamp("2026-12-02"))
    a, c, lo = p.adj_close.copy(), p.close.copy(), p.low.copy()
    for arr in (a, c, lo):
        arr[i, :] = arr[i - 1, :]                                      # placeholders at the previous close...
    for arr in (a, c, lo):
        arr[i, 0] = arr[i - 1, 0] * 1.01                               # ...but one stray bar 1% away
    stray = data.Panel(p.dates, list(p.tickers), a, c, lo)
    s = SY.state(monkeypatch, G, SY.truncate(stray, "2026-12-02"), "robinhood")
    assert any("declared closures with traded bars" in b for b in G.broken(s.guard))   # latest date: blocked
    later = SY.state(monkeypatch, G, SY.truncate(stray, "2026-12-03"), "robinhood")
    assert G.broken(later.guard) == []                                  # complete: 1 of 134 is no trading


def test_a_genuine_closure_is_void_once_robinhoods_own_bars_reach_the_next_session(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    p = SY.panel(end="2026-12-04")
    fc = _rh_forecast(monkeypatch, p)
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    shut = SY.truncate(SY.panel(end="2026-12-04", drop=["2026-12-02"]), "2026-12-03")   # no bar on 12-02
    s = SY.state(monkeypatch, G, shut, "robinhood")
    assert G.broken(s.guard) == []
    void = G.score("2026-12-02", state=s, fc=fc, now="2026-12-04T00:00:00Z")
    assert void["void"] and void["guard"]["closure_checked"]["source"] == "robinhood"
    assert void["target_bars"] == {"bars": "given state"}
    early = SY.state(monkeypatch, G, shut, "robinhood", rh_last="2026-12-01")   # its own bars end before 12-03
    with pytest.raises(SystemExit, match="does not reach"):
        G.score("2026-12-02", state=early, fc=fc, now="2026-12-04T00:00:00Z")


def test_the_void_score_waits_for_robinhoods_bars_of_every_forecast_name(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    p = SY.panel(end="2026-12-04")
    fc = _rh_forecast(monkeypatch, p)
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    names = sorted(fc["stocks_q_next"])
    served = {n: pd.Timestamp("2026-12-03") for n in names}
    served[names[0]] = pd.Timestamp("2026-12-01")                      # one name not published through 12-03
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: dict(served))
    with pytest.raises(SystemExit, match="not final through 2026-12-03"):
        G.score("2026-12-02", fc=fc, now="2026-12-04T00:00:00Z")


def test_a_robinhood_forecast_waits_only_for_names_that_traded_the_session_before(tmp_path, monkeypatch, capsys):
    SY.declare(monkeypatch, LC, tmp_path, [])
    monkeypatch.setattr(G, "OUT", tmp_path / "o")
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 03:00", tz="UTC"))
    halted, late = SY.UNIVERSE[0], SY.UNIVERSE[1]
    p = SY.truncate(SY.panel(end="2026-12-04"), "2026-12-01")
    p = _only(p, "2026-11-30", set(SY.UNIVERSE) - {halted})            # halted on 11-30 and 12-01
    p = _only(p, "2026-12-01", set(SY.UNIVERSE) - {halted, late})      # late: not published on 12-01 yet
    s = SY.state(monkeypatch, G, p, "robinhood")
    monkeypatch.setattr(G, "live_state", lambda source, closed=None: s)
    served = {n: pd.Timestamp("2026-12-01") for n in SY.UNIVERSE}
    served[halted] = served[late] = pd.Timestamp("2026-11-30")
    monkeypatch.setattr(LC, "rh_served_through", lambda paths=None: dict(served))
    assert G.rh_short(s, served, "2026-12-01") == ([late], [halted])
    with pytest.raises(SystemExit, match="call again later"):
        G.write_forecast("2026-12-02", "robinhood")
    served[late] = pd.Timestamp("2026-12-01")                          # published later in the night
    path = G.write_forecast("2026-12-02", "robinhood")
    fc = json.loads(path.read_text())
    assert fc["robinhood_names_not_waited_for"]["names"] == [halted] and halted not in fc["stocks_q_next"]
    out = G.check("robinhood")["robinhood_final_through"]
    assert out["names_short_of_latest_session"] == [] and out["names_not_waited_for"] == [halted]


def test_a_score_on_the_yahoo_fallback_does_not_compare_robinhoods_origin_bars(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    p = SY.panel(end="2026-12-04")
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(p, "2026-12-02"), "robinhood"), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}
    assert fc["data"]["source"] == "robinhood" and fc["origin_bars"]
    res = G.score("2026-12-03", state=SY.state(monkeypatch, G, p), fc=fc, now="2026-12-04T00:00:00Z")
    assert "origin_bar_revisions" not in res["guard"] and "yahoo" in res["guard"]["origin_bars_not_compared"]
    same = G.score("2026-12-03", state=SY.state(monkeypatch, G, p, "robinhood"), fc=fc, now="2026-12-04T00:00:00Z")
    assert same["guard"]["origin_bar_revisions"] == []


def test_the_lock_messages_name_the_real_problem(monkeypatch):
    code = {"sha256": {"f": "A"}, "git_head": "h", "dirty": False}
    shallow = {"specs_sha256": LC.spec_sha(), "problems": ["the git history is shallow (git fetch --unshallow)"],
               "versions": [{"number": 1, "code_sha256": {"f": "A"}, "declared_utc": "2026-12-01T22:00:00Z",
                             "effective_utc": None}]}
    monkeypatch.setattr(LC, "lock_view", lambda: shallow)
    monkeypatch.setattr(LC, "code_info", lambda: code)
    assert LC.write_problems(now="2026-12-02T00:30:00Z") == shallow["problems"]
    assert "src/fearsignal" in LC.declared({"sha256": {"f": "A"}, "dirty": True}, "2026-12-02T00:30:00Z", shallow)


def test_rh_bars_skips_a_call_no_later_than_a_file_without_a_fetch_time(tmp_path, monkeypatch):
    RB = _load("rh_bars", "research/live/rh_bars.py")
    monkeypatch.setattr(RB, "DIR", tmp_path / "rh")
    U = universe.tickers()
    inp = {"interval": "day", "adjustment_type": "all", "bounds": "regular", "end_time": "2026-11-26",
           "start_time": "2026-11-13", "symbols": U[:75]}

    def pay(*days):
        return {"data": {"results": [{"symbol": s, "bars": [{"begins_at": f"{d}T00:00:00Z", "close_price": "1",
                                                              "low_price": "1"} for d in days]} for s in U[:75]]}}

    (tmp_path / "rh").mkdir()
    legacy = tmp_path / "rh" / "bars_batch1_20261113_20261125.json"   # saved before fetch times were recorded
    legacy.write_text(json.dumps({"data": pay("2026-11-24", "2026-11-25")["data"], "input": inp}))

    def transcript(name, ts, payload):
        lines = [{"timestamp": ts, "message": {"content": [{"type": "tool_use", "id": f"toolu_{name}", "name": RB.TOOL,
                                                            "input": inp}]}},
                 {"timestamp": ts, "message": {"content": [{"type": "tool_result", "tool_use_id": f"toolu_{name}",
                                                            "content": [{"type": "text", "text": json.dumps(payload)}]}]}}]
        q = tmp_path / f"{name}.jsonl"
        q.write_text("".join(json.dumps(x) + "\n" for x in lines))
        return q
    old = RB.save([transcript("a", "2026-11-25T21:30:00Z", pay("2026-11-24"))])    # holds bars through 11-24 only
    assert old["written_as_later_call"] == [] and "no later real bar" in old["skipped"][0]["why"]
    new = RB.save([transcript("b", "2026-11-26T10:00:00Z", pay("2026-11-24", "2026-11-25", "2026-11-26"))])
    assert new["written_as_later_call"] == ["bars_batch1_20261113_20261125_r20261126T100000Z.json"]


def test_a_layers_forecast_without_a_guarded_forecast_refuses_cleanly(tmp_path, monkeypatch):
    SY.declare(monkeypatch, LC, tmp_path, [])
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(LC, "now_utc", lambda: pd.Timestamp("2026-12-02 03:00", tz="UTC"))
    with pytest.raises(SystemExit, match="no guarded forecast for 2026-12-02 yet"):
        L.make("2026-12-02")


def test_extra_scores_skip_a_forecast_across_a_retracted_closure(tmp_path, monkeypatch):
    XS = _load("extra_scores", "research/live/extra_scores.py")
    SY.declare(monkeypatch, LC, tmp_path, ["2026-12-02"])
    p = SY.panel(end="2026-12-11")
    i = p.dates.get_loc(pd.Timestamp("2026-12-02"))
    keep = np.ones(len(p.dates), bool)
    keep[i] = False
    shut = data.Panel(p.dates[keep], list(p.tickers), p.adj_close[keep], p.close[keep], p.low[keep])
    fc = {**G.make(SY.state(monkeypatch, G, SY.truncate(shut, "2026-12-01")), "2026-12-03"),
          "made_at_utc": "2026-12-02T23:00:00Z"}                        # from 12-01's close, over the closure
    SY.declare(monkeypatch, LC, tmp_path, [])                           # withdrawn: 12-02 traded
    s = SY.state(monkeypatch, G, p)
    monkeypatch.setattr(XS.guard, "live_state", lambda source, closed=None: s)
    monkeypatch.setattr(XS, "OUT", tmp_path)
    monkeypatch.setattr(XS, "EXTRA", tmp_path / "extra_scores")
    (tmp_path / "forecast_2026-12-03.json").write_text(json.dumps(fc, default=float))
    assert XS.update(now="2026-12-12T00:00:00Z") == []
    XS.rebuild()
    assert "| 2026-12-03 | not scored (not one session) |" in (tmp_path / "EXTRA_SCORES.md").read_text()
