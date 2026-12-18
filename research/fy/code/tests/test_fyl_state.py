"""Part B, 19.2 "merge": the forecast-only state read of fyl_state.py (LIVE_LETF 12, 13.4, 13.5) on synthetic data.

Splits spliced without a jump, stale Yahoo, missing T-1, interpolated bars, dividends, suspect_jump, source_conflict,
halted funds, the 60-session floor, a split effective today, close_revised; the caps and the read log."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_state as S
import fyl_world as W


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return W.World(tmp_path_factory.mktemp("w"))


def _truth_returns(w, sym, asof="2026-12-17"):
    y = w.yahoo_view(sym, asof)
    return S._yahoo_returns(y)


def _rh_frame(w, sym, asof, start, end):
    v = w.rh_view(sym, asof, start, end)
    return v[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


# --------------------------------------------------------------------------- merge

def test_reverse_split_inside_the_window_is_spliced_without_a_jump(world):
    # Yahoo downloaded before SQQQ's 1:10 reverse split (2026-11-05), Robinhood bars after it (adjustment "all")
    y = world.yahoo_view("SQQQ", "2026-10-30")
    rh = _rh_frame(world, "SQQQ", "2026-12-17", "2026-10-01", "2026-12-18")
    m = S.merge(y, rh, "2026-12-17")
    truth = _truth_returns(world, "SQQQ")
    r = m["r"]
    assert r.index.max() == pd.Timestamp("2026-12-17")
    common = r.index.intersection(truth.index)
    tail = common[common >= pd.Timestamp("2026-10-01")]
    assert np.max(np.abs(r.loc[tail] - truth.loc[tail])) < 1e-6
    assert abs(r.loc[pd.Timestamp("2026-11-05")]) < 0.5          # no -90% or +900% day
    assert "state_stale" not in m["flags"] and m["src_last"] == "rh"


def test_stale_yahoo_is_extended_by_robinhood(world):
    y = world.yahoo_view("QQQ", "2026-12-10")
    rh = _rh_frame(world, "QQQ", "2026-12-17", "2026-11-12", "2026-12-18")
    m = S.merge(y, rh, "2026-12-17")
    assert m["last"] == pd.Timestamp("2026-12-17")
    assert m["src_last"] == "rh" and not m["flags"]
    truth = _truth_returns(world, "QQQ")
    for d in ("2026-12-11", "2026-12-14", "2026-12-17"):
        assert m["r"].loc[pd.Timestamp(d)] == pytest.approx(truth.loc[pd.Timestamp(d)], abs=2e-4)


def test_missing_previous_session_is_state_stale(world):
    y = world.yahoo_view("QQQ", "2026-12-16")
    m = S.merge(y, None, "2026-12-17")
    assert "state_stale" in m["flags"] and m["src_last"] is None
    rh = _rh_frame(world, "QQQ", "2026-12-16", "2026-11-12", "2026-12-17")
    m = S.merge(y, rh, "2026-12-17")
    assert "state_stale" in m["flags"]


def test_interpolated_bar_is_ignored_and_yahoo_supplies_the_last_close(world):
    doc = {"tool": "get_equity_historicals", "data": {"data": {"results": [{"symbol": "QQQ", "bars": []}]}}}
    v = world.rh_view("QQQ", "2026-12-17", "2026-12-01", "2026-12-18")
    bars = [{"begins_at": f"{C.ds(r.date)}T00:00:00Z", "open_price": f"{r.open:.6f}", "high_price": f"{r.high:.6f}",
             "low_price": f"{r.low:.6f}", "close_price": f"{r.close:.6f}", "volume": 1, "session": "reg"}
            for r in v.itertuples(index=False)]
    bars[-1] = dict(bars[-1], interpolated=True, close_price=bars[-2]["close_price"])
    doc["data"]["data"]["results"][0]["bars"] = bars
    rh = S.rh_bars(doc)["QQQ"]
    assert C.ds(rh["date"].iloc[-1]) == "2026-12-16"               # the interpolated bar is dropped
    m = S.merge(world.yahoo_view("QQQ", "2026-12-17"), rh, "2026-12-17")
    assert m["src_last"] == "yahoo" and "src_yahoo_last" in m["flags"] and "state_stale" not in m["flags"]
    m2 = S.merge(world.yahoo_view("QQQ", "2026-12-17"), rh, "2026-12-17", rh_expected=False)
    assert "src_yahoo_last" not in m2["flags"]


def test_dividend_total_return_matches_within_2e4(world):
    t = world.truth["SPY"]
    divd = t.loc[(t["dividend"] > 0) & (t["date"] >= pd.Timestamp("2026-09-01"))
                 & (t["date"] <= pd.Timestamp("2026-12-17")), "date"]
    assert len(divd), "the world pays SPY dividends in the window"
    y = world.yahoo_view("SPY", "2026-08-28")
    rh = _rh_frame(world, "SPY", "2026-12-17", "2026-08-01", "2026-12-18")
    m = S.merge(y, rh, "2026-12-17")
    truth = _truth_returns(world, "SPY")
    for d in divd:
        assert m["r"].loc[d] == pytest.approx(truth.loc[d], abs=2e-4)
    yo = S.merge(world.yahoo_view("SPY", "2026-12-17"), None, "2026-12-17", rh_expected=False)
    for d in divd:
        assert yo["r"].loc[d] == pytest.approx(truth.loc[d], abs=1e-12)


def test_source_conflict_uses_robinhood_on_the_overlap():
    dates = pd.DatetimeIndex(C.sessions_between("2026-11-02", "2026-12-17"))
    c = 100 * np.cumprod(1 + 0.01 * np.sin(np.arange(len(dates))))
    y = pd.DataFrame({"date": dates, "close": c, "dividend": 0.0})
    c2 = c.copy()
    c2[-3:] *= 1.05                                                     # disagrees on the last sessions
    rh = pd.DataFrame({"date": dates[-20:], "open": c2[-20:], "high": c2[-20:], "low": c2[-20:], "close": c2[-20:],
                       "volume": 1.0})
    m = S.merge(y, rh, "2026-12-17")
    assert "source_conflict" in m["flags"]
    rr = S._rh_returns(rh)
    assert m["r"].loc[dates[-3]] == pytest.approx(rr.loc[dates[-3]])
    m_ok = S.merge(y, rh.assign(close=c[-20:]), "2026-12-17")
    assert "source_conflict" not in m_ok["flags"] and m_ok["agree"] == 1.0


def test_split_factor_between_two_robinhood_calls():
    d = pd.DatetimeIndex(C.sessions_between("2026-12-01", "2026-12-10"))
    prev = pd.DataFrame({"date": d, "close": np.linspace(4, 5, len(d))})
    cur = prev.assign(close=prev["close"] * 10)
    assert S.rh_split_factor(cur, prev) == pytest.approx(10.0)
    assert S.rh_split_factor(prev.assign(close=prev["close"] * 1.01), prev) is None


# --------------------------------------------------------------------------- caps and the read log

def _bars_file(ctx, sym, n, last="2026-12-17"):
    days = C.sessions_before(C.ds(pd.Timestamp(last) + pd.Timedelta(days=1)), n)
    df = pd.DataFrame({"date": pd.to_datetime(days), "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0 + np.arange(n),
                       "adj_close": 1.0, "volume": 1.0, "dividend": 0.0, "split": 1.0})
    ctx.bars.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ctx.bars / f"{sym}.parquet", index=False)
    return days


def test_cap_2000_sessions_in_exactly_1260_read_and_logged(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny("2026-12-18", "07:40"))
    days = _bars_file(ctx, "QQQ", 2000)
    rd = S.Reader(ctx, "2026-12-18_am")
    out = rd.bars("u_hist", ["QQQ"], 1260, "u_hist", "2026-12-18", ["close"])
    assert len(out["QQQ"]) == 1260
    lines = C.read_jsonl(ctx.state_log)
    assert len(lines) == 1
    f = lines[0]["files"][0]
    assert f[0] == "data/raw/letf/bars/QQQ.parquet" and f[1] == days[-1260] and f[2] == days[-1] and f[3] == 1260
    assert lines[0]["cap_sessions"] == 1260 and lines[0]["purpose"] == "u_hist"
    with pytest.raises(S.CapError):
        rd.bars("u_hist", ["QQQ"], 1261, "u_hist", "2026-12-18", ["close"])
    with pytest.raises(S.CapError):
        rd.bars("f_state", ["QQQ"], 64, "f_state", "2026-12-18", ["close"])
    assert len(C.read_jsonl(ctx.state_log)) == 1                   # a refused read logs nothing and reads nothing


def test_one_line_per_read_call_with_true_dates(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny("2026-12-18", "07:40"))
    _bars_file(ctx, "QQQ", 300)
    _bars_file(ctx, "SPY", 300, last="2026-12-16")
    rd = S.Reader(ctx, "2026-12-18_am")
    rd.bars("f_state", ["QQQ", "SPY", "MISSING"], 63, "f_state", "2026-12-17", ["close"])
    save = ctx.rh_dir / "2026-12-18" / "2026-12-18_am" / "H1_get_equity_historicals.json"
    save.parent.mkdir(parents=True)
    save.write_text(json.dumps({"tool": "get_equity_historicals", "data": {"data": {"results": [
        {"symbol": "QQQ", "bars": [{"begins_at": "2026-12-15T00:00:00Z", "close_price": "1"},
                                   {"begins_at": "2026-12-16T00:00:00Z", "close_price": "1"}]}]}}}))
    rd.docs("rh_hist", [save], cap=100)
    lines = C.read_jsonl(ctx.state_log)
    assert len(lines) == 2
    assert set(lines[0]) == {"utc", "run_id", "reader", "code_sha", "purpose", "cap_sessions", "files"}
    assert lines[0]["reader"] == "fyl_state" and lines[0]["run_id"] == "2026-12-18_am"
    got = {f[0]: f for f in lines[0]["files"]}
    assert got["data/raw/letf/bars/QQQ.parquet"][2] == "2026-12-16"     # before the cutoff only
    assert got["data/raw/letf/bars/SPY.parquet"][2] == "2026-12-16"
    assert all(len(f[4]) == 8 for f in lines[0]["files"])
    assert lines[1]["files"][0][1:4] == ["2026-12-15", "2026-12-16", 2]
    assert rd.line_range() == [1, 2]


def test_bars_after_the_cutoff_change_nothing(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny("2026-12-18", "07:40"))
    _bars_file(ctx, "QQQ", 300, last="2026-12-16")
    a = S.Reader(ctx, "x").bars("f_state", ["QQQ"], 63, "f_state", "2026-12-17", ["close"])["QQQ"]
    _bars_file(ctx, "QQQ", 301, last="2026-12-17")                    # one more (future) row
    b = S.Reader(ctx, "x").bars("f_state", ["QQQ"], 63, "f_state", "2026-12-17", ["close"])["QQQ"]
    assert C.ds(b["date"].iloc[-1]) == "2026-12-16"
    assert len(a) == len(b) == 63


# --------------------------------------------------------------------------- the pm's prices

def _save(path, tool, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tool": tool, "fetched_utc": "2026-12-18T19:55:00Z",
                                "data": {"data": data, "guide": "g"}}))
    return path


def _quote(sym, last, prev, adj_prev, now, age_s=20, bid=None, ask=None):
    t = C.iso(C.utc(now) - pd.Timedelta(seconds=age_s))
    return {"symbol": sym, "quote": {"symbol": sym, "last_trade_price": f"{last}", "venue_last_trade_time": t,
                                     "previous_close": f"{prev}", "adjusted_previous_close": f"{adj_prev}",
                                     "previous_close_date": "2026-12-17", "bid_price": f"{bid or last * 0.9999}",
                                     "ask_price": f"{ask or last * 1.0001}", "venue_bid_time": t,
                                     "venue_ask_time": t, "has_traded": True}}


def _snap():
    return {"underlyings": {"NDX": {"proxy": "QQQ", "u_close": 500.0}},
            "funds": {"TQQQ": {"leverage": 3, "key": "NDX", "flags": [], "last_close": 40.0},
                      "SQQQ": {"leverage": -3, "key": "NDX", "flags": [], "last_close": 4.0},
                      "QLD": {"leverage": 2, "key": "NDX", "flags": [], "last_close": 40.0},
                      "UPRO": {"leverage": 3, "key": "NDX", "flags": [], "last_close": 40.0}},
            "market": {"vix": 18.0, "vix_base50_next": 15.0, "selloff_state": "none"}, "skipped": {}}


def test_pm_split_today_close_revised_and_missing_quote(tmp_path):
    now = C.close_utc("2026-12-18") - pd.Timedelta(minutes=64)
    ctx = W.bare_ctx(tmp_path, now)
    res = [_quote("QQQ", 505.0, 500.0, 500.0, now),
           _quote("TQQQ", 41.2, 40.0, 40.0, now),
           _quote("SQQQ", 38.9, 4.0, 40.0, now),                       # 1:10 reverse split effective today
           _quote("QLD", 41.0, 41.0, 41.0, now)]                       # the previous close was revised
    q = _save(ctx.rh_dir / "2026-12-18" / "2026-12-18_pm" / "Q1_get_equity_quotes.json", "get_equity_quotes",
              {"results": res})
    iq = _save(ctx.rh_dir / "2026-12-18" / "2026-12-18_pm" / "IQ_get_index_quotes.json", "get_index_quotes",
               {"quotes": [{"instrument_id": C.cfg()["rh"]["index_ids"]["VIX"], "symbol": "VIX", "value": "19.50",
                            "venue_timestamp": C.iso(now)}]})
    pm = S.pm_state(ctx, S.Reader(ctx, "2026-12-18_pm"), "2026-12-18", _snap(), {"Q1": q, "IQ": iq}, None)
    f = pm["funds"]
    assert f["SQQQ"]["split_today"] == pytest.approx(10.0) and "split" in f["SQQQ"]["note"]
    assert "quote_mismatch" not in f["SQQQ"]["flags"]
    assert "close_revised" in f["QLD"]["flags"]
    assert pm["skipped"]["UPRO"] == "no_quote"
    assert f["TQQQ"]["px_ref_src"] == "rh_last" and not f["TQQQ"]["flags"]
    assert pm["u"]["NDX"]["partial"] == pytest.approx(math.log(505 / 500))
    assert pm["market"]["selloff_state"] == "provisional" and pm["market"]["vix_ratio50"] == pytest.approx(1.3)
    assert pm["market"]["episode_level"] == pytest.approx(18.75)


def test_px_ref_ladder():
    now = C.utc("2026-12-18T19:55:00Z")
    fresh = {"last": 10.0, "last_time": "2026-12-18T19:54:00Z", "bid": 9.99, "ask": 10.01}
    assert S.px_ref(fresh, now, 9.0)["src"] == "rh_last"
    old = dict(fresh, last_time="2026-12-18T19:40:00Z")
    r = S.px_ref(old, now, 9.0)
    assert r["src"] == "rh_mid" and r["flags"] == ["stale_quote"] and r["px"] == pytest.approx(10.0)
    wide = dict(old, bid=9.0, ask=11.0)
    r = S.px_ref(wide, now, 9.5)
    assert r["src"] == "prev_close" and r["px"] == 9.5 and r["flags"] == ["no_live_quote"]
    assert S.px_ref(None, now, 9.5)["flags"] == ["no_live_quote"]


# --------------------------------------------------------------------------- the am state on a synthetic world

@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("base"), "2026-12-18")


def _am_without_rh_bars(w, mk, T="2026-12-18"):
    """An am whose historicals call fails twice: the first finish asks for a retry, the second goes on without
    Robinhood's bars (the stored Yahoo bars alone make the state)."""
    import fyl_run as RUN
    out = W.am(w, mk, T, drop=("H1",))
    assert out["finish"]["exit"] == C.RETRY and [r["k"] for r in out["finish"]["retry"]] == ["H1"]
    ctx = out["ctx"]
    tr = w.answer_plan(ctx, out["start"]["run_id"], now=C.at_ny(T, "07:40"), retry=True, drop=("H1",))
    ctx.now = C.Clock(start=C.at_ny(T, "07:42"))
    res = RUN.finish(ctx, "am", T, tr)
    assert res["exit"] == C.DONE, res
    return res


def test_am_state_halted_floor_and_suspect_jump(prepared, tmp_path):
    w0, _ = prepared
    w = W.clone(w0, tmp_path / "w")
    mk = W.make_ctx_factory(w)
    # a 30% level jump in SOXL's stored bars on a day without a split: suspect_jump
    p = w.root / "data" / "raw" / "letf" / "bars" / "SOXL.parquet"
    df = pd.read_parquet(p)
    j = df.index[df["date"] == pd.Timestamp("2026-12-10")][0]
    for col in ("open", "high", "low", "close"):
        df.loc[j:, col] = df.loc[j:, col] * 1.3
    df.to_parquet(p, index=False)
    # COHR with only 40 sessions of history: the 60-session floor (too_new)
    p = w.root / "data" / "raw" / "letf" / "bars" / "COHR.parquet"
    pd.read_parquet(p).tail(40).to_parquet(p, index=False)
    out = _am_without_rh_bars(w, mk)
    snap = json.loads((w.root / "data/raw/letf/live/runs/2026-12-18_am/state_snapshot.json").read_text())
    codes = {(x["code"], x["detail"].split(":")[0]) for x in snap["warnings"]}
    assert ("suspect_jump", "SOXL") in codes
    assert snap["underlyings"]["COHR"]["error"] == "too_new"
    wide = pd.read_csv(w.root / "outputs/fy/runs/2026-12-18_am.csv")
    cohx = wide.loc[wide["ticker"] == "COHX", "flags"].iloc[0]
    assert "no_forecast:too_new" in cohx
    assert wide.loc[wide["ticker"] == "COHX", "p_tp_m"].isna().all()
    # without Robinhood's historicals every state is Yahoo's: no src_yahoo_last (no Robinhood bars expected)
    assert not any("src_yahoo_last" in str(f) for f in wide["flags"])
    assert "HLTF" not in set(wide["ticker"])                         # halted: out of the universe and the state


def test_halted_fund_is_skipped_by_the_state(prepared, tmp_path):
    w0, _ = prepared
    w = W.clone(w0, tmp_path / "w")
    mk = W.make_ctx_factory(w)
    # MUU stops trading after the universe was built: no bar in the last three sessions
    p = w.root / "data" / "raw" / "letf" / "bars" / "MUU.parquet"
    df = pd.read_parquet(p)
    df[df["date"] < pd.Timestamp("2026-12-15")].to_parquet(p, index=False)

    def mk_no_yahoo(now):                      # no refresh (it would fetch the missing rows back)
        c = mk(now)
        c.yahoo = False
        return c
    _am_without_rh_bars(w, mk_no_yahoo)
    snap = json.loads((w.root / "data/raw/letf/live/runs/2026-12-18_am/state_snapshot.json").read_text())
    assert snap["skipped"].get("MUU") == "halted"
    wide = pd.read_csv(w.root / "outputs/fy/runs/2026-12-18_am.csv")
    assert "MUU" not in set(wide["ticker"])
