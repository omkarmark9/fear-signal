"""Review (operations and hygiene) of the fy live runner: one regression test per confirmed finding (LIVE_LETF.md,
section "Review (operations and hygiene)"). Synthetic worlds and fake Yahoo only; nothing here reads data/raw.

R1  the state used Robinhood bars that the validator had marked "symbol unused" (a bar dated T, out of order, outside
    the call's window), so a pm without its am snapshot could splice today's partial bar into the T-1 state;
R2  a weekly Yahoo refresh run on a session day (by hand) stored that session's unfinished row in bars/*.parquet and
    vix.parquet;
R3  an unexpected exception in finish (or start) kept the run's lease live for 40 minutes and blocked a rerun;
R4  px_ref measured a quote's age at the state time instead of at the read;
R5  the outcome reader used Robinhood symbols the validator had marked unused (a zero price);
R6  seal and recovery wrote outputs after the nothing-written time;
R7  a quote whose previous_close_date is not T-1 set the provisional move against the wrong close;
R8  no earnings report in the calendar windows: earn_status must be earn_unknown, not a NaN cut with a date.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_files as FF
import fyl_resolve as RS
import fyl_rh as RH
import fyl_run as RUN
import fyl_state as S
import fyl_world as W
import fyl_yahoo as YH

T = "2026-12-18"
PREV = "2026-12-17"


# --------------------------------------------------------------------------- shared worlds

@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("rbase"), T)


@pytest.fixture
def world(base, tmp_path):
    w = W.clone(base[0], tmp_path / "w")
    return w, W.make_ctx_factory(w)


@pytest.fixture(scope="module")
def yworld(tmp_path_factory):
    return W.World(tmp_path_factory.mktemp("ryworld"), start="2023-01-03", end="2027-01-29")


def _yctx(world, root, now, stored_through):
    w = W.World.__new__(W.World)
    w.__dict__.update(world.__dict__)
    w.root = root
    w.write_tree(stored_through, params=False)
    return w, w.ctx(now)


def _bar(d, px=10.0, **kw):
    b = {"begins_at": f"{d}T00:00:00Z", "open_price": f"{px:.6f}", "high_price": f"{px * 1.01:.6f}",
         "low_price": f"{px * 0.99:.6f}", "close_price": f"{px:.6f}", "volume": 1000, "session": "reg"}
    b.update(kw)
    return b


def _hist_doc(results, start="2026-12-14", end=T):
    inp = {"symbols": [r["symbol"] for r in results], "interval": "day", "bounds": "regular",
           "adjustment_type": "all", "start_time": start, "end_time": end}
    for r in results:
        r.setdefault("interval", "day")
        r.setdefault("bounds", "regular")
    return {"tool": "get_equity_historicals", "k": "H1", "input": inp, "fetched_utc": "2026-12-18T12:33:00Z",
            "data": {"data": {"results": results}, "guide": "g"}}


# --------------------------------------------------------------------------- R1: the state follows the validator

def test_r1_rh_bars_uses_exactly_the_symbols_the_validator_accepts():
    doc = _hist_doc([
        {"symbol": "AAA", "bars": [_bar("2026-12-15"), _bar("2026-12-16"), _bar(PREV), _bar(T, 11.0)]},  # dated T
        {"symbol": "BBB", "bars": [_bar("2026-12-16"), _bar("2026-12-15"), _bar(PREV)]},              # out of order
        {"symbol": "CCC", "bars": [_bar("2026-12-15"), _bar("2026-12-16"), _bar(PREV, 0.0)]},          # zero price
        {"symbol": "DDD", "bars": [_bar("2026-12-15"), _bar("2026-12-16", session="pre"), _bar(PREV)]},  # not reg
        {"symbol": "EEE", "bars": [_bar("2026-12-15"), _bar("2026-12-16"), _bar(PREV, interpolated=True)]},
        {"symbol": "FFF", "bars": [_bar("2026-12-15"), _bar("2026-12-16"), _bar(PREV)]},
    ])
    fatal, nod, warn, _ = RH.validate("get_equity_historicals", doc["input"], doc["data"], T)
    assert fatal is None and set(nod) == {"AAA", "BBB", "CCC", "DDD"}
    assert all("symbol unused" in x for x in warn) and len(warn) == 4
    got = S.rh_bars(doc)
    assert set(got) == {"EEE", "FFF"}
    assert C.ds(got["EEE"]["date"].iloc[-1]) == "2026-12-16"         # the interpolated bar is kept but unused
    # a save without its input (older format): no window to check, but nothing on or after T is used
    bare = {"data": {"data": {"results": [{"symbol": "AAA", "bars": [_bar("2026-12-16"), _bar(PREV), _bar(T)]}]}}}
    assert C.ds(S.rh_bars(bare, before=T)["AAA"]["date"].max()) == PREV


def _with_todays_bar(w):
    """Robinhood serving today's bar (the session in progress) to a historicals call with end_time T."""
    orig = w.rh_payload

    def pay(tool, inp, T_, now):
        p = orig(tool, inp, T_, now)
        if tool == "get_equity_historicals":
            frac = w._session_frac(T_, now)
            for r in p["data"]["results"]:
                y = w.yahoo_view(r["symbol"], T_)
                if y.empty or C.ds(y["date"].iloc[-1]) != T_:
                    continue
                t = y.iloc[-1]
                px = float(t["open"] + (t["close"] - t["open"]) * frac) * 1.07     # a big move today
                r["bars"].append({"begins_at": f"{T_}T00:00:00Z", "open_price": f"{t['open']:.6f}",
                                  "close_price": f"{px:.6f}", "high_price": f"{max(t['open'], px):.6f}",
                                  "low_price": f"{min(t['open'], px):.6f}", "volume": 1000, "session": "reg"})
        return p
    w.rh_payload = pay


def test_r1_pm_without_its_am_never_splices_todays_bar_into_the_state(world):
    w, mk = world
    _with_todays_bar(w)
    p = W.pm(w, mk, T)
    assert p["start"]["status"] == "go"
    assert any(c["k"].startswith("H") for c in p["start"]["calls"])      # the am's calls ride with the pm
    assert p["finish"]["exit"] == C.DONE, p["finish"]
    rid = p["finish"]["run_id"]
    snap = json.loads((p["ctx"].run_dir(rid) / "state_snapshot.json").read_text())
    assert snap["asof"] == PREV
    for key, u in snap["underlyings"].items():
        assert u["U"]["asof"] == PREV, key
        assert u["u_close_date"] in (None, PREV), key
    for tk, f in snap["funds"].items():
        assert f["last_close_date"] == PREV, tk
    rep = json.loads((p["ctx"].run_dir(rid) / "save_report.json").read_text())
    assert any("symbol unused" in x for x in rep["warnings"])


# --------------------------------------------------------------------------- R2: no unfinished session is stored

@pytest.mark.parametrize("label", [T, "2026-12-19"])
def test_r2_weekly_refresh_on_a_session_day_stores_no_row_of_that_session(yworld, tmp_path, label):
    # the first weekly is run by hand (go-live step 4); on a weekday at 11:00 Yahoo serves today's unfinished row
    w, ctx = _yctx(yworld, tmp_path, C.at_ny(T, "11:00"), "2026-11-02")
    (ctx.bars / "SOXL.parquet").unlink()                                 # a new fund: a full download
    ctx.yf = w.fake_yf(T, clock=ctx.now)
    rep = YH.refresh_weekly(ctx, label, ["QQQ", "SOXL", "SQQQ"], run_id=f"{label}_weekly")
    assert "SOXL" in rep["new"] and any(r["symbol"] == "SQQQ" for r in rep["rebased"])   # SQQQ: 1:10 on 11-05
    for s in ("QQQ", "SOXL", "SQQQ", "^VIX", "^VIX3M", "^VXN", "^IRX"):
        b = pd.read_parquet(ctx.bars / f"{s}.parquet")
        assert C.ds(b["date"].max()) == PREV, s
    assert C.ds(pd.read_parquet(ctx.raw / "vix.parquet")["date"].max()) == PREV
    assert C.ds(pd.read_parquet(ctx.raw / "rates.parquet")["date"].max()) == PREV


def test_r2_weekly_refresh_on_saturday_keeps_fridays_final_row(yworld, tmp_path):
    w, ctx = _yctx(yworld, tmp_path, C.at_ny("2026-12-19", "12:41"), "2026-12-10")
    ctx.yf = w.fake_yf(T, clock=ctx.now)
    YH.refresh_weekly(ctx, "2026-12-19", ["QQQ"], run_id="2026-12-19_weekly")
    assert C.ds(pd.read_parquet(ctx.bars / "QQQ.parquet")["date"].max()) == T
    assert C.ds(pd.read_parquet(ctx.raw / "vix.parquet")["date"].max()) == T


def test_r2_first_unfinal_day():
    assert C.first_unfinal_day(C.at_ny(T, "11:00")) == T
    assert C.first_unfinal_day(C.at_ny(T, "16:10")) == T                 # before the settle time
    assert C.first_unfinal_day(C.at_ny(T, "17:00")) == "2026-12-19"
    assert C.first_unfinal_day(C.at_ny("2026-12-19", "12:41")) == "2026-12-19"   # no session: nothing dated today
    assert C.first_unfinal_day(C.at_ny("2026-12-24", "13:31")) == "2026-12-25"   # half day, after 13:00 + settle


# --------------------------------------------------------------------------- R3: the lease after an unexpected error

def test_r3_unexpected_error_in_finish_frees_the_lease_and_a_rerun_seals(world, monkeypatch):
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    orig = RUN.Run.compute
    n = {"calls": 0}

    def flaky(self):
        n["calls"] += 1
        if n["calls"] == 1:
            raise RuntimeError("synthetic failure in compute")
        return orig(self)
    monkeypatch.setattr(RUN.Run, "compute", flaky)
    with pytest.raises(RuntimeError):
        W.pm(w, mk, T)
    ctx0 = mk(C.close_utc(T) - pd.Timedelta(minutes=62))
    st = json.loads(FF.state_path(ctx0, f"{T}_pm").read_text())
    assert st["lease"] is None and "RuntimeError" in st["history"][-1]["event"]
    t1 = C.close_utc(T) - pd.Timedelta(minutes=60)                        # 15:00, well before the no-start time
    ctx = mk(t1)
    s = RUN.start(ctx, "pm", T, rerun="compute failed")
    assert s["status"] == "go" and s["run_id"] == f"{T}_pm_r1"
    tr = w.answer_plan(ctx, s["run_id"], now=t1 + pd.Timedelta(minutes=1))
    ctx.now = C.Clock(start=t1 + pd.Timedelta(minutes=2))
    f = RUN.finish(ctx, "pm", T, tr)
    assert f["exit"] == C.DONE and f["run_id"] == f"{T}_pm_r1"


def test_r3_unexpected_error_in_start_frees_the_lease(world, monkeypatch):
    w, mk = world
    import fyl_plan as PL

    def broken(*a, **k):
        raise OSError("synthetic: disk full")
    monkeypatch.setattr(PL, "write_plan", broken)
    ctx = mk(C.at_ny(T, "07:31"))
    with pytest.raises(OSError):
        RUN.start(ctx, "am", T)
    st = json.loads(FF.state_path(ctx, f"{T}_am").read_text())
    assert st["lease"] is None and "OSError" in st["history"][-1]["event"]


# --------------------------------------------------------------------------- R4: the quote's age at the read

def test_r4_quote_age_is_measured_at_the_read(world):
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    # the quotes are read at 14:55; finish runs at 15:10 (late, but before the no-start time)
    p = W.pm(w, mk, T, answer=t0 + pd.Timedelta(minutes=2), finish=t0 + pd.Timedelta(minutes=17))
    assert p["finish"]["exit"] == C.DONE, p["finish"]
    wide = pd.read_csv(w.root / "outputs/fy/runs" / f"{T}_pm.csv", keep_default_na=False)
    assert len(wide) and set(wide["px_ref_src"]) == {"rh_last"}
    assert not wide["flags"].str.contains("stale_quote").any()


def test_r4_px_ref_reads_the_save_time(tmp_path):
    read = C.utc("2026-12-18T19:55:00Z")
    late = read + pd.Timedelta(minutes=15)
    ctx = W.bare_ctx(tmp_path, late)
    q = {"symbol": "TQQQ", "quote": {"symbol": "TQQQ", "last_trade_price": "41.0",
                                     "venue_last_trade_time": "2026-12-18T19:54:40Z", "previous_close": "40.0",
                                     "adjusted_previous_close": "40.0", "previous_close_date": PREV,
                                     "bid_price": "40.99", "ask_price": "41.01", "venue_bid_time": "2026-12-18T19:54:40Z",
                                     "venue_ask_time": "2026-12-18T19:54:40Z", "has_traded": True}}
    qq = dict(q, symbol="QQQ", quote=dict(q["quote"], symbol="QQQ", last_trade_price="505.0",
                                          previous_close="500.0", adjusted_previous_close="500.0",
                                          bid_price="504.9", ask_price="505.1"))
    path = ctx.rh_dir / T / f"{T}_pm" / "Q1_get_equity_quotes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tool": "get_equity_quotes", "fetched_utc": C.iso(read),
                                "data": {"data": {"results": [q, qq]}, "guide": "g"}}))
    snap = {"underlyings": {"NDX": {"proxy": "QQQ", "u_close": 500.0}},
            "funds": {"TQQQ": {"leverage": 3, "key": "NDX", "flags": [], "last_close": 40.0}},
            "market": {"vix": 18.0, "vix_base50_next": 15.0, "selloff_state": "none"}, "skipped": {}}
    pm = S.pm_state(ctx, S.Reader(ctx, f"{T}_pm"), T, snap, {"Q1": path}, None)
    assert pm["funds"]["TQQQ"]["px_ref_src"] == "rh_last"
    assert pm["u"]["NDX"]["src"] == "rh_last"


# --------------------------------------------------------------------------- R5: outcomes follow the validator

def test_r5_outcome_reader_skips_symbols_the_validator_rejects(tmp_path):
    ctx = W.bare_ctx(tmp_path, C.at_ny("2026-12-28", "07:40"))
    s = C.sessions_from("2026-12-01", 8)
    good = [(d, 10.0, 10.2, 9.9, 10.0 + i * 0.01) for i, d in enumerate(s)]
    bad = [(d, 10.0, 10.2, 9.9, 0.0 if i == 2 else 10.0) for i, d in enumerate(s)]
    res = []
    for tk, rows in (("AAA", good), ("BBB", bad)):
        res.append({"symbol": tk, "interval": "day", "bounds": "regular",
                    "bars": [{"begins_at": f"{d}T00:00:00Z", "open_price": f"{o}", "high_price": f"{h}",
                              "low_price": f"{lo}", "close_price": f"{c}", "session": "reg"}
                             for d, o, h, lo, c in rows]})
    doc = {"tool": "get_equity_historicals", "input": {"adjustment_type": "all", "start_time": "2026-12-01"},
           "data": {"data": {"results": res}, "guide": "g"}}
    got = RS._rh_bars(doc)
    assert set(got) == {"AAA"}


# --------------------------------------------------------------------------- R6: nothing written after the deadline

def test_r6_seal_refuses_after_the_nothing_written_time(world, monkeypatch):
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    orig = FF.seal

    def slow_seal(ctx, run_id, crash_at=None, **kw):
        ctx.now = C.Clock(start=C.close_utc(T) - pd.Timedelta(minutes=9))      # 15:51: the clock crossed 15:50
        return orig(ctx, run_id, crash_at, **kw)
    monkeypatch.setattr(FF, "seal", slow_seal)
    with pytest.raises(C.FylStop) as e:
        W.pm(w, mk, T)
    assert e.value.code == C.LATE
    assert [x["run_id"] for x in FF.ledger_lines(mk(C.at_ny(T, "16:00")))] == [f"{T}_am"]
    assert not (w.root / "outputs/fy/runs" / f"{T}_pm.csv").exists()


ORIG_SEAL = FF.seal


def test_r6_recovery_does_not_roll_a_pm_forward_after_its_deadline(world, monkeypatch):
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE

    def crash(ctx, run_id, crash_at=None, **kw):
        raise RuntimeError("synthetic crash after mark_ready")
    monkeypatch.setattr(FF, "seal", crash)
    with pytest.raises(RuntimeError):
        W.pm(w, mk, T)
    monkeypatch.setattr(FF, "seal", ORIG_SEAL)
    man = json.loads((w.root / f"data/raw/letf/live/runs/{T}_pm/staging/MANIFEST.json").read_text())
    assert man["meta"]["ready_to_seal"]
    # the next command runs the next session's morning: the pm is past its deadline and stays out of outputs
    ctx = mk(C.at_ny("2026-12-21", "07:31"))
    notes = FF.recover(ctx)
    assert not FF.sealed_entry(ctx, f"{T}_pm")
    assert not (w.root / "outputs/fy/runs" / f"{T}_pm.csv").exists()
    log = pd.read_csv(w.root / "outputs/fy/letf_forecasts.csv", keep_default_na=False)
    assert set(log["run_id"]) == {f"{T}_am"}
    assert any("past its nothing-written time" in x for x in notes)
    assert FF.recover(ctx) == []                                          # shelved once, not again


def test_r6_every_production_seal_enforces_the_deadline():
    import ast
    import inspect
    for mod in (RUN, FF):
        for n in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", None)) == "seal":
                kws = {k.arg: k.value for k in n.keywords}
                assert "enforce_deadline" in kws and getattr(kws["enforce_deadline"], "value", None) is True, \
                    (mod.__name__, ast.unparse(n))


def test_r6_recovery_still_completes_a_partly_sealed_run(world, monkeypatch):
    """A crash after the first log append must roll forward even late: the append-only chain needs the ledger line."""
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE

    def crash(ctx, run_id, crash_at=None, **kw):
        return ORIG_SEAL(ctx, run_id, crash_at="c1", **kw)
    monkeypatch.setattr(FF, "seal", crash)
    with pytest.raises(RuntimeError, match="after step c1"):
        W.pm(w, mk, T)
    monkeypatch.setattr(FF, "seal", ORIG_SEAL)
    ctx = mk(C.at_ny("2026-12-21", "07:31"))
    notes = FF.recover(ctx)
    assert FF.sealed_entry(ctx, f"{T}_pm") and any("rolled forward" in x for x in notes)
    FF.verify_ledger_chain(ctx)


# --------------------------------------------------------------------------- R7: the base of the provisional move

def test_r7_quote_with_a_stale_previous_close_date_does_not_set_the_move(tmp_path):
    now = C.close_utc(T) - pd.Timedelta(minutes=64)
    ctx = W.bare_ctx(tmp_path, now)
    t = C.iso(now - pd.Timedelta(seconds=20))

    def quote(sym, last, prev, pdate):
        return {"symbol": sym, "quote": {"symbol": sym, "last_trade_price": f"{last}", "venue_last_trade_time": t,
                                         "previous_close": f"{prev}", "adjusted_previous_close": f"{prev}",
                                         "previous_close_date": pdate, "bid_price": f"{last * 0.9999}",
                                         "ask_price": f"{last * 1.0001}", "venue_bid_time": t, "venue_ask_time": t,
                                         "has_traded": True}}
    # QQQ's quote still carries the close of 12-16 (480): the move against it would be +5.2%, not +1%
    path = ctx.rh_dir / T / f"{T}_pm" / "Q1_get_equity_quotes.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tool": "get_equity_quotes", "fetched_utc": C.iso(now),
                                "data": {"data": {"results": [quote("QQQ", 505.0, 480.0, "2026-12-16"),
                                                              quote("TQQQ", 41.2, 40.0, PREV)]}, "guide": "g"}}))
    snap = {"underlyings": {"NDX": {"proxy": "QQQ", "u_close": 500.0, "u_close_date": PREV}},
            "funds": {"TQQQ": {"leverage": 3, "key": "NDX", "flags": [], "last_close": 40.0,
                               "last_close_date": PREV}},
            "market": {"vix": 18.0, "vix_base50_next": 15.0, "selloff_state": "none"}, "skipped": {}}
    pm = S.pm_state(ctx, S.Reader(ctx, f"{T}_pm"), T, snap, {"Q1": path}, None)
    assert pm["u"]["NDX"]["u_ret_today"] == pytest.approx(505.0 / 500.0 - 1.0)
    assert "prev_close_date" in pm["u"]["NDX"]["flags"]


# --------------------------------------------------------------------------- R8: no report found -> earn_unknown

def test_r8_no_report_in_the_calendar_windows_is_earn_unknown():
    import fyl_fake_model as F
    # only Yahoo's weekly history knows of a future report; the Robinhood calendar windows hold none
    hist = {"NVDA": [{"date": "2026-11-19", "timing": "pm"}, {"date": "2027-02-25", "timing": "pm"}]}
    e = S._earnings_for(F.model, T, ["NVDA"], {}, hist)["NVDA"]
    assert e["earn_status"] == "none_found"                 # the model then flags earn_unknown (8.2), no cut
    assert e["next"] is None and "earn_unverified" not in e["flags"] and not np.isfinite(e["react_k"])
    # a report in the calendar windows still sets the cut and the status
    rh = {"NVDA": [{"date": "2027-01-05", "timing": "pm", "verified": False, "src": "E1"}]}
    e2 = S._earnings_for(F.model, T, ["NVDA"], rh, hist)["NVDA"]
    assert e2["earn_status"] == "unverified" and e2["next"] == "2027-01-05" and np.isfinite(e2["react_k"])
