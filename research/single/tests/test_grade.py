"""Tests for research.single.grade on synthetic bars (no network)."""
import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from research.single import grade as G

S0 = 100.0
ASOF = "2026-12-14 16:00 ET close (S0 100.00)"
SESS = pd.bdate_range("2026-12-15", "2027-03-31")


def bars(closes, opens=None, highs=None, lows=None, ticker="ANT", dates=None):
    d = dates if dates is not None else SESS[: len(closes)]
    c = np.asarray(closes, float)
    o = np.asarray(opens if opens is not None else c, float)
    h = np.asarray(highs if highs is not None else np.maximum(o, c), float)
    lo = np.asarray(lows if lows is not None else np.minimum(o, c), float)
    return pd.DataFrame({"date": d, "ticker": ticker, "open": o, "high": h, "low": lo, "close": c})


def frow(fid, family, event, start, end, **kw):
    r = {k: "" for k in ["forecast_id", "made_at_utc", "data_asof", "model_version", "underlying", "family", "event",
                         "window_start", "window_end", "kind", "model_prob", "market_prob", "model_value",
                         "market_value", "model_q05", "model_q25", "model_q50", "model_q75", "model_q95",
                         "market_method", "resolves_on", "scoring", "notes"]}
    r.update({"forecast_id": fid, "data_asof": ASOF, "underlying": "ANT", "family": family, "event": event,
              "window_start": start, "window_end": end, "kind": "binary"})
    r.update({k: str(v) for k, v in kw.items()})
    return r


def run(rows, b, asof="2027-03-31", done=(), snaps=None):
    fc = pd.DataFrame(rows, dtype=str)
    return {g["forecast_id"]: g for g in G.grade(fc, b, "test", dt.date.fromisoformat(asof), set(done), snapshots=snaps,
                                               now_utc="2026-12-15T00:00:00Z")}


def qqq_flat(n):
    return bars([400.0] * n, ticker="QQQ", dates=SESS[:n])


def test_terminal_above_below_and_ties():
    c = [101, 102, 103, 104, 120.0]           # Dec 21 = index 4
    b = pd.concat([bars(c), qqq_flat(5)])
    rows = [frow("t1", "terminal", "ANT closes at or above +20% (>= $120.00) on 2026-12-21", "2026-12-14", "2026-12-21", model_prob=0.3, market_prob=0.2),
            frow("t2", "terminal", "ANT closes at or below -15% (<= $85.00) on 2026-12-21", "2026-12-14", "2026-12-21", model_prob=0.1, market_prob=0.2),
            frow("t3", "terminal", "ANT closes at or above +20% (>= $120.00) on 2026-12-22", "2026-12-14", "2026-12-22", model_prob=0.3)]
    g = run(rows, b)
    assert g["t1"]["outcome"] == "1"                     # tie counts
    assert g["t2"]["outcome"] == "0"
    assert "t3" not in g                                  # no bar yet
    assert float(g["t1"]["brier_model"]) == pytest.approx((0.3 - 1) ** 2, abs=1e-6)
    assert float(g["t1"]["skill_brier"]) == pytest.approx((0.2 - 1) ** 2 - (0.3 - 1) ** 2, abs=1e-6)


def test_window_first_from_asof_close_then_between_closes():
    c = [99, 98, 101, 103, 102]
    b = pd.concat([bars(c), qqq_flat(5)])
    rows = [frow("w1", "window", "x", "2026-12-14", "2026-12-17", model_prob=0.5, model_value=0.0,
                 model_q05=-0.1, model_q25=-0.02, model_q50=0, model_q75=0.02, model_q95=0.1),
            frow("w2", "window", "y", "2026-12-17", "2026-12-21", model_prob=0.5)]
    g = run(rows, b)
    assert g["w1"]["outcome"] == "1" and float(g["w1"]["realized_value"]) == pytest.approx(0.01, abs=1e-6)
    assert g["w1"]["pit_bucket"] == "q25-q50" or g["w1"]["pit_bucket"] == "q50-q75"
    assert g["w2"]["outcome"] == "1" and float(g["w2"]["realized_value"]) == pytest.approx(102 / 101 - 1, abs=1e-6)


def test_vol_uses_returns_from_the_asof_close():
    c = [110.0, 99.0, 108.9]
    b = pd.concat([bars(c), qqq_flat(3)])
    rows = [frow("v1", "vol", "realized vol ... exceeds the 2026-12-17 ATM implied vol 0.775", "2026-12-15", "2026-12-17", model_prob=0.6)]
    g = run(rows, b)
    lr = np.diff(np.log([100.0] + c))
    rv = math.sqrt(252 * np.mean(lr ** 2))
    assert float(g["v1"]["realized_value"]) == pytest.approx(rv, abs=1e-6)
    assert g["v1"]["outcome"] == str(int(rv > 0.775))


def test_exit_stock_target_gap_and_stop_and_time():
    # target via a gapped open on day 3 (open 125 >= 120): fills at 125
    c = [101, 105, 126, 127]
    o = [100, 102, 125, 126]
    b = pd.concat([bars(c, opens=o), qqq_flat(4)])
    rows = [frow("e1", "exit", "stock +20%/-15%: target fills before a close at or below the stop, by the 2026-12-18 close", "2026-12-15", "2026-12-18", model_prob=0.4, market_prob=0.4),
            frow("e2", "exit", "stock +20%/-15%: stopped out (a close at or below the stop before the target), by the 2026-12-18 close", "2026-12-15", "2026-12-18", model_prob=0.4),
            frow("e3", "exit", "stock +20%/-15%: return at exit (target, stop or the 2026-12-18 close), after half-spreads", "2026-12-15", "2026-12-18", kind="value", model_value=0.0, market_value=0.01)]
    g = run(rows, b)
    assert g["e1"]["outcome"] == "1" and g["e2"]["outcome"] == "0"
    hs = G.HALF_SPREAD["stock"]
    assert float(g["e3"]["realized_value"]) == pytest.approx(1.25 * (1 - hs) / (1 + hs) - 1, abs=1e-6)
    assert g["e1"]["resolved_on"] == str(SESS[2].date())
    # stop on a close, target not reached; the intraday low below the stop does not count
    b2 = pd.concat([bars([95, 90, 84.9, 130], lows=[90, 80, 84, 120]), qqq_flat(4)])
    g2 = run(rows, b2)
    assert g2["e1"]["outcome"] == "0" and g2["e2"]["outcome"] == "1"
    assert float(g2["e3"]["realized_value"]) == pytest.approx(0.849 * (1 - hs) / (1 + hs) - 1, abs=1e-6)
    # neither: unresolved before the window ends, time exit at the end close
    b3 = pd.concat([bars([101, 102]), qqq_flat(2)])
    assert run(rows, b3) == {}
    b4 = pd.concat([bars([101, 102, 103, 104]), qqq_flat(4)])
    g4 = run(rows, b4)
    assert g4["e1"]["outcome"] == "0" and g4["e2"]["outcome"] == "0"
    assert float(g4["e3"]["realized_value"]) == pytest.approx(1.04 * (1 - hs) / (1 + hs) - 1, abs=1e-6)
    assert g4["e3"]["outcome"] == "" and g4["e3"]["sqerr_model"] != ""


def test_exit_modeled_funds_match_the_forecast_construction():
    c = [110.0, 99.0]
    o = [101.0, 108.0]
    h = [112.0, 109.0]
    lo = [100.5, 98.0]
    ant = G.series(bars(c, opens=o, highs=h, lows=lo), "ANT")
    nav = G.fund_bars(ant, S0, 2.0)
    g1 = 1 + 2 * 0.10 + (1 - 2) * G.R_FIN / 252 - G.COST[2.0] / 252
    assert nav["close"].iloc[0] == pytest.approx(g1, abs=1e-6)
    assert nav["high"].iloc[0] == pytest.approx(1 + 2 * 0.12, abs=1e-6)
    g2 = 1 + 2 * (99 / 110 - 1) + (1 - 2) * G.R_FIN / 252 - G.COST[2.0] / 252
    assert nav["close"].iloc[1] == pytest.approx(g1 * g2, abs=1e-6)
    inv = G.fund_bars(ant, S0, -2.0)
    assert inv["high"].iloc[0] == pytest.approx(1 - 2 * (100.5 / 100 - 1))   # inverse fund: from the low


def test_trigger_and_conditional_with_qqq_filter_and_void():
    # day 2: -11% with QQQ -3% (does not qualify for the conditional); day 4: -12% with QQQ -1% (qualifies)
    c = [100, 89, 90, 79.2, 80, 81, 82, 83, 84, 85]
    qc = [400, 388, 390, 386.1, 390, 391, 392, 393, 394, 395]
    b = pd.concat([bars(c), bars(qc, ticker="QQQ")])
    rows = [frow("tr", "trigger", "ANT has a close-to-close fall of 10% or more ...", "2026-12-15", "2027-02-19", model_prob=0.6),
            frow("cd", "conditional", "IF ANT first closes 10% or more below ... with QQQ above -2% that day ...", "2026-12-15", "2027-03-26", model_prob=0.52, model_value=0.027)]
    d0 = str(SESS[3].date())                                              # the qualifying trigger
    pq = 0.5 * math.erfc(0.5 * 0.8 * math.sqrt(5 / 252) / math.sqrt(2))
    g = run(rows, b, asof="2027-03-31", snaps={d0: pq})
    assert g["tr"]["outcome"] == "1" and g["tr"]["resolved_on"] == str(SESS[1].date())
    assert g["cd"]["outcome"] == "1"                                      # 79.2 -> 84 five sessions later
    assert float(g["cd"]["realized_value"]) == pytest.approx(84 / 79.2 - 1, abs=1e-6)
    assert float(g["cd"]["market_prob"]) == pytest.approx(pq, abs=1e-6)
    assert "snapshot of " + d0 in g["cd"]["notes"]
    # a snapshot from another day is not the trigger close: no market number
    g0 = run(rows, b, asof="2027-03-31", snaps={str(SESS[1].date()): 0.4})
    assert g0["cd"]["market_prob"] == "" and g0["cd"]["skill_brier"] == "" and "no market snapshot" in g0["cd"]["notes"]
    # waiting for the 5th session: not graded
    b2 = pd.concat([bars(c[:6]), bars(qc[:6], ticker="QQQ")])
    assert "cd" not in run(rows, b2, asof="2026-12-31")
    # no trigger at all: the trigger resolves 0 at its end; the conditional is void only after Mar 19
    flat = [100 + i * 0.1 for i in range(len(SESS))]
    b3 = pd.concat([bars(flat, dates=SESS), bars([400] * len(SESS), ticker="QQQ", dates=SESS)])
    g3 = run(rows, b3, asof="2027-03-31")
    assert g3["tr"]["outcome"] == "0" and g3["cd"]["outcome"] == "void"
    g4 = run(rows, b3[b3.date <= "2027-03-10"], asof="2027-03-10")
    assert g4["tr"]["outcome"] == "0" and "cd" not in g4


def test_earnings_reaction_session_is_excluded_from_triggers():
    assert G.EARNINGS_REACTION == {"2027-02-25"}         # release assumed after the Feb 24 close, as the model paths
    i = SESS.get_loc(pd.Timestamp("2027-02-24"))
    d, pre = SESS[i: i + 3], SESS[:i]
    rows = [frow("tr", "trigger", "...", "2026-12-15", "2027-02-26", model_prob=0.6)]
    c = [100.0] * len(pre) + [100.0, 85.0, 86.0]          # the -15% day is 2027-02-25, the assumed reaction session
    b = pd.concat([bars(c, dates=pre.append(d)), bars([400.0] * len(c), ticker="QQQ", dates=pre.append(d))])
    assert run(rows, b, asof="2027-02-26")["tr"]["outcome"] == "0"
    c2 = [100.0] * len(pre) + [85.0, 86.0, 87.0]          # a -15% day on 2027-02-24 is not the reaction: it counts
    b2 = pd.concat([bars(c2, dates=pre.append(d)), bars([400.0] * len(c2), ticker="QQQ", dates=pre.append(d))])
    g2 = run(rows, b2, asof="2027-02-26")
    assert g2["tr"]["outcome"] == "1" and g2["tr"]["resolved_on"] == "2027-02-24"


def test_market_snapshot_only_on_the_trigger_close():
    c = [100, 89, 90, 79.2, 80, 81, 82, 83, 84, 85]
    qc = [400, 388, 390, 386.1, 390, 391, 392, 393, 394, 395]
    b = pd.concat([bars(c), bars(qc, ticker="QQQ")])
    fc = pd.DataFrame([frow("cd", "conditional", "IF ...", "2026-12-15", "2027-03-29", model_prob=0.52)], dtype=str)
    trig = SESS[3].date()
    snap = G.take_snapshots(fc, b, trig, 0.8, set(), "test", now_utc="x")
    assert len(snap) == 1 and snap[0]["date"] == str(trig)
    assert float(snap[0]["market_prob"]) == pytest.approx(G.market_prob_5d(0.8), abs=1e-6)
    assert G.take_snapshots(fc, b, trig, 0.8, {str(trig)}, "test") == []      # already recorded
    assert G.take_snapshots(fc, b, SESS[4].date(), 0.8, set(), "test") == []  # a later day is not the trigger close
    assert G.take_snapshots(fc, b, SESS[1].date(), 0.8, set(), "test") == []  # QQQ -3% that day: no trigger
    assert G.take_snapshots(fc, b, trig, None, set(), "test") == []           # no IV given


def test_superseded_rows_are_graded_and_named():
    c = [101, 102, 103, 104, 120.0]
    b = pd.concat([bars(c), qqq_flat(5)])
    ev = "ANT closes at or above +20% (>= $120.00) on 2026-12-21"
    rows = [frow("ANT-20261214-terminal-001", "terminal", ev, "2026-12-14", "2026-12-21", model_prob=0.3, market_prob=0.2),
            frow("ANT-20261215-terminal-080", "terminal", ev, "2026-12-14", "2026-12-21", model_prob=0.3, market_prob=0.25,
                 notes="supersedes ANT-20261214-terminal-001: same event")]
    g = run(rows, b)
    assert g["ANT-20261214-terminal-001"]["superseded_by"] == "ANT-20261215-terminal-080"
    assert g["ANT-20261215-terminal-080"]["superseded_by"] == ""
    assert float(g["ANT-20261215-terminal-080"]["market_prob"]) == pytest.approx(0.25)


def test_done_rows_are_skipped_and_asof_cuts_bars():
    c = [101, 102, 103, 104, 120.0]
    b = pd.concat([bars(c), qqq_flat(5)])
    rows = [frow("t1", "terminal", "ANT closes at or above +20% (>= $120.00) on 2026-12-21", "2026-12-14", "2026-12-21", model_prob=0.3)]
    assert run(rows, b, done={"t1"}) == {}
    assert run(rows, b, asof="2026-12-18") == {}          # the Dec 21 bar is after the as-of date


def test_default_asof_waits_for_the_close():
    t = dt.datetime(2026, 12, 15, 20, 0, tzinfo=dt.timezone.utc)     # 15:00 ET
    assert G.default_asof(t) == dt.date(2026, 12, 14)
    t2 = dt.datetime(2026, 12, 15, 22, 0, tzinfo=dt.timezone.utc)    # 17:00 ET
    assert G.default_asof(t2) == dt.date(2026, 12, 15)


def test_real_log_parses_every_row():
    fc = pd.read_csv(G.FORECASTS, dtype=str, keep_default_na=False)
    assert fc["forecast_id"].is_unique
    ex = fc[fc.family == "exit"]
    assert all(G.EXIT_RE.match(e) for e in ex.event), [e for e in ex.event if not G.EXIT_RE.match(e)]
    for e in fc[fc.family == "terminal"].event:
        assert "(>= $" in e or "(<= $" in e
    for _, r in fc.iterrows():
        assert G.s0_of(r) > 0
    sup = G.superseded_map(fc)
    assert set(sup) <= set(fc.forecast_id) and set(sup.values()) <= set(fc.forecast_id)
    for old, new in sup.items():                    # a replacement keeps the family and, except triggers, the event
        o, n = fc.set_index("forecast_id").loc[old], fc.set_index("forecast_id").loc[new]
        assert o.family == n.family
        if o.family in ("terminal", "exit"):
            assert o.event == n.event and o.model_prob == n.model_prob and o.model_value == n.model_value


def test_window_void_when_the_reaction_session_moves(monkeypatch):
    c = [101, 102, 103, 104, 105]
    b = pd.concat([bars(c), qqq_flat(5)])
    ev = "ANT's total return ... is above zero (run-up; void if ANT's first earnings reaction session is not 2027-02-25)"
    rows = [frow("w", "window", ev, "2026-12-15", "2026-12-21", model_prob=0.57, market_prob=0.49)]
    g = run(rows, b)
    assert g["w"]["outcome"] == "1"                         # the assumed date holds: graded
    monkeypatch.setattr(G, "EARNINGS_REACTION", {"2027-02-26"})
    g2 = run(rows, b)
    assert g2["w"]["outcome"] == "void" and g2["w"]["brier_model"] == ""


def test_moved_report_voids_rows_that_priced_it_in_the_wrong_place(monkeypatch):
    n = SESS.get_loc(pd.Timestamp("2027-03-19")) + 1
    c = [100.0 + 0.01 * i for i in range(n)]               # no 10% falls, no +20%/-15% exits
    b = pd.concat([bars(c), qqq_flat(n)])
    t_pre = frow("tp", "terminal", "ANT closes at or above +20% (>= $120.00) on 2027-02-19", "2026-12-14", "2027-02-19",
                 model_prob=0.3, market_prob=0.2)
    t_post = frow("tq", "terminal", "ANT closes at or above +20% (>= $120.00) on 2027-03-19", "2026-12-14", "2027-03-19",
                  model_prob=0.3, market_prob=0.2)
    t_early = frow("te", "terminal", "ANT closes at or above +20% (>= $120.00) on 2027-01-15", "2026-12-14", "2027-01-15",
                   model_prob=0.3, market_prob=0.2)
    rows = [t_pre, t_post, t_early]
    g = run(rows, b)                                       # the assumed reaction (Feb 25) holds: all graded
    assert all(g[k]["outcome"] == "0" for k in ("tp", "tq", "te"))
    monkeypatch.setattr(G, "EARNINGS_REACTION", {"2027-02-18"})
    g2 = run(rows, b)
    assert g2["tp"]["outcome"] == "void" and g2["tp"]["brier_model"] == ""   # report moved inside a pre-report window
    assert g2["tq"]["outcome"] == "0"                      # both dates inside: graded
    assert g2["te"]["outcome"] == "0"                      # neither date inside: graded
    monkeypatch.setattr(G, "EARNINGS_REACTION", {"2027-03-04"})
    g3 = run([t_pre], b)
    assert g3["tp"]["outcome"] == "0"                      # report moved later: still outside, graded


def test_moved_report_cut_at_resolution_date():
    row = {"window_start": "2026-12-14", "window_end": "2027-02-24"}
    G_old = G.EARNINGS_REACTION
    try:
        G.EARNINGS_REACTION = {"2027-02-18"}
        assert G.reaction_assumption_broken(row)                          # unresolved to the window end: void
        assert not G.reaction_assumption_broken(row, pd.Timestamp("2027-01-08"))   # resolved before both dates
        assert G.reaction_assumption_broken(row, pd.Timestamp("2027-02-19"))       # resolved after the moved report
    finally:
        G.EARNINGS_REACTION = G_old
