"""CW (research/trading/long/CW.md): the rule, execution timing, the gate series, the paper tracker and
the read's refusals, on synthetic worlds only (no real outcome is computed here)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "trading" / "long"))

import cw  # noqa: E402
import cw_dev  # noqa: E402
import cw_lock  # noqa: E402
import cw_paper  # noqa: E402
import cw_read  # noqa: E402
import livecal  # noqa: E402

from fearsignal import universe  # noqa: E402
from fearsignal.trading import engine, gates, registry, signals  # noqa: E402


def _world(seed=0, end="2025-12-31", hole=None):
    """Synthetic prices and rule features on the real calendar and the real 134 tickers."""
    rng = np.random.default_rng(seed)
    idx = livecal.sessions_between("2023-01-03", end)
    T, cols = len(idx), universe.tickers()
    N = len(cols)
    drift = rng.normal(0, 0.0015, N)                       # persistent residual drift: winners exist
    lr = drift + rng.normal(0, 0.018, (T, N)) + rng.normal(0, 0.01, (T, 1))
    close = 50 * np.exp(np.cumsum(lr, axis=0))
    open_ = close * np.exp(rng.normal(0, 0.006, (T, N)))
    f = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    vol = f(rng.uniform(5e5, 3e6, (T, N)))
    prices = engine.Prices(f(open_), f(close), f(close) * vol, f(close), vol)
    el = f(np.ones((T, N), bool))
    stress = rng.uniform(size=T) < 0.3
    x = f(np.abs(rng.normal(0, 1.0, (T, N))) * np.where(stress, 1.8, 0.9)[:, None])
    v = f(rng.normal(0, 1.5, (T, N)))
    g = f(rng.normal(0, 1.2, (T, N)))
    calm = ~stress[:, None] & (rng.uniform(size=(T, N)) < 0.03)
    x = x.mask(calm, rng.uniform(3, 6, (T, N)))
    v = v.mask(calm, rng.uniform(-5, -2.1, (T, N)))
    g = g.mask(calm, rng.uniform(-5, -2.1, (T, N)))
    share2 = (x >= 2).mean(axis=1)
    rf = signals.RuleFeatures(
        eligible=el, x=x, Z=f(rng.normal(1, 0.6, (T, N))), q_next=f(rng.uniform(0, 0.1, (T, N))),
        P_panic=f(rng.uniform(0, 0.3, (T, N))), sigma=f(np.full((T, N), 0.02)), r=f(lr),
        rB=pd.Series(lr.mean(axis=1), index=idx), beta=f(rng.uniform(0.7, 1.3, (T, N))),
        u=v, v=v, gamma=g, g_seg=g, g_all=g, relvol=f(rng.uniform(0.5, 3, (T, N))), price_ok=el,
        dv_med20=f(np.full((T, N), 5e7)), liquid20=el, systemic=share2 >= 0.10, share_hit2=share2,
        half_day=pd.Series(idx.isin(signals.half_days()), index=idx),
        M_pct=pd.Series(rng.normal(0.5, 1.0, T), index=idx))
    return cw_paper.Data(rf, prices, "synthetic")


@pytest.fixture(scope="module")
def world():
    return _world()


# ------------------------------------------------------------------------------------------ the rule

def test_schedule_matches_the_declared_dev_days():
    dates = livecal.sessions_between("2023-01-03", "2025-12-31")
    cfg = json.loads(cw.CONFIG.read_text())["rule"]["schedule"]
    got = [str(d.date()) for d in cw.schedule_days(dates) if d <= pd.Timestamp("2025-12-31")]
    assert got == cfg["dev_schedule_days"]
    fut = livecal.sessions_between("2023-01-03", "2027-03-31")
    nxt = [str(d.date()) for d in cw.schedule_days(fut) if d >= pd.Timestamp("2026-12-01")]
    assert nxt[:4] == cfg["next_schedule_days"]


def test_formation_window_and_scores_by_hand():
    T = 200
    idx = pd.bdate_range("2024-01-01", periods=T)
    rng = np.random.default_rng(3)
    u = pd.DataFrame(rng.normal(0, 1, (T, 2)), index=idx, columns=["A", "B"])
    u.iloc[100:110, 1] = np.nan                       # 10 missing residuals inside B's window
    mom, ID, n = cw.formation(u)
    t = 150
    w = u.iloc[t - 125: t - 20]                        # rows t-125 .. t-21
    assert len(w) == 105
    for c in ("A", "B"):
        x = w[c].dropna()
        assert n.iloc[t][c] == len(x)
        assert mom.iloc[t][c] == pytest.approx(x.mean())
        assert ID.iloc[t][c] == pytest.approx(np.sign(x.mean()) * ((x < 0).mean() - (x > 0).mean()))
    u2 = u.copy()
    u2.iloc[t - 20: t + 1] = 99.0                     # t-20..t are skipped
    m2, i2, _ = cw.formation(u2)
    assert m2.iloc[t].equals(mom.iloc[t]) and i2.iloc[t].equals(ID.iloc[t])
    u3 = u.copy()
    u3.iloc[40:120, 0] = np.nan                       # A keeps < 84 finite residuals in the window
    m3, _, n3 = cw.formation(u3)
    assert n3.iloc[t]["A"] < cw.NMIN and np.isnan(m3.iloc[t]["A"])


def test_sets_top_third_then_continuous_half_with_ties_by_column_order():
    idx = pd.DatetimeIndex(["2024-01-02"])
    cols = universe.tickers()[:9]
    mom = pd.DataFrame([[0.9, 0.8, 0.8, 0.5, 0.4, 0.3, -0.1, 0.0, 0.2]], index=idx, columns=cols)
    ID = pd.DataFrame([[0.1, -0.2, -0.2, 0, 0, 0, 0, 0, 0]], index=idx, columns=cols)
    one = pd.DataFrame(True, index=idx, columns=cols)

    class R:                                            # the three fields families._names reads
        eligible = one
        price_ok = one
        liquid20 = one
    s = cw.sets(R, mom, ID)
    assert list(s.W.columns[s.W.iloc[0]]) == list(cols[:3])     # ceil(9/3) = 3: 0.9, then the tie 0.8 / 0.8
    assert list(s.CW.columns[s.CW.iloc[0]]) == list(cols[1:3])  # ceil(3/2) = 2 lowest ID: -0.2, -0.2
    assert list(s.DW.columns[s.DW.iloc[0]]) == [cols[0]]
    assert s.mom_rank.iloc[0, 1] == 2 and s.mom_rank.iloc[0, 2] == 3


def test_nd1_block_covers_t_minus_20_to_t(world):
    rf = world.rf
    nd = pd.DataFrame({"date": [rf.x.index[100]], "ticker": [rf.x.columns[5]], "weight": [1.0]})
    b = cw.nd1_block(rf, nd)
    col = b.iloc[:, 5]
    assert not col.iloc[99] and col.iloc[100] and col.iloc[120] and not col.iloc[121]
    assert int(b.sum().sum()) == 21
    assert cw.nd1_entries(rf).equals(registry.entries(next(v for v in __import__(
        "fearsignal.trading.families", fromlist=["ND"]).ND.variants if v.name == "ND1"), rf))


def test_no_look_ahead_a_signal_at_t_uses_data_through_t(world):
    full = cw.Rule(world.rf, world.prices)
    t = pd.Timestamp("2025-06-05")                      # a schedule day
    assert full.sched[t]
    i = world.prices.dates.get_loc(t)
    rng = np.random.default_rng(9)
    p = world.prices
    upto = lambda fr: np.repeat(np.asarray(fr.index <= t)[:, None], fr.shape[1], axis=1)
    bump = lambda fr: fr.where(upto(fr), fr * np.exp(rng.normal(0, 0.3, fr.shape)))
    prices2 = engine.Prices(bump(p.adj_open), bump(p.adj_close), p.dollar_volume, bump(p.close), p.volume)
    rf2 = world.rf.__class__(**{k: getattr(world.rf, k) for k in world.rf.__dataclass_fields__})
    rf2.x = world.rf.x.where(upto(world.rf.x), 5.0)            # later shocks everywhere
    rf2.v = world.rf.v.where(upto(world.rf.v), -4.0)
    rf2.g_seg = world.rf.g_seg.where(upto(world.rf.g_seg), -4.0)
    pert = cw.Rule(rf2, prices2)
    cutr = cw.Rule(cw_paper.cut(world, t).rf, cw_paper.cut(world, t).prices)
    for name in cw.ORDER:
        a = full.selected(name).iloc[: i + 1]
        assert a.equals(pert.selected(name).iloc[: i + 1])
        assert a.equals(cutr.selected(name))
        assert full.selected(name).iloc[i].sum() > 0
    assert full.mom.iloc[: i + 1].equals(pert.mom.iloc[: i + 1])


def test_entries_only_on_schedule_days_no_reentry_within_H_and_block_applied(world):
    rule = cw.Rule(world.rf, world.prices)
    sched = set(cw.schedule_days(world.prices.dates))
    pos = {d: k for k, d in enumerate(world.prices.dates)}
    for name, H in cw.VARIANTS.items():
        e = rule.entries(name)
        assert set(pd.to_datetime(e["date"])) <= sched
        for tk, g in e.groupby("ticker"):
            ix = sorted(pos[d] for d in pd.to_datetime(g["date"]))
            assert all(b - a >= H for a, b in zip(ix, ix[1:]))
        blk = rule.block.to_numpy()
        cix = {c: j for j, c in enumerate(world.prices.adj_close.columns)}
        assert not any(blk[pos[d], cix[tk]] for d, tk in zip(pd.to_datetime(e["date"]), e["ticker"]))
        assert e.groupby("date").size().max() <= cw.CAP


# ------------------------------------------------------------------------------------------ execution and gate

def test_execution_enters_at_the_next_open_and_exits_H_sessions_later(world):
    rule = cw.Rule(world.rf, world.prices)
    sig = rule.entries("CW1")
    res = cw.run(sig, world.rf, world.prices, 63, "2024-01-02", "2025-12-31")
    d = world.prices.dates
    pos = {x: k for k, x in enumerate(d)}
    tr = res.trades
    assert len(tr) > 50
    for s, e, x in zip(tr["signal_date"], tr["entry"], tr["exit"]):
        assert pos[e] == pos[s] + 1 and pos[x] == pos[s] + 1 + 63
    assert pd.to_datetime(tr["exit"]).max() <= pd.Timestamp("2025-12-31")
    r2 = cw.run(sig, world.rf, world.prices, 63, "2024-01-02", "2025-12-31", delay=2)
    for s, e in zip(r2.trades["signal_date"], r2.trades["entry"]):
        assert pos[e] == pos[s] + 2


def _prices(close, open_=None, vol=1e7, start="2024-01-02"):
    T, N = close.shape
    idx = pd.bdate_range(start, periods=T)
    cols = [f"S{j}" for j in range(N)]
    c = pd.DataFrame(close, index=idx, columns=cols)
    o = pd.DataFrame(open_ if open_ is not None else close, index=idx, columns=cols)
    return engine.Prices(o, c, pd.DataFrame(vol, index=idx, columns=cols), c, pd.DataFrame(1e5, index=idx, columns=cols))


def test_gate_series_on_a_hand_built_case():
    close = np.full((40, 3), 100.0)
    open_ = close.copy()
    close[21, 0] = 110.0                       # S0 bought at the open of 21 (signal 20) gains 10% that day
    open_[22:, 0] = 110.0
    close[22:, 0] = 110.0
    p = _prices(close, open_)
    sig = pd.DataFrame({"date": [p.dates[20]], "ticker": ["S0"]})
    c = 1e-3
    ct = cw.calendar_time(sig, p, H=5, cost_bps=10.0)["ct_excess_net"]
    lp, lb = 0.10, 0.10 / 3
    assert ct.iloc[21] == pytest.approx(lp - lb - c * (1 + lp))           # intraday leg of the entry day
    assert ct.iloc[22:26].abs().max() == pytest.approx(0.0)
    # exit at the open of 26: the overnight leg pays the exit cost
    assert ct.iloc[26] == pytest.approx(-c)
    assert (ct.iloc[:21] == 0).all() and (ct.iloc[27:] == 0).all()
    eng = engine.run_cohorts(sig, p, H=5, cost_bps=10.0)
    assert np.allclose(eng.daily["ct_excess_net"].to_numpy(), ct.to_numpy())
    # with the book still open at 23, the series stops there and no exit cost is charged
    open_ct = cw.calendar_time(sig, p, H=5, cost_bps=10.0, through=p.dates[23])["ct_excess_net"]
    assert len(open_ct) == 24 and np.allclose(open_ct.to_numpy(), ct.iloc[:24].to_numpy())


def test_calendar_time_equals_the_engine_on_closed_books_and_extends_to_open_ones(world):
    rule = cw.Rule(world.rf, world.prices)
    sig = rule.entries("CW1")
    sig = sig[pd.to_datetime(sig["date"]) <= pd.Timestamp("2025-06-30")]
    eng = engine.run_cohorts(sig, world.prices, H=63, cost_bps=10.0, beta=world.rf.beta)
    mine = cw.calendar_time(sig, world.prices, 63, beta=world.rf.beta)
    assert np.allclose(eng.daily["ct_excess_net"].to_numpy(), mine["ct_excess_net"].to_numpy(), atol=1e-14)
    D = pd.Timestamp("2025-05-15")                       # positions open at D: identical through D
    part = cw.calendar_time(sig, world.prices, 63, beta=world.rf.beta, through=D)["ct_excess_net"]
    assert np.allclose(part.to_numpy(), eng.daily["ct_excess_net"].loc[:D].to_numpy(), atol=1e-14)


def test_dev_counts_and_window_helpers_need_no_return(world):
    rule = cw.Rule(world.rf, world.prices)
    c = cw_dev.counts(rule)
    assert c["CW1"]["last_signal"] <= "2025-09-30" and c["CW2"]["last_signal"] <= "2025-07-01"
    assert c["dev_schedule_days"][0] == "2024-01-02" and len(c["dev_schedule_days"]) == 24
    assert c["CW1"]["signal_days"] == 21 and c["CW2"]["signal_days"] == 18


# ------------------------------------------------------------------------------------------ tracker

def _plan(world, track_from="2025-01-02"):
    return cw_paper.make_plan(world.prices.dates, track_from=track_from, countable_after="2025-01-01T00:00:00Z")


def _replay(world, out, first, last, plan=None):
    plan = plan or _plan(world)
    rule = cw.Rule(world.rf, world.prices)
    for k, D in enumerate(world.prices.dates):
        if pd.Timestamp(first) <= D <= pd.Timestamp(last):
            now = livecal.close_utc(D) + pd.Timedelta(minutes=31)
            cw_paper.check_data(cw_paper.cut(world, D), D, now)
            cw_paper.session(rule, k, plan, out, now, {"source": "synthetic"})
    return plan


@pytest.fixture(scope="module")
def tracked(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("paper")
    plan = _replay(world, out, "2025-01-02", "2025-05-30")
    return out, plan


def test_tracker_exits_match_the_engine(world, tracked):
    out, plan = tracked
    ex = pd.DataFrame(cw_paper.read_rows(out, "exits"))
    ex = ex[ex["variant"] == "CW1"]
    assert len(ex) > 5
    rule = cw.Rule(world.rf, world.prices)
    sig = rule.entries("CW1")
    sig = sig[pd.to_datetime(sig["date"]).isin([pd.Timestamp("2025-01-02"), pd.Timestamp("2025-02-04")])]
    eng = engine.run_cohorts(sig, world.prices, H=63, cost_bps=10.0, beta=world.rf.beta).trades
    eng = eng.set_index([eng["signal_date"].dt.strftime("%Y-%m-%d"), "ticker"])
    assert set(ex["signal_date"]) == {"2025-01-02", "2025-02-04"} and len(ex) == len(eng)
    for r in ex.itertuples():
        k = (r.signal_date, r.ticker)
        assert r.exit_open == str(eng.loc[k, "exit"].date())
        assert r.excess_net_10bps == pytest.approx(eng.loc[k, "excess_net"], abs=2e-6)
        assert r.ret_gross == pytest.approx(eng.loc[k, "ret"], abs=2e-6)
    fills = [f for f in cw_paper.read_rows(out, "fills") if f["signal_date"] == "2025-01-02"]
    assert {f["date"] for f in fills} == {"2025-01-03"}
    tk = [t for t in cw_paper.read_rows(out, "tickets") if t["signal_date"] == "2025-01-02"]
    assert {t["sample"] for t in tk if t["variant"] == "CW1"} == {"countable 1/21"}
    assert all(t["entry_open"] == "2025-01-03" for t in tk)
    sells = [t for t in cw_paper.read_rows(out, "tickets") if t["action"] in ("sell", "roll")
             and t["closes_position"].startswith("T:CW1:2025-01-02")]
    assert sells and all(t["signal_date"] == "2025-04-04" for t in sells)   # 63 sessions after 2025-01-02
    assert all(t["exit_open"] == "2025-04-07" for t in sells if t["action"] == "sell")


def test_tracker_is_idempotent_and_append_only(world, tracked, tmp_path):
    out, plan = tracked
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    rule = cw.Rule(world.rf, world.prices)
    k = world.prices.dates.get_loc(pd.Timestamp("2025-03-04"))
    r = cw_paper.session(rule, k, plan, out, livecal.close_utc("2025-03-04") + pd.Timedelta(hours=1))
    assert r["status"].startswith("already written")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # a later session only appends: every earlier file is a prefix of the new one
    out2 = tmp_path / "p2"
    _replay(world, out2, "2025-01-02", "2025-02-28", plan)
    short = {n: (out2 / f"{n}.jsonl").read_text() for n in cw_paper.FILES if (out2 / f"{n}.jsonl").exists()}
    _replay(world, out2, "2025-03-03", "2025-03-31", plan)
    for n, txt in short.items():
        assert (out2 / f"{n}.jsonl").read_text().startswith(txt)
    # a crash after some files were written: the rerun appends no duplicate
    (out2 / "session_2025-03-31.json").unlink()
    _replay(world, out2, "2025-03-31", "2025-03-31", plan)
    ids = [r["id"] for n in cw_paper.FILES for r in cw_paper.read_rows(out2, n)]
    assert len(ids) == len(set(ids))
    row = cw_paper.correct(out2, "marks", cw_paper.read_rows(out2, "marks")[0]["id"], {"close_adj": 1.0}, "test")
    assert row["corrects"] and (out2 / "marks.jsonl").read_text().startswith(short["marks"])


def test_tracker_respects_holidays_half_days_and_marks_late_rows(world, tracked):
    out, plan = tracked
    names = {p.name for p in out.glob("session_*.json")}
    assert "session_2025-01-20.json" not in names and "session_2025-04-18.json" not in names   # MLK, Good Friday
    s = json.loads((out / "session_2025-04-17.json").read_text())
    assert s["next_open"] == "2025-04-21"
    assert not s["late"]
    D = pd.Timestamp("2024-12-24")                       # a half-day: final at 13:30 New York
    assert not livecal.final(D, pd.Timestamp("2024-12-24 18:25", tz="UTC"))
    assert livecal.final(D, pd.Timestamp("2024-12-24 18:31", tz="UTC"))
    w = cw_paper.cut(world, D)
    with pytest.raises(cw_lock.Refused, match="not final"):
        cw_paper.check_data(w, D, pd.Timestamp("2024-12-24 18:25", tz="UTC"))
    cw_paper.check_data(w, D, pd.Timestamp("2024-12-24 18:31", tz="UTC"))
    with pytest.raises(cw_lock.Refused, match="stale"):
        cw_paper.check_fresh(w.prices.dates, pd.Timestamp("2024-12-26 21:40", tz="UTC"))
    cw_paper.check_fresh(w.prices.dates, pd.Timestamp("2024-12-26 14:00", tz="UTC"))
    rule = cw.Rule(world.rf, world.prices)
    late_out = out.parent / "late"
    k = world.prices.dates.get_loc(pd.Timestamp("2025-01-02"))
    rec = cw_paper.session(rule, k, plan, late_out, pd.Timestamp("2025-01-03 15:00", tz="UTC"))
    assert rec["late"] and all(t["late"] for t in cw_paper.read_rows(late_out, "tickets"))


def test_tracker_catches_up_missed_sessions_in_order_marked_late(world, tmp_path):
    D = pd.Timestamp("2025-01-10")
    data = cw_paper.cut(world, D)
    plan = cw_paper.make_plan(data.prices.dates, track_from="2025-01-02", countable_after="2025-01-01T00:00:00Z")
    now = livecal.close_utc(D) + pd.Timedelta(minutes=45)
    res = cw_paper.run(data, tmp_path, now=now, plan=plan)
    want = [str(d.date()) for d in livecal.sessions_between("2025-01-02", D)]
    assert [r["date"] for r in res] == want and "2025-01-09" not in want      # the 2025-01-09 closure
    assert all(r["late"] for r in res[:-1]) and not res[-1]["late"]
    assert any(t["late"] for t in cw_paper.read_rows(tmp_path, "tickets"))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert cw_paper.run(data, tmp_path, now=now, plan=plan) == []               # rerun: nothing new
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    with pytest.raises(cw_lock.Refused, match="stale"):
        cw_paper.run(data, tmp_path, now=livecal.close_utc("2025-01-13") + pd.Timedelta(hours=1), plan=plan)


def test_tracker_refuses_broken_panels_and_declared_closures(world, monkeypatch):
    D = pd.Timestamp("2025-06-02")
    w = cw_paper.cut(world, D)
    now = livecal.close_utc(D) + pd.Timedelta(minutes=40)
    bad = cw_paper.Data(w.rf, engine.Prices(*(getattr(w.prices, f).drop(pd.Timestamp("2025-05-15"))
                                             for f in ("adj_open", "adj_close", "dollar_volume", "close", "volume"))),
                        "synthetic")
    with pytest.raises(cw_lock.Refused, match="sessions held"):
        cw_paper.check_data(bad, D, now)
    thin = cw_paper.Data(w.rf, engine.Prices(w.prices.adj_open, w.prices.adj_close.copy(), w.prices.dollar_volume,
                                            w.prices.close, w.prices.volume), "synthetic")
    thin.prices.adj_close.iloc[-1, :20] = np.nan
    with pytest.raises(cw_lock.Refused, match="usable bars"):
        cw_paper.check_data(thin, D, now)
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([D]))
    with pytest.raises(cw_lock.Refused, match="not a session"):
        cw_paper.check_data(w, D, now)


def test_tracker_interim_look_writes_only_the_decision(world, tmp_path):
    plan = cw_paper.make_plan(world.prices.dates, track_from="2024-01-02", countable_after="2024-01-01T00:00:00Z")
    assert plan.sample[2] <= pd.Timestamp("2025-12-31")
    rule = cw.Rule(world.rf, world.prices)
    k = world.prices.dates.get_loc(plan.sample[2])
    rec = cw_paper.session(rule, k, plan, tmp_path, livecal.close_utc(plan.sample[2]) + pd.Timedelta(hours=1))
    assert rec["interim"]["decision"] in ("continue", "stop for harm")
    if rec["interim"]["decision"] == "continue":
        assert rec["interim"] == {"decision": "continue"}


def test_rehearsal_never_writes_the_live_record():
    with pytest.raises(cw_lock.Refused):
        cw_paper.main(["--rehearse-dev", "2025-01-02", "2025-01-03", "--out", str(cw_paper.PAPER)])


# ------------------------------------------------------------------------------------------ read

def _iso(s):
    return pd.Timestamp(s, tz="UTC")


def test_read_refuses_before_the_declared_read_time(tmp_path, monkeypatch):
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, k, v)
    smp = cw_read.sample(countable_after="2026-12-03T00:00:00Z")
    assert str(smp["cohorts"][0].date()) == "2026-12-07" and str(smp["cohorts"][-1].date()) == "2028-08-09"
    assert str(smp["first"].date()) == "2026-12-08" and str(smp["last"].date()) == "2028-11-08"
    assert smp["n_sessions"] == 484
    with pytest.raises(cw_lock.Refused, match="runs once its bars are final"):
        cw_read.read(now=_iso("2028-11-08 21:00"), countable_after="2026-12-03T00:00:00Z", verify=False)
    assert not (tmp_path / "marker.jsonl").exists()          # nothing was written


def test_read_refuses_a_second_read_and_after_a_harm_stop(tmp_path, monkeypatch):
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, k, v)
    (tmp_path / "marker.jsonl").write_text('{"kind": "start"}\n')
    with pytest.raises(cw_lock.Refused, match="earlier read"):
        cw_read.preflight(_iso("2029-01-02"), None, None, pd.DatetimeIndex([]), None, {}, None,
                          countable_after="2026-12-03T00:00:00Z", verify=False)
    (tmp_path / "marker.jsonl").unlink()
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "session_2027-11-23.json").write_text(json.dumps({"date": "2027-11-23",
                                                                "interim": {"decision": "stop for harm"}}))
    monkeypatch.setattr(cw_paper, "PAPER", paper)
    assert cw_read.harm_stop() == "2027-11-23"
    with pytest.raises(cw_lock.Refused, match="harm"):
        cw_read.preflight(_iso("2029-01-02"), None, None, pd.DatetimeIndex([]), None, {}, None,
                          countable_after="2026-12-03T00:00:00Z", verify=False)
    with pytest.raises(cw_lock.Refused, match="calendar-reason"):
        cw_read.preflight(_iso("2029-01-02"), None, None, pd.DatetimeIndex(["2027-03-03"]), None, {}, None,
                          countable_after="2026-12-03T00:00:00Z", verify=False)


def test_read_decision_rule():
    assert cw_read.decide(1.7, 3e-4, 0.01, 1e-4, 0.02)["outcome"] == "claimed, IR_post > 0"
    assert cw_read.decide(1.7, 3e-4, 0.01, 1e-4, -0.01)["outcome"] == "claimed; not traded"
    assert cw_read.decide(1.6, 3e-4, 0.01, 1e-4, 0.02)["outcome"] == "inconclusive"
    assert cw_read.decide(1.7, 3e-4, -0.01, 1e-4, 0.02)["outcome"] == "not supported"
    assert cw_read.decide(1.7, 3e-4, 0.01, -1e-5, 0.02)["claimed"] is False
    assert cw_read.decide(-0.5, -1e-4, 0.01, -1e-4, 0.02)["tracker"] == "stops issuing tickets"


def test_read_runs_end_to_end_on_a_synthetic_sample(tmp_path, monkeypatch):
    w = _world(seed=1, end="2026-03-31")                 # synthetic sessions only
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies"),
                 ("N_PLACEBO", 20)):
        monkeypatch.setattr(cw_read, k, v)
    dev = tmp_path / "dev_events.csv"
    pd.DataFrame({"entry": pd.bdate_range("2024-01-03", periods=40, freq="W-WED"),
                  "excess_net": np.linspace(-0.05, 0.06, 40)}).to_csv(dev, index=False)
    monkeypatch.setattr(cw_read, "DEV_EVENTS", dev)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    assert smp["last"] <= pd.Timestamp("2026-03-31")
    doc = cw_read.read(now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2), data=w, countable_after=ca,
                       verify=False, paper=tmp_path / "nopaper")
    assert doc["P_CW"]["gate_t"] == pytest.approx(doc["variants"]["CW1"]["gate_10bps"]["t"])
    assert doc["variants"]["CW1"]["gate_10bps"]["n_days"] == smp["n_sessions"] == 484
    marks = [json.loads(x) for x in (tmp_path / "marker.jsonl").read_text().splitlines()]
    assert [m["kind"] for m in marks] == ["start", "complete"]
    assert len(list((tmp_path / "pro").glob("read_*.json"))) == 1 and len(list((tmp_path / "copies").iterdir())) == 1
    with pytest.raises(cw_lock.Refused, match="earlier read"):
        cw_read.read(now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=3), data=w, countable_after=ca,
                     verify=False, paper=tmp_path / "nopaper")


def test_lock_refuses_changed_files(monkeypatch):
    lock = {"files": {"research/trading/long/cw.py": "0" * 64}, "src_fearsignal_tree": cw_lock.src_tree(),
            "environment": cw_lock.environment()}
    monkeypatch.setattr(cw_lock, "load_lock", lambda: lock)
    monkeypatch.setattr(cw_lock, "lock_commits", lambda: ["x"])
    with pytest.raises(cw_lock.Refused, match="differ from the lock"):
        cw_lock.verify_lock(require_clean=False)
    lock["files"] = {"research/trading/long/cw.py": cw_lock.sha256("research/trading/long/cw.py")}
    lock["environment"] = {"python": "2.7", "packages": {}}
    with pytest.raises(cw_lock.Refused, match="environment"):
        cw_lock.verify_lock(require_clean=False)
    assert cw_lock.verify_lock(env_reason="test", require_clean=False)["env_reason"] == "test"
