"""CW (research/trading/long/CW.md): the rule, execution timing, the gate series, the paper tracker and
the read's refusals, on synthetic worlds only (no real outcome is computed here). The tests named after a
review finding (VP-1..VP-10, F1..F4; round 2: A..G; round 3: A3..G3; round 4: A4..H4, after V3-*/V3C-*; round 5:
named after VD4-*, V4-*, V4C-* and K5; round 6: VC5-*, A-1, VD5-*, B-1 and H) cover the fixes made before the first
countable day (LOG.md). No test
assumes the calendar tables' last year: the extension tests add the year after it, and the tables' end is read
from cw_paper.COVER_END and livecal.

No test depends on the date it runs or on the repository's live state: every clock is injected (the tracker's
and the read's ``now``), declared closures are none unless a test declares some, and the tracker's and the read's
record directories, the exits file and the reads the tracker consults are temporary (the module fixture
``_isolated``), and so are the declared re-scales and the run lock's file. The lock the tracker checks before every
run is one made from the files on disk, src/fearsignal's content hash and the static config files at the start; the
check itself is tested against a mismatched lock and a changed copy of src/fearsignal. The operational re-lock tests
build a real temporary git repository; nothing here writes into the repository."""

import ast
import errno
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import json
import marshal
import os
import pickle
import re
import shutil
import subprocess
import sys
import types
from dataclasses import replace
from datetime import date, timedelta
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


def _lock_doc(src_sha=None, **kw):
    """A lock of the files on disk: the locked files, src/fearsignal's content hash and the static config files."""
    return {"files": {f: cw_lock.sha256(f) for f in cw_lock.LOCKED},
            "src_fearsignal_sha256": cw_lock.src_sha256() if src_sha is None else src_sha,
            "config_files": {f: cw_lock.sha256(f) for f in cw_lock.CONFIG_LOCKED}, **kw}


@pytest.fixture(scope="module", autouse=True)
def _isolated(tmp_path_factory):
    """See the module docstring: temporary state, no declared closure, and a lock of the files on disk."""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("cw_state")
    lock = tmp / "lock.json"
    lock.write_text(json.dumps(_lock_doc()))
    mp.setattr(cw_lock, "LOCK", lock)
    mp.setattr(cw_lock, "RUN_LOCK", tmp / "cw_run.lock")
    mp.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    for k, v in (("READS", tmp / "reads"), ("PAPER", tmp / "paper"), ("EXITS", tmp / "exits.json"),
                 ("SPLITS", tmp / "splits.json")):
        mp.setattr(cw_paper, k, v)
    for k, v in (("OUT", tmp / "pro"), ("RUNLOG", tmp / "pro" / "RUNLOG.md"), ("MARKER", tmp / "marker.jsonl"),
                 ("COPIES", tmp / "copies")):
        mp.setattr(cw_read, k, v)
    yield tmp
    mp.undo()


@pytest.fixture(scope="module")
def world():
    return _world()


def _consistent(w):
    """The world with its $5 floor taken from its own raw closes, as signals.rule_features makes it (the
    synthetic rf otherwise passes every name)."""
    return cw_paper.Data(replace(w.rf, price_ok=w.prices.close >= 5.0), w.prices, w.source)


@pytest.fixture(scope="module")
def cworld(world):
    return _consistent(world)


def _drop(w, *days):
    """The world without the given sessions in any frame (a closure declared for them)."""
    days = pd.DatetimeIndex(pd.to_datetime(list(days)))
    keep = lambda fr: fr.drop(days.intersection(fr.index)) if isinstance(fr, (pd.DataFrame, pd.Series)) else fr
    rf = replace(w.rf, **{f: keep(getattr(w.rf, f)) for f in w.rf.__dataclass_fields__})
    p = w.prices
    return cw_paper.Data(rf, engine.Prices(*(keep(getattr(p, f)) for f in ("adj_open", "adj_close", "dollar_volume",
                                                                          "close", "volume"))), w.source)


def _ledger_ok(out, through, plan):
    """Every entered position has at most one closing ticket and one exit; every position whose exit open on
    ``plan``'s calendar (its slot's, CW.md 3.4 on today's calendar) is on or before ``through`` has its closing
    ticket, and every closing ticket that executes by ``through`` (the first session after its write date) has
    its exit; no (variant, ticker) is held twice at once; and each variant has at most one cohort per slot."""
    through = pd.Timestamp(through)
    closers, exits = {}, {}
    for t in cw_paper.read_rows(out, "tickets"):
        if "corrects" in t:                                  # a correction row (VC5-1) is not a ticket
            continue
        if t["action"] in ("sell", "roll"):
            closers.setdefault(t["closes_position"], []).append(t)
    for x in cw_paper.read_rows(out, "exits"):
        if "corrects" not in x:
            exits.setdefault(x["ticket_id"], []).append(x)
    pos = cw_paper.positions(out, plan)
    assert pos
    spans = {}
    for q in pos:
        assert len(closers.get(q.ticket_id, [])) <= 1 and len(exits.get(q.ticket_id, [])) <= 1, q
        X = plan.exit_open(q.slot, q.H)
        assert X is not None
        if X <= through:
            assert len(closers.get(q.ticket_id, [])) == 1, q
        if q.ticket_id in closers and plan.next_after(cw_paper.written(closers[q.ticket_id][0])) <= through:
            assert len(exits.get(q.ticket_id, [])) == 1, q
        end = pd.Timestamp(exits[q.ticket_id][0]["exit_open"]) if q.ticket_id in exits else pd.Timestamp.max
        spans.setdefault((q.variant, q.ticker), []).append((q.entry, end))
    for k, v in spans.items():
        v = sorted(v)
        assert all(b[0] >= a[1] for a, b in zip(v, v[1:])), (k, v)          # a roll exits and enters at one open
    _one_cohort_per_slot(out)
    return pos


def _one_cohort_per_slot(out):
    """Each (variant, slot) has buys and rolls from one signal date only."""
    by = {}
    for t in cw_paper.read_rows(out, "tickets"):
        if t.get("action") in ("buy", "roll"):
            by.setdefault((t["variant"], t["slot"]), set()).add(t["signal_date"])
    assert all(len(v) == 1 for v in by.values()), {k: v for k, v in by.items() if len(v) > 1}
    return by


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


def _replay(world, out, first, last, plan=None, exits=None):
    """The tracker's sessions first..last on ``world`` as run() processes them: the rule recomputed once on the
    data with the recorded closes applied (prepare, which pins the closes on the first run), then each session
    with a clock 31 minutes after its close."""
    plan = plan or _plan(world)
    rule, ctx = cw_paper.prepare(world, out, exits or {}, plan)
    for k, D in enumerate(world.prices.dates):
        if pd.Timestamp(first) <= D <= pd.Timestamp(last):
            now = livecal.close_utc(D) + pd.Timedelta(minutes=31)
            cw_paper.check_data(cw_paper.cut(world, D), D, now, exits)
            cw_paper.session(rule, k, plan, out, now, {"source": "synthetic"}, ctx=ctx)
    return plan


@pytest.fixture(scope="module")
def tracked(cworld, tmp_path_factory):
    out = tmp_path_factory.mktemp("paper")
    plan = _replay(cworld, out, "2025-01-02", "2025-05-30")
    return out, plan


def test_tracker_exits_match_the_engine(cworld, tracked):
    out, plan = tracked
    ex = pd.DataFrame(cw_paper.read_rows(out, "exits"))
    ex = ex[ex["variant"] == "CW1"]
    assert len(ex) > 5
    rule = cw.Rule(cworld.rf, cworld.prices)
    sig = rule.entries("CW1")
    sig = sig[pd.to_datetime(sig["date"]).isin([pd.Timestamp("2025-01-02"), pd.Timestamp("2025-02-04")])]
    eng = engine.run_cohorts(sig, cworld.prices, H=63, cost_bps=10.0, beta=cworld.rf.beta).trades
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
    assert all(x["sessions_held"] == 63 and x["exit_planned"] == x["exit_open"] and "calendar_correction" not in x
               for x in cw_paper.read_rows(out, "exits") if x["variant"] == "CW1")
    assert not cw_paper.read_rows(out, "divergences")                  # nothing departs from the rule
    _ledger_ok(out, "2025-05-30", plan)


def test_tracker_is_idempotent_and_append_only(cworld, tracked, tmp_path):
    out, plan = tracked
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    rule = cw.Rule(cworld.rf, cworld.prices)
    k = cworld.prices.dates.get_loc(pd.Timestamp("2025-03-04"))
    r = cw_paper.session(rule, k, plan, out, livecal.close_utc("2025-03-04") + pd.Timedelta(hours=1))
    assert r["status"].startswith("already written")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # a later session only appends: every earlier file is a prefix of the new one; the pin is never rewritten
    out2 = tmp_path / "p2"
    _replay(cworld, out2, "2025-01-02", "2025-02-28", plan)
    short = {n: (out2 / f"{n}.jsonl").read_text() for n in cw_paper.FILES if (out2 / f"{n}.jsonl").exists()}
    pin = (out2 / cw_paper.PIN).read_bytes()
    _replay(cworld, out2, "2025-03-03", "2025-03-31", plan)
    for n, txt in short.items():
        assert (out2 / f"{n}.jsonl").read_text().startswith(txt)
    assert (out2 / cw_paper.PIN).read_bytes() == pin
    # a crash after some files were written: the rerun appends no duplicate
    (out2 / "session_2025-03-31.json").unlink()
    _replay(cworld, out2, "2025-03-31", "2025-03-31", plan)
    ids = [r["id"] for n in cw_paper.FILES for r in cw_paper.read_rows(out2, n)]
    assert len(ids) == len(set(ids))
    row = cw_paper.correct(out2, "marks", cw_paper.read_rows(out2, "marks")[0]["id"], {"close_adj": 1.0}, "test",
                           now=livecal.close_utc("2025-04-01"))
    assert row["corrects"] and (out2 / "marks.jsonl").read_text().startswith(short["marks"])
    assert row["written_utc"] == "2025-04-01T20:00:00Z"


def test_tracker_respects_holidays_half_days_and_marks_late_rows(cworld, tracked):
    out, plan = tracked
    names = {p.name for p in out.glob("session_*.json")}
    assert "session_2025-01-20.json" not in names and "session_2025-04-18.json" not in names   # MLK, Good Friday
    s = json.loads((out / "session_2025-04-17.json").read_text())
    assert s["next_open"] == "2025-04-21"
    assert not s["late"]
    D = pd.Timestamp("2024-12-24")                       # a half-day: final at 13:30 New York
    assert not livecal.final(D, pd.Timestamp("2024-12-24 18:25", tz="UTC"))
    assert livecal.final(D, pd.Timestamp("2024-12-24 18:31", tz="UTC"))
    w = cw_paper.cut(cworld, D)
    with pytest.raises(cw_lock.Refused, match="not final"):
        cw_paper.check_data(w, D, pd.Timestamp("2024-12-24 18:25", tz="UTC"))
    cw_paper.check_data(w, D, pd.Timestamp("2024-12-24 18:31", tz="UTC"))
    with pytest.raises(cw_lock.Refused, match="stale"):
        cw_paper.check_fresh(w.prices.dates, pd.Timestamp("2024-12-26 21:40", tz="UTC"))
    cw_paper.check_fresh(w.prices.dates, pd.Timestamp("2024-12-26 14:00", tz="UTC"))
    rule = cw.Rule(cworld.rf, cworld.prices)
    late_out = out.parent / "late"
    k = cworld.prices.dates.get_loc(pd.Timestamp("2025-01-02"))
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
    # VP-8: a fill carries its ticket's late flag (the ticket was written after the open it fills at)
    tk = {t["id"]: t for t in cw_paper.read_rows(tmp_path, "tickets")}
    fills = cw_paper.read_rows(tmp_path, "fills")
    assert fills and all(f["ticket_late"] == bool(tk[f["ticket_id"]]["late"]) for f in fills)
    assert any(f["ticket_late"] and "paper reconstruction" in f["note"] for f in fills)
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


def test_rehearsal_never_writes_the_live_record(monkeypatch):
    monkeypatch.setattr(cw_paper, "dev_data", lambda: pytest.fail("the rehearsal loaded data"))
    with pytest.raises(cw_lock.Refused, match="never writes the live record"):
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


def _record(w, paper, track_from, last, edit=None):
    """A tracker record the read relies on, written directly (no tracker run): the pin of ``w``'s raw closes from the
    anchor through the session before ``track_from``, and a session file for every session from ``track_from``
    through ``last`` with that session's raw closes and this code's hashes. ``edit``: {date: {ticker: close}}."""
    paper.mkdir(parents=True, exist_ok=True)
    cw_paper.write_new(paper / cw_paper.PIN, json.dumps(cw_paper.pin_doc(w, track_from), allow_nan=False) + "\n")
    pin, code = {"sha256": cw_lock.sha256(paper / cw_paper.PIN)}, cw_paper.code_sha256()
    close = w.prices.close
    for d in close.index[(close.index >= pd.Timestamp(track_from)) & (close.index <= pd.Timestamp(last))]:
        rc = {c: float(v) for c, v in close.loc[d].items()}
        rc.update((edit or {}).get(str(d.date()), {}))
        doc = {"date": str(d.date()), "raw_closes": {"raw_close": rc}, "pinned_closes": pin, "code_sha256": code,
               "lock_sha256": cw_lock.sha256(cw_lock.LOCK), "code": {"environment": cw_lock.environment()}}
        (paper / f"session_{d.date()}.json").write_text(json.dumps(doc))
    return paper


def test_read_runs_end_to_end_on_a_synthetic_sample(tmp_path, monkeypatch):
    w = _consistent(_world(seed=1, end="2026-03-31"))    # synthetic sessions only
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
    # F2: the tracker recorded the first countable day's raw closes; one name stood below $5 at that close
    S = smp["cohorts"][0]
    picked = cw.Rule(w.rf, w.prices).selected("CW1").loc[S]
    X = picked.index[picked.to_numpy(bool)][0]
    paper = _record(w, tmp_path / "paper", S, smp["last"], edit={str(S.date()): {X: 1.0}})
    doc = cw_read.read(now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2), data=w, countable_after=ca,
                       verify=False, paper=paper)
    assert doc["P_CW"]["gate_t"] == pytest.approx(doc["variants"]["CW1"]["gate_10bps"]["t"])
    assert doc["variants"]["CW1"]["gate_10bps"]["n_days"] == smp["n_sessions"] == 484
    marks = [json.loads(x) for x in (tmp_path / "marker.jsonl").read_text().splitlines()]
    assert [m["kind"] for m in marks] == ["start", "complete"]
    assert len(list((tmp_path / "pro").glob("read_*.json"))) == 1 and len(list((tmp_path / "copies").iterdir())) == 1
    rep = doc["reported"]
    fix = rep["recorded_closes"]["corrections_of_fact"]
    assert [(x["date"], x["ticker"], x["price_ok_recorded"]) for x in fix] == [(str(S.date()), X, False)]
    read_sig = {tuple(x) for x in rep["tracker_vs_read"]["in_read_not_tracker"]}
    assert (str(S.date()), X) not in read_sig and any(d == str(S.date()) for d, _ in read_sig)
    # F1: the gate's structure over the sample
    gs = rep["gate_structure"]
    assert gs["gate"]["mean_daily"] == pytest.approx(doc["variants"]["CW1"]["gate_10bps"]["mean_daily"])
    assert sum(v["n_sessions"] for v in gs["by_cohorts_held_at_close"].values()) == 484
    assert gs["by_cohorts_held_at_close"][3]["n_sessions"] == gs["gate_full_book"]["n_days"] == 399
    assert gs["by_cohorts_held_at_close"][1]["n_sessions"] == gs["by_cohorts_held_at_close"][2]["n_sessions"] == 42
    assert gs["cohort_equal_weight"]["n_days"] == 484
    sh = gs["share_of_gate_sum"]
    assert sh["first_42"] + sh["last_42"] == pytest.approx(sh["first_and_last_42"])
    # F3: C3 as declared and like for like (the base net of the same round trip)
    sg = rep["signatures"]
    assert sg["C3_like_for_like"] == pytest.approx(sg["C3_mean_e_minus_base"] + 1 - (1 - 1e-3) ** 2)
    # F4: IR_post on the sample's events decides; the pooled dev-and-sample version is reported
    assert doc["IR_post"]["n_events"] == doc["variants"]["CW1"]["events"]["n_events"]
    assert doc["IR_post_pooled_dev_and_sample"]["n_dev_events"] == 40
    assert doc["dev_events_sha256"] == hashlib.sha256(dev.read_bytes()).hexdigest()     # V4-3: the bytes it pooled
    g = doc["P_CW"]
    assert doc["decision"] == cw_read.decide(g["gate_t"], g["gate_mean"], g["event_mean"], g["gate_mean_25bps"],
                                             doc["IR_post"]["IR_post"])
    assert doc["completed_utc"] == doc["start"]["time_utc"] == livecal.iso(livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2))
    assert all(m["time_utc"] == doc["completed_utc"] for m in marks)          # G: one injected clock
    assert doc["start"]["pinned_closes"]["sha256"] == cw_lock.sha256(paper / cw_paper.PIN)
    tc = doc["tracker_code"]                              # B: the code the session files recorded, with session ranges
    assert [(x["first"], x["last"]) for x in tc["cw_paper.py"]] == [(str(S.date()), str(smp["last"].date()))]
    assert set(tc) == {"lock_sha256", "cw_paper.py", "cw_lock.py", "livecal.py", "src_fearsignal", "environment",
                       "operational_relocks", "code_at_git_head"} and tc["operational_relocks"] == []
    assert tc["code_at_git_head"] == {"sessions_checked": 0, "sessions_without_git_head": len(list(paper.glob("session_*.json"))),
                                      "heads": 0, "heads_not_found": [], "mismatches": [], "ok": True}
    cr = doc["reported"]["tracker_crash_repairs"]
    assert {k: cr[k] for k in ("n", "by_kind", "records", "corrections")} == {"n": 0, "by_kind": {}, "records": [],
                                                                              "corrections": []}
    assert cr["pin_chain"]["chain_ok"] and cr["pin_chain"]["n_records"] == 0
    assert doc["reported"]["tracker_corrections"] == {"n": 0, "by_file": {f"{n}.jsonl": 0 for n in cw_paper.FILES},
                                                      "rows": []}
    with pytest.raises(cw_lock.Refused, match="earlier read"):
        cw_read.read(now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=3), data=w, countable_after=ca,
                     verify=False, paper=paper)


def test_lock_refuses_changed_files(monkeypatch):
    lock = {"files": {"research/trading/long/cw.py": "0" * 64}, "src_fearsignal_tree": cw_lock.src_tree(),
            "src_fearsignal_sha256": cw_lock.src_sha256(), "environment": cw_lock.environment(),
            "config_files": {f: cw_lock.sha256(f) for f in cw_lock.CONFIG_LOCKED}}
    monkeypatch.setattr(cw_lock, "load_lock", lambda: lock)
    monkeypatch.setattr(cw_lock, "lock_commits", lambda: ["x"])
    with pytest.raises(cw_lock.Refused, match="differ from the lock"):
        cw_lock.verify_lock(require_clean=False)
    lock["files"] = {"research/trading/long/cw.py": cw_lock.sha256("research/trading/long/cw.py")}
    lock["environment"] = {"python": "2.7", "packages": {}}
    with pytest.raises(cw_lock.Refused, match="environment"):
        cw_lock.verify_lock(require_clean=False)
    assert cw_lock.verify_lock(env_reason="test", require_clean=False)["env_reason"] == "test"


# ------------------------------------------------------------------------------------------ review fixes

def _plan_for(w, track_from="2025-01-02"):
    return cw_paper.make_plan(w.prices.dates, track_from=track_from, countable_after="2025-01-01T00:00:00Z")


def test_vp2_a_closure_declared_after_the_tracker_processed_it_never_stalls_the_tracker(cworld, tmp_path, monkeypatch):
    """2025-03-07 (the 2025-03-06 cohort's recorded entry) and 2025-03-12, both already processed, and
    2025-04-07 (the open the 2025-01-02 cohort's sells and rolls were written for) are declared closed after
    the fact: every later run goes through, each position gets one closing ticket and one exit, the record
    carries calendar corrections, slot 2025-04-04's day moves to 2025-04-09 on today's calendar without a second
    cohort, and later exits follow today's calendar (exit_moved, exactly H sessions from the slot's entry)."""
    out = tmp_path / "late"
    _replay(cworld, out, "2025-01-02", "2025-04-04", _plan_for(cworld))
    closed = pd.DatetimeIndex(["2025-03-07", "2025-03-12", "2025-04-07"])
    monkeypatch.setattr(livecal, "closures", lambda: closed)
    w2 = _drop(cworld, *closed)
    plan2 = _replay(w2, out, "2025-04-08", "2025-08-29", _plan_for(w2))
    pos = _ledger_ok(out, "2025-08-29", plan2)
    ex = {x["ticket_id"]: x for x in cw_paper.read_rows(out, "exits")}
    first = [q for q in pos if q.signal_date == pd.Timestamp("2025-01-02") and q.variant == "CW1"]
    assert first and all(ex[q.ticket_id]["exit_open"] == "2025-04-08" and "not a session" in
                         ex[q.ticket_id]["calendar_correction"] for q in first)
    fills = [f for f in cw_paper.read_rows(out, "fills") if f["signal_date"] == "2025-04-04"]
    assert fills and all(f["date"] == "2025-04-08" and "planned entry 2025-04-07" in f["calendar_correction"]
                         for f in fills)
    div = cw_paper.read_rows(out, "divergences")
    cal = [r for r in div if r["kind"] == "calendar_correction"]
    assert any(r["id"].startswith("V:calendar_correction:exit:") for r in cal)
    third = [q for q in pos if q.signal_date == pd.Timestamp("2025-03-06")]     # entered on a day later declared closed
    assert third and all(q.entry == pd.Timestamp("2025-03-07") for q in third)
    assert all(f"V:calendar_correction:entry:{q.ticket_id}" in {r["id"] for r in cal} for q in third)
    marks = [m for m in cw_paper.read_rows(out, "marks") if m["ticket_id"] == third[0].ticket_id
             and m["data_through"] >= "2025-04-08"]
    assert marks and all(m["entry"] == "2025-03-10" for m in marks)                # valued from the next open
    # the 2025-03-06 slot's entry open on today's calendar is 2025-03-10: H sessions from there, at its exit open
    gone = [q for q in third if q.ticket_id in ex]
    assert {q.variant for q in gone} == {"CW1"}
    for q in gone:
        x = ex[q.ticket_id]
        assert x["entry"] == "2025-03-10" and x["sessions_held"] == q.H and x["exit_open"] == str(plan2.exit_open(q.slot, q.H).date())
    assert plan2.slot_day(plan2.slot_of("2025-04-04")) == pd.Timestamp("2025-04-09")
    k = plan2.slot_of("2025-04-09")
    assert not [t for t in cw_paper.read_rows(out, "tickets") if t["signal_date"] == "2025-04-09"]
    one = [r for r in cal if r["id"] == "V:calendar_correction:cohort:CW1:2025-04-09"]
    assert one and one[0]["slot"] == k and one[0]["slot_cohort_signal_dates"] == ["2025-04-04"]
    assert json.loads((out / "session_2025-04-09.json").read_text())["slot"]["status"] == "already processed on 2025-04-04"
    moved = [r for r in div if r["kind"] == "exit_moved"]
    assert moved and not any(r["id"].startswith("V:calendar_correction:sell:") for r in cal)
    assert not [t for t in cw_paper.read_rows(out, "tickets") if "not a schedule day" in t.get("calendar_correction", "")]


def test_vp2_a_retracted_closure_never_stalls_the_tracker(cworld, tmp_path, monkeypatch):
    """2025-03-12 is declared closed while the tracker runs, then retracted: the restored session is caught up
    late and no run raises. Positions follow today's calendar: those entered before it exit after exactly H
    sessions at their slot's exit open (exit_moved, no correction), the cohort issued on the shifted day
    2025-04-07 keeps slot 2025-04-04 (no second cohort) and exits at the slot's exit open, held H - 1, flagged."""
    out = tmp_path / "retracted"
    c = pd.Timestamp("2025-03-12")
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    _replay(w2, out, "2025-01-02", "2025-04-10", _plan_for(w2))
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    D = pd.Timestamp("2025-04-11")
    res = cw_paper.run(cw_paper.cut(cworld, D), out, now=livecal.close_utc(D) + pd.Timedelta(minutes=45),
                       plan=_plan_for(cworld), exits={})
    assert [r["date"] for r in res] == ["2025-03-12", "2025-04-11"] and res[0]["late"]
    plan = _replay(cworld, out, "2025-04-14", "2025-08-29", _plan_for(cworld))
    pos = _ledger_ok(out, "2025-08-29", plan)
    div = cw_paper.read_rows(out, "divergences")
    assert [r for r in div if r["kind"] == "calendar_correction"]
    # the control (A): slot 2025-04-04's cohort was issued on the shifted day 2025-04-07; the restored 2025-04-04
    # was processed as a non-schedule day and gets no second cohort
    assert set().union(*(d for (v, k), d in _one_cohort_per_slot(out).items()
                         if k == plan.slot_of("2025-04-04"))) == {"2025-04-07"}
    ex = {x["ticket_id"]: x for x in cw_paper.read_rows(out, "exits")}
    for q in pos:
        x = ex.get(q.ticket_id)
        if x is None:
            continue
        if q.signal_date == pd.Timestamp("2025-02-04"):     # held across the restored session: exactly H, no correction
            assert x["sessions_held"] == q.H and "calendar_correction" not in x and x["exit_planned"] != x["exit_open"]
        if q.signal_date == pd.Timestamp("2025-04-07"):     # entered a session late: the rule's exit date, flagged
            assert x["sessions_held"] == q.H - 1 and "after its slot's entry open" in x["calendar_correction"]
    assert [r for r in div if r["kind"] == "exit_moved"]
    assert not [t for t in cw_paper.read_rows(out, "tickets") if "not a schedule day" in t.get("calendar_correction", "")]


def _revised(w, tk, through, factor):
    """The world with ``tk``'s bars on or before ``through`` re-scaled by ``factor`` (a vendor's re-adjustment
    of past bars)."""
    def sc(fr):
        fr = fr.copy()
        fr.loc[:pd.Timestamp(through), tk] = fr.loc[:pd.Timestamp(through), tk] * factor
        return fr
    p = w.prices
    return cw_paper.Data(w.rf, engine.Prices(sc(p.adj_open), sc(p.adj_close), p.dollar_volume, sc(p.close), p.volume),
                         w.source)


def test_vp1_a_revised_past_bar_never_makes_the_tracker_buy_a_name_it_holds(cworld, tmp_path):
    """NVTS is bought in the 2025-01-02 cohort. Its bars through 2024-07-26 are then re-scaled by 1.5, so the
    rule recomputed from the anchor no longer selects it on 2025-01-02 and selects it again on 2025-02-04,
    while the tracker still holds it. The tracker does not buy it again, writes a divergence citing the
    recomputed path, and the session files' panel hashes show the revision."""
    out = tmp_path / "revised"
    S1, S2, X = pd.Timestamp("2025-01-02"), pd.Timestamp("2025-02-04"), "NVTS"
    world = cworld
    plan = _plan_for(world)
    _replay(world, out, "2025-01-02", "2025-02-03", plan)
    held = [q for q in cw_paper.positions(out) if q.ticker == X and q.variant == "CW1"]
    assert len(held) == 1 and held[0].signal_date == S1
    w2 = _revised(world, X, "2024-07-26", 1.5)
    r2 = cw.Rule(w2.rf, w2.prices)
    assert not r2.selected("CW1").loc[S1, X] and r2.selected("CW1").loc[S2, X]      # the path moved
    _replay(w2, out, "2025-02-04", "2025-02-10", plan)
    _ledger_ok(out, "2025-02-10", plan)
    assert not [t for t in cw_paper.read_rows(out, "tickets") if t["ticker"] == X and t["signal_date"] == str(S2.date())
                and t["variant"] == "CW1"]
    div = [r for r in cw_paper.read_rows(out, "divergences") if r["kind"] == "held_not_rebought"]
    d = next(r for r in div if r["variant"] == "CW1" and r["ticker"] == X)
    assert d["date"] == str(S2.date()) and d["ticket_id"] == held[0].ticket_id
    assert d["recomputed_path"]["selects_on_the_held_signal_date"] is False
    assert str(S2.date()) in d["recomputed_path"]["selected_on"]
    s_before = json.loads((out / "session_2025-02-03.json").read_text())
    s_after = json.loads((out / "session_2025-02-04.json").read_text())
    assert s_before["inputs_sha256"]["panel_through_session"] == cw_paper.panel_sha256(world.rf, world.prices, "2025-02-03")
    assert s_after["inputs_sha256"]["panel_through_session"] == cw_paper.panel_sha256(w2.rf, w2.prices, "2025-02-04")
    assert cw_paper.panel_sha256(w2.rf, w2.prices, "2025-02-03") != s_before["inputs_sha256"]["panel_through_session"]
    assert d["id"] in s_after["divergences"]


def test_vp3_the_tracker_floor_counts_declared_exits(world, tmp_path):
    """14 names leave the data after 2025-05-30: undeclared, the tracker refuses; declared in the exits file,
    it runs (a departed held name keeps its last value and exits on time); 34 departures still refuse (75%)."""
    gone = universe.tickers()[:14]
    after = pd.Timestamp("2025-06-02")

    def without(w, names):
        p = w.prices
        blank = lambda fr: fr.mask(pd.DataFrame(np.repeat((fr.index >= after)[:, None], fr.shape[1], 1), index=fr.index,
                                                columns=fr.columns) & fr.columns.isin(names)[None, :])
        rf = replace(w.rf, r=blank(w.rf.r))
        return cw_paper.Data(rf, engine.Prices(blank(p.adj_open), blank(p.adj_close), p.dollar_volume, blank(p.close),
                                               p.volume), w.source)
    w14 = without(world, gone)
    D = pd.Timestamp("2025-06-03")
    now = livecal.close_utc(D) + pd.Timedelta(minutes=40)
    with pytest.raises(cw_lock.Refused, match="usable bars for 120 of 134"):
        cw_paper.check_data(cw_paper.cut(w14, D), D, now)
    f = tmp_path / "exits.json"
    f.write_text(json.dumps({"exits": [{"ticker": t, "date": "2025-05-30", "reason": "test", "source": "synthetic",
                                        "declared_utc": "2025-06-02T21:00:00Z"} for t in gone]}))
    ex = cw_paper.load_exits(f)
    cov = cw_paper.check_data(cw_paper.cut(w14, D), D, now, ex)
    assert cov["floor"] == pytest.approx(0.9 * 120) and cov["price_cache"] == 120 and len(cov["exits_before"]) == 14
    cw_paper.check_exits_data(w14, ex)
    with pytest.raises(cw_lock.Refused, match="last usable bar"):
        cw_paper.check_exits_data(w14, {**ex, universe.tickers()[20]: pd.Timestamp("2025-05-30")})   # still trades
    w34 = without(world, universe.tickers()[:34])
    ex34 = {t: pd.Timestamp("2025-05-30") for t in universe.tickers()[:34]}
    with pytest.raises(cw_lock.Refused, match="usable bars for 100 of 134"):
        cw_paper.check_data(cw_paper.cut(w34, D), D, now, ex34)
    du = {"declared_utc": "2025-06-02T21:00:00Z"}
    for bad in ([{"ticker": "ZZZZ", "date": "2025-05-30", "reason": "x", "source": "y", **du}],
                [{"ticker": gone[0], "date": "2025-05-30", "reason": "x", "source": "y"}],          # no declared_utc
                [{"ticker": gone[0], "date": "2025-05-30", "reason": "", "source": "y", **du}],
                [{"ticker": gone[0], "date": "2025-5-30", "reason": "x", "source": "y", **du}]):
        f.write_text(json.dumps({"exits": bad}))
        with pytest.raises(cw_lock.Refused):
            cw_paper.load_exits(f)
    # the tracker runs through the departures with the exits declared; the session files record them
    out = tmp_path / "exits"
    plan = _plan_for(w14)
    rule = cw.Rule(w14.rf, w14.prices)
    ctx = {"exits": ex, "data": w14}
    for k, Dk in enumerate(w14.prices.dates):
        if pd.Timestamp("2025-01-02") <= Dk <= pd.Timestamp("2025-07-15"):
            nk = livecal.close_utc(Dk) + pd.Timedelta(minutes=31)
            cw_paper.check_data(cw_paper.cut(w14, Dk), Dk, nk, ex)
            cw_paper.session(rule, k, plan, out, nk, {"source": "synthetic"}, ctx=ctx)
    s = json.loads((out / "session_2025-06-03.json").read_text())
    assert s["coverage"]["price_cache"] == 120 and len(s["coverage"]["exits_declared"]) == 14
    departed = [q for q in _ledger_ok(out, "2025-07-15", plan) if q.ticker in gone and q.entry < after]
    assert departed
    for q in departed:
        marks = [m for m in cw_paper.read_rows(out, "marks") if m["ticket_id"] == q.ticket_id and m["entry"] == str(q.entry.date())]
        late = [m for m in marks if pd.Timestamp(m["data_through"]) >= after]
        assert all(m["ret_since_entry"] == late[0]["ret_since_entry"] for m in late)  # the last value carries


def test_f2_the_price_floor_uses_the_recorded_closes(cworld, tmp_path):
    """The tracker records every name's raw close at every close (and pins those before its start); on those
    sessions the $5 floor follows the recorded close where the data's own close now falls on the other side (a
    later split), and each such name-day is listed."""
    out = tmp_path / "closes"
    _replay(cworld, out, "2025-01-02", "2025-01-03", _plan_for(cworld))
    s = json.loads((out / "session_2025-01-02.json").read_text())
    assert set(s["schedule_closes"]["raw_close"]) == set(universe.tickers())
    s3 = json.loads((out / "session_2025-01-03.json").read_text())
    assert "schedule_closes" not in s3 and set(s3["raw_closes"]["raw_close"]) == set(universe.tickers())
    rec = cw_paper.recorded_closes(out)
    want = livecal.sessions_between("2024-01-02", "2025-01-03")
    assert rec.index.equals(want)                                   # pinned 2024 sessions and both session files
    D3 = pd.Timestamp("2025-01-03")
    assert (rec.loc[D3].to_numpy() == cworld.prices.close.loc[D3].reindex(rec.columns).to_numpy()).all()
    S = pd.Timestamp("2025-01-02")
    above = cworld.prices.close.loc[S].drop("NVDA")[lambda c: c >= 5].index[0]
    rec.loc[S, above] = 2.0                              # it stood at $2 then; a reverse split since lifted it
    rec.loc[S, "NVDA"] = np.nan                          # no close recorded: the data's own stands
    rf2, diffs = cw_paper.price_ok_as_recorded(cworld.rf, rec, cworld.prices.close)
    assert not rf2.price_ok.loc[S, above] and cworld.rf.price_ok.loc[S, above]
    assert rf2.price_ok.loc[S, "NVDA"] == cworld.rf.price_ok.loc[S, "NVDA"]
    assert [(d["ticker"], d["price_ok_recorded"], d["price_ok_data"]) for d in diffs] == [(above, False, True)]
    other = rf2.price_ok.drop(index=S)
    assert other.equals(cworld.rf.price_ok.drop(index=S))      # only recorded schedule days change


def test_vp4_vp5_read_refusals_on_the_data_write_nothing(tmp_path, monkeypatch):
    """Data that end early, a missing session before the sample, a thin session before the sample and a
    declared exit that is not the name's last bar each refuse before the start record: nothing is written,
    and the read on complete data is then a plain first read."""
    w = _world(seed=1, end="2026-03-31")
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, k, v)
    stub = {"variants": {}, "P_CW": {"gate_t": 0.0}, "IR_post": {}, "reported": {},
            "decision": {"claimed": False, "outcome": "stub", "tier": 0, "tracker": "continues"}}
    monkeypatch.setattr(cw_read, "compute", lambda data, smp, paper=None, recorded=None: stub)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    now = livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2)
    kw = dict(now=now, countable_after=ca, verify=False, paper=_record(w, tmp_path / "paper", smp["first"], smp["last"]))

    def nothing():
        assert not (tmp_path / "marker.jsonl").exists() and not (tmp_path / "pro").exists()
    with pytest.raises(cw_lock.Refused, match="before the sample's last session"):
        cw_read.read(data=cw_paper.cut(w, smp["sessions"][-2]), **kw)
    nothing()
    assert pd.Timestamp("2024-02-13") < smp["first"]
    with pytest.raises(cw_lock.Refused, match="from the anchor"):
        cw_read.read(data=_drop(w, "2024-02-13"), **kw)
    nothing()
    thin = cw_paper.Data(w.rf, engine.Prices(w.prices.adj_open, w.prices.adj_close.copy(), w.prices.dollar_volume,
                                            w.prices.close, w.prices.volume), "synthetic")
    thin.prices.adj_close.loc[pd.Timestamp("2024-02-20"), thin.prices.adj_close.columns[:20]] = np.nan
    with pytest.raises(cw_lock.Refused, match="too few names"):
        cw_read.read(data=thin, **kw)
    nothing()
    with pytest.raises(cw_lock.Refused, match="last usable bar"):
        cw_read.read(data=w, exited=["NVDA=2025-06-02"], exit_reason="test", **kw)
    nothing()
    doc = cw_read.read(data=w, **kw)
    assert [json.loads(x)["kind"] for x in (tmp_path / "marker.jsonl").read_text().splitlines()] == ["start", "complete"]
    assert doc["start"]["coverage"]["sessions_checked_from_anchor"] == len(cw_read.calendar_sessions()[
        cw_read.calendar_sessions() <= smp["last"]])
    assert doc["start"]["rerun_reason"] is None


def _ex(t, d, **kw):
    return {"ticker": t, "date": d, "reason": "test", "source": "synthetic", "declared_utc": "2025-06-01T21:00:00Z", **kw}


def _git_history(repo, versions):
    """A real git repository whose exits file goes through ``versions`` (one commit each)."""
    repo.mkdir()
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                                   *a], cwd=repo, check=True, capture_output=True)
    g("init", "-q")
    f = repo / "config" / "trading_long_cw_exits.json"
    f.parent.mkdir()
    for k, v in enumerate(versions):
        f.write_text(json.dumps(v, indent=1) + "\n")
        g("add", "-A")
        g("commit", "-q", "-m", f"v{k}")
    return f


def test_read_takes_the_committed_exits_and_checks_their_history(tmp_path):
    f = tmp_path / "exits.json"
    f.write_text(json.dumps({"exits": [_ex("NVDA", "2027-03-01")]}))
    assert cw_read.all_exits((), f) == {"NVDA": pd.Timestamp("2027-03-01")}
    assert cw_read.all_exits(["AMD=2027-04-01"], f) == {"NVDA": pd.Timestamp("2027-03-01"),
                                                        "AMD": pd.Timestamp("2027-04-01")}
    with pytest.raises(cw_lock.Refused, match="disagrees"):
        cw_read.all_exits(["NVDA=2027-03-02"], f)
    # D: both lists are append-only over the file's git history (a real repository, several commits)
    a = {"exits": [], "retractions": []}
    b = {"exits": [_ex("NVDA", "2027-03-01")], "retractions": []}
    c = {"exits": [_ex("NVDA", "2027-03-01"), _ex("AMD", "2027-04-01")], "retractions": []}
    d = {"exits": c["exits"], "retractions": [_ex("NVDA", "2027-03-01", declared_utc="2027-03-09T14:00:00Z")]}
    ok = _git_history(tmp_path / "ok", [a, b, c, d])
    cw_read.check_exits_history(ok, root=tmp_path / "ok")
    assert cw_paper.load_exits(ok) == {"AMD": pd.Timestamp("2027-04-01")}       # the exits less the retractions
    edited = {"exits": [_ex("NVDA", "2027-03-02"), _ex("AMD", "2027-04-01")], "retractions": []}
    removed = {"exits": [_ex("AMD", "2027-04-01")], "retractions": []}
    unretracted = {"exits": c["exits"], "retractions": []}
    for name, bad in (("edited", [a, b, c, edited]), ("removed", [a, b, c, removed]),
                      ("unretracted", [a, b, c, d, unretracted])):
        path = _git_history(tmp_path / name, bad)
        with pytest.raises(cw_lock.Refused, match="append-only"):
            cw_read.check_exits_history(path, root=tmp_path / name)


def test_vp10_tier_follows_the_reads_consequence(tmp_path, monkeypatch):
    monkeypatch.setattr(cw_paper, "READS", tmp_path)
    assert cw_paper.tier_in_force("2028-11-09")["tier"] == 0
    (tmp_path / "read_20281109T013000Z.json").write_text(json.dumps(
        {"consequence": {"tier": 1, "outcome": "claimed, IR_post > 0"}, "completed_utc": "2028-11-09T01:40:00Z",
         "IR_post": {"IR_post": 0.006}}))
    assert cw_paper.tier_in_force("2028-11-08")["tier"] == 0           # signalled before the read: paper
    t = cw_paper.tier_in_force("2028-11-09")
    assert t["tier"] == 1 and t["IR_post"] == 0.006 and "operational" in t["sizing"]


def test_vp6_livecal_is_locked_and_kept_clean():
    assert "research/live/livecal.py" in cw_lock.LOCKED and "research/live/livecal.py" in cw_lock.CLEAN_PATHS
    real = cw_lock.ROOT / "config" / "trading_long_cw_lock.json"         # the committed lock, not the module fixture's
    assert set(json.loads(real.read_text())["files"]) == set(cw_lock.LOCKED)
    assert "livecal.py" in cw_paper.code_sha256()


# ------------------------------------------------------------------------------------------ round-2 review fixes

def _run_at(world, out, D, plan, minutes=45, **kw):
    """The tracker's entry point on the data as they stand at D's close, ``minutes`` after it."""
    return cw_paper.run(cw_paper.cut(world, D), out, now=livecal.close_utc(D) + pd.Timedelta(minutes=minutes),
                        plan=plan, exits=kw.pop("exits", {}), **kw)


def _exits_by_ticket(out):
    return {x["ticket_id"]: x for x in cw_paper.read_rows(out, "exits")}


def test_a_a_schedule_day_closed_from_the_start_and_retracted_mid_holding(cworld, tmp_path, monkeypatch):
    """2025-03-06 (slot j's schedule day) is declared closed from the start, so slot j's cohort is issued on the
    shifted day 2025-03-07; the closure is retracted mid-holding. The restored 2025-03-06 is processed late, issues
    nothing (one cohort per slot) and writes one calendar correction citing the 2025-03-07 cohort; no name is held
    twice and the ledger is clean; the 2025-03-07 cohort exits at its slot's exit open, held H - 1, flagged."""
    out = tmp_path / "s06"
    c = pd.Timestamp("2025-03-06")
    plan = _plan_for(cworld)
    assert plan.is_schedule(c)
    j = plan.slot_of(c)
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    _replay(w2, out, "2025-01-02", "2025-03-20", _plan_for(w2))
    shifted = [t for t in cw_paper.read_rows(out, "tickets") if t["action"] in ("buy", "roll") and t["slot"] == j]
    assert shifted and {t["signal_date"] for t in shifted} == {"2025-03-07"}
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    res = _run_at(cworld, out, pd.Timestamp("2025-03-21"), plan)
    assert [r["date"] for r in res] == ["2025-03-06", "2025-03-21"] and res[0]["late"]
    assert res[0]["slot"] == {"index": j, "day": "2025-03-06", "status": "already processed on 2025-03-07"}
    assert not [t for t in cw_paper.read_rows(out, "tickets") if t["signal_date"] == "2025-03-06"]
    div = cw_paper.read_rows(out, "divergences")
    for name in cw.ORDER:
        r = [x for x in div if x["id"] == f"V:calendar_correction:cohort:{name}:2025-03-06"]
        assert len(r) == 1 and r[0]["slot"] == j and r[0]["slot_processed_on"] == "2025-03-07"
        assert r[0]["slot_cohort_signal_dates"] == ["2025-03-07"]
        assert set(r[0]["slot_cohort_names"]) == {t["ticker"] for t in shifted if t["variant"] == name}
    assert not [x for x in div if x["kind"] == "held_not_rebought"]
    _replay(cworld, out, "2025-03-24", "2025-08-29", plan)
    pos = _ledger_ok(out, "2025-08-29", plan)
    ex = _exits_by_ticket(out)
    late = [q for q in pos if q.signal_date == pd.Timestamp("2025-03-07") and q.variant == "CW1"]
    assert late and all(ex[q.ticket_id]["sessions_held"] == q.H - 1 and ex[q.ticket_id]["exit_open"] ==
                        str(plan.exit_open(j, q.H).date()) and "after its slot's entry open" in
                        ex[q.ticket_id]["calendar_correction"] for q in late)


def test_a_a_slot_whose_day_ran_as_a_non_schedule_day_gets_its_cohort_late(cworld, tmp_path, monkeypatch):
    """2025-03-12 is declared closed from the start, so slot k's day (2025-04-04 on the exchange's calendar) runs
    as a non-schedule day; the closure is retracted before the run of 2025-04-07 (the shifted schedule day). That
    run issues slot k's cohort late: the selections of 2025-04-04, tickets flagged late, a calendar correction,
    fills at the next open. Positions whose exit open (2025-04-07) passed without a sell leave at the next open with
    a calendar correction, and the late cohort exits on the rule's date, held H - 1, flagged (B)."""
    out = tmp_path / "gap"
    c, d_k = pd.Timestamp("2025-03-12"), pd.Timestamp("2025-04-04")
    plan = _plan_for(cworld)
    k = plan.slot_of(d_k)
    assert plan.slot_day(k) == d_k
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    _replay(w2, out, "2025-01-02", "2025-04-04", _plan_for(w2))
    assert json.loads((out / "session_2025-04-04.json").read_text())["slot"] is None   # not a schedule day then
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    res = _run_at(cworld, out, pd.Timestamp("2025-04-07"), plan)
    assert [r["date"] for r in res] == ["2025-03-12", "2025-04-07"]
    s = json.loads((out / "session_2025-04-07.json").read_text())
    assert s["slot"] is None and s["late_slots"] == [{"index": k, "day": "2025-04-04", "status": "issued late"}]
    tk = [t for t in cw_paper.read_rows(out, "tickets") if t["action"] in ("buy", "roll") and t["slot"] == k]
    rule = cw.Rule(cworld.rf, cworld.prices)
    for name in cw.ORDER:
        mine = {t["ticker"] for t in tk if t["variant"] == name}
        sel = rule.selected(name).loc[d_k]
        assert mine == set(sel.index[sel.to_numpy(bool)])             # the slot day's selections
    assert tk and all(t["signal_date"] == "2025-04-04" and t["data_through"] == "2025-04-07" and t["late"] and
                      t["entry_open"] == "2025-04-08" and t["late_cohort"]["issued_at"] == "2025-04-07" for t in tk)
    div = {x["id"]: x for x in cw_paper.read_rows(out, "divergences")}
    for name in cw.ORDER:
        r = div[f"V:calendar_correction:cohort:{name}:2025-04-04"]
        assert r["slot"] == k and r["issued_at"] == "2025-04-07" and r["entry_open"] == "2025-04-08"
    first = [q for q in cw_paper.positions(out, plan) if q.signal_date == pd.Timestamp("2025-01-02") and q.variant == "CW1"]
    assert first and all(f"V:calendar_correction:sell:{q.ticket_id}" in div for q in first)
    plan = _replay(cworld, out, "2025-04-08", "2025-08-29", plan)
    pos = _ledger_ok(out, "2025-08-29", plan)
    fills = {f["ticket_id"]: f for f in cw_paper.read_rows(out, "fills")}
    assert all(fills[t["id"]]["date"] == "2025-04-08" and "late cohort" in fills[t["id"]]["note"] for t in tk)
    ex = _exits_by_ticket(out)
    assert all(ex[q.ticket_id]["exit_open"] == "2025-04-08" and ex[q.ticket_id]["sessions_held"] == q.H + 1
               for q in first)
    lc = [q for q in pos if q.slot == k and q.variant == "CW1"]
    assert lc and all(ex[q.ticket_id]["exit_open"] == str(plan.exit_open(k, q.H).date()) and
                      ex[q.ticket_id]["sessions_held"] == q.H - 1 and
                      "after its slot's entry open" in ex[q.ticket_id]["calendar_correction"] for q in lc)
    assert not [x for x in cw_paper.read_rows(out, "divergences") if x["kind"] == "selection_revised"]


def test_b_a_closure_declared_before_it_moves_exits_with_the_calendar(cworld, tmp_path, monkeypatch):
    """2025-03-12 is declared closed on 2025-03-10, before it happens: every position held across it exits after
    exactly H sessions at its slot's exit open on today's calendar, nothing is a calendar correction, and each
    cohort whose exit open moved after its fill gets one exit_moved divergence."""
    out = tmp_path / "declared"
    _replay(cworld, out, "2025-01-02", "2025-03-10", _plan_for(cworld))
    c = pd.Timestamp("2025-03-12")
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    plan = _replay(w2, out, "2025-03-11", "2025-08-29", _plan_for(w2))
    pos = _ledger_ok(out, "2025-08-29", plan)
    ex = _exits_by_ticket(out)
    done = [q for q in pos if q.ticket_id in ex]
    assert len(done) > 20 and all(ex[q.ticket_id]["sessions_held"] == q.H and "calendar_correction" not in ex[q.ticket_id]
                                  for q in done)
    div = cw_paper.read_rows(out, "divergences")
    assert not [x for x in div if x["kind"] == "calendar_correction"]
    moved = {(x["variant"], x["signal_date"]): x for x in div if x["kind"] == "exit_moved"}
    assert moved[("CW1", "2025-01-02")]["exit_planned"] == "2025-04-07"
    assert moved[("CW1", "2025-01-02")]["exit_open"] == "2025-04-08"
    across = {(q.variant, str(q.signal_date.date())) for q in done if q.exit_planned < c or q.entry > c}
    assert not across & set(moved)                                    # a cohort not held across it did not move


def test_b_a_planned_exit_open_declared_closed_before_its_sell_ticket(cworld, tmp_path, monkeypatch):
    """2025-04-07, the 2025-01-02 cohort's planned exit open, is declared closed on 2025-04-01, before the sell
    tickets are written at 2025-04-04's close: they are written for 2025-04-08, the positions leave after exactly
    63 sessions with no calendar correction, and the cohort's exit_moved divergence records the move."""
    out = tmp_path / "exit_early"
    _replay(cworld, out, "2025-01-02", "2025-04-01", _plan_for(cworld))
    c = pd.Timestamp("2025-04-07")
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    plan = _replay(w2, out, "2025-04-02", "2025-05-30", _plan_for(w2))
    pos = _ledger_ok(out, "2025-05-30", plan)
    first = [q for q in pos if q.signal_date == pd.Timestamp("2025-01-02") and q.variant == "CW1"]
    closers = {t["closes_position"]: t for t in cw_paper.read_rows(out, "tickets") if t.get("closes_position")}
    assert first and all(closers[q.ticket_id]["signal_date"] == "2025-04-04" and
                         (closers[q.ticket_id]["exit_open"] if closers[q.ticket_id]["action"] == "sell"
                          else closers[q.ticket_id]["entry_open"]) == "2025-04-08" for q in first)
    ex = _exits_by_ticket(out)
    assert all(ex[q.ticket_id]["exit_open"] == "2025-04-08" and ex[q.ticket_id]["sessions_held"] == 63 and
               ex[q.ticket_id]["exit_planned"] == "2025-04-07" and "calendar_correction" not in ex[q.ticket_id]
               for q in first)
    div = cw_paper.read_rows(out, "divergences")
    assert not [x for x in div if x["kind"] == "calendar_correction"]
    assert [x for x in div if x["id"] == "V:exit_moved:CW1:2025-01-02"][0]["n_positions"] == len(first)


def test_b_an_exit_beyond_the_tables_stays_open_and_the_tracker_refuses_only_when_needed(cworld, tmp_path, monkeypatch):
    """With the NYSE tables ending 2025-06-30 (simulated), positions whose exit open lies beyond them are filled
    with no planned exit, stay open and are marked; nothing raises. The tracker refuses, writing nothing, only at
    the session whose next session the tables do not cover. On the real tables that is their last session, the last
    one on or before cw_paper.COVER_END (2028-12-29 with the 2028 tables; read from the tables, so an operational
    extension leaves this test passing: review finding VD4-3)."""
    end = pd.Timestamp("2025-06-30")
    real = livecal._covered

    def covered(last):
        if last > end:
            raise ValueError("the NYSE holiday / early-close tables do not cover these sessions; extend them")
        real(last)
    monkeypatch.setattr(livecal, "_covered", covered)
    plan = _plan_for(cworld)
    plan.cal = plan.cal[plan.cal <= end]
    out = tmp_path / "tables"
    _replay(cworld, out, "2025-01-02", "2025-06-27", plan)
    tk = {t["id"]: t for t in cw_paper.read_rows(out, "tickets")}
    beyond = [t for t in tk.values() if t["action"] in ("buy", "roll") and t["exit_open"] is None]
    assert beyond and {t["variant"] for t in beyond} == {"CW1", "CW2"}
    fills = [f for f in cw_paper.read_rows(out, "fills") if f["ticket_id"] in {t["id"] for t in beyond}]
    assert fills and all(f["exit_planned"] is None for f in fills if f["status"] == "entered")
    open_ids = {f["ticket_id"] for f in fills if f["status"] == "entered" and f["date"] <= "2025-06-26"}
    marked = {m["ticket_id"] for m in cw_paper.read_rows(out, "marks") if m["data_through"] == "2025-06-27"}
    assert open_ids and open_ids <= marked and not open_ids & set(_exits_by_ticket(out))
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(cw_lock.Refused, match="extend them"):
        _run_at(cworld, out, end, plan)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    monkeypatch.setattr(livecal, "_covered", real)
    tail = livecal.sessions_between(cw_paper.COVER_END - pd.Timedelta(days=14), cw_paper.COVER_END)
    prev, last = tail[-2], tail[-1]                     # the tables' last two sessions
    assert cw_paper.COVER_END - last < pd.Timedelta(days=5) and cw_paper.check_tables(prev) == last
    with pytest.raises(cw_lock.Refused, match="extend them"):
        cw_paper.check_tables(last)
    full = _plan_for(cworld)
    assert full.cal[-1] == last and full.exit_open(len(full.cal) // cw.STEP, 126) is None


def _split(w, ratios):
    """The vendor's data after forward splits (the r07 case): each name's prices re-scaled by 1/ratio on every
    date (the raw close included), its share volume x ratio, and the $5 floor recomputed from the new closes."""
    p = w.prices

    def sc(fr, inv=False):
        fr = fr.copy()
        for t, r in ratios.items():
            fr[t] = fr[t] * (r if inv else 1.0 / r)
        return fr
    close = sc(p.close)
    return cw_paper.Data(replace(w.rf, price_ok=close >= 5.0),
                         engine.Prices(sc(p.adj_open), sc(p.adj_close), p.dollar_volume, close, sc(p.volume, inv=True)),
                         w.source)


def test_c_the_pinned_closes_are_written_once_and_checked(cworld, tmp_path, monkeypatch):
    """The tracker's first real run pins every name's raw close from the anchor through the session before its
    start (exclusive create) and every session file records its SHA-256; a dry run writes nothing; a rerun never
    rewrites it; a pin changed or missing after the first session file refuses (tracker and read)."""
    plan = _plan_for(cworld)
    out = tmp_path / "pin"
    D = pd.Timestamp("2025-01-06")
    dry = _run_at(cworld, out, D, plan, dry_run=True)
    assert [r["session"]["date"] for r in dry] == ["2025-01-02", "2025-01-03", "2025-01-06"] and not out.exists()
    _run_at(cworld, out, D, plan)
    doc = json.loads((out / cw_paper.PIN).read_text())
    assert doc["first"] == "2024-01-02" and doc["last"] == "2024-12-31" and doc["track_from"] == "2025-01-02"
    assert doc["dates"] == [str(d.date()) for d in livecal.sessions_between("2024-01-02", "2024-12-31")]
    pin = cw_paper.pin_frame(doc)
    assert (pin.to_numpy() == cworld.prices.close.loc["2024-01-02":"2024-12-31"].reindex(columns=pin.columns)
            .to_numpy()).all()                                        # full precision
    sha = cw_lock.sha256(out / cw_paper.PIN)
    recs = [json.loads(p.read_text()) for p in sorted(out.glob("session_*.json"))]
    assert all(s["pinned_closes"]["sha256"] == sha and s["lock_sha256"] == cw_lock.sha256(cw_lock.LOCK) for s in recs)
    _run_at(cworld, out, pd.Timestamp("2025-01-07"), plan)
    assert cw_lock.sha256(out / cw_paper.PIN) == sha
    cw_paper.pinned(cworld, tmp_path / "x", plan)
    with monkeypatch.context() as mp:                                 # exclusive create, even if a pin went unseen
        mp.setattr(cw_paper, "load_pin", lambda out: (None, None))
        with pytest.raises(FileExistsError):
            cw_paper.pinned(cworld, tmp_path / "x", plan)
    good = (out / cw_paper.PIN).read_bytes()
    (out / cw_paper.PIN).write_bytes(good.replace(b"]]", b", 1.0]]"))
    with pytest.raises(cw_lock.Refused, match="not the file the first session file records"):
        _run_at(cworld, out, pd.Timestamp("2025-01-08"), plan)
    with pytest.raises(cw_lock.Refused, match="not the file the first session file records"):
        cw_paper.recorded_closes(out)
    (out / cw_paper.PIN).unlink()
    with pytest.raises(cw_lock.Refused, match="missing"):
        _run_at(cworld, out, pd.Timestamp("2025-01-08"), plan)
    assert not (out / "session_2025-01-08.json").exists()


def test_c_a_split_after_the_start_leaves_the_tracker_path_and_the_read_unchanged(cworld, tmp_path):
    """GFS is selected on 2024-12-02, before the tracker's start, so the rule does not select it on 2025-01-02 (held:
    no re-entry within H). A 22:1 split on 2025-03-03 re-scales its past closes below $5, which would drop it from
    2024-12-02's universe and select it on 2025-01-02 in today's data (the r07 AMAT and v06 GLW cases). With the
    pinned closes the tracker's recomputed path and the read's countable event set are unchanged, and the
    disagreement is a recorded_close divergence (tracker) and a correction of fact (read)."""
    P, S, X, Z = pd.Timestamp("2024-12-02"), pd.Timestamp("2025-01-02"), "GFS", pd.Timestamp("2025-03-03")
    pre = cworld
    post = _split(pre, {X: 22})
    r_pre = cw.Rule(pre.rf, pre.prices)
    assert r_pre.selected("CW1").loc[P, X] and r_pre.mask("CW").loc[S, X] and not r_pre.selected("CW1").loc[S, X]
    assert post.prices.close.at[P, X] < 5 <= pre.prices.close.at[P, X]
    plan = _plan_for(pre)
    out = tmp_path / "split"
    _replay(pre, out, "2025-01-02", "2025-02-28", plan)
    _replay(post, out, "2025-03-03", "2025-03-31", plan)
    rec = cw_paper.recorded_closes(out)
    rule, ctx = cw_paper.prepare(post, out, {}, plan)
    for name in cw.ORDER:
        a, b = r_pre.selected(name).loc[:Z - pd.Timedelta(days=1)], rule.selected(name).loc[:Z - pd.Timedelta(days=1)]
        assert a.equals(b)                                            # the tracker's path before the split
    div = cw_paper.read_rows(out, "divergences")
    assert not [x for x in div if x["kind"] == "selection_revised"]
    rc = [x for x in div if x["kind"] == "recorded_close" and x["ticker"] == X]
    assert rc and str(P.date()) in {d["date"] for d in rc[0]["days"]}
    # without the pin (the session files' closes only), the split selects GFS on 2025-01-02
    rf_np, _ = cw_paper.price_ok_as_recorded(post.rf, rec.loc[S:], post.prices.close)
    assert cw.Rule(rf_np, post.prices).selected("CW1").loc[S, X]
    # the read: same rule, same countable event set as the tracker's tickets
    read_rule, fix = cw_read.read_rule(post, rec)
    assert any(f["date"] == str(P.date()) and f["ticker"] == X and f["price_ok_recorded"] for f in fix)
    days = [d for d in cw_read.sample(countable_after="2025-01-01T00:00:00Z")["cohorts"] if d <= pd.Timestamp("2025-03-31")]
    sig = read_rule.entries("CW1")
    sig = sig[pd.to_datetime(sig["date"]).isin(days)]
    diff = cw_read.tracker_differences(out, sig, pd.DataFrame({"signal_date": [], "ticker": []}))
    assert diff["read_signals"] > 0 and diff["in_read_not_tracker"] == [] and diff["in_tracker_not_read"] == []
    assert (str(S.date()), X) not in {tuple(x) for x in diff["in_read_not_tracker"]}


def test_d_an_exit_declared_in_error_refuses_until_retracted(cworld, tmp_path, monkeypatch):
    """AAOI's bars stop after 2025-05-30 and an exit is declared; they resume on 2025-06-16 (a halt taken for a
    delisting, the v07 case): the tracker refuses until the exit is retracted, then runs. A retraction of an exit
    never declared, or without its keys, refuses."""
    N, ex_day = "AAOI", "2025-05-30"
    gap = cw_paper.Data(replace(cworld.rf, r=cworld.rf.r.copy()),
                        engine.Prices(cworld.prices.adj_open.copy(), cworld.prices.adj_close.copy(),
                                      cworld.prices.dollar_volume, cworld.prices.close.copy(), cworld.prices.volume),
                        cworld.source)
    m = (gap.prices.adj_close.index >= pd.Timestamp("2025-06-02")) & (gap.prices.adj_close.index <= pd.Timestamp("2025-06-13"))
    for fr in (gap.prices.adj_open, gap.prices.adj_close, gap.prices.close, gap.rf.r):
        fr.loc[m, N] = np.nan
    f = tmp_path / "exits.json"
    monkeypatch.setattr(cw_paper, "EXITS", f)
    doc = {"exits": [_ex(N, ex_day)], "retractions": []}
    f.write_text(json.dumps(doc))
    ex = cw_paper.load_exits()
    assert ex == {N: pd.Timestamp(ex_day)}
    plan = _plan_for(gap, track_from="2025-05-28")
    out = tmp_path / "relist"
    _replay(gap, out, "2025-05-28", "2025-06-12", plan, exits=ex)
    _run_at(gap, out, pd.Timestamp("2025-06-13"), plan, exits=None)   # the file's exits: still its last bar
    with pytest.raises(cw_lock.Refused, match="last usable bar"):
        _run_at(gap, out, pd.Timestamp("2025-06-16"), plan, exits=None)
    assert not (out / "session_2025-06-16.json").exists()
    doc["retractions"].append(_ex(N, ex_day, declared_utc="2025-06-16T21:00:00Z"))
    f.write_text(json.dumps(doc))
    assert cw_paper.load_exits() == {}
    res = _run_at(gap, out, pd.Timestamp("2025-06-16"), plan, exits=None)
    assert [r["date"] for r in res] == ["2025-06-16"] and res[0]["coverage"]["exits_declared"] == {}
    for bad in ({"exits": [], "retractions": [_ex(N, ex_day, declared_utc="2025-06-16T21:00:00Z")]},
                {"exits": [_ex(N, ex_day)], "retractions": [_ex(N, ex_day)]},
                {"exits": [_ex(N, ex_day)], "retractions": [_ex(N, "2025-05-29", declared_utc="2025-06-16T21:00:00Z")]},
                {"exits": [_ex(N, ex_day), _ex(N, "2025-07-31")], "retractions": []}):
        f.write_text(json.dumps(bad))
        with pytest.raises(cw_lock.Refused):
            cw_paper.load_exits()
    f.write_text(json.dumps({"exits": [_ex(N, ex_day), _ex(N, "2025-07-31")],
                             "retractions": [_ex(N, ex_day, declared_utc="2025-06-16T21:00:00Z")]}))
    assert cw_paper.load_exits() == {N: pd.Timestamp("2025-07-31")}  # declared again after the retraction


def test_e_a_revised_past_bar_is_a_selection_revised_divergence_and_a_hash_change_alone_is_not(cworld, tmp_path):
    """After NVTS's past bars are revised (the VP-1 case), every session compares the rule recomputed on today's
    data on each past slot with the tickets issued for it: one selection_revised row per difference, written once.
    A revision that changes the panel's hash but no selection writes nothing; the session files record the hash
    through the previous session on the run's data as an audit field."""
    S1, X = pd.Timestamp("2025-01-02"), "NVTS"
    plan = _plan_for(cworld)
    out = tmp_path / "revised"
    _replay(cworld, out, "2025-01-02", "2025-02-03", plan)
    assert not cw_paper.read_rows(out, "divergences")
    w2 = _revised(cworld, X, "2024-07-26", 1.5)
    _replay(w2, out, "2025-02-04", "2025-02-12", plan)
    k1 = plan.slot_of(S1)
    rid = f"V:selection_revised:CW1:{k1}:{X}:issued"
    rows = [x for x in cw_paper.read_rows(out, "divergences") if x["kind"] == "selection_revised"]
    assert [x["id"] for x in rows].count(rid) == 1
    r = next(x for x in rows if x["id"] == rid)
    assert r["date"] == "2025-02-04" and r["slot_day"] == "2025-01-02" and "revised" in r["note"]
    listed = [json.loads((out / f"session_{d}.json").read_text())["divergences"] for d in ("2025-02-04", "2025-02-05")]
    assert rid in listed[0] and rid not in listed[1]                   # deduplicated across runs
    assert not [x for x in rows if x["ticker"] == X and x["side"].startswith("selected")]   # held_not_rebought instead
    s3, s4 = (json.loads((out / f"session_{d}.json").read_text())["inputs_sha256"] for d in ("2025-02-03", "2025-02-04"))
    assert s4["panel_through_previous_session"] != s3["panel_through_session"]   # the revision shows in the audit field
    # a hash change alone: a 2023 bar re-scaled changes the hashes and no selection
    out2 = tmp_path / "hash_only"
    _replay(cworld, out2, "2025-01-02", "2025-02-03", plan)
    w3 = _revised(cworld, "AMD", "2023-01-04", 1.01)
    _replay(w3, out2, "2025-02-04", "2025-02-12", plan)
    a, b = (json.loads((out2 / f"session_{d}.json").read_text())["inputs_sha256"] for d in ("2025-02-03", "2025-02-04"))
    assert b["panel_through_previous_session"] != a["panel_through_session"]
    assert not cw_paper.read_rows(out2, "divergences")
    c, d = (json.loads((out2 / f"session_{x}.json").read_text())["inputs_sha256"] for x in ("2025-02-04", "2025-02-05"))
    assert d["panel_through_previous_session"] == c["panel_through_session"]   # no revision between these runs


def test_f_every_tracker_run_checks_the_lock_first_and_writes_nothing_on_a_mismatch(cworld, tmp_path, monkeypatch):
    """A lock whose hashes differ from the files on disk, or that lacks a locked file, refuses every tracker run
    before any data are loaded or anything is written: run and dry run, the command line (live, dry run,
    rehearsal) and rehearse(). git and the tree's cleanliness are not consulted. With the matching lock the run
    goes through and records the lock's SHA-256."""
    lock = tmp_path / "lock.json"
    files = {f: cw_lock.sha256(f) for f in cw_lock.LOCKED}
    src = cw_lock.src_sha256()
    monkeypatch.setattr(cw_lock, "LOCK", lock)
    monkeypatch.setattr(cw_paper, "live_data", lambda closed: pytest.fail("data loaded before the lock check"))
    monkeypatch.setattr(cw_paper, "dev_data", lambda: pytest.fail("data loaded before the lock check"))
    out = tmp_path / "paper"
    plan = _plan_for(cworld)
    for bad, msg in (({**files, "research/trading/long/cw.py": "0" * 64}, "changed: \\['research/trading/long/cw.py'\\]"),
                     ({f: h for f, h in files.items() if f != "research/live/livecal.py"}, "not in the lock")):
        lock.write_text(json.dumps({**_lock_doc(src), "files": bad}))
        for kw in ({}, {"dry_run": True}):
            with pytest.raises(cw_lock.Refused, match=msg):
                _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan, **kw)
        for argv in (["--out", str(out)], ["--dry-run", "--out", str(out)],
                     ["--rehearse-dev", "2025-01-02", "2025-01-03", "--out", str(out)]):
            with pytest.raises(cw_lock.Refused, match=msg):
                cw_paper.main(argv)
        with pytest.raises(cw_lock.Refused, match=msg):
            cw_paper.rehearse("2025-01-02", "2025-01-03", out, "2025-01-01T00:00:00Z")
        assert not out.exists()
    lock.write_text(json.dumps(_lock_doc(src)))
    monkeypatch.setattr(cw_lock, "git", lambda *a, **k: pytest.fail("the tracker's lock check reads no git state"))
    got = cw_lock.check_files()
    assert {k: got[k] for k in ("lock_sha256", "files", "src_fearsignal_sha256", "config_files", "modules")} == \
        {"lock_sha256": cw_lock.sha256(lock), "files": len(cw_lock.LOCKED), "src_fearsignal_sha256": src,
         "config_files": len(cw_lock.CONFIG_LOCKED), "modules": len(cw_lock.LOCKED_MODULES)}
    res = _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan)
    assert [r["date"] for r in res] == ["2025-01-02", "2025-01-03"] and res[0]["lock_sha256"] == cw_lock.sha256(lock)


# ------------------------------------------------------------------------------------------ round-3 review fixes

ROLL = "2025-04-04"                       # the suite world's first CW1 exit day: rolls, buys and sells for 04-07


@pytest.fixture(scope="module")
def crash_base(cworld, tmp_path_factory):
    """A clean control through 2025-04-08 and a record through 2025-04-03 that each crash case copies."""
    plan = _plan(cworld)
    ctrl = tmp_path_factory.mktemp("crash_ctrl")
    _replay(cworld, ctrl, "2025-01-02", "2025-04-08", plan)
    assert [t for t in cw_paper.read_rows(ctrl, "tickets") if t["action"] == "roll" and t["signal_date"] == ROLL]
    base = tmp_path_factory.mktemp("crash_base")
    _replay(cworld, base, "2025-01-02", "2025-04-03", plan)
    return plan, ctrl, base


def _copy(base, dst):
    shutil.copytree(base, dst)
    return dst


def _session_cmp(doc):
    """A session file without the crash repairs' records (its crash_repair field)."""
    return {k: v for k, v in doc.items() if k != "crash_repair"}


def _same_record(out, ctrl, ignore=()):
    """The five files row for row (ids, order and content: the rerun's rows replace the partial run's) and every
    session file equal to the control's, apart from the crash repairs' records (and the session fields ``ignore``
    names: the lock's SHA-256, which run() records and the test's direct replay does not); every session file lists
    the crash repairs recorded for it, and each saved cut hashes to its record. Returns the crash repairs."""
    for n in cw_paper.FILES:
        assert cw_paper.read_rows(out, n) == cw_paper.read_rows(ctrl, n), n
        assert cw_paper.torn_tail(out, n) is None, n
    names = sorted(p.name for p in ctrl.glob("session_*.json"))
    assert sorted(p.name for p in out.glob("session_*.json")) == names
    reps = cw_paper.read_rows(out, cw_paper.REPAIRS)
    assert cw_paper.torn_tail(out, cw_paper.REPAIRS) is None
    for nm in names:
        doc = json.loads((out / nm).read_text())
        assert doc.get("crash_repair", []) == [r for r in reps if r["session"] == nm[8:18]], nm
        a, b = _session_cmp(doc), json.loads((ctrl / nm).read_text())
        for k in ignore:
            a.pop(k, None), b.pop(k, None)
        assert a == b, nm
    for r in reps:
        if r.get("saved"):
            assert hashlib.sha256((out / r["saved"]).read_bytes()).hexdigest() == r["sha256"]
        if r.get("replaces_torn_record"):
            tr = r["replaces_torn_record"]
            assert hashlib.sha256((out / tr["saved"]).read_bytes()).hexdigest() == tr["sha256"]
    assert len({r["id"] for r in reps}) == len(reps)
    assert not list(out.glob(cw_paper.TMP_PREFIX + "*")) and not list((out / cw_paper.REPAIRS).glob(cw_paper.TMP_PREFIX + "*"))
    return reps


def _ids(rows, day):
    return [r["id"] for r in rows if r.get("data_through") == day]


def _kill_append(monkeypatch, name, offset=None):
    """The next append to ``name`` dies: before writing (offset None) or after its first ``offset`` bytes (a negative
    offset counts from the end of what it would write)."""
    real = cw_paper.append_rows

    def dying(out, n, rows):
        if n != name:
            return real(out, n, rows)
        monkeypatch.setattr(cw_paper, "append_rows", real)
        if offset is not None:
            b = cw_paper._lines(cw_paper._new_rows(out, n, rows))
            k = offset if offset >= 0 else len(b) + offset
            assert 0 < k < len(b)
            with open(out / f"{n}.jsonl", "ab") as fh:
                fh.write(b[:k])
        raise OSError("killed")
    monkeypatch.setattr(cw_paper, "append_rows", dying)


@pytest.mark.parametrize("where", ["divergences", "tickets", "fills", "marks", "session_file"])
def test_a3_a_crash_between_files_on_a_roll_day_is_repaired_on_the_rerun(cworld, crash_base, tmp_path, monkeypatch,
                                                                         where):
    """F1, V3-2: a crash on the first roll day before the given write (every earlier write done; the session file not
    written). The rows its partial run left (data_through == the session, no session file) are provisional: the rerun
    records and cuts them, writes the session's rows again, and the record equals a clean run's row for row and file
    for file (every session file compared in full); one cut per file the partial run wrote, with the ids it cut."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    if where == "session_file":
        real = cw_paper.write_new
        monkeypatch.setattr(cw_paper, "write_new", lambda p, t: (_ for _ in ()).throw(OSError("killed"))
                            if p.name.startswith("session_") else real(p, t))
        with pytest.raises(OSError):
            _replay(cworld, out, ROLL, ROLL, plan)
        monkeypatch.setattr(cw_paper, "write_new", real)
        assert not (out / f"session_{ROLL}.json").exists() and not list(out.glob(cw_paper.TMP_PREFIX + "*"))
    else:
        _kill_append(monkeypatch, where)
        with pytest.raises(OSError):
            _replay(cworld, out, ROLL, ROLL, plan)
    _replay(cworld, out, ROLL, "2025-04-08", plan)          # the rerun, then the next sessions
    order = ["divergences", "tickets", "fills", "marks", "exits"]
    wrote = order if where == "session_file" else order[:order.index(where)]
    want = {f"{n}.jsonl": _ids(cw_paper.read_rows(ctrl, n), ROLL) for n in wrote if _ids(cw_paper.read_rows(ctrl, n), ROLL)}
    rep = _same_record(out, ctrl)
    assert {r["file"]: r["ids"] for r in rep} == want and all(r["kind"] == "cut" and r["session"] == ROLL for r in rep)


@pytest.mark.parametrize("name,day", [("tickets", ROLL), ("marks", ROLL), ("fills", "2025-04-07"),
                                      ("exits", "2025-04-07")])
@pytest.mark.parametrize("offset", [1, 0.5, -1])
def test_a3_a_torn_last_line_is_recorded_and_removed_by_the_next_write(cworld, crash_base, tmp_path, monkeypatch,
                                                                     name, day, offset):
    """A kill mid-append leaves bytes after the file's last newline (here 1 byte in, half way, or all but the final
    newline). Readers never parse them; the rerun records the cut of the session's provisional rows and the torn
    bytes (file, offset of the session's first row, byte count, SHA-256, the bytes saved whole), cuts and appends the
    rows again: the record equals a clean run's."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    if day != ROLL:
        _replay(cworld, out, ROLL, ROLL, plan)
    size = (out / f"{name}.jsonl").stat().st_size if (out / f"{name}.jsonl").exists() else 0
    b = cw_paper._lines([r for r in cw_paper.read_rows(ctrl, name) if r["data_through"] == day])
    k = int(len(b) * offset) if 0 < offset < 1 else offset
    _kill_append(monkeypatch, name, k)
    with pytest.raises(OSError):
        _replay(cworld, out, day, day, plan)
    t = cw_paper.torn_tail(out, name)
    assert t["offset"] == size + (b[:k if k > 0 else len(b) + k].rfind(b"\n") + 1) and t["bytes"] > 0
    rows = cw_paper.read_rows(out, name)                     # the torn tail is never read as data
    assert all(r["id"] in {x["id"] for x in cw_paper.read_rows(ctrl, name)} for r in rows)
    with pytest.raises(cw_lock.Refused, match="torn line"):
        cw_paper.append_rows(out, name, [{"id": "x"}])        # only a session's write removes it
    _replay(cworld, out, day, "2025-04-08", plan)
    rep = _same_record(out, ctrl)
    mine = [r for r in rep if r["file"] == f"{name}.jsonl"]
    kk = k if k > 0 else len(b) + k
    assert [(r["offset"], r["bytes"], r["torn_bytes"]) for r in mine] == [(size, kk, t["bytes"])]
    assert (out / mine[0]["saved"]).read_bytes() == b[:kk] and mine[0]["ids"] == _ids(cw_paper.read_rows(ctrl, name), day)[
        :b[:kk].count(b"\n")]
    assert {r["session"] for r in rep} == {day}


def test_a3_an_empty_or_partial_session_file_or_pin_left_by_a_kill(cworld, crash_base, tmp_path):
    """An earlier version wrote the session file and the pin in place, so a kill could leave them empty or partial
    (write_new cannot). The next real run moves such a file aside (kept, never a record), records it, and processes
    the session again, or pins again: the record equals a clean run's. A dry run refuses and changes nothing."""
    plan, ctrl, base = crash_base
    for content in (b"", None):
        out = _copy(base, tmp_path / f"s{content is None}")
        _replay(cworld, out, ROLL, ROLL, plan)
        sf = out / f"session_{ROLL}.json"
        sf.write_bytes(content if content is not None else sf.read_bytes()[:len(sf.read_bytes()) // 2])
        with pytest.raises(cw_lock.Refused, match="not a complete session record"):
            cw_paper.session_records(out)
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        with pytest.raises(cw_lock.Refused, match="moves them aside"):
            _run_at(cworld, out, pd.Timestamp(ROLL), plan, minutes=31, dry_run=True)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
        res = _run_at(cworld, out, pd.Timestamp(ROLL), plan, minutes=31)
        assert [r["date"] for r in res] == [ROLL]
        _replay(cworld, out, "2025-04-07", "2025-04-08", plan)
        rep = _same_record(out, ctrl, ignore=("lock_sha256",))
        moved = [r for r in rep if r["kind"] == "moved"]
        assert [r["file"] for r in moved] == [f"session_{ROLL}.json"] and (out / moved[0]["moved_to"]).exists()
        # the session's rows were provisional once its file was moved aside: cut and written again
        assert sorted(r["file"] for r in rep if r["kind"] == "cut") == sorted(
            f"{n}.jsonl" for n in cw_paper.FILES if _ids(cw_paper.read_rows(ctrl, n), ROLL))
    # the pin: a first run killed while it wrote the pin (no session file yet)
    ctrl2, out2 = tmp_path / "pin_ctrl", tmp_path / "pin_out"
    D = pd.Timestamp("2025-01-06")
    _run_at(cworld, ctrl2, D, plan, minutes=31)
    out2.mkdir()
    (out2 / cw_paper.PIN).write_bytes((ctrl2 / cw_paper.PIN).read_bytes()[:500])
    _run_at(cworld, out2, D, plan, minutes=31)
    assert (out2 / cw_paper.PIN).read_bytes() == (ctrl2 / cw_paper.PIN).read_bytes()
    rep = _same_record(out2, ctrl2)
    assert [r["file"] for r in rep] == [cw_paper.PIN]
    # a leftover temporary is ignored by readers and removed by the next real run
    (out2 / f"{cw_paper.TMP_PREFIX}session_2025-01-07.json.1.x").write_text("{")
    _run_at(cworld, out2, pd.Timestamp("2025-01-07"), plan, minutes=31)
    assert not list(out2.glob(cw_paper.TMP_PREFIX + "*"))


def test_a3_an_exit_at_or_before_the_entry_open_refuses(cworld, crash_base, tmp_path):
    """A closing ticket that would execute at or before its position's entry open (the shape round 2's crash left)
    is a declared refusal naming the position and the ticket, and nothing is written for the session."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    _replay(cworld, out, ROLL, ROLL, plan)
    buy = next(t for t in cw_paper.read_rows(out, "tickets") if t["action"] == "buy" and t["data_through"] == ROLL)
    bad = {**buy, "id": buy["id"].replace(":buy", ":sell"), "action": "sell", "closes_position": buy["id"],
           "exit_open": "2025-04-07"}
    cw_paper.append_rows(out, "tickets", [bad])
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(cw_lock.Refused, match=f"{buy['id']}.*{bad['id']}.*at or before its entry open"):
        _replay(cworld, out, "2025-04-07", "2025-04-07", plan)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def _src_copy(tmp_path):
    src = tmp_path / "src_copy" / "fearsignal"
    shutil.copytree(cw_lock.SRC, src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assert cw_lock.src_sha256(src) == cw_lock.src_sha256()
    return src


def test_b3_src_fearsignal_is_checked_on_every_tracker_run(cworld, tmp_path, monkeypatch):
    """B (V2-1): the lock's src_fearsignal_sha256 is a git-free content hash of src/fearsignal. On a temporary copy
    of it, a modified file and an added file each refuse run, dry run, rehearse and main before any data are loaded
    or anything is written; so does fearsignal imported from another path; a lock without the hash refuses. Rows and
    session files record the src hash, session files the environment (git HEAD only on the live path)."""
    src = _src_copy(tmp_path)
    lock = tmp_path / "lock.json"
    files = {f: cw_lock.sha256(f) for f in cw_lock.LOCKED}
    lock.write_text(json.dumps(_lock_doc(cw_lock.src_sha256(src))))
    monkeypatch.setattr(cw_lock, "LOCK", lock)
    monkeypatch.setattr(cw_lock, "SRC", src)
    monkeypatch.setattr(cw_lock, "imported_src", lambda: src.resolve())
    monkeypatch.setattr(cw_paper, "live_data", lambda closed: pytest.fail("data loaded before the lock check"))
    monkeypatch.setattr(cw_paper, "dev_data", lambda: pytest.fail("data loaded before the lock check"))
    monkeypatch.setattr(cw_lock, "git", lambda *a, **k: pytest.fail("the tracker's lock check reads no git state"))
    out = tmp_path / "paper"
    plan = _plan_for(cworld)
    assert cw_lock.check_files()["src_fearsignal_sha256"] == cw_lock.src_sha256(src)

    def refuses(msg):
        for kw in ({}, {"dry_run": True}):
            with pytest.raises(cw_lock.Refused, match=msg):
                _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan, **kw)
        for argv in (["--out", str(out)], ["--dry-run", "--out", str(out)],
                     ["--rehearse-dev", "2025-01-02", "2025-01-03", "--out", str(out)]):
            with pytest.raises(cw_lock.Refused, match=msg):
                cw_paper.main(argv)
        with pytest.raises(cw_lock.Refused, match=msg):
            cw_paper.rehearse("2025-01-02", "2025-01-03", out, "2025-01-01T00:00:00Z")
        assert not out.exists()
    f = src / "trading" / "signals.py"
    good = f.read_bytes()
    f.write_bytes(good.replace(b"20e6", b"30e6", 1))            # a modified file
    refuses("src/fearsignal .* is not the locked tree")
    f.write_bytes(good)
    (src / "trading" / "extra.py").write_text("X = 1\n")          # an added file
    refuses("src/fearsignal .* is not the locked tree")
    (src / "trading" / "extra.py").unlink()
    (src / "trading" / "__pycache__").mkdir(exist_ok=True)
    (src / "trading" / "__pycache__" / "x.pyc").write_bytes(b"x")  # bytecode caches are not part of the tree
    assert cw_lock.src_sha256(src) == json.loads(lock.read_text())["src_fearsignal_sha256"]
    monkeypatch.setattr(cw_lock, "imported_src", lambda: (tmp_path / "elsewhere" / "fearsignal").resolve())
    refuses("imported from")                                      # another checkout, or a stale install
    monkeypatch.setattr(cw_lock, "imported_src", lambda: src.resolve())
    lock.write_text(json.dumps({k: v for k, v in _lock_doc().items() if k != "src_fearsignal_sha256"}))
    refuses("no src_fearsignal_sha256")
    lock.write_text(json.dumps(_lock_doc(cw_lock.src_sha256(src))))
    res = _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan)
    assert [r["date"] for r in res] == ["2025-01-02", "2025-01-03"]
    assert all(r["code_sha256"]["src_fearsignal"] == cw_lock.src_sha256(src) for r in res)
    assert all(r["code"] == {"environment": cw_lock.environment(), "git_head": None} for r in res)
    assert {t["code_sha256"]["src_fearsignal"] for t in cw_paper.read_rows(out, "tickets")} == {cw_lock.src_sha256(src)}


def test_b3_the_read_refuses_a_countable_session_recorded_on_other_code(tmp_path, monkeypatch):
    """B: a session file from the first countable day on that recorded a cw.py or src/fearsignal hash other than the
    lock's refuses the read, writing nothing; practice sessions may differ, and the result lists each value's range."""
    w = _world(seed=1, end="2026-03-31")
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, k, v)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    paper = _record(w, tmp_path / "paper", "2024-02-01", smp["last"])
    lock = cw_lock.load_lock()
    for day, key in ((smp["cohorts"][0], "src_fearsignal"), (smp["last"], "cw.py")):
        f = paper / f"session_{day.date()}.json"
        good = f.read_text()
        doc = json.loads(good)
        doc["code_sha256"][key] = "0" * 64
        f.write_text(json.dumps(doc))
        with pytest.raises(cw_lock.Refused, match="other than the lock's"):
            cw_read.tracker_code(paper, smp, lock)
        f.write_text(good)
    f = paper / "session_2024-02-01.json"                            # practice: reported, not refused
    doc = json.loads(f.read_text())
    doc["code_sha256"]["cw_paper.py"] = doc["code_sha256"]["src_fearsignal"] = "1" * 64
    f.write_text(json.dumps(doc))
    tc = cw_read.tracker_code(paper, smp, lock)
    n = len(list(paper.glob("session_*.json")))
    assert [(x["first"], x["n_sessions"]) for x in tc["cw_paper.py"]] == [("2024-02-01", 1), ("2024-02-02", n - 1)]
    assert [x["n_sessions"] for x in tc["environment"]] == [n]


def test_c3_a_restored_schedule_day_keeps_its_slot_in_the_revision_check(cworld, tmp_path, monkeypatch):
    """C (V2-2): 2025-03-06 closed from the start and retracted at the 03-21 run (A(i)); slots_done keeps the
    shifted day's issuing record, so a later revision of past bars that changes slot j's selection writes
    selection_revised rows for slot j."""
    out = tmp_path / "s06"
    c = pd.Timestamp("2025-03-06")
    plan = _plan_for(cworld)
    j = plan.slot_of(c)
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    _replay(w2, out, "2025-01-02", "2025-03-20", _plan_for(w2))
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    _run_at(cworld, out, pd.Timestamp("2025-03-21"), plan)
    done = cw_paper.slots_done(cw_paper.session_records(out), plan)
    assert done[j] == {"date": "2025-03-07", "status": "issued"}
    _replay(cworld, out, "2025-03-24", "2025-03-31", plan)
    wr = _revised(cworld, "ARM", "2024-09-30", 1.5)
    r0, r1 = cw.Rule(cworld.rf, cworld.prices).selected("CW1"), cw.Rule(wr.rf, wr.prices).selected("CW1")
    assert not r0.loc[c].equals(r1.loc[c])                     # the revision moves slot j's selection
    _replay(wr, out, "2025-04-01", "2025-04-02", plan)
    rows = [x for x in cw_paper.read_rows(out, "divergences") if x["kind"] == "selection_revised" and x["slot"] == j]
    assert rows and {x["slot_day"] for x in rows} == {"2025-03-06"}


def test_e3_the_read_refuses_an_empty_or_incomplete_record(tmp_path, monkeypatch):
    """E (RV2-1): no pin (an empty paper directory), or recorded closes that miss a session from the anchor through
    the sample's last, refuse the read before its start record: nothing is written."""
    w = _world(seed=1, end="2026-03-31")
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, k, v)
    monkeypatch.setattr(cw_read, "compute", lambda *a, **k: pytest.fail("computed"))
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    kw = dict(now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2), countable_after=ca, verify=False, data=w)
    (tmp_path / "empty").mkdir()
    with pytest.raises(cw_lock.Refused, match="no pinned closes"):
        cw_read.read(paper=tmp_path / "empty", **kw)
    paper = _record(w, tmp_path / "paper", smp["first"], smp["last"])
    gone = smp["sessions"][100]
    (paper / f"session_{gone.date()}.json").unlink()
    with pytest.raises(cw_lock.Refused, match=f"miss 1 session.*{gone.date()}"):
        cw_read.read(paper=paper, **kw)
    assert not (tmp_path / "marker.jsonl").exists() and not (tmp_path / "pro").exists()


def _split_case(cworld):
    """r12 on the suite world: a name CW1 selects on schedule day S = 2025-03-06 whose close a split effective
    Z = 2025-03-07 re-scales under $5 (so the rule on the split data drops it at S)."""
    S, Z = pd.Timestamp("2025-03-06"), pd.Timestamp("2025-03-07")
    sel = cw.Rule(cworld.rf, cworld.prices).selected("CW1").loc[S]
    for tk in sel.index[sel.to_numpy(bool)]:
        r = int(cworld.prices.close.at[S, tk] // 5.0) + 1
        post = _split(cworld, {tk: r})
        if not cw.Rule(post.rf, post.prices).selected("CW1").loc[S, tk]:
            return S, Z, tk, r, post
    pytest.skip("no selected name to split")


def _split_decl(tk, eff, r, kind="split"):
    return {tk: [{"effective": pd.Timestamp(eff), "ratio": float(r), "kind": kind}]}


def test_f3_a_late_session_after_a_split_refuses_until_the_split_is_declared(cworld, tmp_path):
    """F (RV2-2, the r12 case): 03-05 and 03-06 are missed and caught up at the 03-07 run, after a split effective
    03-07. Undeclared, the run refuses writing nothing (name, ratio, sessions). Declared, 03-06 records today's close
    x the ratio (its close then), both variants buy the name as on time, and the tickets equal the on-time run's. A
    ratio that does not match refuses; a correction records today's close; on time, nothing changes."""
    S, Z, X, r, post = _split_case(cworld)
    plan = _plan_for(cworld)
    base = tmp_path / "base"
    _replay(cworld, base, "2025-01-02", "2025-03-04", plan)
    on = _copy(base, tmp_path / "on")                       # on time: the split's data only at Z (the latest)
    _run_at(cworld, on, pd.Timestamp("2025-03-05"), plan, minutes=31)
    _run_at(cworld, on, S, plan, minutes=31)
    _run_at(post, on, Z, plan, minutes=31)
    on_t = {t["id"] for t in cw_paper.read_rows(on, "tickets") if t["signal_date"] == str(S.date())}
    assert {f"T:{v}:{S.date()}:{X}:buy" for v in cw.ORDER} <= on_t
    assert json.loads((on / f"session_{S.date()}.json").read_text())["raw_closes"]["raw_close"][X] == \
        cworld.prices.close.at[S, X]
    late = _copy(base, tmp_path / "late")
    before = {p.name: p.read_bytes() for p in late.iterdir()}
    with pytest.raises(cw_lock.Refused, match=f"{X}.*'ratio': {round(float(r), 6)}.*2025-03-05.*2025-03-06"):
        _run_at(post, late, Z, plan, minutes=31, splits={})
    with pytest.raises(cw_lock.Refused, match="do not match"):
        _run_at(post, late, Z, plan, minutes=31, splits=_split_decl(X, Z, r * 1.05))
    assert {p.name: p.read_bytes() for p in late.iterdir()} == before
    res = _run_at(post, late, Z, plan, minutes=31, splits=_split_decl(X, Z, r))
    assert [x["date"] for x in res] == ["2025-03-05", str(S.date()), str(Z.date())]
    s6 = json.loads((late / f"session_{S.date()}.json").read_text())
    assert s6["raw_closes"]["raw_close"][X] == pytest.approx(cworld.prices.close.at[S, X], rel=1e-12)
    assert s6["late_raw_closes"]["names"][X]["factor"] == r
    late_t = {t["id"] for t in cw_paper.read_rows(late, "tickets") if t["signal_date"] == str(S.date())}
    assert late_t == on_t
    tk = next(t for t in cw_paper.read_rows(late, "tickets") if t["id"] == f"T:CW1:{S.date()}:{X}:buy")
    assert tk["inputs"]["raw_close"] == pytest.approx(cworld.prices.close.at[S, X], abs=1e-5)
    assert tk["shares"] == int(cw_paper.PAPER_NOTIONAL // cworld.prices.close.at[S, X])
    rec = cw_paper.recorded_closes(late)                     # the read's floor uses the recorded close
    rl, _ = cw_read.read_rule(post, rec)
    assert rl.selected("CW1").loc[S, X]
    # a correction: today's close stands (the name is not bought at S)
    corr = _copy(base, tmp_path / "corr")
    _run_at(post, corr, Z, plan, minutes=31, splits=_split_decl(X, Z, r, "correction"))
    s6c = json.loads((corr / f"session_{S.date()}.json").read_text())
    assert s6c["raw_closes"]["raw_close"][X] == post.prices.close.at[S, X] and "late_raw_closes" not in s6c
    assert f"T:CW1:{S.date()}:{X}:buy" not in {t["id"] for t in cw_paper.read_rows(corr, "tickets")}


def test_f3_a_restored_day_between_two_recorded_sessions_after_a_split(cworld, tmp_path, monkeypatch):
    """2025-03-12 is closed from the start; NVDA splits 4:1 effective 2025-03-17; the closure is retracted at the
    03-21 run, so 03-12 is restored between the recorded 03-11 and 03-13. Undeclared, the run refuses; declared, 03-12
    records today's close x 4, its close then."""
    R, Z, X = pd.Timestamp("2025-03-12"), pd.Timestamp("2025-03-17"), "NVDA"
    post = _split(cworld, {X: 4})
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([R]))
    w2, p2 = _drop(cworld, R), _drop(post, R)
    out = tmp_path / "restored"
    plan2 = _plan_for(w2)
    _replay(w2, out, "2025-01-02", "2025-03-14", plan2)
    _replay(p2, out, "2025-03-17", "2025-03-20", plan2)
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    plan = _plan_for(cworld)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(cw_lock.Refused, match=f"{X}.*2025-03-11.*2025-03-12"):
        _run_at(post, out, pd.Timestamp("2025-03-21"), plan, splits={})
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    res = _run_at(post, out, pd.Timestamp("2025-03-21"), plan, splits=_split_decl(X, Z, 4))
    assert [x["date"] for x in res] == ["2025-03-12", "2025-03-21"] and res[0]["late"]
    s = json.loads((out / "session_2025-03-12.json").read_text())
    assert s["raw_closes"]["raw_close"][X] == pytest.approx(cworld.prices.close.at[R, X], rel=1e-12)


def test_f3_the_splits_file_is_validated_and_append_only(tmp_path):
    e = {"ticker": "NVDA", "effective": "2027-01-15", "ratio": 4, "kind": "split", "source": "test",
         "declared_utc": "2027-01-16T21:00:00Z"}
    f = tmp_path / "splits.json"
    f.write_text(json.dumps({"splits": [e], "retractions": []}))
    assert cw_paper.load_splits(f) == {"NVDA": [{"effective": pd.Timestamp("2027-01-15"), "ratio": 4.0, "kind": "split"}]}
    later = {"declared_utc": "2027-01-17T21:00:00Z"}
    f.write_text(json.dumps({"splits": [e], "retractions": [{**e, **later, "reason": "wrong date"}]}))
    assert cw_paper.load_splits(f) == {}
    noops = []
    f.write_text(json.dumps({"splits": [e, e], "retractions": []}))         # a line repeated: a reported no-op (V3-3)
    assert cw_paper.load_splits(f, report=noops) == {"NVDA": [{"effective": pd.Timestamp("2027-01-15"), "ratio": 4.0,
                                                                "kind": "split"}]} and len(noops) == 1
    for bad in ({"splits": [{**e, "kind": "merger"}]}, {"splits": [{**e, "ratio": -1}]},
                {"splits": [{k: v for k, v in e.items() if k != "source"}]},
                {"splits": [{k: v for k, v in e.items() if k != "declared_utc"}]},
                {"splits": [e], "retractions": [{**e, "reason": "same time"}]},          # a tie: no order
                {"splits": [], "retractions": [{**e, "reason": "x"}]}):
        f.write_text(json.dumps(bad))
        with pytest.raises(cw_lock.Refused):
            cw_paper.load_splits(f)
    a = {"splits": [], "retractions": []}
    b = {"splits": [e], "retractions": []}
    ok = _git_history(tmp_path / "ok", [a, b])
    g = ok.parent / "trading_long_cw_splits.json"
    ok.rename(g)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit", "-qam",
                    "x"], cwd=tmp_path / "ok", capture_output=True)
    for name, versions in (("good", [a, b]), ("bad", [a, b, a])):
        repo = tmp_path / name
        repo.mkdir()
        gg = lambda *x: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                                        "commit.gpgsign=false", *x], cwd=repo, check=True, capture_output=True)
        gg("init", "-q")
        path = repo / "config" / "trading_long_cw_splits.json"
        path.parent.mkdir()
        for k, v in enumerate(versions):
            path.write_text(json.dumps(v))
            gg("add", "-A")
            gg("commit", "-q", "-m", f"v{k}")
        if name == "good":
            cw_read.check_splits_history(path, root=repo)
            path.write_text(json.dumps({"splits": [], "retractions": []}))       # an uncommitted rewrite
            with pytest.raises(cw_lock.Refused, match="working copy"):
                cw_paper.check_history(path, ("splits", "retractions"), root=repo, worktree=True)
        else:
            with pytest.raises(cw_lock.Refused, match="append-only"):
                cw_read.check_splits_history(path, root=repo)


def test_g3_a_run_with_nothing_pending_writes_nothing(cworld, tmp_path):
    """G (F4): a run before the first session's close (nothing pending) writes nothing, not even the pin, and an idle
    run on a record leaves it byte-identical."""
    plan = _plan_for(cworld, track_from="2025-01-03")
    out = tmp_path / "idle"
    assert _run_at(cworld, out, pd.Timestamp("2025-01-02"), plan) == [] and not out.exists()
    _run_at(cworld, out, pd.Timestamp("2025-01-06"), plan)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert _run_at(cworld, out, pd.Timestamp("2025-01-06"), plan, minutes=90) == []
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


# ------------------------------------------------------------------------------------------ round-4 review fixes

def _nyse_year(y):
    """NYSE's closures and early closes of year ``y`` by the exchange's standing rules, as YYYY-MM-DD strings: New
    Year's Day (not observed when it falls on a Saturday), Martin Luther King Jr. Day, Washington's Birthday, Good
    Friday, Memorial Day, Juneteenth, Independence Day, Labor Day, Thanksgiving and Christmas, a Saturday holiday
    observed the Friday before and a Sunday one the Monday after; early closes on July 3 and on Christmas Eve when each
    falls Monday to Thursday, and on the day after Thanksgiving. They give the 2023-2028 tables' rows (checked in
    test_vd4_3_the_extension_is_year_agnostic) and the rows an operational extension adds."""
    def nth(month, weekday, n):
        d = date(y, month, 1) + timedelta((weekday - date(y, month, 1).weekday()) % 7)
        if n > 0:
            return d + timedelta(7 * (n - 1))
        while (d + timedelta(7)).month == month:
            d += timedelta(7)
        return d

    def observed(d):
        return d - timedelta(1) if d.weekday() == 5 else d + timedelta(1) if d.weekday() == 6 else d
    a, b, c = y % 19, y // 100, y % 100                  # Easter (anonymous Gregorian algorithm)
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    m7 = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    k = (a + 11 * h + 22 * m7) // 451
    easter = date(y, (h + m7 - 7 * k + 114) // 31, (h + m7 - 7 * k + 114) % 31 + 1)
    hol = [] if date(y, 1, 1).weekday() == 5 else [observed(date(y, 1, 1))]
    hol += [nth(1, 0, 3), nth(2, 0, 3), easter - timedelta(2), nth(5, 0, -1), observed(date(y, 6, 19)),
            observed(date(y, 7, 4)), nth(9, 0, 1), nth(11, 3, 4), observed(date(y, 12, 25))]
    half = [d for d in (date(y, 7, 3), nth(11, 3, 4) + timedelta(1), date(y, 12, 24))
            if d.weekday() <= 4 and (d.month == 11 or d.weekday() <= 3)]
    return [str(d) for d in sorted(hol)], [str(d) for d in half]


def _table_rows(text, name):
    """The YYYY-MM-DD strings of the literal table ``name`` in a module's source."""
    for n in ast.parse(text).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name:
            return [x.value for x in ast.walk(n.value) if isinstance(x, ast.Constant) and isinstance(x.value, str)]
    raise AssertionError(name)


def _extend_tables(src, extra=b""):
    """An operational re-lock's change (CW.md 10.8, the first builder's record item 1) in a copy of src/fearsignal: the
    year after the tables' last year (read from the copy's NYSE_HOLIDAYS, never a fixed year: review finding VD4-3)
    added to calendar.NYSE_HOLIDAYS and forecast.HALF_DAYS by NYSE's rules (``_nyse_year``), HALF_DAYS_COVER_THROUGH
    moved to that year's last day (TABLES_FROM untouched), and the years in the docstring and the comment that
    describe the tables. Returns (the year, its closures, its early closes)."""
    cal, fc = src / "trading" / "calendar.py", src / "forecast.py"
    t, f = cal.read_text(), fc.read_text()
    last = max(int(x[:4]) for x in _table_rows(t, "NYSE_HOLIDAYS"))
    y = last + 1
    hol, half = _nyse_year(y)
    q = lambda ds: ", ".join(f'"{d}"' for d in ds)
    i = t.index("])", t.index("NYSE_HOLIDAYS = pd.to_datetime(["))
    t = (t[:i] + f"    # {y}\n    {q(hol[:6])},\n" + (f"    {q(hol[6:])},\n" if hol[6:] else "") + t[i:]) \
        .replace(f"will not open, 2023-{last}:", f"will not open, 2023-{y}:", 1)
    i = f.index("])", f.index("HALF_DAYS = pd.to_datetime(["))
    f = (f[:i] + f",\n                            # {y}\n                            {q(half)}" + f[i:])
    f = re.sub(r'HALF_DAYS_COVER_THROUGH = pd\.Timestamp\("\d{4}-12-31"\)',
               f'HALF_DAYS_COVER_THROUGH = pd.Timestamp("{y}-12-31")', f, count=1) \
        .replace(f"sessions, 2023-{last}.", f"sessions, 2023-{y}.", 1)
    cal.write_text(t)
    fc.write_text(f)
    assert [x for x in _table_rows(t, "NYSE_HOLIDAYS") if x.startswith(f"{y}-")] == hol
    assert [x for x in _table_rows(f, "HALF_DAYS") if x.startswith(f"{y}-")] == half
    assert _table_rows(f, "HALF_DAYS_COVER_THROUGH") == [f"{y}-12-31"]
    return y, hol, half


def _seed_locked(repo):
    """Copies of the files the lock records (LOCKED and CONFIG_LOCKED) in ``repo``, byte for byte: a lock of the files
    on disk (``_lock_doc``) is then one HEAD holds once they are committed (cw_lock.check_committed, review finding
    A-1)."""
    for f in cw_lock.LOCKED + cw_lock.CONFIG_LOCKED:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cw_lock.ROOT / f, repo / f)


def _lock_repo(tmp_path):
    """A real git repository with a copy of src/fearsignal and of the locked files (``_seed_locked``); ``relock``
    commits src, then a lock of it (with its src_fearsignal_tree), and returns the src hash."""
    repo = tmp_path / "repo"
    src = repo / "src" / "fearsignal"
    shutil.copytree(cw_lock.SRC, src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _seed_locked(repo)
    g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                                   *a], cwd=repo, check=True, capture_output=True)
    g("init", "-q")

    def relock(msg):
        g("add", "-A")
        g("commit", "-q", "--allow-empty", "-m", f"src: {msg}")
        h = cw_lock.src_sha256(src)
        tree = cw_lock.git("rev-parse", "HEAD:src/fearsignal", cwd=repo).strip()
        (repo / "config" / "trading_long_cw_lock.json").write_text(json.dumps({**_lock_doc(h), "src_fearsignal_tree": tree}))
        g("add", "-A")
        g("commit", "-q", "-m", f"lock: {msg}")
        return h
    return repo, src, relock


def _set_src(paper, h, first=None, last=None, key="src_fearsignal"):
    """The session files from ``first`` through ``last`` record ``h`` as their ``key`` code hash."""
    for p in sorted(paper.glob("session_*.json")):
        d = pd.Timestamp(p.name[8:18])
        if (first is None or d >= pd.Timestamp(first)) and (last is None or d <= pd.Timestamp(last)):
            doc = json.loads(p.read_text())
            doc["code_sha256"][key] = h
            p.write_text(json.dumps(doc))


@pytest.fixture(scope="module")
def relock_case():
    w = _world(seed=1, end="2026-03-31")
    smp = cw_read.sample(countable_after="2024-03-01T00:00:00Z")
    return w, smp, smp["sessions"][380]


def test_a4_the_read_takes_an_operational_relock_under_the_new_and_the_old_lock(relock_case, tmp_path, monkeypatch):
    """V3-1: in a real git repository, the calendar tables are extended mid-sample and the lock replaced. The record
    split between the two src hashes passes under the new lock (the earlier code found in the first lock commit) and,
    after the tables are reverted and the lock replaced again, under the old one (the later code found in the second
    lock commit); the result lists each operational re-lock: the hashes, its sessions and the tables changed."""
    w, smp, M = relock_case
    repo, src, relock = _lock_repo(tmp_path)
    monkeypatch.setattr(cw_lock, "SRC", src)
    old = {p: (src / p).read_bytes() for p in ("trading/calendar.py", "forecast.py")}
    h0 = relock("first")
    paper = _record(w, tmp_path / "paper", "2024-02-01", smp["last"])           # every session on h0
    _extend_tables(src)
    h1 = relock("the next year's tables")
    _set_src(paper, h1, M)
    S, L, Mp = str(smp["cohorts"][0].date()), str(smp["last"].date()), str(smp["sessions"][379].date())
    tables = {"forecast.py": ["HALF_DAYS", "HALF_DAYS_COVER_THROUGH"], "trading/calendar.py": ["NYSE_HOLIDAYS"]}
    tc = cw_read.tracker_code(paper, smp, _lock_doc(h1), root=repo)
    assert [(x["src_fearsignal"], x["to"], x["first"], x["last"], x["changed"]) for x in tc["operational_relocks"]] == \
        [(h0, h1, S, Mp, tables)]
    assert [(x["value"], x["last"]) for x in tc["src_fearsignal"]] == [(h0, Mp), (h1, L)]
    for p, b in old.items():                                                   # the old lock again
        (src / p).write_bytes(b)
    assert relock("the tables reverted") == h0
    tc = cw_read.tracker_code(paper, smp, _lock_doc(h0), root=repo)
    assert [(x["src_fearsignal"], x["to"], x["first"], x["last"], x["changed"]) for x in tc["operational_relocks"]] == \
        [(h1, h0, str(M.date()), L, tables)]


def test_a4_only_the_calendar_tables_are_operational(relock_case, tmp_path, monkeypatch):
    """V3-1: the re-lock with any other change refuses the read, naming the hash and the files (a signals.py change, a
    calendar function's change, a table made a computed value, a top-level statement added to forecast.py, a file
    added); and so does a table row that is not a real date written YYYY-MM-DD, or a table out of order (VD4-2:
    "now", "today", "NaT", a time-zone row, two rows swapped, a row twice); docstring and comment changes pass; a hash
    that no committed lock records refuses; a session after the sample's last is not checked. The year extended is
    the one after the tables' last (VD4-3)."""
    w, smp, M = relock_case
    repo, src, relock = _lock_repo(tmp_path)
    monkeypatch.setattr(cw_lock, "SRC", src)
    old = cw_lock.src_contents(src)
    y = max(int(x[:4]) for x in _table_rows((src / "trading" / "calendar.py").read_text(), "NYSE_HOLIDAYS")) + 1
    hol, half = _nyse_year(y)
    h0 = relock("first")
    paper = _record(w, tmp_path / "paper", "2024-02-01", smp["last"])
    S, Mp = str(smp["cohorts"][0].date()), str(smp["sessions"][379].date())

    def restore():
        for p in set(cw_lock.src_contents(src)) - set(old):
            (src / p).unlink()
        for p, b in old.items():
            (src / p).write_bytes(b)

    def edit(p, a, b):
        f = src / p
        x = f.read_bytes()
        assert a in x
        f.write_bytes(x.replace(a, b, 1))
    cases = [("trading/signals.py", lambda: edit("trading/signals.py", b"20e6", b"30e6")),
             ("trading/calendar.py", lambda: edit("trading/calendar.py", b"HALF_DAYS), 13, 16)", b"HALF_DAYS), 13, 17)")),
             ("forecast.py", lambda: edit("forecast.py", f'pd.Timestamp("{y}-12-31")'.encode(),
                                          f'pd.Timestamp("{y}-12-31") + pd.Timedelta(days=1)'.encode())),
             ("trading/calendar.py", lambda: edit("trading/calendar.py", f'    "{hol[0]}",'.encode(),
                                                  f'    *["{hol[0]}"],'.encode())),
             ("forecast.py", lambda: (src / "forecast.py").write_bytes((src / "forecast.py").read_bytes() + b"EXTRA = 1\n")),
             ("trading/extra.py", lambda: (src / "trading" / "extra.py").write_text("X = 1\n")),
             # VD4-2: strings that are not dates written YYYY-MM-DD, and tables out of order
             ("forecast.py", lambda: edit("forecast.py", f'pd.Timestamp("{y}-12-31")'.encode(), b'pd.Timestamp("now")')),
             ("trading/calendar.py", lambda: edit("trading/calendar.py", f'    "{hol[0]}",'.encode(),
                                                  f'    "{hol[0]}", "today",'.encode())),
             ("forecast.py", lambda: edit("forecast.py", f'pd.Timestamp("{y}-12-31")'.encode(), b'pd.Timestamp("NaT")')),
             ("forecast.py", lambda: edit("forecast.py", f'"{half[-1]}"'.encode(), f'"{half[-1]}T00:00:00+14:00"'.encode())),
             ("trading/calendar.py", lambda: edit("trading/calendar.py", f'"{hol[0]}", "{hol[1]}"'.encode(),
                                                  f'"{hol[1]}", "{hol[0]}"'.encode())),
             ("trading/calendar.py", lambda: edit("trading/calendar.py", f'"{hol[0]}",'.encode(),
                                                  f'"{hol[0]}", "{hol[0]}",'.encode()))]
    for n, (bad, change) in enumerate(cases):
        restore()
        _extend_tables(src)
        change()
        h = relock(f"case {n}")
        _set_src(paper, h, M)
        with pytest.raises(cw_lock.Refused, match=rf"'{h0}': {{'sessions': \('{S}', '{Mp}', 381\), 'files': \['{bad}'\]}}"
                                                  r".*operational re-lock \(CW.md's first builder's record, item 1"):
            cw_read.tracker_code(paper, smp, _lock_doc(h), root=repo)
    restore()                                                    # docstrings and comments are not code
    assert _extend_tables(src) == (y, hol, half)
    edit("trading/calendar.py", f"# {y}\n".encode(), f"# {y} (NYSE, checked 2027-02-01)\n".encode())
    edit("forecast.py", b"# live code refuses dates beyond this", f"# live code refuses dates beyond this ({y})".encode())
    h = relock("comments")
    _set_src(paper, h, M)
    assert [x["src_fearsignal"] for x in cw_read.tracker_code(paper, smp, _lock_doc(h), root=repo)["operational_relocks"]] == [h0]
    restore()                                                    # recorded code that no committed lock records
    assert cw_lock.src_sha256(src) == h0
    _set_src(paper, h0)
    _set_src(paper, "f" * 64, M)
    with pytest.raises(cw_lock.Refused, match=f"'{'f' * 64}'.*no committed revision of the lock records this hash"):
        cw_read.tracker_code(paper, smp, _lock_doc(h0), root=repo)
    _set_src(paper, h0)                                          # after the sample's last session: not checked
    nxt = livecal.next_session(smp["last"])
    doc = json.loads((paper / f"session_{smp['last'].date()}.json").read_text())
    doc.update(date=str(nxt.date()), code_sha256={**doc["code_sha256"], "src_fearsignal": "0" * 64, "cw.py": "0" * 64})
    (paper / f"session_{nxt.date()}.json").write_text(json.dumps(doc))
    assert cw_read.tracker_code(paper, smp, _lock_doc(h0), root=repo)["operational_relocks"] == []


def test_a4_table_changes_of_the_next_years_extension(tmp_path):
    """The next year's extension (2029 on the 2028 tables) changes the three tables only (TABLES_FROM untouched); the
    module docstring and comments are not compared."""
    src = _src_copy(tmp_path)
    old = cw_lock.src_contents(src)
    _extend_tables(src)
    beyond, changed = cw_lock.table_changes(old, cw_lock.src_contents(src))
    assert beyond == [] and changed == {"forecast.py": ["HALF_DAYS", "HALF_DAYS_COVER_THROUGH"],
                                        "trading/calendar.py": ["NYSE_HOLIDAYS"]}
    assert cw_lock.table_changes(old, old) == ([], {})


# B4 (V3C-1): the read's files whole, the tracker's refusal on a damaged one, the torn-tail rule

def test_b4_a_kill_while_the_read_writes_its_result_leaves_no_result_file(tmp_path, monkeypatch):
    """V3C-1: the read writes its result and the copy whole (temporary file, fsync, exclusive link), so a kill while
    it writes them leaves no read_*.json (at most a .tmp-* that no reader matches): the tracker's readers of the
    reads are unaffected, and the rerun with --rerun-reason writes one complete result. A torn marker line left by a
    kill is replaced by the next record, which notes it. V4C-3: each rerun names the leftover temporaries in its start
    record and the run log and removes them, so none remains after the rerun; git ignores them."""
    w = _consistent(_world(seed=1, end="2026-03-31"))    # synthetic sessions only
    pro = tmp_path / "pro"
    for k, v in (("OUT", pro), ("RUNLOG", pro / "RUNLOG.md"), ("MARKER", tmp_path / "marker.jsonl"),
                 ("COPIES", tmp_path / "copies"), ("N_PLACEBO", 20)):
        monkeypatch.setattr(cw_read, k, v)
    monkeypatch.setattr(cw_paper, "READS", pro)
    dev = tmp_path / "dev_events.csv"
    pd.DataFrame({"entry": pd.bdate_range("2024-01-03", periods=40, freq="W-WED"),
                  "excess_net": np.linspace(-0.05, 0.06, 40)}).to_csv(dev, index=False)
    monkeypatch.setattr(cw_read, "DEV_EVENTS", dev)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    paper = _record(w, tmp_path / "paper", smp["cohorts"][0], smp["last"])
    at = lambda h: livecal.close_utc(smp["last"]) + pd.Timedelta(hours=h)

    class Kill(BaseException):
        pass

    real_open, real_link = open, cw_paper.os.link

    def torn_open(file, mode="r", *a, **k):            # the temporary of the result: half its bytes, then the kill
        fh = real_open(file, mode, *a, **k)
        if Path(file).name.startswith(cw_paper.TMP_PREFIX + "read_") and "x" in mode:
            class Torn:
                def __enter__(self):
                    return self

                def __exit__(self, *e):
                    fh.close()

                def write(self, b):
                    fh.write(b[:len(b) // 2])
                    fh.flush()
                    raise Kill("torn temporary")
            return Torn()
        return fh

    def dying_link(src, dst, *a, **k):                   # the whole temporary, killed before its link
        if Path(dst).name.startswith("read_"):
            raise Kill("before the link")
        return real_link(src, dst, *a, **k)

    kills = (("torn temporary", lambda: monkeypatch.setattr(cw_paper, "open", torn_open, raising=False)),
             ("before the link", lambda: monkeypatch.setattr(cw_paper.os, "link", dying_link)))
    for n, (what, arm) in enumerate(kills):
        arm()
        with pytest.raises(Kill, match=what):
            cw_read.read(rerun_reason="rerun after a kill" if n else None, now=at(2 + n), data=w,
                         countable_after=ca, verify=False, paper=paper)
        monkeypatch.setattr(cw_paper, "open", real_open, raising=False)
        monkeypatch.setattr(cw_paper.os, "link", real_link)
        assert [q.name for d in (pro, tmp_path / "copies") if d.exists() for q in d.glob("read_*.json")] == []
        assert cw_paper.stopped(paper) is None and cw_paper.tier_in_force(smp["last"] + pd.Timedelta(days=7)) == {"tier": 0}
    (pro / f"{cw_paper.TMP_PREFIX}read_20990101T000000Z.json.1.x").write_text("{")   # what a SIGKILL leaves: ignored
    assert cw_paper.stopped(paper) is None and cw_paper.tier_in_force(smp["last"] + pd.Timedelta(days=7)) == {"tier": 0}
    with open(tmp_path / "marker.jsonl", "ab") as fh:     # a kill while a marker line was appended
        fh.write(b'{"kind": "sta')
    with open(pro / "RUNLOG.md", "ab") as fh:
        fh.write(b"- 2026-0")
    doc = cw_read.read(rerun_reason="rerun after two kills", now=at(4), data=w, countable_after=ca, verify=False,
                       paper=paper)
    outs = list(pro.glob("read_*.json"))
    marks = [json.loads(x) for x in (tmp_path / "marker.jsonl").read_text().splitlines()]
    assert [m["kind"] for m in marks] == ["start", "start", "start", "complete"] and len(outs) == 1
    assert marks[2]["replaces_torn_line"]["bytes"] == len(b'{"kind": "sta') and "replaces_torn_line" not in marks[3]
    log = (pro / "RUNLOG.md").read_text()
    assert log.endswith("\n") and "replaces a torn line: 8 bytes" in log and "- 2026-0-" not in log
    assert (tmp_path / "copies" / outs[0].name).read_bytes() == outs[0].read_bytes()
    assert marks[-1]["sha256"] == cw_lock.sha256(outs[0]) and json.loads(outs[0].read_text())["decision"] == doc["decision"]
    want = 1 if doc["decision"]["tier"] == 1 else 0
    assert cw_paper.tier_in_force(smp["last"] + pd.Timedelta(days=7))["tier"] == want
    # V4C-3: the torn temporary of the first kill, named by the second read's start record; the one a SIGKILL left,
    # by the third's; each removed, so no .tmp-* remains, and git ignores any under outputs/trading/long/CW/
    rm = [[Path(x["file"]).name for x in m["removed_temporaries"]] for m in marks if m["kind"] == "start"]
    assert rm[0] == [] and len(rm[1]) == 1 and rm[1][0].startswith(cw_paper.TMP_PREFIX + "read_")
    assert rm[2] == [f"{cw_paper.TMP_PREFIX}read_20990101T000000Z.json.1.x"]
    assert marks[2]["removed_temporaries"][0] | {"file": None} == {"file": None, "bytes": 1,
                                                                   "sha256": hashlib.sha256(b"{").hexdigest()}
    assert log.count("removed leftover temporaries of a killed read") == 2
    assert not [q for d in (pro, tmp_path / "copies") for q in d.glob(cw_paper.TMP_PREFIX + "*")]
    for rel in ("outputs/trading/long/CW/prospective/.tmp-read_20990101T000000Z.json.1.x",
                "outputs/trading/long/CW/paper/.tmp-session_2026-12-07.json.1.x"):
        assert subprocess.run(["git", "check-ignore", "-q", rel], cwd=cw_lock.ROOT).returncode == 0, rel


@pytest.mark.parametrize("bad", ["empty", "half", "not_an_object"])
def test_b4_a_damaged_read_file_is_a_declared_refusal_writing_nothing(cworld, crash_base, tmp_path, monkeypatch, bad):
    """V3C-1: a read_*.json that is empty or not a complete JSON object (never a result) refuses every tracker run,
    the dry run too, naming the file and the operator's step, and writes nothing, even beside the rerun's complete
    result; moved aside, the tracker runs the session."""
    plan, ctrl, base = crash_base
    pro = tmp_path / "pro"
    pro.mkdir()
    monkeypatch.setattr(cw_paper, "READS", pro)
    good = json.dumps({"consequence": {"tier": 0, "outcome": "inconclusive", "tracker": "continues"},
                       "completed_utc": "2025-04-04T02:00:00Z", "IR_post": {"IR_post": 0.0}}, indent=1) + "\n"
    damaged = {"empty": b"", "half": good.encode()[:len(good) // 2], "not_an_object": b"[]\n"}[bad]
    (pro / "read_20250404T010000Z.json").write_bytes(damaged)
    (pro / "read_20250404T020000Z.json").write_text(good)       # the rerun's complete result
    out = _copy(base, tmp_path / "out")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    for kw in ({}, {"dry_run": True}):
        with pytest.raises(cw_lock.Refused, match=r"read_20250404T010000Z\.json is empty or not a complete read result"):
            _run_at(cworld, out, pd.Timestamp(ROLL), plan, minutes=31, **kw)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    (pro / "read_20250404T020000Z.json").rename(pro / "read_20250404T000000Z.json")   # the damaged one is now the latest
    with pytest.raises(cw_lock.Refused, match="--rerun-reason"):
        cw_paper.tier_in_force(ROLL)
    (pro / "read_20250404T010000Z.json").rename(pro / ".partial-read_20250404T010000Z.json")
    assert [r["date"] for r in _run_at(cworld, out, pd.Timestamp(ROLL), plan, minutes=31)] == [ROLL]


# C4 (V3-2, V3C-2, V3C-3): an incomplete session's rows are provisional, cut (recorded first) and replaced

def _snapshot(out):
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("case", ["v12_fill", "ticket_not_reproduced"])
def test_c4_a_rerun_on_changed_data_replaces_the_partial_runs_rows(cworld, crash_base, tmp_path, monkeypatch, case):
    """V3-2 (the v12 case): a crash after the fills append on 2025-04-07, then a rerun on revised data in which a name
    the partial run filled 'entered' has no open at 04-07; or a crash on the roll day after the tickets append, then a
    rerun on data that no longer selects a name the partial run issued. The partial run's rows are cut (recorded,
    their bytes saved) and the rerun's written: the record equals a clean run's on the revised data, positions and
    marks included."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    clean = _copy(base, tmp_path / "clean")
    if case == "v12_fill":
        D = "2025-04-07"
        for o in (out, clean):
            _replay(cworld, o, ROLL, ROLL, plan)
        _kill_append(monkeypatch, "marks")
        with pytest.raises(OSError):
            _replay(cworld, out, D, D, plan)
        X = next(f for f in cw_paper.read_rows(out, "fills") if f["data_through"] == D and f["status"] == "entered")["ticker"]
        p = cworld.prices
        ao = p.adj_open.copy()
        ao.loc[pd.Timestamp(D), X] = np.nan
        w2 = cw_paper.Data(cworld.rf, engine.Prices(ao, p.adj_close, p.dollar_volume, p.close, p.volume), cworld.source)
        gone = f"F:CW1:{ROLL}:{X}" if f"F:CW1:{ROLL}:{X}" in _ids(cw_paper.read_rows(out, "fills"), D) else None
    else:
        D = ROLL
        _kill_append(monkeypatch, "fills")
        with pytest.raises(OSError):
            _replay(cworld, out, D, D, plan)
        sel = cw.Rule(cworld.rf, cworld.prices).selected("CW1").loc[ROLL]
        for X in sel.index[sel.to_numpy(bool)]:
            w2 = _revised(cworld, X, "2024-09-30", 1.5)
            if not cw.Rule(w2.rf, w2.prices).selected("CW1").loc[ROLL, X]:
                break
        else:
            pytest.skip("no revision drops a selected name")
        gone = next(i for i in _ids(cw_paper.read_rows(out, "tickets"), D) if f":{X}:" in i and i.startswith("T:CW1"))
    assert not [q for q in cw_paper.positions(out, plan) if q.ticker == X and str(q.entry.date()) == D]   # provisional
    _replay(w2, out, D, "2025-04-08", plan)                  # the rerun, then the next session
    _replay(w2, clean, D, "2025-04-08", plan)                # no crash, the same data
    rep = _same_record(out, clean)
    assert all(r["kind"] == "cut" and r["session"] == D for r in rep)
    cut_ids = [i for r in rep for i in r["ids"]]
    if gone:
        assert gone in cut_ids
    fx = [(f["status"], f["reason"]) for f in cw_paper.read_rows(out, "fills") if f["ticker"] == X and f["data_through"] == D]
    assert fx == [(f["status"], f["reason"]) for f in cw_paper.read_rows(clean, "fills") if f["ticker"] == X and f["data_through"] == D]
    assert sorted(q.ticket_id for q in cw_paper.positions(out, plan)) == sorted(q.ticket_id for q in cw_paper.positions(clean, plan))


def test_c4_a_rerun_after_the_next_open_flags_every_row_late(cworld, crash_base, tmp_path, monkeypatch):
    """V3C-2: the partial run of the roll day wrote its divergences and tickets on time; the rerun runs after the next
    open. Every row of the session is the rerun's, flagged late like the session file (none of the partial run's
    on-time rows stays), and the record equals a clean run's at the same late clock."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    _kill_append(monkeypatch, "fills")
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    assert [t["late"] for t in cw_paper.read_rows(out, "tickets") if t["data_through"] == ROLL] and \
        not any(t["late"] for t in cw_paper.read_rows(out, "tickets") if t["data_through"] == ROLL)
    partial = sorted(f"{n}.jsonl" for n in cw_paper.FILES
                     if any(r.get("data_through") == ROLL for r in cw_paper.read_rows(out, n)))
    assert "tickets.jsonl" in partial
    late = 66 * 60                                           # Monday 14:00 UTC: after 04-07's open, its bars not final
    assert [r["date"] for r in _run_at(cworld, out, pd.Timestamp(ROLL), plan, minutes=late)] == [ROLL]
    ctl = _copy(base, tmp_path / "ctl")
    _run_at(cworld, ctl, pd.Timestamp(ROLL), plan, minutes=late)
    rep = _same_record(out, ctl)
    assert json.loads((out / f"session_{ROLL}.json").read_text())["late"]
    rows = [r for n in cw_paper.FILES for r in cw_paper.read_rows(out, n) if r.get("data_through") == ROLL]
    assert rows and all(r["late"] for r in rows)
    assert sorted(r["file"] for r in rep) == partial


@pytest.mark.parametrize("where", ["after_saving_the_bytes", "inside_the_record", "after_the_record"])
def test_c4_a_kill_inside_the_repair_is_repaired_by_the_rerun(cworld, crash_base, tmp_path, monkeypatch, where):
    """Double kills: a crash after the tickets append on the roll day, then the rerun killed inside the repair (after
    the cut bytes are saved, while the record is written: a torn line in crash_repairs.jsonl, or after the record,
    before the cut). The next rerun completes: one record per cut, a torn record replaced first (a torn_record record
    that notes it), the saved bytes kept, and the record equal to a clean run's."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    _kill_append(monkeypatch, "fills")
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    partial = sorted(f"{n}.jsonl" for n in cw_paper.FILES
                     if any(r.get("data_through") == ROLL for r in cw_paper.read_rows(out, n)))
    real = cw_paper._record_repair

    class Kill(BaseException):
        pass

    def dying(o, rec):
        if where == "inside_the_record":
            line = cw_paper._lines([rec])
            with open(o / "crash_repairs.jsonl", "ab") as fh:
                fh.write(line[:len(line) // 2])
        elif where == "after_the_record":
            real(o, rec)
        raise Kill(where)
    monkeypatch.setattr(cw_paper, "_record_repair", dying)
    with pytest.raises(Kill):
        _replay(cworld, out, ROLL, ROLL, plan)
    monkeypatch.setattr(cw_paper, "_record_repair", real)
    assert cw_paper.final_rows(out, "tickets") == [t for t in cw_paper.read_rows(base, "tickets")]
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    rep = _same_record(out, ctrl)
    assert sorted(r["file"] for r in rep if r["kind"] == "cut") == partial and "tickets.jsonl" in partial
    assert [r["kind"] for r in rep if r.get("replaces_torn_record")] == \
        (["torn_record"] if where == "inside_the_record" else [])


def test_c4_a_triple_kill_and_a_second_tear_at_the_same_offset(cworld, crash_base, tmp_path, monkeypatch):
    """Three kills on the roll day: tickets.jsonl torn after 7 bytes; the rerun tears it again at the same offset
    after 11 bytes (other bytes: a second record, not deduplicated away); the next rerun dies while it writes its first
    record (a torn line in crash_repairs.jsonl). The last rerun completes: every cut recorded once, with distinct ids
    for the two tears, and the session file lists every repair of the session, the earlier partial reruns' included."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    size = (out / "tickets.jsonl").stat().st_size
    _kill_append(monkeypatch, "tickets", 7)
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    _kill_append(monkeypatch, "tickets", 11)
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    _kill_append(monkeypatch, "tickets", 11)                # the same bytes again: the same cut, recorded once
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    real = cw_paper._record_repair

    def torn(o, rec):
        line = cw_paper._lines([rec])
        with open(o / "crash_repairs.jsonl", "ab") as fh:
            fh.write(line[:9])
        raise OSError("killed")
    monkeypatch.setattr(cw_paper, "_record_repair", torn)
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    monkeypatch.setattr(cw_paper, "_record_repair", real)
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    rep = _same_record(out, ctrl)
    tk = [(r["offset"], r["bytes"], r["torn_bytes"]) for r in rep if r.get("file") == "tickets.jsonl"]
    assert tk == [(size, 7, 7), (size, 11, 11)] and len({r["id"] for r in rep if r.get("file") == "tickets.jsonl"}) == 2
    assert [(r["kind"], r["replaces_torn_record"]["bytes"]) for r in rep if r.get("replaces_torn_record")] == \
        [("torn_record", 9)]
    assert json.loads((out / f"session_{ROLL}.json").read_text())["crash_repair"] == rep


def test_c4_a_row_of_the_record_after_the_provisional_rows_refuses(cworld, crash_base, tmp_path, monkeypatch):
    """A correction row (or a complete session's row) appended after a crash, between the incomplete session's rows
    and the rerun, refuses the rerun, naming the file and the offsets, and nothing is written: restore the file from
    a copy. correct() itself refuses while a session is incomplete."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    _kill_append(monkeypatch, "fills")
    with pytest.raises(OSError):
        _replay(cworld, out, ROLL, ROLL, plan)
    t0 = next(t for t in cw_paper.read_rows(out, "tickets") if t["data_through"] != ROLL)
    with pytest.raises(cw_lock.Refused, match="incomplete session's rows"):
        cw_paper.correct(out, "tickets", t0["id"], {"note": "x"}, "test", now=livecal.close_utc(ROLL))
    good = (out / "tickets.jsonl").read_bytes()
    first = good.index(b'"data_through": "' + ROLL.encode())
    start = good.rfind(b"\n", 0, first) + 1
    for row in ({"id": f"C:{t0['id']}:1", "corrects": t0["id"], "fields": {"note": "x"}, "reason": "test"},
                {**t0, "id": t0["id"] + ":copy"}):
        (out / "tickets.jsonl").write_bytes(good + cw_paper._lines([row]))
        before = _snapshot(out)
        for run in (lambda: _replay(cworld, out, ROLL, ROLL, plan),
                    lambda: _run_at(cworld, out, pd.Timestamp(ROLL), plan, minutes=31)):
            with pytest.raises(cw_lock.Refused, match=rf"tickets\.jsonl: rows that are part of the record lie after the "
                                                      rf"first provisional row .*at byte {start}\).*'offset': {len(good)}.*"
                                                      r"restore tickets\.jsonl from a copy"):
                run()
            assert _snapshot(out) == before
    (out / "tickets.jsonl").write_bytes(good)
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    _same_record(out, ctrl)


# D4 (V3-3): declarations replayed per key in declared_utc order

def test_d4_declarations_replay_declare_retract_and_declare_again(cworld, tmp_path, monkeypatch):
    """Per key in declared_utc order: a retraction ends a declaration, a key may be declared again after its
    retraction (whatever the file order), a declaration of what stands (a duplicate line too) is a reported no-op;
    a retraction of what does not stand, and a declaration and a retraction of one key at one time, refuse. The
    session file records the no-ops."""
    f = tmp_path / "exits.json"
    e1 = _ex("NVDA", "2027-03-01", declared_utc="2027-03-02T21:00:00Z")
    r1 = _ex("NVDA", "2027-03-01", declared_utc="2027-03-05T21:00:00Z")
    e2 = _ex("NVDA", "2027-03-01", declared_utc="2027-03-09T21:00:00Z")
    on, off = {"NVDA": pd.Timestamp("2027-03-01")}, {}
    for doc, want, n_noops in (({"exits": [e1]}, on, 0), ({"exits": [e1], "retractions": [r1]}, off, 0),
                               ({"exits": [e1, e2], "retractions": [r1]}, on, 0),
                               ({"exits": [e2, e1], "retractions": [r1]}, on, 0),
                               ({"exits": [e1, e1]}, on, 1), ({"exits": [e1, e2]}, on, 1),
                               ({"exits": [e1, e2], "retractions": [r1, {**r1, "declared_utc": "2027-03-10T21:00:00Z"}]},
                                off, 0)):
        f.write_text(json.dumps(doc))
        noops = []
        assert cw_paper.load_exits(f, report=noops) == want and len(noops) == n_noops, doc
    for doc, msg in (({"exits": [], "retractions": [r1]}, "does not stand"),
                     ({"exits": [e1], "retractions": [r1, r1]}, "does not stand"),
                     ({"exits": [e2], "retractions": [r1]}, "does not stand"),
                     ({"exits": [e1], "retractions": [{**r1, "declared_utc": e1["declared_utc"]}]}, "no order")):
        f.write_text(json.dumps(doc))
        with pytest.raises(cw_lock.Refused, match=msg):
            cw_paper.load_exits(f)
    s = {"ticker": "NVDA", "effective": "2027-01-15", "ratio": 4, "kind": "split", "source": "test",
         "declared_utc": "2027-01-16T21:00:00Z"}
    sf = tmp_path / "splits.json"
    sf.write_text(json.dumps({"splits": [s, s], "retractions": []}))      # a repeated line: a no-op
    monkeypatch.setattr(cw_paper, "SPLITS", sf)
    out = tmp_path / "paper"
    res = _run_at(cworld, out, pd.Timestamp("2025-01-03"), _plan_for(cworld), splits=None)
    assert [x["key"] for x in res[-1]["declarations"]["no_ops"]] == ["NVDA=2027-01-15=4=split"]
    assert res[-1]["inputs_sha256"]["splits_file"] == cw_lock.sha256(sf)


# E4 (V3-4, V3-5): the modules loaded and the files under src/fearsignal

def _refuses_everywhere(cworld, tmp_path, monkeypatch, msg):
    out = tmp_path / "paper_e"
    plan = _plan_for(cworld)
    monkeypatch.setattr(cw_paper, "live_data", lambda closed: pytest.fail("data loaded before the lock check"))
    monkeypatch.setattr(cw_paper, "dev_data", lambda: pytest.fail("data loaded before the lock check"))
    for kw in ({}, {"dry_run": True}):
        with pytest.raises(cw_lock.Refused, match=msg):
            _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan, **kw)
    for argv in (["--out", str(out)], ["--dry-run", "--out", str(out)],
                 ["--rehearse-dev", "2025-01-02", "2025-01-03", "--out", str(out)]):
        with pytest.raises(cw_lock.Refused, match=msg):
            cw_paper.main(argv)
    with pytest.raises(cw_lock.Refused, match=msg):
        cw_paper.rehearse("2025-01-02", "2025-01-03", out, "2025-01-01T00:00:00Z")
    assert not out.exists()


def test_e4_a_shadowing_cw_module_refuses_every_run(cworld, tmp_path, monkeypatch):
    """V3-4: a cw module loaded from research/live (a byte-identical copy: the files' hashes pass) refuses run, dry run,
    the command line and rehearse, writing nothing; research/trading/long is ahead of research/live on sys.path."""
    shadow = tmp_path / "research" / "live" / "cw.py"
    shadow.parent.mkdir(parents=True)
    shadow.write_bytes((cw_lock.ROOT / "research" / "trading" / "long" / "cw.py").read_bytes())
    m = type(sys)("cw")
    m.__file__ = str(shadow)
    monkeypatch.setitem(sys.modules, "cw", m)
    _refuses_everywhere(cworld, tmp_path, monkeypatch, r"modules loaded from outside the locked tree.*cw is loaded from "
                                                       r".*research/live/cw\.py")
    longp, livep = str(cw_lock.ROOT / "research" / "trading" / "long"), str(cw_lock.ROOT / "research" / "live")
    assert sys.path.index(longp) < sys.path.index(livep)


@pytest.mark.parametrize("foreign", ["trading/signals/__init__.pyc", "trading/signals.cpython-311-x86_64-linux-gnu.so"])
def test_e4_a_sourceless_package_or_an_extension_module_refuses_every_run(cworld, tmp_path, monkeypatch, foreign):
    """V3-5: a sourceless package (trading/signals/__init__.pyc, which Python imports ahead of signals.py) or an
    extension module beside the sources, in a copy of src/fearsignal and in the lock's hash (so the hash alone passes),
    refuses run, dry run, the command line and rehearse, writing nothing; so does a fearsignal module loaded from one."""
    src = _src_copy(tmp_path)
    f = src / foreign
    f.parent.mkdir(exist_ok=True)
    if foreign.endswith(".pyc"):
        import py_compile
        py_compile.compile(str(src / "trading" / "signals.py"), cfile=str(f), doraise=True)
    else:
        f.write_bytes(b"\x7fELF not really")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(_lock_doc(cw_lock.src_sha256(src))))
    monkeypatch.setattr(cw_lock, "LOCK", lock)
    monkeypatch.setattr(cw_lock, "SRC", src)
    monkeypatch.setattr(cw_lock, "imported_src", lambda: src.resolve())
    _refuses_everywhere(cworld, tmp_path, monkeypatch, rf"not \.py sources outside __pycache__/: \['{foreign}'\]")
    f.unlink()
    lock.write_text(json.dumps(_lock_doc(cw_lock.src_sha256(src))))
    real = cw_lock.fearsignal_origins
    monkeypatch.setattr(cw_lock, "fearsignal_origins", lambda: {**real(), "fearsignal.trading.signals": str(
        Path(sys.modules["fearsignal"].__file__).parent / foreign)})
    _refuses_everywhere(cworld, tmp_path, monkeypatch, r"fearsignal\.trading\.signals is loaded from .*not a \.py file")


# F4: the static config files in the lock; the declarations files recorded

def test_f4_the_static_config_files_are_locked_and_the_declarations_recorded(cworld, tmp_path, monkeypatch):
    """F, V4-3: the lock's config_files hold the two config files and the dev run's CW1 events (the read pools them);
    a changed, missing or partial entry refuses everywhere; session files record the declarations files' SHA-256."""
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(cw_lock, "LOCK", lock)
    good = _lock_doc()
    ev = "outputs/trading/long/CW/dev/events_CW1.csv"
    assert set(good["config_files"]) == {"config/frozen_v3.json", "config/trading_inputs.json", ev}
    assert good["config_files"][ev] == cw_lock.sha256(cw_read.DEV_EVENTS) and cw_read.DEV_EVENTS == cw_lock.ROOT / ev
    for bad, msg in (({**good, "config_files": {**good["config_files"], "config/frozen_v3.json": "0" * 64}},
                      r"static config files differ .*changed: \['config/frozen_v3\.json'\]"),
                     ({**good, "config_files": {**good["config_files"], ev: "0" * 64}},
                      r"static config files differ .*changed: \['outputs/trading/long/CW/dev/events_CW1\.csv'\]"),
                     ({k: v for k, v in good.items() if k != "config_files"}, "no config_files"),
                     ({**good, "config_files": {"config/frozen_v3.json": good["config_files"]["config/frozen_v3.json"]}},
                      r"not in the lock: \['config/trading_inputs\.json', 'outputs/trading/long/CW/dev/events_CW1\.csv'\]")):
        lock.write_text(json.dumps(bad))
        _refuses_everywhere(cworld, tmp_path, monkeypatch, msg)
    lock.write_text(json.dumps(good))
    monkeypatch.undo()
    res = _run_at(cworld, tmp_path / "paper", pd.Timestamp("2025-01-03"), _plan_for(cworld))
    ins = res[-1]["inputs_sha256"]
    assert ins["closures_file"] == cw_lock.sha256(livecal.CLOSURES) and {"exits_file", "splits_file"} <= set(ins)


# G4: one run at a time

def test_g4_a_second_run_while_one_holds_the_run_lock_refuses_writing_nothing(cworld, tmp_path, monkeypatch):
    """The tracker (run, dry run, the command line, rehearse) and the read refuse while another process holds the run
    lock, writing nothing; killing the holder (a crash) releases it."""
    lockf = tmp_path / "cw_run.lock"
    monkeypatch.setattr(cw_lock, "RUN_LOCK", lockf)
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl, os, sys, time\n"
                               "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\nfcntl.flock(fd, fcntl.LOCK_EX)\n"
                               "print('held', flush=True)\ntime.sleep(300)\n", str(lockf)], stdout=subprocess.PIPE, text=True)
    out = tmp_path / "paper"
    plan = _plan_for(cworld)
    try:
        assert holder.stdout.readline().strip() == "held"
        _refuses_everywhere(cworld, tmp_path, monkeypatch, "another CW run holds")
        for kw in ({}, {"dry_run": True}):
            with pytest.raises(cw_lock.Refused, match="another CW run holds"):
                _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan, **kw)
        with pytest.raises(cw_lock.Refused, match="another CW run holds.*the read wrote nothing"):
            cw_read.read(now=_iso("2029-01-02"), countable_after="2026-12-03T00:00:00Z", verify=False)
        assert not out.exists() and not cw_read.MARKER.exists()
    finally:
        holder.kill()
        holder.wait()
    monkeypatch.setattr(cw_paper, "live_data", cw_paper.live_data)
    assert [r["date"] for r in _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan)] == ["2025-01-02", "2025-01-03"]


# H4

def test_h4_late_raw_closes_and_the_undeclared_window(cworld, tmp_path):
    """V3C-4: a late session's re-based closes record raw_close, today_close, factor and declared only. V3-2: an
    undeclared re-scale's refusal states the accepted window and lists the name's standing declarations outside it."""
    S, Z, X, r, post = _split_case(cworld)
    plan = _plan_for(cworld)
    base = tmp_path / "base"
    _replay(cworld, base, "2025-01-02", "2025-03-04", plan)
    late = _copy(base, tmp_path / "late")
    outside = _split_decl(X, "2025-03-04", r)                  # effective on t_prev: outside the window
    with pytest.raises(cw_lock.Refused, match=rf"{X}.*'window': \['after 2025-03-04', 'on or before {Z.date()}'\], "
                                              rf"'standing_outside_window': \[{{'effective': '2025-03-04'"):
        _run_at(post, late, Z, plan, minutes=31, splits=outside)
    _run_at(post, late, Z, plan, minutes=31, splits=_split_decl(X, Z, r))
    s6 = json.loads((late / f"session_{S.date()}.json").read_text())
    assert set(s6["late_raw_closes"]["names"][X]) == {"raw_close", "today_close", "factor", "declared"}


def test_h4_the_rehearsal_removes_leftover_temporaries(cworld, tmp_path, monkeypatch):
    monkeypatch.setattr(cw_paper, "dev_data", lambda: cworld)
    out = tmp_path / "reh"
    (out / cw_paper.REPAIRS).mkdir(parents=True)
    (out / f"{cw_paper.TMP_PREFIX}session_2025-01-02.json.1.x").write_text("{")
    (out / cw_paper.REPAIRS / f"{cw_paper.TMP_PREFIX}x.bytes.1.x").write_text("x")
    res = cw_paper.rehearse("2025-01-02", "2025-01-03", out, "2025-01-01T00:00:00Z")
    assert res["sessions"] == 2 and (out / "session_2025-01-03.json").exists()
    assert not list(out.rglob(cw_paper.TMP_PREFIX + "*"))


# ------------------------------------------------------------------------------------------ round-5 review fixes

def _g(repo, *a, date=None) -> str:
    """git in ``repo`` as a test committer (``date``: the author and committer date)."""
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date} if date else None
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                          cwd=repo, check=True, capture_output=True, text=True, env=env).stdout


# VD4-1: the live tracker runs only on HEAD's committed lock

def test_vd4_1_the_live_tracker_runs_only_on_heads_committed_lock(cworld, tmp_path, monkeypatch):
    """VD4-1: in a real git repository, cw_lock.check_committed passes on HEAD's committed lock and refuses a lock
    written and not committed (the table edit committed first, as the procedure says), the same lock staged, an
    uncommitted rewrite of a committed lock, and a committed lock whose src hash no revision's tree hashes to; the
    tracker's live path (no plan), run and dry run, refuses through it before anything is written, and so does the
    command line, under the run lock and before the data load; the paths with a plan (the tests, the rehearsal)
    never call it."""
    repo, src, relock = _lock_repo(tmp_path)
    lockf = repo / cw_lock.LOCK_REL
    relock("first")
    assert cw_lock.check_committed(repo, lockf)["lock_commit"] == _g(repo, "rev-parse", "HEAD").strip()
    _extend_tables(src)
    _g(repo, "commit", "-qm", "src: the next year's tables", "--", "src/fearsignal")
    h1 = cw_lock.src_sha256(src)
    tree = cw_lock.git("rev-parse", "HEAD:src/fearsignal", cwd=repo).strip()
    lockf.write_text(json.dumps({**_lock_doc(h1), "src_fearsignal_tree": tree}))          # cw_lock.py --write
    with pytest.raises(cw_lock.Refused, match="not HEAD's committed lock.*commit the lock alone"):
        cw_lock.check_committed(repo, lockf)
    _g(repo, "add", cw_lock.LOCK_REL)
    with pytest.raises(cw_lock.Refused, match="not HEAD's committed lock"):
        cw_lock.check_committed(repo, lockf)
    _g(repo, "commit", "-qm", "lock: the next year's tables")
    assert cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h1
    lockf.write_text(json.dumps({**json.loads(lockf.read_text()), "made_utc": "2028-07-01T00:00:00Z"}))
    with pytest.raises(cw_lock.Refused, match="not HEAD's committed lock"):
        cw_lock.check_committed(repo, lockf)
    _g(repo, "checkout", "--", cw_lock.LOCK_REL)
    assert cw_lock.check_committed(repo, lockf)
    lockf.write_text(json.dumps({**json.loads(lockf.read_text()), "src_fearsignal_sha256": "f" * 64}))
    _g(repo, "commit", "-qam", "lock: a src hash its tree does not hash to")
    with pytest.raises(cw_lock.Refused, match="no committed revision .* records src/fearsignal ffffffffffff"):
        cw_lock.check_committed(repo, lockf)
    _g(repo, "revert", "--no-edit", "HEAD")
    assert cw_lock.check_committed(repo, lockf)
    # the tracker's live path: an uncommitted lock refuses run and dry run, writing nothing
    monkeypatch.setattr(cw_lock, "ROOT", repo)
    monkeypatch.setattr(cw_lock, "LOCK", lockf)
    monkeypatch.setattr(cw_lock, "check_files", lambda: {"lock_sha256": cw_lock.sha256(lockf)})   # test_f checks it
    monkeypatch.setattr(cw_paper, "check_history", lambda *a, **k: pytest.fail("reached the declarations' history check"))
    lockf.write_text(lockf.read_text() + "\n")
    out, D = tmp_path / "paper", pd.Timestamp("2025-01-03")
    for kw in ({}, {"dry_run": True}):
        with pytest.raises(cw_lock.Refused, match="not HEAD's committed lock"):
            cw_paper.run(cw_paper.cut(cworld, D), out, now=livecal.close_utc(D) + pd.Timedelta(minutes=45), **kw)
    assert not out.exists()
    # the command line: under the run lock, before the data load
    monkeypatch.setattr(cw_paper, "live_data", lambda closed: pytest.fail("data loaded before the committed-lock check"))
    for argv in (["--out", str(out)], ["--dry-run", "--out", str(out)]):
        with pytest.raises(cw_lock.Refused, match="not HEAD's committed lock"):
            cw_paper.main(argv)
    _g(repo, "checkout", "--", cw_lock.LOCK_REL)

    class Loaded(Exception):
        pass

    def loaded(closed):
        raise Loaded()
    monkeypatch.setattr(cw_paper, "live_data", loaded)
    for argv in (["--out", str(out)], ["--dry-run", "--out", str(out)]):
        with pytest.raises(Loaded):                                     # the committed lock passes: the load goes on
            cw_paper.main(argv)
    with pytest.raises(pytest.fail.Exception, match="reached the declarations' history check"):   # passes, goes on
        cw_paper.run(cw_paper.cut(cworld, D), out, now=livecal.close_utc(D) + pd.Timedelta(minutes=45))
    assert not out.exists()
    monkeypatch.undo()
    monkeypatch.setattr(cw_lock, "check_committed", lambda *a, **k: pytest.fail("git read on a path with a plan"))
    monkeypatch.setattr(cw_paper, "dev_data", lambda: cworld)
    assert [r["date"] for r in _run_at(cworld, out, D, _plan_for(cworld))] == ["2025-01-02", "2025-01-03"]
    assert cw_paper.rehearse("2025-01-02", "2025-01-03", tmp_path / "reh", "2025-01-01T00:00:00Z")["sessions"] == 2
    assert cw_paper.main(["--rehearse-dev", "2025-01-02", "2025-01-03", "--out", str(tmp_path / "reh2")]) == 0


# V4-1: a bytecode cache Python would run in place of a checked source

def _plant(origin, kind, planted=True, ignored=False):
    """A bytecode cache for the source ``origin`` where Python looks for it (importlib.util.cache_from_source, under
    the running sys.pycache_prefix): ``kind`` unchecked or checked (hash-based, recording the source's hash) or
    timestamp (recording the source's mtime and size). It holds the source's code with a line added (``planted``)
    or the source's own code; ``ignored``: a cache the loader skips (another magic number, source hash or mtime)."""
    src = origin.read_bytes()
    code = compile(src + b"\nPLANTED = True\n" if planted else src, str(origin), "exec", dont_inherit=True)
    st, magic = origin.stat(), importlib.util.MAGIC_NUMBER
    if kind == "timestamp":
        head = (0).to_bytes(4, "little") + ((int(st.st_mtime) + 7 * ignored) & 0xFFFFFFFF).to_bytes(4, "little") \
            + (st.st_size & 0xFFFFFFFF).to_bytes(4, "little")
    else:
        head = (1 if kind == "unchecked" else 3).to_bytes(4, "little") \
            + importlib.util.source_hash(src + (b"#" if ignored and kind == "checked" else b""))
        if ignored and kind == "unchecked":
            magic = bytes([magic[0] ^ 1]) + magic[1:]
    p = Path(importlib.util.cache_from_source(str(origin)))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(magic + head + marshal.dumps(code))
    return p


@pytest.mark.parametrize("module", ["fearsignal.trading.signals", "cw"])
@pytest.mark.parametrize("kind", ["unchecked", "checked", "timestamp"])
def test_v4_1_a_bytecode_cache_python_would_run_in_place_of_a_source_refuses_every_run(cworld, tmp_path, monkeypatch,
                                                                                         module, kind):
    """V4-1: a cache where Python looks for a loaded fearsignal module's or a locked module's bytecode (here under a
    temporary sys.pycache_prefix, so nothing is written beside the real sources) that importlib's source loader would
    run in place of the source (an unchecked hash-based .pyc; a checked one recording the source's hash; a timestamp
    .pyc recording the source's mtime and size) and that holds other code refuses run, dry run, the command line,
    rehearse and the read, writing nothing. The cache Python writes itself (the source's code) passes, and so does one
    the loader ignores (another magic number, source hash or mtime): the run then goes on."""
    monkeypatch.setattr(sys, "pycache_prefix", str(tmp_path / "pycache"))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)          # the loader below writes no cache of its own
    origin = Path(sys.modules[module].__spec__.origin)
    load = lambda: importlib.machinery.SourceFileLoader(module, str(origin)).get_code(module)
    p = _plant(origin, kind)
    assert "PLANTED" in load().co_names                              # what Python would run
    msg = rf"bytecode caches that do not hold their sources' code.*{re.escape(module)}: {re.escape(str(p))} "
    _refuses_everywhere(cworld, tmp_path, monkeypatch, msg)
    with pytest.raises(cw_lock.Refused, match=msg):
        cw_read.read(now=_iso("2029-01-02"), countable_after="2026-12-03T00:00:00Z", verify=False)
    assert not cw_read.MARKER.exists() and not cw_read.RUNLOG.exists()
    _plant(origin, kind, planted=False)                               # the source's own code
    assert "PLANTED" not in load().co_names and cw_lock.stale_caches() == [] and cw_lock.check_modules()
    _plant(origin, kind, ignored=True)                                # other code the loader never runs
    assert "PLANTED" not in load().co_names and cw_lock.stale_caches() == []
    assert [r["date"] for r in _run_at(cworld, tmp_path / "ok", pd.Timestamp("2025-01-03"), _plan_for(cworld))] == \
        ["2025-01-02", "2025-01-03"]


# V4-2: model 1's fear panel, checked before every live data load

def test_v4_2_the_live_data_load_checks_model_1s_fear_panel_first(tmp_path, monkeypatch):
    """V4-2: model 1's fear panel (data/raw/dev.parquet and holdout.parquet, from which trading/live.state computes the
    live rule features) is checked against config/trading_inputs.json before every live data load, the tracker's and
    the read's: a changed or missing file, or no table to check against, refuses before live.state runs, writing
    nothing; both hashes are among the input files' SHA-256 the session files and the read's start record carry. On a
    synthetic data/raw (no real data file is read or hashed); the committed config records both files."""
    from fearsignal.trading import live, prospective
    assert cw_paper.RAW == cw_paper.fs_data.RAW and cw_paper.INPUTS_LOCK == cw_lock.ROOT / "config" / "trading_inputs.json"
    assert set(cw_paper.FEAR_PANEL) <= set(json.loads(cw_paper.INPUTS_LOCK.read_text())["sha256"])
    for k, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                 ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, k, v)
    raw = tmp_path / "raw"
    raw.mkdir()
    panel = {"dev.parquet": b"a synthetic dev panel", "holdout.parquet": b"a synthetic holdout panel"}
    for f, b in panel.items():
        (raw / f).write_bytes(b)
    sha = {f: hashlib.sha256(b).hexdigest() for f, b in panel.items()}
    inputs = tmp_path / "trading_inputs.json"
    inputs.write_text(json.dumps({"sha256": {**sha, "other.parquet": "0" * 64}}))
    monkeypatch.setattr(cw_paper, "RAW", raw)
    monkeypatch.setattr(cw_paper, "INPUTS_LOCK", inputs)
    live_files = {"live.parquet": "1" * 64, "trade_ohlcv_live.parquet": "2" * 64, "archive/a.parquet": "3" * 64}
    monkeypatch.setattr(prospective, "live_inputs_sha256", lambda: {**live_files, "trading_selected.json": "4" * 64})
    calls = []

    class Loaded(Exception):
        pass

    def state(closed):
        calls.append(closed)
        raise Loaded()
    monkeypatch.setattr(live, "state", state)
    assert cw_paper.input_sha256() == {**live_files, **sha} and cw_read.input_sha256() == {**live_files, **sha}
    with pytest.raises(Loaded):
        cw_paper.live_data(closed=pd.DatetimeIndex([]))                 # the locked panel: the load goes on
    assert len(calls) == 1

    def refuses(msg):
        with pytest.raises(cw_lock.Refused, match=msg):
            cw_paper.live_data(closed=pd.DatetimeIndex([]))
        with pytest.raises(cw_lock.Refused, match=msg):
            cw_read.read(now=_iso("2029-01-02"), countable_after="2026-12-03T00:00:00Z", verify=False)
        assert len(calls) == 1 and not (tmp_path / "marker.jsonl").exists() and not (tmp_path / "pro").exists()
    for f, b in panel.items():
        (raw / f).write_bytes(b + b"!")                                  # changed
        refuses(rf"fear panel in {re.escape(str(raw))} is not the locked one \({{'{re.escape(f)}': {{'locked': "
                rf"'{sha[f]}', 'on_disk': '{hashlib.sha256(b + b'!').hexdigest()}'}}}}")
        (raw / f).unlink()                                               # missing
        refuses(rf"fear panel .*'{re.escape(f)}': {{'locked': '{sha[f]}', 'on_disk': None}}}}; on_disk None: the file "
                rf"is missing\): .*restore dev\.parquet and holdout\.parquet")
        (raw / f).write_bytes(b)
    inputs.write_text(json.dumps({"sha256": {"dev.parquet": sha["dev.parquet"]}}))          # an entry missing
    refuses(r"'holdout\.parquet': {'locked': None")
    inputs.unlink()
    refuses("trading_inputs.json is missing or has no sha256 table")


# V4C-1: a pin no session file records follows the rerun

def _close_revised(w, day, tk, factor):
    """The world with ``tk``'s raw close on ``day`` revised by ``factor`` (a vendor's correction of one past bar)."""
    p = w.prices
    c = p.close.copy()
    c.loc[pd.Timestamp(day), tk] *= factor
    return cw_paper.Data(w.rf, engine.Prices(p.adj_open, p.adj_close, p.dollar_volume, c, p.volume), w.source)


@pytest.mark.parametrize("second_kill", [False, True])
def test_v4c_1_a_pin_no_session_file_records_follows_the_rerun(cworld, tmp_path, monkeypatch, second_kill):
    """V4C-1: a first run killed right after the pin's link (no session file yet) leaves a pin that is not part of the
    record. A rerun on the same data keeps it, recording nothing. After a raw close before track_from is revised, the
    dry run reports the planned replacement and writes nothing, and the rerun saves the old pin whole, records
    pin_replaced (the first session file lists it) and replaces the pin: the pin and every file equal a clean first
    run's on the revised data, apart from the crash repairs' records. A kill inside the replacement (after its record,
    before os.replace) is repaired by the next rerun: one record, the same record. Once a session file records the
    pin, no rerun replaces it."""
    plan, D = _plan_for(cworld), pd.Timestamp("2025-01-03")
    rev = _close_revised(cworld, "2024-06-03", cworld.prices.close.columns[0], 1.01)
    ctrl, ctrl0 = tmp_path / "ctrl", tmp_path / "ctrl0"
    _run_at(rev, ctrl, D, plan)                                     # clean first runs: on the revised data ...
    _run_at(cworld, ctrl0, D, plan)                                 # ... and on the original data
    sha = lambda b: hashlib.sha256(b).hexdigest()

    class Kill(BaseException):
        pass
    real_write = cw_paper.write_new

    def dying_write(p, t):
        real_write(p, t)
        if Path(p).name == cw_paper.PIN:
            raise Kill("after the pin's link")
    out = tmp_path / "rec"
    monkeypatch.setattr(cw_paper, "write_new", dying_write)
    with pytest.raises(Kill):
        _run_at(cworld, out, D, plan)
    monkeypatch.setattr(cw_paper, "write_new", real_write)
    old, new = (out / cw_paper.PIN).read_bytes(), (ctrl / cw_paper.PIN).read_bytes()
    assert [p.name for p in out.iterdir()] == [cw_paper.PIN] and old == (ctrl0 / cw_paper.PIN).read_bytes() != new
    same = _copy(out, tmp_path / "same")
    _run_at(cworld, same, D, plan)                                  # the same data: kept, nothing recorded
    assert _same_record(same, ctrl0) == [] and (same / cw_paper.PIN).read_bytes() == old
    before = _snapshot(out)
    res = _run_at(rev, out, D, plan, dry_run=True)
    assert [(r["kind"], r["session"], r["file"], r["sha256"], r["sha256_new"])
            for r in res[0]["session"]["crash_repair_planned"]["pin_replaced"]] == \
        [("pin_replaced", "2025-01-02", cw_paper.PIN, sha(old), sha(new))]
    assert "crash_repair_planned" not in res[1]["session"] and _snapshot(out) == before
    if second_kill:
        real_replace = cw_paper.os.replace

        def dying_replace(a, b, *x, **k):
            if Path(b).name == cw_paper.PIN:
                raise Kill("before the pin's replacement")
            return real_replace(a, b, *x, **k)
        monkeypatch.setattr(cw_paper.os, "replace", dying_replace)
        with pytest.raises(Kill):
            _run_at(rev, out, D, plan)
        monkeypatch.setattr(cw_paper.os, "replace", real_replace)
        assert (out / cw_paper.PIN).read_bytes() == old and not list(out.glob("session_*.json"))
        assert [r["kind"] for r in cw_paper.read_rows(out, cw_paper.REPAIRS)] == ["pin_replaced"]
        assert list(out.glob(cw_paper.TMP_PREFIX + "*"))               # the temporary the kill left
    _run_at(rev, out, D, plan)
    reps = _same_record(out, ctrl)
    assert (out / cw_paper.PIN).read_bytes() == new
    assert [(r["kind"], r["session"], r["file"], r["bytes"], r["sha256"], r["sha256_new"], r["written_utc"])
            for r in reps] == [("pin_replaced", "2025-01-02", cw_paper.PIN, len(old), sha(old), sha(new),
                                cw_paper.iso(livecal.close_utc(D) + pd.Timedelta(minutes=45)))]
    assert (out / reps[0]["saved"]).read_bytes() == old
    s0 = json.loads((out / "session_2025-01-02.json").read_text())
    assert s0["pinned_closes"]["sha256"] == sha(new) and s0["crash_repair"] == reps
    rep = cw_read.crash_repairs(out)
    assert rep["by_kind"] == {"pin_replaced": 1} and rep["records"][0]["saved_sha256_ok"] \
        and rep["records"][0]["sha256_new"] == sha(new)
    # part of the record now: the original data's closes never replace it, and nothing else is written
    snap = _snapshot(out)
    assert _run_at(cworld, out, D, plan, minutes=90) == [] and _snapshot(out) == snap
    assert [r["date"] for r in _run_at(cworld, out, pd.Timestamp("2025-01-06"), plan)] == ["2025-01-06"]
    assert (out / cw_paper.PIN).read_bytes() == new and len(cw_paper.read_rows(out, cw_paper.REPAIRS)) == 1


# V4C-2: a correction holds the run lock and waits for every file

def _holder(lockf):
    """Another process holding the run lock file ``lockf`` until it is killed."""
    p = subprocess.Popen([sys.executable, "-c", "import fcntl, os, sys, time\n"
                          "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\nfcntl.flock(fd, fcntl.LOCK_EX)\n"
                          "print('held', flush=True)\ntime.sleep(300)\n", str(lockf)], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held"
    return p


def test_v4c_2_a_correction_holds_the_run_lock_and_waits_for_every_file(cworld, tmp_path, monkeypatch):
    """V4C-2: a correction refuses, writing nothing, while another process holds the run lock (a tracker run, the read
    or another correction), and while any of the five files holds an incomplete session's rows: here fills.jsonl,
    after a kill in that session's marks write, while the correction is to tickets.jsonl. After the tracker's rerun
    it is appended."""
    lockf = tmp_path / "cw_run.lock"
    monkeypatch.setattr(cw_lock, "RUN_LOCK", lockf)
    plan, out = _plan_for(cworld), tmp_path / "paper"
    _run_at(cworld, out, pd.Timestamp("2025-01-02"), plan)
    tid = cw_paper.read_rows(out, "tickets")[0]["id"]
    _kill_append(monkeypatch, "marks")
    with pytest.raises(OSError, match="killed"):
        _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan)
    assert cw_paper.provisional_tail(out, "fills") is not None and cw_paper.provisional_tail(out, "tickets") is None
    before = _snapshot(out)
    fix = lambda: cw_paper.correct(out, "tickets", tid, {"note": "a test correction"}, "a test",
                                   now=_iso("2025-01-04"))
    with pytest.raises(cw_lock.Refused, match=r"\['fills\.jsonl'\] hold an incomplete session's rows.*nothing was "
                                              r"written"):
        fix()
    holder = _holder(lockf)
    try:
        with pytest.raises(cw_lock.Refused, match=r"another CW run holds .*a correction\): wait.*\(a correction wrote "
                                                  r"nothing\)"):
            fix()
    finally:
        holder.kill()
        holder.wait()
    assert _snapshot(out) == before
    _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan)            # the rerun
    row = fix()
    assert row["corrects"] == tid and cw_paper.read_rows(out, "tickets")[-1] == row


# V4C-4: the run log's header after a kill inside its first write

def test_v4c_4_a_kill_inside_the_run_logs_first_write_leaves_its_header_to_the_next_line(tmp_path, monkeypatch):
    """V4C-4: a kill inside the run log's first write leaves part of its header: 1 byte (a torn line at byte 0), or its
    first line and newline (no torn line). The next line completes the header before itself, so the log starts with
    exactly one whole header; a torn line after a whole header is replaced as before; the marker has no header."""
    log, marker = tmp_path / "pro" / "RUNLOG.md", tmp_path / "marker.jsonl"
    monkeypatch.setattr(cw_read, "RUNLOG", log)
    monkeypatch.setattr(cw_read, "MARKER", marker)
    hdr = "# CW prospective read log (research/trading/long/CW.md 6.3)\n\n"
    at, line = _iso("2029-01-02 01:02:03"), "- 2029-01-02 01:02:03 UTC: read started"
    cw_read._runlog("read started", at)                                # a new log: the header, then the line
    assert log.read_text() == f"{hdr}{line}\n"
    log.write_bytes(hdr.encode()[:1])                                 # 1 byte of the first write
    cw_read._runlog("read started", at)
    assert log.read_text() == (f"{hdr}{line} (this line replaces a torn line: 1 bytes at byte 0, SHA-256 "
                               f"{hashlib.sha256(b'#').hexdigest()}, a kill mid-append)\n")
    log.write_bytes(hdr.encode()[:hdr.index("\n") + 1])               # the header's first line and its newline
    cw_read._runlog("read started", at)
    assert log.read_text() == f"{hdr}{line}\n"
    log.write_bytes(f"{hdr}{line}\n- 2029-0".encode())                 # a torn line after a whole header
    cw_read._runlog("read complete", at)
    t = log.read_text()
    assert t.startswith(f"{hdr}{line}\n- 2029-01-02 01:02:03 UTC: read complete (this line replaces a torn line: 8 "
                        f"bytes at byte {len(hdr) + len(line) + 1},")
    assert t.count("# CW prospective read log") == 1 and t.endswith("\n")
    cw_read._marker({"kind": "start"})                                 # a new marker: no header
    assert marker.read_text() == '{"kind": "start"}\n'
    marker.write_bytes(b"{")
    cw_read._marker({"kind": "start"})
    assert json.loads(marker.read_text()) == {"kind": "start", "replaces_torn_line": {
        "offset": 0, "bytes": 1, "sha256": hashlib.sha256(b"{").hexdigest(), "text": "{"}}


# VD4-2: a table row is a real calendar date written YYYY-MM-DD, in increasing order

@pytest.mark.parametrize("expr,ok", [
    ('pd.to_datetime(["2029-01-01", "2029-01-15"])', True),
    ('pd.Timestamp("2029-12-31")', True),
    ('pd.to_datetime(["2029-01-15", "2029-01-01"])', False),        # not sorted
    ('pd.to_datetime(["2029-01-01", "2029-01-01"])', False),        # a duplicate
    ('pd.to_datetime(["2029-1-1"])', False),
    ('pd.to_datetime(["2029-02-30"])', False),                      # no such day
    ('pd.to_datetime(["2029-01-01 00:00"])', False),
    ('pd.to_datetime(["2029-01-01T00:00:00Z"])', False),
    ('pd.to_datetime(["2029-01-01+05:00"])', False),
    ('pd.to_datetime(["now"])', False),
    ('pd.to_datetime(["today"])', False),
    ('pd.to_datetime(["NaT"])', False),
    ('pd.Timestamp("now")', False),
    ('pd.Timestamp("2029-12-31 23:59")', False),
    ('pd.to_datetime(["２０２９-01-01"])', False),  # full-width digits
    ('pd.to_datetime(["2029-01-01"], utc=True)', False),
    ('pd.to_datetime(DAYS)', False),
    ('pd.to_datetime(["2029-01-" + "01"])', False),
])
def test_vd4_2_a_table_row_is_a_real_calendar_date_written_yyyy_mm_dd_in_increasing_order(expr, ok):
    """VD4-2: the literal tables an operational re-lock may change hold real calendar dates written YYYY-MM-DD (ASCII
    digits), tz-naive, strictly increasing: a computed value ("now", "today"), NaT, a time, a time zone, an unsorted
    or duplicated row, a keyword or a name is not a table."""
    assert cw_lock._literal_table(ast.parse(expr, mode="eval").body) is ok


# VD4-3: the tests' extension is the year after the tables' last

def test_vd4_3_the_extension_is_year_agnostic(tmp_path):
    """VD4-3: NYSE's standing rules (``_nyse_year``) give every row of the tables' years from 2023 (2025-01-09, the
    national day of mourning, is the one closure no rule gives), so the extension the tests make is the year after the
    tables' last, whatever that is: made twice on a copy (two years), each is an operational change (table_changes:
    the tables alone) that moves the coverage to its year's end."""
    cal, fc = (cw_lock.SRC / "trading" / "calendar.py").read_text(), (cw_lock.SRC / "forecast.py").read_text()
    hol, half = _table_rows(cal, "NYSE_HOLIDAYS"), _table_rows(fc, "HALF_DAYS")
    last = max(int(x[:4]) for x in hol)
    assert _table_rows(fc, "HALF_DAYS_COVER_THROUGH") == [f"{last}-12-31"] and cw_paper.COVER_END.year == last
    for y in range(2023, last + 1):
        h, hd = _nyse_year(y)
        assert [x for x in hol if x.startswith(f"{y}-") and x != "2025-01-09"] == h, y
        assert [x for x in half if x.startswith(f"{y}-")] == hd, y
    src = _src_copy(tmp_path)
    tables = {"forecast.py": ["HALF_DAYS", "HALF_DAYS_COVER_THROUGH"], "trading/calendar.py": ["NYSE_HOLIDAYS"]}
    for k in (1, 2):
        before = cw_lock.src_contents(src)
        y, h, hd = _extend_tables(src)
        assert y == last + k and (h, hd) == _nyse_year(y)
        assert cw_lock.table_changes(before, cw_lock.src_contents(src)) == ([], tables)
        assert _table_rows((src / "forecast.py").read_text(), "HALF_DAYS_COVER_THROUGH") == [f"{y}-12-31"]


# K (round 5): the run lock's other failures, the lock history through merges, a read holding the run lock, and a
# record the round-4 tracker started

@pytest.mark.parametrize("case", ["missing directory", "a directory", "no locks"])
def test_k5_a_run_lock_that_cannot_be_opened_or_taken_is_a_declared_refusal(cworld, tmp_path, monkeypatch, case):
    """K: the run lock's file in a missing directory (which is never created), a directory in its place, or a file
    system without flock (ENOLCK): run, dry run, the read and a correction each refuse, naming the file and the
    operator's step, writing nothing."""
    plan, out, rec = _plan_for(cworld), tmp_path / "paper", tmp_path / "rec"
    _run_at(cworld, rec, pd.Timestamp("2025-01-02"), plan)          # a record to correct (the lock still fine)
    tid = cw_paper.read_rows(rec, "tickets")[0]["id"]
    before = _snapshot(rec)
    lockf = tmp_path / "missing" / "cw_run.lock" if case == "missing directory" else tmp_path / "cw_run.lock"
    if case == "a directory":
        lockf.mkdir()
    if case == "no locks":
        def flock(fd, op):
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
        monkeypatch.setattr(cw_lock, "fcntl", types.SimpleNamespace(LOCK_EX=fcntl.LOCK_EX, LOCK_NB=fcntl.LOCK_NB,
                                                                     flock=flock))
    monkeypatch.setattr(cw_lock, "RUN_LOCK", lockf)
    taken = r"taken \(No locks available; a file system without flock\?\): run with data/raw on a local file system"
    opened = r"opened \(.*; its directory must exist and be writable, and the lock must be a regular file\): fix that"
    msg = rf"the run lock {re.escape(str(lockf))} cannot be {taken if case == 'no locks' else opened}, then rerun"
    for kw, what in (({}, "the tracker"), ({"dry_run": True}, r"the tracker \(dry run\)")):
        with pytest.raises(cw_lock.Refused, match=rf"{msg} \({what} wrote nothing\)"):
            _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan, **kw)
    with pytest.raises(cw_lock.Refused, match=rf"{msg} \(the read wrote nothing\)"):
        cw_read.read(now=_iso("2029-01-02"), countable_after="2026-12-03T00:00:00Z", verify=False)
    with pytest.raises(cw_lock.Refused, match=rf"{msg} \(a correction wrote nothing\)"):
        cw_paper.correct(rec, "tickets", tid, {"note": "x"}, "a test", now=_iso("2025-01-04"))
    assert not out.exists() and _snapshot(rec) == before and not cw_read.MARKER.exists()
    assert not (tmp_path / "missing").exists() and (case != "a directory" or not any(lockf.iterdir()))


def test_k5_every_lock_commit_on_heads_history_is_found_through_a_merge(tmp_path):
    """K: HEAD's history is read with --full-history. In a temporary repository shaped like the real one at 22e4dfa (the
    lock revised on a side branch merged into main), here with a merge that keeps main's lock (git merge -s ours),
    git's default history drops the side branch's lock commit; lock_commits, committed_src (the read's lookup of a
    recorded src hash) and countable_after (the first lock commit's author time) see it. On the real history the first
    lock commit is still fcf9855 (2026-12-03T00:04:18Z) and the declaration commit 94be5b0."""
    repo = tmp_path / "repo"
    src = repo / "src" / "fearsignal"
    shutil.copytree(cw_lock.SRC, src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _seed_locked(repo)                              # the declaration among them; HEAD holds what the lock records
    _g(repo, "init", "-q")
    _g(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    _g(repo, "add", "-A")
    _g(repo, "commit", "-qm", "the declaration", date="2026-12-02T23:40:35+00:00")

    def lock(msg, date):
        h = cw_lock.src_sha256(src)
        tree = cw_lock.git("rev-parse", "HEAD:src/fearsignal", cwd=repo).strip()
        (repo / cw_lock.LOCK_REL).write_text(json.dumps({**_lock_doc(h), "src_fearsignal_tree": tree}))
        _g(repo, "add", "-A")
        _g(repo, "commit", "-qm", msg, date=date)
        return h, _g(repo, "rev-parse", "HEAD").strip()
    h1, c1 = lock("lock: the first", "2026-12-03T00:04:18+00:00")
    _g(repo, "checkout", "-qb", "side")
    _extend_tables(src)
    _g(repo, "add", "-A")
    _g(repo, "commit", "-qm", "src: the next year's tables", date="2026-12-03T01:00:00+00:00")
    h2, c2 = lock("lock: the side branch's revision", "2026-12-03T01:01:00+00:00")
    _g(repo, "checkout", "-q", "main")
    (repo / "LOG.md").write_text("main moved on\n")
    _g(repo, "add", "-A")
    _g(repo, "commit", "-qm", "main: a log entry", date="2026-12-03T02:00:00+00:00")
    _g(repo, "merge", "-q", "-s", "ours", "--no-edit", "side", date="2026-12-03T03:00:00+00:00")
    assert h1 != h2 and json.loads((repo / cw_lock.LOCK_REL).read_text())["src_fearsignal_sha256"] == h1
    default = _g(repo, "log", "--format=%H", "--", cw_lock.LOCK_REL).split()
    merge = _g(repo, "rev-parse", "HEAD").strip()
    assert default == [c1]                                          # what the lookup saw before (no --full-history)
    assert cw_lock.lock_commits(repo) == [c1, c2, merge]            # the merge differs from its side parent's lock
    files = cw_lock.committed_src(h2, repo)
    assert files is not None and cw_lock.contents_sha256(files) == h2 and cw_lock.committed_src(h1, repo) is not None
    assert cw_lock.countable_after(repo) == pd.Timestamp("2026-12-03T00:04:18Z")
    assert cw_lock.check_committed(repo, repo / cw_lock.LOCK_REL)["lock_commit"] == merge
    # the real history
    assert cw_lock.lock_commits()[0].startswith("fcf9855") and cw_lock.declaration_commit().startswith("94be5b0")
    assert cw_lock.countable_after() == pd.Timestamp("2026-12-03T00:04:18Z")


def test_k5_the_tracker_and_a_correction_refuse_while_a_read_holds_the_run_lock(cworld, tmp_path, monkeypatch):
    """K: while a read holds the run lock (another process, inside cw_read.read), the tracker (run, dry run, the command
    line, rehearse) and a correction refuse, writing nothing."""
    lockf = tmp_path / "cw_run.lock"
    monkeypatch.setattr(cw_lock, "RUN_LOCK", lockf)
    rec = tmp_path / "rec"
    _run_at(cworld, rec, pd.Timestamp("2025-01-02"), _plan_for(cworld))
    tid = cw_paper.read_rows(rec, "tickets")[0]["id"]
    before = _snapshot(rec)
    child = ("import sys, time\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\nimport cw_lock, cw_read\n"
             "cw_lock.RUN_LOCK = Path(sys.argv[2])\n"
             "def holding(*a, **k):\n    print('held', flush=True)\n    time.sleep(300)\n"
             "cw_read._read = holding\ncw_read.read()\n")
    reader = subprocess.Popen([sys.executable, "-c", child, str(cw_lock.ROOT / "research" / "trading" / "long"),
                               str(lockf)], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONPATH": str(cw_lock.ROOT / "src")})
    try:
        assert reader.stdout.readline().strip() == "held"
        _refuses_everywhere(cworld, tmp_path, monkeypatch, "another CW run holds")
        with pytest.raises(cw_lock.Refused, match=r"another CW run holds .*\(a correction wrote nothing\)"):
            cw_paper.correct(rec, "tickets", tid, {"note": "x"}, "a test", now=_iso("2025-01-04"))
        assert _snapshot(rec) == before
    finally:
        reader.kill()
        reader.wait()


_OLD_TRACKER = """
import json, pickle, sys
from pathlib import Path
old, world, out, state = (Path(x) for x in sys.argv[1:5])
sys.path.insert(0, str(old / "research" / "trading" / "long"))
import pandas as pd
import cw_lock, cw_paper, livecal
assert Path(cw_paper.__file__).resolve() == (old / "research/trading/long/cw_paper.py").resolve()
lock = state / "lock.json"
lock.write_text(json.dumps({"files": {f: cw_lock.sha256(f) for f in cw_lock.LOCKED},
                            "src_fearsignal_sha256": cw_lock.src_sha256(),
                            "config_files": {f: cw_lock.sha256(f) for f in cw_lock.CONFIG_LOCKED}}))
cw_lock.LOCK, cw_lock.RUN_LOCK = lock, state / "cw_run.lock"
livecal.closures = lambda: pd.DatetimeIndex([])
for k in ("READS", "PAPER", "EXITS", "SPLITS"):
    setattr(cw_paper, k, state / k.lower())
w = pickle.loads(world.read_bytes())
plan = cw_paper.make_plan(w.prices.dates, track_from=sys.argv[5], countable_after="2025-01-01T00:00:00Z")
for d in sys.argv[5:]:
    D = pd.Timestamp(d)
    res = cw_paper.run(cw_paper.cut(w, D), out, now=livecal.close_utc(D) + pd.Timedelta(minutes=45), plan=plan,
                       exits={})
    print(json.dumps([r["date"] for r in res]), flush=True)
"""


def _strip_code(x):
    """``x`` without the code and lock hashes it records (which differ between two versions of the tracker)."""
    if isinstance(x, dict):
        return {k: _strip_code(v) for k, v in x.items() if k not in ("code_sha256", "lock_sha256")}
    if isinstance(x, list):
        return [_strip_code(v) for v in x]
    return x


def test_k5_a_record_the_round_4_tracker_started_is_continued_by_this_code(cworld, tmp_path):
    """K: compatibility. The round-4 tracker (22e4dfa's code, from git archive, in a child process) starts a record on
    synthetic data: the pin and two pre-countable sessions, a schedule day (buys) and the next (their fills). This
    code continues it through the first countable day (2025-01-02, buys) and the next (their fills), then an idle run:
    nothing refused, nothing rewritten (each file the old code wrote is a prefix of its file now; the pin and the old
    session files are unchanged), no crash repair, the idle run writes nothing, and the record equals one this code
    made from the start apart from the code and lock hashes; so it does after this code sells and exits the old
    tracker's CW1 cohort (2025-03-06, 2025-03-07). The read's tracker_code passes on the countable sessions and lists
    both tracker versions."""
    rev = "22e4dfabb121c9d0cf8d4c6566629dd23b0b8ceb"
    if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"], cwd=cw_lock.ROOT, capture_output=True).returncode:
        pytest.skip("22e4dfa is not in this repository's history")
    old, state = tmp_path / "old", tmp_path / "state"
    old.mkdir()
    state.mkdir()
    tar = subprocess.run(["git", "archive", "--format=tar", rev, "research/trading/long", "research/live/livecal.py",
                          "src/fearsignal", "config", "tests/test_long_cw.py"], cwd=cw_lock.ROOT, capture_output=True,
                         check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar, check=True)
    world = tmp_path / "world.pkl"
    world.write_bytes(pickle.dumps(cworld))
    script = tmp_path / "old_tracker.py"
    script.write_text(_OLD_TRACKER)
    dates = cworld.prices.dates
    sched = cw.schedule_days(dates)
    D0 = sched[sched < pd.Timestamp("2025-01-02")][-1]
    D1 = dates[dates.get_loc(D0) + 1]
    out, ctrl = tmp_path / "paper", tmp_path / "ctrl"
    r = subprocess.run([sys.executable, str(script), str(old), str(world), str(out), str(state), str(D0.date()),
                        str(D1.date())], capture_output=True, text=True, timeout=900,
                       env={**os.environ, "PYTHONPATH": str(old / "src")})
    assert r.returncode == 0, r.stderr[-4000:]
    assert [json.loads(x) for x in r.stdout.splitlines()] == [[str(D0.date())], [str(D1.date())]]
    snap0 = _snapshot(out)
    assert cw_paper.PIN in snap0 and f"session_{D1.date()}.json" in snap0 and cw_paper.read_rows(out, "fills")
    plan = _plan_for(cworld, track_from=str(D0.date()))
    for D in (D0, D1):
        _run_at(cworld, ctrl, D, plan)                                 # this code from the start, the same clocks
    for D in ("2024-12-31", "2025-01-02", "2025-01-03"):
        for o in (out, ctrl):
            _run_at(cworld, o, pd.Timestamp(D), plan)
    snap = _snapshot(out)
    for name, b in snap0.items():
        assert snap[name][:len(b)] == b, name
        assert name.endswith(".jsonl") or snap[name] == b, name
    assert _run_at(cworld, out, pd.Timestamp("2025-01-03"), plan, minutes=90) == [] and _snapshot(out) == snap

    def same_as_ctrl():
        assert not cw_paper.read_rows(out, cw_paper.REPAIRS)
        for n in cw_paper.FILES:
            assert _strip_code(cw_paper.read_rows(out, n)) == _strip_code(cw_paper.read_rows(ctrl, n)), n
        names = sorted(p.name for p in out.glob("session_*.json"))
        assert names == sorted(p.name for p in ctrl.glob("session_*.json"))
        for nm in names:
            assert _strip_code(json.loads((out / nm).read_text())) == _strip_code(json.loads((ctrl / nm).read_text())), nm
    same_as_ctrl()
    tk = cw_paper.read_rows(out, "tickets")
    assert {(t["signal_date"], t["action"]) for t in tk} == {(str(D0.date()), "buy"), ("2025-01-02", "buy")}
    assert {f["data_through"] for f in cw_paper.read_rows(out, "fills")} == {str(D1.date()), "2025-01-03"}
    # on to the exit of the old tracker's CW1 cohort: this code sells and exits what the old one bought
    for D in ("2025-03-06", "2025-03-07"):
        for o in (out, ctrl):
            _run_at(cworld, o, pd.Timestamp(D), plan)
    same_as_ctrl()
    old_cw1 = {t["id"] for t in tk if t["signal_date"] == str(D0.date()) and t["variant"] == "CW1"}
    closing = [t for t in cw_paper.read_rows(out, "tickets") if t["action"] in ("sell", "roll")]
    assert old_cw1 and {t["closes_position"] for t in closing} == old_cw1
    assert {t["signal_date"] for t in closing} == {"2025-03-06"}
    assert {(x["ticket_id"], x["exit_open"]) for x in cw_paper.read_rows(out, "exits")} == \
        {(i, "2025-03-07") for i in old_cw1}
    _ledger_ok(out, "2025-03-07", plan)
    tc = cw_read.tracker_code(out, cw_read.sample(countable_after="2025-01-01T00:00:00Z"), _lock_doc())
    old_paper = cw_lock.sha256(old / "research" / "trading" / "long" / "cw_paper.py")
    assert [(x["value"], x["first"], x["last"]) for x in tc["cw_paper.py"]] == \
        [(old_paper, str(D0.date()), str(D1.date())),
         (cw_lock.sha256(cw_paper.__file__), str(dates[dates.get_loc(D1) + 1].date()), "2025-03-07")]
    # the old tracker's sessions record 22e4dfa's src/fearsignal and this code's the one on disk: one span while the
    # two are the same, two once an operational re-lock has extended the tables (review finding VD4-3)
    old_src, src = cw_lock.src_sha256(old / "src" / "fearsignal"), cw_lock.src_sha256()
    spans = ([(src, str(D0.date()), "2025-03-07")] if old_src == src else
             [(old_src, str(D0.date()), str(D1.date())), (src, str(dates[dates.get_loc(D1) + 1].date()), "2025-03-07")])
    assert [(x["value"], x["first"], x["last"]) for x in tc["src_fearsignal"]] == spans
    assert tc["operational_relocks"] == []


# ------------------------------------------------------------------------------------------ round-6 review fixes

# VC5-1: a correction row is not a ticket, fill, mark, exit or divergence (the tracker's readers and the read's)

def _rows(out, name, corrections=False):
    """``name``'s rows without the correction rows (``corrections``: the correction rows only), in file order."""
    return [r for r in cw_paper.read_rows(out, name) if ("corrects" in r) == corrections]


def _same_sessions(out, ctrl):
    """Every session file of ``out`` equal to the control's, and the same session files."""
    names = sorted(p.name for p in ctrl.glob("session_*.json"))
    assert sorted(p.name for p in out.glob("session_*.json")) == names
    for nm in names:
        assert json.loads((out / nm).read_text()) == json.loads((ctrl / nm).read_text()), nm


def _no_signals():
    return pd.DataFrame({"date": [], "ticker": []}), pd.DataFrame({"signal_date": [], "ticker": []})


def test_vc5_1_a_tickets_correction_never_stops_the_tracker_or_the_read(cworld, crash_base, tmp_path):
    """VC5-1: correction rows (correct(): each cites a ticket and has no variant or action) in tickets.jsonl, here of
    a CW1 buy and of a CW2 buy, before the roll day 2025-04-04 (a schedule day: an on-time cohort). The run through it
    and the later sessions go through, the five files equal a clean run's apart from the correction rows, every
    session file equals the clean run's, and the read's tracker comparison is the clean record's."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    tk = cw_paper.read_rows(out, "tickets")
    ids = [next(t["id"] for t in tk if t["action"] == "buy" and t["variant"] == v) for v in cw.ORDER]
    rows = [cw_paper.correct(out, "tickets", i, {"note": "a test correction"}, "a test", now=_iso("2025-04-03 23:00"))
            for i in ids]
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    for n in cw_paper.FILES:
        assert _rows(out, n) == cw_paper.read_rows(ctrl, n), n
    assert _rows(out, "tickets", True) == rows
    _same_sessions(out, ctrl)
    got = cw_read.tracker_differences(out, *_no_signals())
    assert got == cw_read.tracker_differences(ctrl, *_no_signals()) and got["tracker_countable_tickets"] > 0


def test_vc5_1_a_tickets_correction_never_stops_a_restored_schedule_day(cworld, tmp_path, monkeypatch):
    """VC5-1, the restored schedule day (test_a_a_schedule_day_closed_from_the_start_and_retracted_mid_holding's
    2025-03-06, retracted after 2025-03-20): with a correction row in tickets.jsonl, the late run processes the
    restored day as there (no cohort, the slot already processed, one calendar correction per variant citing the
    2025-03-07 cohort's names)."""
    out = tmp_path / "s06"
    c = pd.Timestamp("2025-03-06")
    plan = _plan_for(cworld)
    j = plan.slot_of(c)
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(cworld, c)
    _replay(w2, out, "2025-01-02", "2025-03-20", _plan_for(w2))
    shifted = [t for t in cw_paper.read_rows(out, "tickets") if t["action"] in ("buy", "roll") and t["slot"] == j]
    cw_paper.correct(out, "tickets", shifted[0]["id"], {"note": "a test correction"}, "a test",
                     now=_iso("2025-03-21 01:00"))
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))
    res = _run_at(cworld, out, pd.Timestamp("2025-03-21"), plan)
    assert [r["date"] for r in res] == ["2025-03-06", "2025-03-21"]
    assert res[0]["slot"] == {"index": j, "day": "2025-03-06", "status": "already processed on 2025-03-07"}
    div = cw_paper.read_rows(out, "divergences")
    for name in cw.ORDER:
        r = [x for x in div if x["id"] == f"V:calendar_correction:cohort:{name}:2025-03-06"]
        assert len(r) == 1 and r[0]["slot_cohort_signal_dates"] == ["2025-03-07"]
        assert set(r[0]["slot_cohort_names"]) == {t["ticker"] for t in shifted if t["variant"] == name}


def test_vc5_1_corrections_of_every_file_change_nothing_on_any_path(cworld, tmp_path, monkeypatch):
    """VC5-1: note-only correction rows of each kind of row the five files hold (tickets: buys of both variants, a
    sell and a roll; fills: entered, and not entered for a name with no open at its entry session; marks; exits;
    divergences), written between runs, and runs through every path that reads the record: non-schedule days, the
    roll day 2025-04-04 (sells, rolls, buys), the exit open 2025-04-07 (the first cohort's exits, the roll day's
    fills), the next schedule day 2025-05-06 declared closed from the start (its cohort issued on 2025-05-07) and
    restored after 2025-05-09 (processed late: no cohort, one calendar correction per variant citing the 2025-05-07
    cohort), and a late catch-up of four sessions. A control makes the same runs without the corrections. Every run
    goes through; the five files equal the control's apart from the correction rows, which are the rows correct()
    returned, in file order (the fills corrections here replace fields the tracker's state never reads: applied,
    they change nothing); every session file equals the control's. A correction of a correction refuses, writing
    nothing; a second and a third correction of one row are C:<id>:2 and C:<id>:3. The read lists every correction
    row (cw_read.corrections: the original found, applied by the tracker for fills only), applies none, and its
    tracker comparison and crash-repair report are the control's."""
    c, roll = pd.Timestamp("2025-05-06"), pd.Timestamp(ROLL)
    p = cworld.prices                         # no open for a name the roll day buys and nothing holds: 'not entered'
    ao = p.adj_open.copy()
    ao.loc[pd.Timestamp("2025-04-07"), "ICHR"] = np.nan
    W = cw_paper.Data(cworld.rf, engine.Prices(ao, p.adj_close, p.dollar_volume, p.close, p.volume), cworld.source)
    plan = _plan_for(W)
    assert plan.is_schedule(c) and plan.slot_of(c) == plan.slot_of(roll) + 1
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(W, c)
    plan2 = _plan_for(w2)
    out, ctrl = tmp_path / "rec", tmp_path / "ctrl"
    made = []

    def fix(name, rid, when, fields=None):
        row = cw_paper.correct(out, name, rid, fields or {"note": f"a test correction of {rid}"}, "a test",
                               now=_iso(when))
        made.append((name, row))
        return row

    def first(name, pred=lambda r: True):
        return next(r for r in _rows(out, name) if pred(r))

    def both(step):
        return [step(o) for o in (out, ctrl)]

    both(lambda o: _replay(w2, o, "2025-01-02", "2025-04-02", plan2))
    buy1 = first("tickets", lambda t: t["action"] == "buy" and t["variant"] == "CW1")
    assert fix("tickets", buy1["id"], "2025-04-02 23:00")["id"] == f"C:{buy1['id']}:1"
    fix("tickets", first("tickets", lambda t: t["action"] == "buy" and t["variant"] == "CW2")["id"], "2025-04-02 23:00")
    fix("fills", first("fills", lambda f: f["status"] == "entered")["id"], "2025-04-02 23:01",
        {"note": "a test", "reason": "a field the tracker's state never reads"})
    fix("marks", first("marks")["id"], "2025-04-02 23:02")
    both(lambda o: _run_at(w2, o, pd.Timestamp("2025-04-03"), plan2))           # a non-schedule day
    second = fix("tickets", buy1["id"], "2025-04-03 23:00")
    assert second["id"] == f"C:{buy1['id']}:2"
    before = _snapshot(out)
    with pytest.raises(cw_lock.Refused, match=rf"{re.escape(second['id'])} is a correction row \(it corrects "
                                              rf"{re.escape(buy1['id'])}\).*cite {re.escape(buy1['id'])}.*nothing "
                                              rf"was written"):
        cw_paper.correct(out, "tickets", second["id"], {"note": "x"}, "a test", now=_iso("2025-04-03 23:05"))
    assert _snapshot(out) == before
    both(lambda o: _run_at(w2, o, roll, plan2))                                 # the roll day: sells, rolls, buys
    for action in ("sell", "roll"):
        fix("tickets", first("tickets", lambda t: t["signal_date"] == ROLL and t["action"] == action)["id"],
            "2025-04-04 23:00")
    both(lambda o: _run_at(w2, o, pd.Timestamp("2025-04-07"), plan2))           # exits, the roll day's fills
    fix("exits", first("exits")["id"], "2025-04-07 23:00")
    fix("fills", first("fills", lambda f: f["date"] == "2025-04-07" and f["status"] == "entered")["id"],
        "2025-04-07 23:00")
    fix("fills", first("fills", lambda f: f["status"] == "not entered" and f["ticker"] == "ICHR")["id"],
        "2025-04-07 23:00")
    assert fix("tickets", buy1["id"], "2025-04-07 23:01")["id"] == f"C:{buy1['id']}:3"
    both(lambda o: _replay(w2, o, "2025-04-08", "2025-05-09", plan2))          # the shifted cohort on 2025-05-07
    shifted = [t for t in _rows(out, "tickets") if t["signal_date"] == "2025-05-07" and t["action"] in ("buy", "roll")]
    assert shifted
    fix("tickets", shifted[0]["id"], "2025-05-09 23:00")
    fix("marks", first("marks", lambda m: m["id"].endswith(":2025-05-09"))["id"], "2025-05-09 23:01")
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))      # the closure retracted
    for res in both(lambda o: _run_at(W, o, pd.Timestamp("2025-05-12"), plan)):
        assert [r["date"] for r in res] == ["2025-05-06", "2025-05-12"]
        assert res[0]["slot"]["status"] == "already processed on 2025-05-07"
    cal = [r for r in _rows(out, "divergences") if r["id"].startswith("V:calendar_correction:cohort:")]
    assert len(cal) == len(cw.ORDER) and all(r["slot_cohort_signal_dates"] == ["2025-05-07"] for r in cal)
    fix("divergences", cal[0]["id"], "2025-05-12 23:00")
    fix("exits", first("exits")["id"], "2025-05-12 23:01")
    for res in both(lambda o: _run_at(W, o, pd.Timestamp("2025-05-16"), plan)):        # a late catch-up
        assert [r["date"] for r in res] == ["2025-05-13", "2025-05-14", "2025-05-15", "2025-05-16"]
    assert {n for n, _ in made} == set(cw_paper.FILES)
    for n in cw_paper.FILES:
        assert _rows(out, n) == cw_paper.read_rows(ctrl, n), n
        assert _rows(out, n, True) == [r for k, r in made if k == n], n
    _same_sessions(out, ctrl)
    _ledger_ok(out, "2025-05-16", plan)
    assert cw_paper.positions(out, plan) == cw_paper.positions(ctrl, plan)
    # the read: every correction listed, none applied; its tracker comparison and crash repairs are the control's
    assert cw_read.tracker_differences(out, *_no_signals()) == cw_read.tracker_differences(ctrl, *_no_signals())
    assert cw_read.crash_repairs(out) == cw_read.crash_repairs(ctrl)
    got = cw_read.corrections(out)
    assert got["n"] == len(made) and got["by_file"] == {f"{n}.jsonl": sum(k == n for k, _ in made)
                                                        for n in cw_paper.FILES}
    assert [(x["file"], x["id"], x["corrects"], x["fields"], x["reason"], x["written_utc"]) for x in got["rows"]] == \
        [(f"{n}.jsonl", r["id"], r["corrects"], r["fields"], r["reason"], r["written_utc"])
         for n in cw_paper.FILES for k, r in made if k == n]
    assert all(x["original_found"] and x["applied_by_tracker"] == (x["file"] == "fills.jsonl") for x in got["rows"])
    assert cw_read.corrections(ctrl) == {"n": 0, "by_file": {f"{n}.jsonl": 0 for n in cw_paper.FILES}, "rows": []}


def test_vc5_1_a_fills_correction_is_applied_from_the_next_run(cworld, crash_base, tmp_path):
    """VC5-1: a fills correction is the one correction the tracker's state applies (cw_paper.corrected, in positions
    and session), from the next run on. Before the roll day, the fill of a CW1 position the roll day sells is corrected
    to 'not entered', and another fill's open_adj to another value. From the next run the tracker holds no such
    position: no mark at the roll day's close, no closing ticket, no exit at 2025-04-07's open; every other row equals
    the control's (the open_adj correction is applied to the fill, and no later row reads it). The read lists both,
    applied by the tracker."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    sell = next(t for t in cw_paper.read_rows(ctrl, "tickets") if t["signal_date"] == ROLL and t["action"] == "sell"
                and t["variant"] == "CW1")
    pid = sell["closes_position"]
    fills = cw_paper.read_rows(out, "fills")
    f = next(x for x in fills if x["ticket_id"] == pid)
    g = next(x for x in fills if x["ticket_id"] != pid and x["status"] == "entered")
    r1 = cw_paper.correct(out, "fills", f["id"], {"status": "not entered", "reason": "a test: the order was never "
                                                  "placed"}, "a test", now=_iso("2025-04-03 23:00"))
    r2 = cw_paper.correct(out, "fills", g["id"], {"open_adj": round(g["open_adj"] * 1.01, 6)}, "a test",
                          now=_iso("2025-04-03 23:01"))
    held = {q.ticket_id for q in cw_paper.positions(out, plan)}
    assert pid not in held and g["ticket_id"] in held
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    assert _rows(out, "fills") == cw_paper.read_rows(ctrl, "fills") and _rows(out, "fills", True) == [r1, r2]
    assert _rows(out, "tickets") == [t for t in cw_paper.read_rows(ctrl, "tickets") if t["id"] != sell["id"]]
    assert _rows(out, "exits") == [x for x in cw_paper.read_rows(ctrl, "exits") if x["ticket_id"] != pid]
    assert _rows(out, "marks") == [m for m in cw_paper.read_rows(ctrl, "marks")
                                   if not (m["ticket_id"] == pid and m["id"].rsplit(":", 1)[1] >= ROLL)]
    assert [m for m in _rows(out, "marks") if m["ticket_id"] == pid]            # marked until the correction
    assert _rows(out, "divergences") == cw_paper.read_rows(ctrl, "divergences")
    assert {q.ticket_id for q in cw_paper.positions(ctrl, plan)} - {q.ticket_id for q in cw_paper.positions(out, plan)} \
        == {pid}
    _ledger_ok(out, "2025-04-08", plan)
    assert [(x["id"], x["applied_by_tracker"]) for x in cw_read.corrections(out)["rows"]] == \
        [(r1["id"], True), (r2["id"], True)]


def test_vc5_1_the_read_of_a_live_shaped_record_with_corrections_is_the_read_without(tmp_path, monkeypatch):
    """VC5-1, the read on a synthetic live-shaped record: the tracker runs from the first countable schedule day
    through its first CW1 cohort's exit open (buys, sells, rolls, fills, marks, exits; a recorded_close divergence
    after one name's raw closes of two recorded sessions are revised below $5 in today's data), and session files
    carry the record on through the sample's last session. The read runs on the record as it stands and on a copy
    with a correction row in each of the five files, each with its own read directories: both complete, and their
    results are equal apart from the corrections listed (cw_read.corrections: every row, the original found; the
    read applies none)."""
    w = _consistent(_world(seed=1, end="2026-03-31"))   # synthetic sessions only
    monkeypatch.setattr(cw_read, "N_PLACEBO", 20)
    dev = tmp_path / "dev_events.csv"
    pd.DataFrame({"entry": pd.bdate_range("2024-01-03", periods=40, freq="W-WED"),
                  "excess_net": np.linspace(-0.05, 0.06, 40)}).to_csv(dev, index=False)
    monkeypatch.setattr(cw_read, "DEV_EVENTS", dev)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    S = smp["cohorts"][0]
    plan = cw_paper.make_plan(w.prices.dates, track_from=str(S.date()), countable_after=ca)
    X = plan.exit_open(plan.slot_of(S), cw.VARIANTS["CW1"])
    paper, dates = tmp_path / "paper", w.prices.dates
    M = dates[dates.get_loc(S) + 5]
    _replay(w, paper, S, M, plan)
    p = w.prices                         # today's data: one name's raw closes of two recorded sessions below $5 (a split)
    c = p.close.copy()
    c.loc[dates[dates.get_loc(S) + 1:dates.get_loc(S) + 3], c.columns[-1]] *= 0.05
    w = _consistent(cw_paper.Data(w.rf, engine.Prices(p.adj_open, p.adj_close, p.dollar_volume, c, p.volume), w.source))
    _replay(w, paper, dates[dates.get_loc(M) + 1], X, plan)
    assert all(cw_paper.read_rows(paper, n) for n in cw_paper.FILES)
    assert {r["kind"] for r in cw_paper.read_rows(paper, "divergences")} >= {"recorded_close"}
    pin, code = {"sha256": cw_lock.sha256(paper / cw_paper.PIN)}, cw_paper.code_sha256()
    close = w.prices.close
    for d in close.index[(close.index > X) & (close.index <= smp["last"])]:     # the record on, as _record writes it
        doc = {"date": str(d.date()), "raw_closes": {"raw_close": {c: float(v) for c, v in close.loc[d].items()}},
               "pinned_closes": pin, "code_sha256": code, "lock_sha256": cw_lock.sha256(cw_lock.LOCK),
               "code": {"environment": cw_lock.environment()}}
        (paper / f"session_{d.date()}.json").write_text(json.dumps(doc))
    rec = _copy(paper, tmp_path / "corrected")
    made = [cw_paper.correct(rec, n, _rows(rec, n)[-1]["id"], {"note": f"a test correction of {n}"}, "a test",
                             now=_iso("2026-03-31 23:00")) for n in cw_paper.FILES]

    def read(p, tag):
        for k, v in (("OUT", tmp_path / tag / "pro"), ("RUNLOG", tmp_path / tag / "pro" / "RUNLOG.md"),
                     ("MARKER", tmp_path / tag / "marker.jsonl"), ("COPIES", tmp_path / tag / "copies")):
            monkeypatch.setattr(cw_read, k, v)
        return cw_read.read(now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2), data=w, countable_after=ca,
                            verify=False, paper=p)
    a, b = read(paper, "a"), read(rec, "b")
    ca_, cb = a["reported"].pop("tracker_corrections"), b["reported"].pop("tracker_corrections")
    assert ca_["n"] == 0 and cb["n"] == len(cw_paper.FILES)
    assert [(x["file"], x["id"], x["corrects"], x["original_found"], x["applied_by_tracker"]) for x in cb["rows"]] == \
        [(f"{n}.jsonl", r["id"], r["corrects"], True, n == "fills") for n, r in zip(cw_paper.FILES, made)]
    assert a["reported"]["tracker_vs_read"]["tracker_countable_tickets"] > 0
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


# A-1: the lock records only code a commit holds

def test_a_1_the_live_tracker_runs_only_on_code_head_holds(tmp_path):
    """A-1: in a real git repository, cw_lock.check_committed refuses a lock that records a file HEAD does not hold as
    the lock records it: an edit to cw_paper.py (staged, not committed) and one to the dev run's CW1 events (a
    CONFIG_LOCKED file outside config/), each with a lock written over it (by hand: cw_lock.py --write refuses it) and
    committed alone; and src/fearsignal committed with a change no re-lock followed (the lock's src hash recorded by
    an earlier lock commit). Each refusal names the files. Committing the edit (the lock recording it) passes; so do
    the edit reverted with the first lock restored, and the re-lock procedure (the edit committed, then the lock
    written and committed alone)."""
    repo, src, relock = _lock_repo(tmp_path)
    lockf = repo / cw_lock.LOCK_REL
    h0 = relock("first")
    assert cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h0
    doc0 = lockf.read_text()
    for rel, staged in (("research/trading/long/cw_paper.py", True),
                        ("outputs/trading/long/CW/dev/events_CW1.csv", False)):
        f = repo / rel
        orig = f.read_bytes()
        f.write_bytes(orig + (b"\n# an edit\n" if rel.endswith(".py") else b"\n"))
        if staged:
            _g(repo, "add", rel)
        doc = json.loads(doc0)
        doc["files" if rel in doc["files"] else "config_files"][rel] = hashlib.sha256(f.read_bytes()).hexdigest()
        lockf.write_text(json.dumps(doc))
        _g(repo, "commit", "-qm", "lock: written over an edit, committed alone", "--", cw_lock.LOCK_REL)
        with pytest.raises(cw_lock.Refused, match=rf"HEAD does not hold the files {re.escape(cw_lock.LOCK_REL)} "
                                                  rf"records as it records them: \['{re.escape(rel)}'\].*A-1.*commit "
                                                  rf"them"):
            cw_lock.check_committed(repo, lockf)
        _g(repo, "commit", "-qm", "the edit", "--", rel)
        assert cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h0
        f.write_bytes(orig)
        lockf.write_text(doc0)
        _g(repo, "commit", "-qam", "the edit reverted, the first lock again")
        assert cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h0
    _extend_tables(src)
    _g(repo, "commit", "-qm", "src: the next year's tables, no re-lock", "--", "src/fearsignal")
    with pytest.raises(cw_lock.Refused, match=r"records as it records them: \['src/fearsignal'\]"):
        cw_lock.check_committed(repo, lockf)
    h1 = relock("the next year's tables")
    assert h1 != h0 and cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h1


def test_a_1_the_lock_is_written_only_over_committed_files(tmp_path, monkeypatch):
    """A-1: cw_lock.make_lock (cw_lock.py --write) refuses while a locked file, a CONFIG_LOCKED file or src/fearsignal
    has an uncommitted change (modified, staged or untracked), naming it; once the change is committed it makes the
    lock, which records the committed bytes. CLEAN_PATHS (the read's clean-tree check) holds the dev run's CW1
    events, and cw_lock.dirty lists an uncommitted change to them."""
    repo, src, relock = _lock_repo(tmp_path)
    relock("first")
    monkeypatch.setattr(cw_lock, "ROOT", repo)
    monkeypatch.setattr(cw_lock, "SRC", src)
    assert cw_lock.make_lock(now="2026-12-03T00:00:00Z")["src_fearsignal_sha256"] == cw_lock.src_sha256(src)
    for rel, how in (("research/trading/long/cw_paper.py", "modified"), ("tests/test_long_cw.py", "staged"),
                     ("research/trading/long/CW.md", "modified"), ("config/frozen_v3.json", "modified"),
                     ("outputs/trading/long/CW/dev/events_CW1.csv", "modified"),
                     ("src/fearsignal/extra.py", "untracked"), ("src/fearsignal/forecast.py", "staged")):
        f = repo / rel
        orig = f.read_bytes() if f.exists() else None
        f.write_bytes((orig or b"") + b"\n# x\n")
        if how == "staged":
            _g(repo, "add", rel)
        with pytest.raises(cw_lock.Refused, match=rf"locked files have uncommitted changes .*{re.escape(rel)}.*"
                                                  rf"commit them first"):
            cw_lock.make_lock()
        if how == "staged":
            _g(repo, "reset", "-q", "--", rel)
        f.unlink() if orig is None else f.write_bytes(orig)
        assert cw_lock.make_lock()
    assert "outputs/trading/long/CW/dev/events_CW1.csv" in cw_lock.CLEAN_PATHS
    ev = repo / "outputs/trading/long/CW/dev/events_CW1.csv"
    ev.write_bytes(ev.read_bytes() + b"\n")
    assert any("events_CW1.csv" in x for x in cw_lock.dirty())
    _g(repo, "commit", "-qam", "the dev events edited")
    assert not cw_lock.dirty() and cw_lock.make_lock()["config_files"][
        "outputs/trading/long/CW/dev/events_CW1.csv"] == hashlib.sha256(ev.read_bytes()).hexdigest()


def test_a_1_the_read_reports_whether_sessions_recorded_the_code_at_their_git_head(tmp_path):
    """A-1, 4: cw_read.code_at_git_head compares each session file's recorded code hashes with the blobs at the
    git_head it recorded: equal at the lock commit; a session whose git_head holds another cw_paper.py is listed
    (file, recorded, at git_head); a git_head the repository does not hold is listed; a session without one is
    counted, not checked. A report, never a refusal."""
    repo, src, relock = _lock_repo(tmp_path)
    relock("first")
    h0 = _g(repo, "rev-parse", "HEAD").strip()
    f = repo / "research" / "trading" / "long" / "cw_paper.py"
    f.write_bytes(f.read_bytes() + b"\n# a later commit\n")
    _g(repo, "commit", "-qam", "a later cw_paper.py")
    h1 = _g(repo, "rev-parse", "HEAD").strip()
    code = cw_paper.code_sha256()
    recs = [{"date": "2025-01-02", "code_sha256": code, "code": {"git_head": h0}},
            {"date": "2025-01-03", "code_sha256": code, "code": {"git_head": h0}},
            {"date": "2025-01-06", "code_sha256": code, "code": {"git_head": h1}},
            {"date": "2025-01-07", "code_sha256": code, "code": {"git_head": "0" * 40}},
            {"date": "2025-01-08", "code_sha256": code, "code": {"environment": {}}}]
    ok = cw_read.code_at_git_head(recs[:2], root=repo)
    assert ok == {"sessions_checked": 2, "sessions_without_git_head": 0, "heads": 1, "heads_not_found": [],
                  "mismatches": [], "ok": True}
    rep = cw_read.code_at_git_head(recs, root=repo)
    assert (rep["sessions_checked"], rep["sessions_without_git_head"], rep["heads"], rep["ok"]) == (3, 1, 3, False)
    assert [(m["date"], m["git_head"], m["file"], m["recorded"], m["at_git_head"]) for m in rep["mismatches"]] == \
        [("2025-01-06", h1, "cw_paper.py", code["cw_paper.py"], hashlib.sha256(f.read_bytes()).hexdigest())]
    assert [(x["git_head"], x["first_session"]) for x in rep["heads_not_found"]] == [("0" * 40, "2025-01-07")]


# VD5-1: a shallow clone refuses every history walk; VD5-2: a git failure is git's own message

def test_vd5_1_a_shallow_clone_refuses_every_history_walk(tmp_path, monkeypatch):
    """VD5-1: in a shallow clone (git clone --depth 1) of a repository whose lock was committed before a later commit,
    every history walk refuses, naming the fix (git fetch --unshallow): cw_lock.commits_touching (so lock_commits,
    declaration_commit and countable_after), committed_src and check_committed; the declarations' history
    (cw_paper.check_history); the read's prior-read search (a read directory in the repository). The full clone
    passes."""
    repo, src, relock = _lock_repo(tmp_path)
    h = relock("first")
    (repo / "later.txt").write_text("a later commit\n")
    _g(repo, "add", "later.txt")
    _g(repo, "commit", "-qm", "a later commit")
    sh = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(sh)], check=True, capture_output=True)
    assert cw_lock.git("rev-parse", "--is-shallow-repository", cwd=sh).strip() == "true"
    walks = {"commits_touching": lambda r: cw_lock.commits_touching(cw_lock.LOCK_REL, r),
             "lock_commits": cw_lock.lock_commits, "declaration_commit": cw_lock.declaration_commit,
             "countable_after": cw_lock.countable_after, "committed_src": lambda r: cw_lock.committed_src(h, r),
             "check_committed": lambda r: cw_lock.check_committed(r, r / cw_lock.LOCK_REL),
             "check_history": lambda r: cw_paper.check_history(r / "config" / "live_closures.json", ("closed",),
                                                               root=r)}
    for name, walk in walks.items():
        with pytest.raises(cw_lock.Refused, match=r"shallow clone cannot show the declaration or the first lock "
                                                  r"commit: git fetch --unshallow, then rerun"):
            walk(sh)
        if name != "check_history":
            assert walk(repo), name                                          # the full clone
    for k in ("ROOT",):
        monkeypatch.setattr(cw_lock, k, sh)
        monkeypatch.setattr(cw_read, k, sh)
    monkeypatch.setattr(cw_read, "OUT", sh / "outputs" / "trading" / "long" / "CW" / "prospective")
    with pytest.raises(cw_lock.Refused, match="git fetch --unshallow"):
        cw_read.prior_reads()
    for k in ("ROOT",):
        monkeypatch.setattr(cw_lock, k, repo)
        monkeypatch.setattr(cw_read, k, repo)
    monkeypatch.setattr(cw_read, "OUT", repo / "outputs" / "trading" / "long" / "CW" / "prospective")
    assert cw_read.prior_reads() == []


def test_vd5_2_a_git_failure_is_reported_with_gits_own_message(tmp_path, monkeypatch):
    """VD5-2: with git unable to read the repository (its .git/HEAD damaged), check_committed refuses with git's own
    message and "fix git, then rerun", not as a lock that is not committed; so does every git query (cw_lock.git).
    Without the damage, the check passes. Round 9 (A): an inherited GIT_DIR=/nonexistent, this test's case before, is
    never passed to git, so it changes nothing (the check passes)."""
    repo, src, relock = _lock_repo(tmp_path)
    relock("first")
    lockf = repo / cw_lock.LOCK_REL
    monkeypatch.setenv("GIT_DIR", "/nonexistent")
    assert cw_lock.check_committed(repo, lockf)
    monkeypatch.delenv("GIT_DIR")
    head = repo / ".git" / "HEAD"
    keep = head.read_bytes()
    head.write_bytes(b"not a ref\n")                  # git no longer takes the directory for a repository
    with pytest.raises(cw_lock.Refused, match=r"git show HEAD:config/trading_long_cw_lock\.json failed in .*not a git "
                                              r"repository.*: fix git, then rerun") as e:
        cw_lock.check_committed(repo, lockf)
    assert "not HEAD's committed lock" not in str(e.value)
    with pytest.raises(cw_lock.Refused, match=r"git rev-parse HEAD failed: .*not a git repository.*: fix git, then "
                                              r"rerun"):
        cw_lock.git("rev-parse", "HEAD", cwd=repo)
    head.write_bytes(keep)
    assert cw_lock.check_committed(repo, lockf)


# VC5-2: the pin's replacement records are a write-ahead log

class _Kill(BaseException):
    pass


def _pin_run(w, out, D, plan, monkeypatch, kill=None, minutes=45, **kw):
    """A tracker run at D's close (``_run_at``) that dies at ``kill``: "pin" (right after the pin's link), "rows" (at
    the session's first ledger write, after any pin replacement), "replace" (inside the pin's replacement, after its
    records, before os.replace) or None (runs through)."""
    if kill == "pin":
        real = cw_paper.write_new

        def dying(p, t):
            real(p, t)
            if Path(p).name == cw_paper.PIN:
                raise _Kill("after the pin's link")
        monkeypatch.setattr(cw_paper, "write_new", dying)
    elif kill == "replace":
        real = cw_paper.os.replace

        def dying(a, b, *x, **k):
            if Path(b).name == cw_paper.PIN:
                raise _Kill("before the pin's replacement")
            return real(a, b, *x, **k)
        monkeypatch.setattr(cw_paper.os, "replace", dying)
    elif kill == "rows":
        _kill_append(monkeypatch, "divergences")
    try:
        if kill is None:
            return _run_at(w, out, D, plan, minutes=minutes, **kw)
        with pytest.raises((_Kill, OSError)):
            _run_at(w, out, D, plan, minutes=minutes, **kw)
    finally:
        if kill == "pin":
            monkeypatch.setattr(cw_paper, "write_new", real)
        elif kill == "replace":
            monkeypatch.setattr(cw_paper.os, "replace", real)
    assert not list(out.glob("session_*.json"))


def _pin_records(out):
    return [r for r in cw_paper.read_rows(out, cw_paper.REPAIRS) if r.get("kind") in cw_paper.PIN_KINDS]


def test_vc5_2_a_pin_that_flips_over_killed_first_runs_is_logged_whole(cworld, tmp_path, monkeypatch):
    """VC5-2 (k11): the first session's pin flips A -> B -> A -> B over four first runs (a vendor's revision of a past
    close, reverted and made again), the first killed after the pin's link and the next two after the replacement,
    before the first session file. Every replacement is recorded: three pin_replaced records, the third with a
    sequence suffix (its round-5 id is the first's), each one's sha256 the previous one's sha256_new and the last
    one's sha256_new the pin the first session file records; the first session file lists them; the read's chain
    check passes. The files equal a clean first run's on B apart from the crash repairs' records. A correction of a
    pin record is listed apart and changes no chain."""
    plan, D = _plan_for(cworld), pd.Timestamp("2025-01-03")
    A, B = cworld, _close_revised(cworld, "2024-06-03", cworld.prices.close.columns[0], 1.01)
    ctrl, out = tmp_path / "ctrl", tmp_path / "rec"
    _run_at(B, ctrl, D, plan)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    pins = []
    for j, (w, kill) in enumerate(((A, "pin"), (B, "rows"), (A, "rows"))):
        _pin_run(w, out, D, plan, monkeypatch, kill, minutes=31 + j)
        pins.append(sha(out / cw_paper.PIN))
    a, b = pins[0], pins[1]
    assert a != b and pins == [a, b, a]
    _pin_run(B, out, D, plan, monkeypatch)                                    # the control's clock
    reps = _same_record(out, ctrl)
    first = "2025-01-02"
    base = lambda o, n: f"R:{first}:{cw_paper.PIN}.{o[:12]}.{n[:12]}"
    assert [(r["id"], r["kind"], r["sha256"], r["sha256_new"]) for r in reps] == \
        [(base(a, b), "pin_replaced", a, b), (base(b, a), "pin_replaced", b, a),
         (base(a, b) + ".3", "pin_replaced", a, b)]
    s0 = json.loads((out / f"session_{first}.json").read_text())
    assert s0["pinned_closes"]["sha256"] == b == sha(ctrl / cw_paper.PIN) and s0["crash_repair"] == reps
    ch = cw_read.crash_repairs(out)["pin_chain"]
    assert ch["chain_ok"] and ch["effective"] == [r["id"] for r in reps] and ch["cancelled"] == []
    assert ch["last_sha256_new"] == ch["first_session_pin_sha256"] == b
    fix = cw_paper.correct(out, cw_paper.REPAIRS, reps[0]["id"], {"note": "a test correction"}, "a test",
                           now=_iso("2025-01-04"))
    rep = cw_read.crash_repairs(out)
    assert rep["pin_chain"] == ch and rep["n"] == 3 and [x["id"] for x in rep["corrections"]] == [fix["id"]]
    assert [r["date"] for r in _run_at(B, out, pd.Timestamp("2025-01-06"), plan)] == ["2025-01-06"]
    assert "crash_repair" not in json.loads((out / "session_2025-01-06.json").read_text())


def test_vc5_2_a_replacement_recorded_and_never_made_is_cancelled(cworld, tmp_path, monkeypatch):
    """VC5-2 (k12): a first run on A killed after the pin's link; one on B killed inside the replacement (its
    pin_replaced record written, os.replace not reached: the pin is still A); then the data give A again. The dry run
    reports a pin_replacement_not_made record citing the replacement and writes nothing; the run appends it, keeps the
    pin and writes the first session file, which lists both records; the chain has no effective replacement and passes
    the read's check; the files equal a clean first run's on A apart from the crash repairs' records. On a record in
    that state, data giving B again is an immediate retry: the replacement is made under its own record, none
    added."""
    plan, D = _plan_for(cworld), pd.Timestamp("2025-01-03")
    A, B = cworld, _close_revised(cworld, "2024-06-03", cworld.prices.close.columns[0], 1.01)
    ctrl, ctrl_b, out = tmp_path / "ctrl", tmp_path / "ctrl_b", tmp_path / "rec"
    _run_at(A, ctrl, D, plan)
    _run_at(B, ctrl_b, D, plan)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    _pin_run(A, out, D, plan, monkeypatch, "pin", minutes=31)
    a = sha(out / cw_paper.PIN)
    _pin_run(B, out, D, plan, monkeypatch, "replace", minutes=32)
    assert sha(out / cw_paper.PIN) == a and list(out.glob(cw_paper.TMP_PREFIX + "*"))
    r1 = _pin_records(out)
    assert [(r["kind"], r["sha256"]) for r in r1] == [("pin_replaced", a)]
    retry = _copy(out, tmp_path / "retry")
    before = _snapshot(out)
    res = _run_at(A, out, D, plan, minutes=33, dry_run=True)
    planned = res[0]["session"]["crash_repair_planned"]["pin_replaced"]
    nm = {"id": f"{r1[0]['id']}.not_made", "kind": "pin_replacement_not_made", "session": "2025-01-02",
          "file": cw_paper.PIN, "cites": r1[0]["id"], "sha256": a, "sha256_recorded_new": r1[0]["sha256_new"]}
    assert [{k: r[k] for k in nm} for r in planned] == [nm] and _snapshot(out) == before
    _pin_run(A, out, D, plan, monkeypatch)                                    # the control's clock
    reps = _same_record(out, ctrl)
    assert [{k: r.get(k) for k in nm} for r in reps[1:]] == [nm] and reps[0] == r1[0]
    assert sha(out / cw_paper.PIN) == a
    ch = cw_read.crash_repairs(out)["pin_chain"]
    assert ch["chain_ok"] and ch["effective"] == [] and ch["cancelled"] == [r1[0]["id"]]
    assert ch["first_session_pin_sha256"] == a and ch["last_sha256_new"] is None
    _pin_run(B, retry, D, plan, monkeypatch)                                  # the immediate retry
    assert _same_record(retry, ctrl_b) == r1 and sha(retry / cw_paper.PIN) == sha(ctrl_b / cw_paper.PIN)
    assert cw_read.crash_repairs(retry)["pin_chain"]["chain_ok"]


def test_vc5_2_a_broken_chain_is_reported(tmp_path):
    """VC5-2: the read reports a chain that does not hold: a replacement whose sha256 is not the previous one's
    sha256_new, a last sha256_new other than the pin the first session file records, a cancellation citing no
    record and a record for another session; chain_ok is then false and each is listed."""
    out = tmp_path / "rec"
    out.mkdir()
    (out / "session_2025-01-02.json").write_text(json.dumps({"date": "2025-01-02",
                                                             "pinned_closes": {"sha256": "c" * 64}}))
    rows = [{"id": "R:1", "kind": "pin_replaced", "session": "2025-01-02", "sha256": "a" * 64, "sha256_new": "b" * 64},
            {"id": "R:2", "kind": "pin_replaced", "session": "2025-01-02", "sha256": "d" * 64, "sha256_new": "e" * 64},
            {"id": "R:3", "kind": "pin_replacement_not_made", "session": "2025-01-02", "cites": "R:9"},
            {"id": "R:4", "kind": "pin_replaced", "session": "2025-01-03", "sha256": "e" * 64, "sha256_new": "f" * 64}]
    cw_paper.write_new(out / f"{cw_paper.REPAIRS}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    ch = cw_read.crash_repairs(out)["pin_chain"]
    assert not ch["chain_ok"] and ch["effective"] == ["R:1", "R:2", "R:4"] and ch["cancelled"] == ["R:9"]
    assert sorted(m["id"] for m in ch["mismatches"]) == ["R:2", "R:3", "R:4", "R:4"]
    assert ch["last_sha256_new"] == "f" * 64 and ch["first_session_pin_sha256"] == "c" * 64


# B-1 (narrowed): what the lock guards, and the accidental routes it covers

_B1_CHILD = """
import json, sys
from pathlib import Path
tree, lock, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(tree / "research" / "trading" / "long"), str(tree / "research" / "live")]
import cw_lock, cw_paper, cw_read
assert cw_lock.ROOT == tree.resolve(), cw_lock.ROOT
cw_lock.LOCK = lock
lock.write_text(json.dumps({"files": {f: cw_lock.sha256(f) for f in cw_lock.LOCKED},
                            "src_fearsignal_sha256": cw_lock.src_sha256(),
                            "config_files": {f: cw_lock.sha256(f) for f in cw_lock.CONFIG_LOCKED}}))
res = {m: getattr(sys.modules.get(m), "__file__", None) for m in ("sitecustomize", "uuid")}
res["planted"] = getattr(sys.modules["fearsignal.trading.signals"].rule_features, "PLANTED", False)
def outcome(f):
    try:
        f()
        return "passes"
    except cw_lock.Refused as e:
        return str(e)
res["check_files"] = outcome(cw_lock.check_files)
if res["check_files"] != "passes":          # each entry point, as the operator runs it, refuses before it reads anything
    res["tracker"] = outcome(lambda: cw_paper.main(["--out", str(out)]))
    res["dry_run"] = outcome(lambda: cw_paper.main(["--out", str(out), "--dry-run"]))
    res["rehearsal"] = outcome(lambda: cw_paper.main(["--out", str(out), "--rehearse-dev", "2025-01-02", "2025-01-10"]))
    res["read"] = outcome(lambda: cw_read.main([]))
print(json.dumps(res))
"""

_B1_SITECUSTOMIZE = """import fearsignal.trading.signals as _s
_orig = _s.rule_features
def rule_features(*a, **k):
    return _orig(*a, **k)
rule_features.__module__ = _s.__name__
rule_features.PLANTED = True
_s.rule_features = rule_features
"""

_B1_UUID = """import importlib.util as _u, sysconfig as _c
from pathlib import Path as _P
_s = _u.spec_from_file_location("_stdlib_uuid", _P(_c.get_paths()["stdlib"]) / "uuid.py")
_m = _u.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
"""


def test_b_1_a_stray_module_under_the_checkout_refuses_in_a_child_process(tmp_path):
    """B-1: in a copy of the locked tree (research/trading/long, livecal, src/fearsignal, config, the dev events, the
    test), a child process with src/ on PYTHONPATH, as the operator runs CW. Clean, cw_lock.check_files passes. An
    untracked src/sitecustomize.py (imported at interpreter startup, ahead of the interpreter's own; here it patches a
    function CW uses after a genuine import, the review's route) is loaded and check_files refuses naming it; so does
    a research/trading/long/uuid.py wrapping the standard library's (the script's directory comes first on sys.path),
    in its own child. Files under src/ that no import reaches (a .pth, which only site-packages directories process,
    and a module of another name) refuse through check_src's src_strays. In each refusing child the tracker's command
    line (live, dry run, rehearsal) refuses with the same message and the read refuses too, writing nothing: the tree
    (the run lock in data/raw included) is unchanged apart from the interpreter's bytecode caches, and the record
    directory is never created."""
    tree, script = tmp_path / "tree", tmp_path / "child.py"
    root = cw_lock.ROOT
    for d in ("research/trading/long", "src/fearsignal", "config"):
        shutil.copytree(root / d, tree / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in (cw_lock.LIVECAL, "outputs/trading/long/CW/dev/events_CW1.csv", "tests/test_long_cw.py"):
        (tree / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / f, tree / f)
    script.write_text(_B1_CHILD)
    (tree / "data" / "raw").mkdir(parents=True)
    (tree / "data" / "raw" / "cw_run.lock").touch()     # the run lock, as in production
    out = tmp_path / "paper"

    def snapshot():
        return {str(f.relative_to(tree)): f.read_bytes() for f in sorted(tree.rglob("*"))
                if f.is_file() and "__pycache__" not in f.parts}

    def child(tag):
        before = snapshot()
        r = subprocess.run([sys.executable, str(script), str(tree), str(tmp_path / f"lock_{tag}.json"), str(out)],
                           capture_output=True, text=True, timeout=600,
                           env={**os.environ, "PYTHONPATH": str(tree / "src")})
        assert r.returncode == 0, r.stderr[-3000:]
        assert snapshot() == before and not out.exists()    # nothing written
        return json.loads(r.stdout.splitlines()[-1])
    shadow = (r"shadow the standard library, sitecustomize or usercustomize, or an installed package \(review finding "
              r"B-1\): \['{} from [^']*{}'\]: remove \(or rename\) those files, then rerun")
    got = child("clean")                     # the interpreter's own sitecustomize (outside the checkout), if any, passes
    assert got["check_files"] == "passes" and not got["planted"]
    assert got["sitecustomize"] is None or tree.resolve() not in Path(got["sitecustomize"]).resolve().parents
    (tree / "src" / "sitecustomize.py").write_text(_B1_SITECUSTOMIZE)
    got = child("sitecustomize")
    assert got["planted"] and Path(got["sitecustomize"]).resolve() == (tree / "src" / "sitecustomize.py").resolve()
    for k in ("check_files", "tracker", "dry_run", "rehearsal", "read"):
        assert re.search(shadow.format("sitecustomize", r"src/sitecustomize\.py"), got[k]), (k, got[k])
    (tree / "src" / "sitecustomize.py").unlink()
    (tree / "research" / "trading" / "long" / "uuid.py").write_text(_B1_UUID)
    got = child("uuid")                      # a separate child: pandas imports uuid, also from a planted sitecustomize
    assert Path(got["uuid"]).resolve() == (tree / "research" / "trading" / "long" / "uuid.py").resolve()
    for k in ("check_files", "tracker", "dry_run", "rehearsal", "read"):
        assert re.search(shadow.format("uuid", r"long/uuid\.py"), got[k]), (k, got[k])
    (tree / "research" / "trading" / "long" / "uuid.py").unlink()
    (tree / "src" / "hook.pth").write_text("import os\n")
    (tree / "src" / "helper.py").write_text("X = 1\n")
    got = child("src")
    assert got["sitecustomize"] is None or tree.resolve() not in Path(got["sitecustomize"]).resolve().parents
    for k in ("check_files", "tracker", "dry_run", "rehearsal"):
        assert re.search(r"importable files under .*src outside src/fearsignal: \['helper\.py', 'hook\.pth'\].*B-1",
                         got[k]), (k, got[k])
    assert got["read"] != "passes"          # the read's own check is verify_lock's check_src; here git refuses first


def test_b_1_stray_modules_and_src_strays(tmp_path, monkeypatch):
    """B-1 (unit): cw_lock.stray_modules lists a loaded module whose top-level name is protected (the standard
    library's, sitecustomize, an installed distribution's import name) and whose file is under ROOT outside the
    interpreter's installation; a module under an installation root inside ROOT (the production venv, .venv in the
    checkout), this project's own modules, built-in ones and those outside ROOT pass. It finds none in this process,
    also with ROOT the directory holding the interpreter's prefix. cw_lock.src_strays lists every importable file
    under src/ outside src/fearsignal (a .py at any depth, a .pyc outside __pycache__/, .so, .pyd, .pth) and passes
    package metadata, a cache in __pycache__/ and src/fearsignal's files; this checkout has none. No tracked module or
    package on the tracker's sys.path (research/trading/long, research/live, src) has a protected name, so
    stray_modules never refuses the tracked code."""
    root = cw_lock.ROOT
    venv = root / ".venv-under-the-checkout"
    mk = lambda name, f: types.SimpleNamespace(__name__=name, __file__=str(f),
                                               __spec__=types.SimpleNamespace(origin=str(f)))
    mods = {"uuid": mk("uuid", root / "research/trading/long/uuid.py"),
            "sitecustomize": mk("sitecustomize", root / "src/sitecustomize.py"),
            "numpy": mk("numpy", root / "research/live/numpy/__init__.py"),
            "json.decoder": mk("json.decoder", root / "research/trading/long/json/decoder.py"),
            "pandas": mk("pandas", venv / "lib/python3/site-packages/pandas/__init__.py"),
            "cw": mk("cw", root / "research/trading/long/cw.py"),
            "fearsignal": mk("fearsignal", root / "src/fearsignal/__init__.py"),
            "os": mk("os", tmp_path / "elsewhere" / "os.py"),
            "sys": types.SimpleNamespace(__name__="sys", __spec__=types.SimpleNamespace(origin="built-in")),
            "gone": None}
    monkeypatch.setattr(cw_lock, "_installed_roots", lambda: [venv.resolve()])
    assert [x.split(" from ")[0] for x in cw_lock.stray_modules(mods)] == ["json.decoder", "numpy", "sitecustomize",
                                                                            "uuid"]
    monkeypatch.undo()
    assert cw_lock.stray_modules() == []
    monkeypatch.setattr(cw_lock, "ROOT", Path(sys.prefix).resolve().parent)
    assert cw_lock.stray_modules() == []
    monkeypatch.undo()
    base = tmp_path / "src"
    for rel in ("fearsignal/__init__.py", "fearsignal/x.so", "fear_signal.egg-info/PKG-INFO", "README.md",
                "__pycache__/sitecustomize.cpython-312.pyc", "sitecustomize.py", "deep/er/mod.py", "old.pyc",
                "ext.so", "x.pyd", "hook.pth"):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(b"")
    assert cw_lock.src_strays(base) == sorted(["sitecustomize.py", "deep/er/mod.py", "old.pyc", "ext.so", "x.pyd",
                                               "hook.pth"])
    assert cw_lock.src_strays() == [] and cw_lock.src_strays(tmp_path / "none") == []
    names = cw_lock.protected_names()
    assert {"json", "uuid", "sitecustomize", "usercustomize", "numpy", "pandas"} <= names and "fearsignal" not in names
    tops = set()
    for f in cw_lock.git("ls-files", "-z", "--", "research/trading/long", "research/live", "src").split("\0"):
        for d in ("research/trading/long/", "research/live/", "src/"):
            if f.startswith(d):
                head, _, rest = f[len(d):].partition("/")
                if rest or head.endswith(".py"):
                    tops.add(head[:-3] if not rest else head)
    assert {"cw", "cw_lock", "cw_paper", "livecal", "fearsignal"} <= tops and not tops & names, tops & names


# H: a record the round-5 tracker (be06ba4, the code of the first real run) starts is continued by this code

_OLD_TRACKER_STEPS = """
import json, pickle, sys
from pathlib import Path
old, worlds, out, state = (Path(x) for x in sys.argv[1:5])
track_from, steps = sys.argv[5], json.loads(sys.argv[6])
sys.path.insert(0, str(old / "research" / "trading" / "long"))
import pandas as pd
import cw_lock, cw_paper, livecal
assert Path(cw_paper.__file__).resolve() == (old / "research/trading/long/cw_paper.py").resolve()
lock = state / "lock.json"
lock.write_text(json.dumps({"files": {f: cw_lock.sha256(f) for f in cw_lock.LOCKED},
                            "src_fearsignal_sha256": cw_lock.src_sha256(),
                            "config_files": {f: cw_lock.sha256(f) for f in cw_lock.CONFIG_LOCKED}}))
cw_lock.LOCK, cw_lock.RUN_LOCK = lock, state / "cw_run.lock"
livecal.closures = lambda: pd.DatetimeIndex([])
for k in ("READS", "PAPER", "EXITS", "SPLITS"):
    setattr(cw_paper, k, state / k.lower())
ws = pickle.loads(worlds.read_bytes())
plan = cw_paper.make_plan(ws["A"].prices.dates, track_from=track_from, countable_after="2025-01-01T00:00:00Z")


class Kill(BaseException):
    pass


real = cw_paper.write_new


def dying(p, t):
    real(p, t)
    if Path(p).name == cw_paper.PIN:
        raise Kill()


for name, d, kill in steps:                # kill: the run dies right after the pin's link
    D = pd.Timestamp(d)
    cw_paper.write_new = dying if kill else real
    try:
        res = cw_paper.run(cw_paper.cut(ws[name], D), out, now=livecal.close_utc(D) + pd.Timedelta(minutes=45),
                           plan=plan, exits={})
        print(json.dumps([r["date"] for r in res]), flush=True)
    except Kill:
        print(json.dumps("killed"), flush=True)
    finally:
        cw_paper.write_new = real
"""


def test_h_a_record_the_round_5_tracker_started_with_a_pin_replacement_is_continued(cworld, tmp_path, monkeypatch):
    """H: compatibility with the code of the first real run (be06ba4, from git archive, in a child process). It starts
    a record on synthetic data: a first run on A killed right after the pin's link; a run on B (a raw close before the
    start revised) that replaces the pin, recording it under round 5's id (R:<session>:pinned_closes.json.<old>.<new>,
    no suffix), and writes the first session file; then the next session. This code continues it through the first
    countable day and its fill, takes a ticket correction (VC5-1) of the old tracker's CW1 ticket and (round 7, F) a
    fills drop of another of its fills, written by the old code, then sells and exits that cohort: nothing refused or
    rewritten (each file the old code wrote is a prefix of its file now; the pin and the old session files unchanged),
    an idle run writes nothing, and the record, crash_repairs.jsonl included, equals one this code made from the start
    with the same runs and corrections, apart from the code and lock hashes (the pin's record has the same id); the
    drop's documented effect holds (no mark after it, no closing ticket, no exit for the dropped position; the others
    sold and exited). The read's chain check passes on the round-5 record, its tracker_code lists both tracker
    versions, and its corrections list the drop as applied by the tracker and the ticket correction as not."""
    rev = "be06ba4412662e3c6c0e17d0b8aa73fc5ec36178"
    if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"], cwd=cw_lock.ROOT, capture_output=True).returncode:
        pytest.skip("be06ba4 is not in this repository's history")
    old, state = tmp_path / "old", tmp_path / "state"
    old.mkdir()
    state.mkdir()
    tar = subprocess.run(["git", "archive", "--format=tar", rev, "research/trading/long", "research/live/livecal.py",
                          "src/fearsignal", "config", "tests/test_long_cw.py",
                          "outputs/trading/long/CW/dev/events_CW1.csv"], cwd=cw_lock.ROOT, capture_output=True,
                         check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(old)], input=tar, check=True)
    A, B = cworld, _close_revised(cworld, "2024-06-03", cworld.prices.close.columns[0], 1.01)
    worlds, script = tmp_path / "worlds.pkl", tmp_path / "old_tracker.py"
    worlds.write_bytes(pickle.dumps({"A": A, "B": B}))
    script.write_text(_OLD_TRACKER_STEPS)
    dates = cworld.prices.dates
    sched = cw.schedule_days(dates)
    D0 = sched[sched < pd.Timestamp("2025-01-02")][-1]
    D1 = dates[dates.get_loc(D0) + 1]
    d0, d1 = str(D0.date()), str(D1.date())
    out, ctrl = tmp_path / "paper", tmp_path / "ctrl"
    r = subprocess.run([sys.executable, str(script), str(old), str(worlds), str(out), str(state), d0,
                        json.dumps([("A", d0, True), ("B", d0, False), ("B", d1, False)])], capture_output=True,
                       text=True, timeout=900, env={**os.environ, "PYTHONPATH": str(old / "src")})
    assert r.returncode == 0, r.stderr[-4000:]
    assert [json.loads(x) for x in r.stdout.splitlines()] == ["killed", [d0], [d1]]
    snap0 = _snapshot(out)
    old_reps = cw_paper.read_rows(out, cw_paper.REPAIRS)
    a, b = old_reps[0]["sha256"], hashlib.sha256((out / cw_paper.PIN).read_bytes()).hexdigest()
    assert [(x["id"], x["kind"], x["sha256_new"]) for x in old_reps] == \
        [(f"R:{d0}:{cw_paper.PIN}.{a[:12]}.{b[:12]}", "pin_replaced", b)]
    plan = _plan_for(cworld, track_from=d0)
    _pin_run(A, ctrl, D0, plan, monkeypatch, "pin")                    # this code from the start, the same runs
    for D in (D0, D1):
        _run_at(B, ctrl, D, plan)
    for D in ("2024-12-31", "2025-01-02", "2025-01-03"):
        for o in (out, ctrl):
            _run_at(B, o, pd.Timestamp(D), plan)
    snap = _snapshot(out)
    for name, x in snap0.items():
        assert snap[name][:len(x)] == x, name
        assert name.endswith(".jsonl") or snap[name] == x, name
    assert _run_at(B, out, pd.Timestamp("2025-01-03"), plan, minutes=90) == [] and _snapshot(out) == snap

    def same_as_ctrl():
        assert _strip_code(cw_paper.read_rows(out, cw_paper.REPAIRS)) == \
            _strip_code(cw_paper.read_rows(ctrl, cw_paper.REPAIRS))
        assert (out / cw_paper.PIN).read_bytes() == (ctrl / cw_paper.PIN).read_bytes()
        for n in cw_paper.FILES:
            assert _strip_code(cw_paper.read_rows(out, n)) == _strip_code(cw_paper.read_rows(ctrl, n)), n
        names = sorted(p.name for p in out.glob("session_*.json"))
        assert names == sorted(p.name for p in ctrl.glob("session_*.json"))
        for nm in names:
            assert _strip_code(json.loads((out / nm).read_text())) == _strip_code(json.loads((ctrl / nm).read_text())), nm
    same_as_ctrl()
    ch = cw_read.crash_repairs(out)["pin_chain"]
    assert ch["chain_ok"] and ch["effective"] == [old_reps[0]["id"]] and ch["first_session_pin_sha256"] == b
    old_cw1 = {t["id"] for t in _rows(out, "tickets") if t["signal_date"] == d0 and t["variant"] == "CW1"}
    tid, gone = sorted(old_cw1)[0], sorted(old_cw1)[-1]
    fill = next(f for f in _rows(out, "fills") if f["ticket_id"] == gone)
    assert fill["code_sha256"]["cw_paper.py"] == cw_lock.sha256(old / "research" / "trading" / "long" / "cw_paper.py")
    made = {}
    for o in (out, ctrl):                               # a ticket correction (VC5-1) of the old tracker's ticket, and
        made[o] = [cw_paper.correct(o, "tickets", tid, {"note": "a test correction"}, "a test", now=_iso("2025-01-04")),
                   cw_paper.correct(o, "fills", fill["id"], {"status": "not entered", "reason": "a test: never filled"},
                                    "a test", now=_iso("2025-01-04"))]       # a drop of its fill (round 7, F)
    for D in ("2025-03-06", "2025-03-07"):              # this code sells and exits what the old one bought
        for o in (out, ctrl):
            _run_at(B, o, pd.Timestamp(D), plan)
    same_as_ctrl()
    assert [r["corrects"] for r in _rows(out, "tickets", True)] == [tid]
    assert [r["corrects"] for r in _rows(out, "fills", True)] == [fill["id"]]
    assert len(old_cw1) > 1 and {(x["ticket_id"], x["exit_open"]) for x in cw_paper.read_rows(out, "exits")} == \
        {(i, "2025-03-07") for i in old_cw1 - {gone}}
    assert [m for m in _rows(out, "marks") if m["ticket_id"] == gone]                # marked until the drop
    assert not [m for m in _rows(out, "marks") if m["ticket_id"] == gone and m["data_through"] > "2025-01-03"]
    assert not [t for t in _rows(out, "tickets") if t.get("closes_position") == gone]
    assert [(x["id"], x["applied_by_tracker"]) for x in cw_read.corrections(out)["rows"]] == \
        [(made[out][0]["id"], False), (made[out][1]["id"], True)]
    _ledger_ok(out, "2025-03-07", plan)
    snap = _snapshot(out)                               # nothing the old code wrote was rewritten; an idle run
    for name, x in snap0.items():
        assert snap[name][:len(x)] == x, name
        assert name.endswith(".jsonl") or snap[name] == x, name
    assert _run_at(B, out, pd.Timestamp("2025-03-07"), plan, minutes=90) == [] and _snapshot(out) == snap
    tc = cw_read.tracker_code(out, cw_read.sample(countable_after="2025-01-01T00:00:00Z"), _lock_doc())
    old_paper = cw_lock.sha256(old / "research" / "trading" / "long" / "cw_paper.py")
    assert [(x["value"], x["first"], x["last"]) for x in tc["cw_paper.py"]] == \
        [(old_paper, d0, d1), (cw_lock.sha256(cw_paper.__file__), str(dates[dates.get_loc(D1) + 1].date()), "2025-03-07")]
    assert cw_read.crash_repairs(out)["pin_chain"]["chain_ok"]


# ------------------------------------------------------------------------------------------ round 7
# A (review findings VC6-1, VC6-2, VD6-1): what a correction may say; B (VC6-3): the step a refusal names; C (B6-1):
# "committed" by content; D (VD6-2): what a checkout writes; E: git missing. The first four tests are the reviewers'
# (adapted: a fill's date, exit_planned and ticket are no longer corrected, and status is only "not entered").

_BAD_FIELDS = ("status=not entered", json.dumps({"status": "not entered"}), ["status", "not entered"],
               [["status", "not entered"]], 5, None, "", {}, {"open_adj": float("nan")}, {1: "x"}, {"note": {1, 2}})


def test_vc6_1_correct_refuses_fields_the_tracker_cannot_read(crash_base, tmp_path):
    """VC6-1: correct() refuses, writing nothing, fields that are not a non-empty JSON object (a string, JSON text
    among them, a list, a number, null, {}, a NaN, a key that is not a string, a value json cannot write) in any file,
    and a fills correction the tracker cannot read or must not apply: a status other than exactly "not entered"
    ("entered" included), a date or exit_planned in any form (no longer corrected), a price that is not a finite
    number > 0, a note or reason that is not a string. A reason that is not a non-empty string and a file other than
    the five and crash_repairs refuse too. Valid fills corrections are still written, in order."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    f = next(x for x in cw_paper.read_rows(out, "fills") if x["status"] == "entered" and x["exit_planned"])
    before = _snapshot(out)
    now = _iso("2025-04-03 23:00")
    bad = list(_BAD_FIELDS) + [
        {"status": "cancelled"}, {"status": "entered"}, {"status": "Not Entered"}, {"status": None},
        {"date": "not a date"}, {"date": "2025-13-02"}, {"date": "2025-02-30"}, {"date": "2025-01-03T14:30:00Z"},
        {"date": f["date"]}, {"date": None}, {"exit_planned": "soon"}, {"exit_planned": None},
        {"exit_planned": f["exit_planned"]}, {"open_adj": 0}, {"open_adj": -1.0}, {"open_adj": "1.5"},
        {"open_raw": True}, {"open_raw": float("inf")}, {"open_raw": 10 ** 400}, {"note": 3}, {"reason": ["x"]},
        {"calendar_correction": "x"}, {"ticket_late": False}]
    for fields in bad:
        with pytest.raises(cw_lock.Refused, match="cannot be written: .*nothing was written"):
            cw_paper.correct(out, "fills", f["id"], fields, "a test", now=now)
    for fields in ("a note", ["x"], None, {}):                  # the object check holds for every file
        with pytest.raises(cw_lock.Refused, match="nothing was written"):
            cw_paper.correct(out, "tickets", f["ticket_id"], fields, "a test", now=now)
    for reason in ("", "  ", None, 3):
        with pytest.raises(cw_lock.Refused, match=r"reason .*a non-empty string.*nothing was written"):
            cw_paper.correct(out, "fills", f["id"], {"note": "x"}, reason, now=now)
    for name in ("session_2025-04-03", "pinned_closes", "fill"):
        with pytest.raises(cw_lock.Refused, match="is not a file a correction can cite.*nothing was written"):
            cw_paper.correct(out, name, f["id"], {"note": "x"}, "a test", now=now)
    assert _snapshot(out) == before
    ok = [cw_paper.correct(out, "fills", f["id"], fields, "a test", now=now)
          for fields in ({"status": "not entered", "reason": "a test"}, {"open_adj": 1.5, "note": None},
                         {"open_raw": 2, "reason": None, "note": "after the drop"})]
    assert [r["id"] for r in ok] == [f"C:{f['id']}:{k}" for k in (1, 2, 3)] and _rows(out, "fills", True) == ok
    with pytest.raises(cw_lock.Refused, match=r"status, its corrections applied, is 'not entered'.*nothing was written"):
        cw_paper.correct(out, "fills", f["id"], {"status": "not entered"}, "a test", now=now)
    assert f["ticket_id"] not in {q.ticket_id for q in cw_paper.positions(out, plan)}


def test_vc6_1_a_correction_row_whose_fields_are_not_an_object_never_stops_the_tracker(cworld, crash_base, tmp_path):
    """VC6-1: fills correction rows the tracker cannot apply (fields that are JSON text, a list, a date or a ticket,
    and one citing nothing), appended without correct(), as code before its check could write them, of the CW1 fill
    the roll day sells, are never applied: positions() is the uncorrected record's, the runs through the roll day go
    through, the five files equal the control's apart from those rows, every session file equals the control's, and
    the read lists each, not applied by the tracker, with its problems. Correction rows whose id is not a string (a
    hand edit: a list, an object) in fills, tickets, divergences and crash_repairs never stop a run either. (Round 8
    corrects round 7's wording here, "rows whose id is not a string": every row below cites a row; an ORIGINAL row
    whose id is not a string did stop a run, and is now refused as a damaged line, round 8, C.)"""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    sell = next(t for t in cw_paper.read_rows(ctrl, "tickets") if t["signal_date"] == ROLL and t["action"] == "sell"
                and t["variant"] == "CW1")
    f = next(x for x in cw_paper.read_rows(out, "fills") if x["ticket_id"] == sell["closes_position"])
    vals = (json.dumps({"status": "not entered"}), ["status", "not entered"], {"date": "2025-01-32"},
            {"ticket_id": "T:CW1:2025-01-02:NOPE:buy"}, {"status": "entered", "note": "x"})
    rows = [{"id": f"C:{f['id']}:{k}", "corrects": f["id"], "fields": v, "reason": "a test",
             "code_sha256": cw_paper.code_sha256(), "written_utc": "2025-04-03T23:00:00Z"}
            for k, v in enumerate(vals, 1)]
    rows.append({"id": "C:x:1", "corrects": ["F:CW1:x"], "fields": {"status": "not entered"}, "reason": None})
    cw_paper.append_rows(out, "fills", rows)
    odd = {"fills": {"id": ["C", 1], "corrects": f["id"], "fields": {"date": "2025-01-32"}, "reason": "a test"},
           "tickets": {"id": {"C": 2}, "corrects": f["ticket_id"], "fields": {"note": "x"}, "reason": "a test"},
           "divergences": {"id": ["C", 3], "corrects": "V:x", "fields": "x", "reason": "a test"},
           cw_paper.REPAIRS: {"id": ["C", 4], "corrects": "R:x", "fields": {"note": "x"}, "reason": "a test"}}
    for name, r in odd.items():                         # ids that are not strings (a hand edit)
        with open(out / f"{name}.jsonl", "ab") as fh:
            fh.write((json.dumps(r) + "\n").encode())
    assert cw_paper.positions(out, plan) == cw_paper.positions(base, plan)
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    for n in cw_paper.FILES:
        assert _rows(out, n) == cw_paper.read_rows(ctrl, n), n
    assert _rows(out, "fills", True) == rows + [odd["fills"]]
    _same_sessions(out, ctrl)
    got = cw_read.corrections(out)["rows"]
    fx = [x for x in got if x["file"] == "fills.jsonl"]
    assert [(x["id"], x["original_found"], x["applied_by_tracker"]) for x in fx] == \
        [(r["id"], r["id"] != "C:x:1", False) for r in rows + [odd["fills"]]]
    assert [bool(x["problems"]) for x in fx] == [True] * (len(rows) - 1) + [False, True]
    assert [(x["file"], x["id"], x["applied_by_tracker"]) for x in got if x["file"] != "fills.jsonl"] == \
        [("tickets.jsonl", {"C": 2}, False), ("divergences.jsonl", ["C", 3], False)]
    assert [x["id"] for x in cw_read.crash_repairs(out)["corrections"]] == [["C", 4]]
    assert cw_read.tracker_differences(out, *_no_signals()) == cw_read.tracker_differences(ctrl, *_no_signals())


def test_vc6_2_a_fills_correction_of_its_ticket_or_id_refuses_writing_nothing(cworld, crash_base, tmp_path):
    """VC6-2: a fill's id derives from its ticket (F:<variant>:<signal date>:<ticker>), so a fills correction of
    ticket_id or id (to another filled ticket, an unknown one, or with other fields) refuses, writing nothing, naming
    the keys. Applied, it left the fill's own ticket unfilled in session(): every later run filled it again, marked a
    position entered that day with a calendar correction no closure caused, and the run at the closing ticket's open
    refused. Here the record then runs through the exit open (2025-04-07) as the control's, every row and session file
    equal."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    sell = next(t for t in cw_paper.read_rows(ctrl, "tickets") if t["signal_date"] == ROLL and t["action"] == "sell"
                and t["variant"] == "CW1")
    pid = sell["closes_position"]
    fills = cw_paper.read_rows(out, "fills")
    f = next(x for x in fills if x["ticket_id"] == pid)
    g = next(x for x in fills if x["ticket_id"] != pid and x["status"] == "entered")
    before = _snapshot(out)
    for fields in ({"ticket_id": g["ticket_id"]}, {"ticket_id": "T:CW1:2025-01-02:NOPE:buy"}, {"id": "F:CW1:x:y"},
                   {"status": "not entered", "ticket_id": g["ticket_id"]}, {"variant": "CW2"}, {"corrects": g["id"]}):
        with pytest.raises(cw_lock.Refused, match=r"cannot be written: \[.*\] identify the row or record its "
                                                  r"provenance.*nothing was written"):
            cw_paper.correct(out, "fills", f["id"], fields, "a test", now=_iso("2025-04-03 23:00"))
    assert _snapshot(out) == before
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    for n in cw_paper.FILES:
        assert cw_paper.read_rows(out, n) == cw_paper.read_rows(ctrl, n), n
    assert [x for x in cw_paper.read_rows(out, "exits") if x["ticket_id"] == pid]
    _same_sessions(out, ctrl)


def test_vd6_1_a_fills_correction_of_another_ticket_or_a_malformed_value_refuses(cworld, crash_base, tmp_path):
    """VD6-1: a fills correction names only cw_paper.FILL_FIELDS, each in its form. Before, a ticket_id correction left
    the ticket unfilled (a wrong mark, a false calendar correction, a refusal at its exit open on every rerun); an
    unparseable date or exit_planned crashed every run; a null date dropped the position silently; a fields that is
    not a dict crashed every run, which no later correction could undo. Each refuses now, writing nothing; the tracker
    then runs through the roll day and the exit open and its record equals the control's. A well-formed correction is
    still written."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    fills = cw_paper.read_rows(out, "fills")
    held = {q.ticket_id for q in cw_paper.positions(out, plan)}
    ent = [x for x in fills if x["status"] == "entered" and x["variant"] == "CW1" and x["ticket_id"] in held]
    f, g = ent[0], ent[1]
    before = _snapshot(out)
    bad = [{"ticket_id": g["ticket_id"]}, {"ticket_id": f["ticket_id"] + ":typo"}, {"variant": "CW2"},
           {"ticker": g["ticker"]}, {"signal_date": "2025-01-03"}, {"date": "2025-01-32"}, {"date": None},
           {"date": ""}, {"date": "2025-1-3"}, {"date": "2025-01-04"}, {"exit_planned": "2025-04-31"},
           {"exit_planned": None}, {"status": "filled"}, {"open_adj": float("nan")}, {"open_raw": "12.5"},
           {"note": 3}, {}, json.dumps({"status": "not entered"}), ["status", "not entered"], None]
    for fields in bad:
        with pytest.raises(cw_lock.Refused, match="cannot be written.*nothing was written"):
            cw_paper.correct(out, "fills", f["id"], fields, "a test", now=_iso("2025-04-03 23:00"))
    assert _snapshot(out) == before
    _replay(cworld, out, ROLL, "2025-04-08", plan)
    _same_record(out, ctrl)
    ok = cw_paper.correct(out, "fills", g["id"], {"open_adj": 1.0, "note": "a test"}, "a test",
                          now=_iso("2025-04-08 23:00"))
    assert _rows(out, "fills", True) == [ok]


def _drop_expected(ctrl, tid, after):
    """The control's rows and session files with a drop's documented effect (cw_paper.correct): from the first session
    after ``after``, no mark, closing ticket or exit of the position ``tid``; a roll ticket that would have closed it
    is a buy (no position to close), whose fill and marks cite the buy. Returns ({file: rows}, {session file: doc})."""
    later = lambda r: str(r.get("data_through")) > after
    rows, gone, renamed = {}, {}, {}
    for t in cw_paper.read_rows(ctrl, "tickets"):
        if t.get("closes_position") == tid and later(t) and t["action"] == "roll":
            renamed[t["id"]] = t["id"][:-len(":roll")] + ":buy"
    for n in cw_paper.FILES:
        rows[n] = []
        for r in cw_paper.read_rows(ctrl, n):
            drop = ((n in ("marks", "exits") and r.get("ticket_id") == tid and later(r))
                    or (n == "tickets" and r.get("closes_position") == tid and later(r) and r["action"] == "sell"))
            if drop:
                gone.setdefault((r["data_through"], n), []).append(r)
                continue
            if n == "tickets" and r["id"] in renamed:
                r = {**r, "id": renamed[r["id"]], "action": "buy", "shares_sold": None, "closes_position": None}
            elif r.get("ticket_id") in renamed:
                r = {**r, "ticket_id": renamed[r["ticket_id"]]}
            rows[n].append(r)
    sessions = {}
    for p in sorted(ctrl.glob("session_*.json")):
        doc, d = json.loads(p.read_text()), p.name[8:18]
        for n in ("tickets", "marks", "exits"):
            doc["counts"][n] -= len(gone.get((d, n), []))
        for m in gone.get((d, "marks"), []):
            doc["counts"]["open_after_close"][m["variant"]] -= 1
        sold = {(t["variant"], t["ticker"]) for t in gone.get((d, "tickets"), [])}
        doc["next_open_actions"] = [a for a in doc["next_open_actions"] if (a["variant"], a["ticker"]) not in sold
                                    or a["action"] != "sell"]
        for a in doc["next_open_actions"]:
            if f"T:{a['variant']}:{d}:{a['ticker']}:roll" in renamed:
                a["action"] = "buy"
        sessions[p.name] = doc
    return rows, sessions


def _same_as_dropped(out, ctrl, tid, after, corrections):
    """``out`` equals the control with the drop's documented effect (``_drop_expected``), its correction rows
    ``corrections`` apart; the session files too."""
    want, sessions = _drop_expected(ctrl, tid, after)
    for n in cw_paper.FILES:
        assert _rows(out, n) == want[n], n
    assert [r for n in cw_paper.FILES for r in _rows(out, n, True)] == corrections
    assert sorted(p.name for p in out.glob("session_*.json")) == sorted(sessions)
    for nm, doc in sessions.items():
        assert _session_cmp(json.loads((out / nm).read_text())) == doc, nm


def test_r7_a_drop_at_each_point_of_a_hold(cworld, crash_base, tmp_path, monkeypatch):
    """Round 7, A: a fills drop ({"status": "not entered"}, final) at each point of a hold, on the roll day's cohort
    (entered 2025-04-07) and the first cohort (sold on the roll day, exiting 2025-04-07):
    - before its first mark: a kill between the entry session's fills and marks leaves the fill provisional, and the
      drop refuses ("run the tracker first"), writing nothing; after the rerun it is accepted (its first mark written):
      from the next run no mark is written for it;
    - after its sell ticket, before the exit open: the ticket stays, and no exit follows it;
    - after its exit: refused ("its exit is recorded; annotate with a note instead"), writing nothing; a note is
      accepted and changes nothing;
    - a second drop of a dropped fill refuses (its status, corrections applied, is already "not entered").
    Every record equals the control with the drop's documented effect (``_drop_expected``), session files included;
    _ledger_ok holds, and the read lists each drop as applied by the tracker."""
    plan, ctrl, base = crash_base
    # after the sell ticket (written on the roll day), before the exit open (2025-04-07)
    out = _copy(base, tmp_path / "sold")
    _replay(cworld, out, ROLL, ROLL, plan)
    sell = next(t for t in _rows(out, "tickets") if t["signal_date"] == ROLL and t["action"] == "sell")
    pid = sell["closes_position"]
    f = next(x for x in _rows(out, "fills") if x["ticket_id"] == pid)
    c1 = cw_paper.correct(out, "fills", f["id"], {"status": "not entered", "reason": "never filled"}, "a test",
                          now=_iso("2025-04-04 23:00"))
    _replay(cworld, out, "2025-04-07", "2025-04-08", plan)
    _same_as_dropped(out, ctrl, pid, ROLL, [c1])
    assert sell in _rows(out, "tickets") and not [x for x in _rows(out, "exits") if x["ticket_id"] == pid]
    _ledger_ok(out, "2025-04-08", plan)
    # after its exit: refused; a note is accepted and changes nothing
    x = next(x for x in _rows(out, "exits") if x["exit_open"] == "2025-04-07")
    g = next(r for r in _rows(out, "fills") if r["ticket_id"] == x["ticket_id"])
    before = _snapshot(out)
    with pytest.raises(cw_lock.Refused, match=rf"{re.escape(g['id'])}: its exit is recorded \({re.escape(x['id'])}\).*"
                                              rf"annotate it with a note instead.*nothing was written"):
        cw_paper.correct(out, "fills", g["id"], {"status": "not entered"}, "a test", now=_iso("2025-04-08 23:00"))
    with pytest.raises(cw_lock.Refused, match=r"its corrections applied, is 'not entered': there is no position to "
                                              r"drop.*nothing was written"):
        cw_paper.correct(out, "fills", f["id"], {"status": "not entered"}, "a test", now=_iso("2025-04-08 23:00"))
    assert _snapshot(out) == before
    c2 = cw_paper.correct(out, "fills", g["id"], {"note": "held and sold as recorded"}, "a test",
                          now=_iso("2025-04-08 23:01"))
    assert cw_paper.positions(out, plan) == [q for q in cw_paper.positions(ctrl, plan) if q.ticket_id != pid]
    assert [(r["id"], r["applied_by_tracker"]) for r in cw_read.corrections(out)["rows"]] == \
        [(c1["id"], True), (c2["id"], True)]
    # before the first mark (the entry session killed between its fills and its marks), then after it
    out = _copy(base, tmp_path / "entry")
    _replay(cworld, out, ROLL, ROLL, plan)
    _kill_append(monkeypatch, "marks")
    with pytest.raises(OSError, match="killed"):
        _replay(cworld, out, "2025-04-07", "2025-04-07", plan)
    new = next(r for r in cw_paper.read_rows(out, "fills") if r["date"] == "2025-04-07" and r["status"] == "entered"
               and r["ticket_id"].endswith(":buy"))
    before = _snapshot(out)
    with pytest.raises(cw_lock.Refused, match=r"'fills\.jsonl'.*\] hold an incomplete session's rows .*run the "
                                              r"tracker first.*nothing was written"):
        cw_paper.correct(out, "fills", new["id"], {"status": "not entered"}, "a test", now=_iso("2025-04-07 23:00"))
    assert _snapshot(out) == before
    _replay(cworld, out, "2025-04-07", "2025-04-07", plan)             # the rerun: the fill and its first mark
    assert [m for m in _rows(out, "marks") if m["ticket_id"] == new["ticket_id"]]
    c3 = cw_paper.correct(out, "fills", new["id"], {"status": "not entered"}, "a test", now=_iso("2025-04-07 23:00"))
    _replay(cworld, out, "2025-04-08", "2025-04-08", plan)
    _same_as_dropped(out, ctrl, new["ticket_id"], "2025-04-07", [c3])
    assert not [m for m in _rows(out, "marks") if m["ticket_id"] == new["ticket_id"] and m["data_through"] > "2025-04-07"]
    _ledger_ok(out, "2025-04-08", plan)


def test_r7_a_drop_of_a_cw2_position_and_of_a_position_its_cohort_rolls(cworld, crash_base, tmp_path):
    """Round 7, A: a drop of a CW2 position mid-hold (H 126: no mark from the next run on, nothing else changes through
    2025-04-08) and of a CW1 position whose name the roll day's cohort selects again (dropped before the roll day: the
    roll that would have closed it is a buy, with no position to close, whose fill and marks cite it; no mark or exit
    of the dropped position). Each record equals the control with the drop's documented effect."""
    plan, ctrl, base = crash_base
    cited = {r.get("ticket_id") for r in cw_paper.read_rows(ctrl, "divergences")} | \
        {t.get("closes_position") for t in cw_paper.read_rows(ctrl, "tickets")}
    q2 = next(q for q in cw_paper.positions(base, plan) if q.variant == "CW2" and q.ticket_id not in cited)
    roll = next(t for t in cw_paper.read_rows(ctrl, "tickets") if t["signal_date"] == ROLL and t["action"] == "roll"
                and t["variant"] == "CW1")
    for tid, tag in ((q2.ticket_id, "cw2"), (roll["closes_position"], "roll")):
        out = _copy(base, tmp_path / tag)
        f = next(x for x in _rows(out, "fills") if x["ticket_id"] == tid)
        c = cw_paper.correct(out, "fills", f["id"], {"status": "not entered", "note": tag}, "a test",
                             now=_iso("2025-04-03 23:00"))
        _replay(cworld, out, ROLL, "2025-04-08", plan)
        _same_as_dropped(out, ctrl, tid, "2025-04-03", [c])
        assert not [m for m in _rows(out, "marks") if m["ticket_id"] == tid and m["data_through"] > "2025-04-03"]
        _ledger_ok(out, "2025-04-08", plan)
    buy = next(t for t in _rows(out, "tickets") if t["id"] == roll["id"][:-len(":roll")] + ":buy")
    assert buy["closes_position"] is None and roll["id"] not in {t["id"] for t in _rows(out, "tickets")}
    assert [r["ticket_id"] for r in _rows(out, "fills") if r["id"] == f"F:CW1:{ROLL}:{roll['ticker']}"] == [buy["id"]]


# every key a fill row has, identity keys of the other files, and unicode, blank and empty keys (a lone surrogate too)
_RAND_KEYS = ("status", "note", "reason", "open_adj", "open_raw", "date", "exit_planned", "ticket_id", "id", "fields",
              "corrects", "variant", "ticker", "signal_date", "code_sha256", "written_utc", "data_through", "late",
              "ticket_late", "kind", "action", "slot", "closes_position", "close_adj", "sha256", "", " ", "Status",
              "st\u00e4tus", "status\u00a0", "\u6ce8\u8a18", "\U0001f600", "\u0000", "\ud800")
_RAND_STR = ("", "x", "not entered", "entered", "Not Entered", "2025-01-32", "F:CW1:x", "{\"status\": 1}",
             "nicht eingetragen", "\u6ce8\u8a18", "\U0001f600", "\ud800", "x" * 5000)
_RAND_FLOAT = (0.0, -1.5, 12.25, float("nan"), float("inf"), float("-inf"), 1e300, 5e-324)


def _rand_json(rng, depth=0):
    """A random JSON value: null, a bool, an int (huge ones beyond a float's range included), a float (NaN and
    infinities included: json.loads reads them, json.dumps(allow_nan=False) refuses), a string (unicode, a lone
    surrogate, 5,000 characters), a list or an object (nested; every fill key, identity keys, unicode and empty keys)."""
    pick = lambda xs: xs[int(rng.integers(0, len(xs)))]
    k = int(rng.integers(0, 9 if depth < 2 else 6))
    if k == 0:
        return None
    if k == 1:
        return bool(rng.integers(0, 2))
    if k == 2:
        return pick((int(rng.integers(-5, 10 ** 6)), 10 ** 30, 10 ** 400, -(10 ** 400)))
    if k == 3:
        return pick(_RAND_FLOAT)
    if k in (4, 5):
        return pick(_RAND_STR)
    if k == 6:
        return [_rand_json(rng, depth + 1) for _ in range(int(rng.integers(0, 3)))]
    return {pick(_RAND_KEYS): _rand_json(rng, depth + 1) for _ in range(int(rng.integers(0, 4)))}


def _rand_fields(rng):
    """Random fields for correct(): malformed or not; a status other than exactly "not entered" (no drop is made:
    test_r7_a_drop_* cover drops)."""
    x = _rand_json(rng)
    if isinstance(x, dict) and x.get("status") == "not entered":
        x["status"] = "not entered "
    return x


def test_r7_a_random_corrections_never_stop_the_tracker_or_the_read(cworld, tmp_path, monkeypatch):
    """Round 7, A (property): between the runs of test_vc5_1_corrections_of_every_file_change_nothing_on_any_path's
    paths (a non-schedule day, the roll day, the exit open with a dry run first, a schedule day declared closed from
    the start and restored after later sessions, a late catch-up), seeded random fields go through correct() for rows
    of every file, crash_repairs included (each refused, writing nothing, or written; only fields
    cw_paper.correction_problems passes are written, and no drop), and random correction rows are appended by hand
    (fields, corrects and reason of any JSON kind: NaN and infinities, ints beyond a float's range, unicode, empty and
    blank keys, a lone surrogate, long strings, nesting; correct() could never write most of them). Never a
    traceback, never a refusal: every run, the dry run, positions() and the read's corrections, tracker comparison and
    crash repairs go through, and the record equals a control without corrections apart from the correction rows;
    the read reports applied_by_tracker true exactly for the fills rows the tracker applies."""
    rng = np.random.default_rng(7)
    c, roll = pd.Timestamp("2025-05-06"), pd.Timestamp(ROLL)
    p = cworld.prices
    ao = p.adj_open.copy()
    ao.loc[pd.Timestamp("2025-04-07"), "ICHR"] = np.nan
    W = cw_paper.Data(cworld.rf, engine.Prices(ao, p.adj_close, p.dollar_volume, p.close, p.volume), cworld.source)
    plan = _plan_for(W)
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([c]))
    w2 = _drop(W, c)
    plan2 = _plan_for(w2)
    out, ctrl = tmp_path / "rec", tmp_path / "ctrl"
    n_ok, n_refused, n_hand = [0], [0], [0]

    def both(step):
        return [step(o) for o in (out, ctrl)]

    def noise(when, k=12):
        for _ in range(k):                                  # through correct()
            name = str(rng.choice(cw_paper.FILES + (cw_paper.REPAIRS,)))
            rows = [r for r in cw_paper.read_rows(out, name) if "corrects" not in r]
            if not rows:
                continue
            rid = rows[int(rng.integers(0, len(rows)))]["id"]
            fields = _rand_fields(rng)
            before = _snapshot(out)
            try:
                row = cw_paper.correct(out, name, rid, fields, str(rng.choice(["a test", "x"])), now=_iso(when))
            except cw_lock.Refused:
                n_refused[0] += 1
                assert _snapshot(out) == before
                continue
            n_ok[0] += 1
            assert not cw_paper.correction_problems(name, row["fields"])
            assert name != "fills" or "status" not in row["fields"]
        for name in cw_paper.FILES:                         # and valid ones, which change nothing the tracker does
            rows = [r for r in cw_paper.read_rows(out, name) if "corrects" not in r]
            if rows:
                fields = {"open_adj": 1.25, "note": None} if name == "fills" else {"note": f"a test at {when}"}
                cw_paper.correct(out, name, rows[int(rng.integers(0, len(rows)))]["id"], fields, "a test",
                                 now=_iso(when))
                n_ok[0] += 1
        for _ in range(k // 2):                             # by hand
            name = str(rng.choice(cw_paper.FILES))
            rows = [r for r in cw_paper.read_rows(out, name) if "corrects" not in r]
            cites = [rows[int(rng.integers(0, len(rows)))]["id"]] if rows else []
            row = {"id": f"C:hand:{n_hand[0]}", "corrects": rng.choice(cites + [None, 3, "F:CW1:x"]) if cites else None,
                   "fields": _rand_fields(rng), "reason": _rand_json(rng)}
            row["corrects"] = row["corrects"].item() if hasattr(row["corrects"], "item") else row["corrects"]
            if rng.integers(0, 4) == 0:
                row["corrects"] = [row["corrects"]]          # unhashable
            fields = row["fields"]
            if name == "fills" and isinstance(fields, dict) and fields.get("status") == "not entered":
                fields["status"] = "not entered "
            with open(out / f"{name}.jsonl", "ab") as fh:
                fh.write((json.dumps(row) + "\n").encode())   # allow_nan: as a hand edit could
            n_hand[0] += 1

    def check():
        assert cw_paper.positions(out, plan) == cw_paper.positions(ctrl, plan)
        for n in cw_paper.FILES:
            assert _rows(out, n) == cw_paper.read_rows(ctrl, n), n
        _same_sessions(out, ctrl)
        assert cw_read.tracker_differences(out, *_no_signals()) == cw_read.tracker_differences(ctrl, *_no_signals())
        rep, rep0 = cw_read.crash_repairs(out), cw_read.crash_repairs(ctrl)
        assert {k: v for k, v in rep.items() if k != "corrections"} == {k: v for k, v in rep0.items() if k != "corrections"}
        got = cw_read.corrections(out)["rows"]
        fills = {r["id"] for r in cw_paper.read_rows(out, "fills") if "corrects" not in r}
        for x in got:
            applies = (x["file"] == "fills.jsonl" and isinstance(x["corrects"], str) and x["corrects"] in fills
                       and not cw_paper.correction_problems("fills", x["fields"]))
            assert x["applied_by_tracker"] == applies, x

    both(lambda o: _replay(w2, o, "2025-01-02", "2025-04-02", plan2))
    noise("2025-04-02 23:00")
    both(lambda o: _run_at(w2, o, pd.Timestamp("2025-04-03"), plan2))           # a non-schedule day
    noise("2025-04-03 23:00")
    both(lambda o: _run_at(w2, o, roll, plan2))                                 # the roll day: sells, rolls, buys
    check()
    noise("2025-04-04 23:00")
    before = _snapshot(out)
    assert [r["session"]["date"] for r in _run_at(w2, out, pd.Timestamp("2025-04-07"), plan2, dry_run=True)] == \
        ["2025-04-07"]
    assert _snapshot(out) == before
    both(lambda o: _run_at(w2, o, pd.Timestamp("2025-04-07"), plan2))           # exits, the roll day's fills
    noise("2025-04-07 23:00")
    both(lambda o: _replay(w2, o, "2025-04-08", "2025-05-09", plan2))          # the shifted cohort on 2025-05-07
    noise("2025-05-09 23:00")
    monkeypatch.setattr(livecal, "closures", lambda: pd.DatetimeIndex([]))      # the closure retracted
    for res in both(lambda o: _run_at(W, o, pd.Timestamp("2025-05-12"), plan)):
        assert [r["date"] for r in res] == ["2025-05-06", "2025-05-12"]
    noise("2025-05-12 23:00")
    for res in both(lambda o: _run_at(W, o, pd.Timestamp("2025-05-16"), plan)):  # a late catch-up
        assert [r["date"] for r in res] == ["2025-05-13", "2025-05-14", "2025-05-15", "2025-05-16"]
    check()
    _ledger_ok(out, "2025-05-16", plan)
    assert n_ok[0] >= 5 and n_refused[0] >= 20 and n_hand[0] >= 20, (n_ok, n_refused, n_hand)


def test_vc6_3_a_correction_refused_for_a_torn_line_names_the_step_that_works(cworld, crash_base, tmp_path,
                                                                             monkeypatch):
    """VC6-3: a kill inside correct() leaves a torn last line in tickets.jsonl and no session's rows pending. A second
    correction refuses, naming the step that works: the tracker's next session run (after the next close) records and
    cuts it; append the correction after that run (not "run the tracker first": an idle run, with nothing to process,
    writes nothing and leaves it, and the correction still refuses). The read reports the torn line (file, offset,
    bytes, sha256) and refuses nothing. The next session's run cuts it (a cut record, the torn bytes saved), and the
    correction is then written. The same for crash_repairs.jsonl (a kill inside a correction of a crash repair: the
    next session's run replaces the torn line). A kill inside a session's run leaves its rows: the correction refuses
    with "run the tracker first", and after the rerun it is written."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    tid = next(t["id"] for t in _rows(out, "tickets") if t["action"] == "buy")
    fix = lambda name=("tickets"), rid=tid, when="2025-04-03 23:30": cw_paper.correct(
        out, name, rid, {"note": "a test correction"}, "a test", now=_iso(when))
    _kill_append(monkeypatch, "tickets", 20)
    with pytest.raises(OSError, match="killed"):
        fix()
    torn = cw_paper.torn_tail(out, "tickets")
    assert torn["bytes"] == 20
    step = (r"end in a torn last line .*no session's rows are pending: the tracker's next session run \(after the "
            r"next close\) records and cuts it .*append the correction after that run \(nothing was written\)")
    before = _snapshot(out)
    with pytest.raises(cw_lock.Refused, match=step):
        fix()
    assert cw_read.torn_tails(out) == {"n": 1, "files": [{k: torn[k] for k in ("file", "offset", "bytes", "sha256")}]}
    assert _run_at(cworld, out, pd.Timestamp("2025-04-03"), plan, minutes=90) == []       # idle: nothing to process
    assert _snapshot(out) == before
    with pytest.raises(cw_lock.Refused, match=step):
        fix()
    _replay(cworld, out, ROLL, ROLL, plan)                                                  # the next session's run
    cut = [r for r in cw_paper.read_rows(out, cw_paper.REPAIRS) if r["kind"] == "cut"]
    assert [(r["file"], r["offset"], r["torn_bytes"], r["ids"], r["session"]) for r in cut] == \
        [("tickets.jsonl", torn["offset"], 20, [], ROLL)]
    assert cw_read.torn_tails(out) == {"n": 0, "files": []}
    row = fix(when=f"{ROLL} 23:30")
    assert _rows(out, "tickets", True) == [row]
    # crash_repairs.jsonl: a kill inside a correction of the cut record
    _kill_append(monkeypatch, cw_paper.REPAIRS, 15)
    with pytest.raises(OSError, match="killed"):
        fix(cw_paper.REPAIRS, cut[0]["id"], f"{ROLL} 23:40")
    with pytest.raises(cw_lock.Refused, match=step):
        fix(cw_paper.REPAIRS, cut[0]["id"], f"{ROLL} 23:41")
    assert [x["file"] for x in cw_read.torn_tails(out)["files"]] == ["crash_repairs.jsonl"]
    assert cw_read.crash_repairs(out)["n"] == 1
    # a kill inside a session's run: its rows are pending, and the tracker's rerun is the step
    _kill_append(monkeypatch, "marks")
    with pytest.raises(OSError, match="killed"):
        _replay(cworld, out, "2025-04-07", "2025-04-07", plan)
    with pytest.raises(cw_lock.Refused, match=r"hold an incomplete session's rows \(session \['2025-04-07'\].*run the "
                                              r"tracker first.*nothing was written"):
        fix(when="2025-04-07 23:00")
    _replay(cworld, out, "2025-04-07", "2025-04-07", plan)               # the rerun cuts the tails
    assert cw_read.torn_tails(out) == {"n": 0, "files": []}
    assert [r["kind"] for r in cw_paper.read_rows(out, cw_paper.REPAIRS)][-1:] == ["cut"]
    assert any(r["kind"] == "torn_record" for r in cw_paper.read_rows(out, cw_paper.REPAIRS))
    fix(when="2025-04-07 23:00")
    fix(cw_paper.REPAIRS, cut[0]["id"], "2025-04-07 23:01")
    for n in cw_paper.FILES:
        assert _rows(out, n) == [r for r in cw_paper.read_rows(ctrl, n) if r["data_through"] <= "2025-04-07"], n


_B61_CHILD = """
import contextlib, io, json, runpy, sys
from pathlib import Path
tree, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(tree / "research" / "trading" / "long"), str(tree / "research" / "live")]
import pandas as pd
import cw_lock, cw_paper, cw_read
assert cw_lock.ROOT == tree.resolve(), cw_lock.ROOT


def no_data(closed):
    raise RuntimeError("reached the data load")


cw_paper.live_data = no_data                 # the tracker's command line stops here when every check passes
res = {}


def outcome(f):
    try:
        f()
        return "passes"
    except cw_lock.Refused as e:
        return str(e)
    except RuntimeError as e:
        return str(e)


res["verify_lock"] = outcome(lambda: cw_lock.verify_lock(env_reason="a test"))
res["check_committed"] = outcome(cw_lock.check_committed)
res["preflight"] = outcome(lambda: cw_read.preflight(pd.Timestamp("2030-01-02", tz="UTC"), None, "a test",
                                                     pd.DatetimeIndex([]), None, {}, None))
res["tracker"] = outcome(lambda: cw_paper.main(["--out", str(out)]))
argv = list(sys.argv)
sys.argv = [str(tree / "research/trading/long/cw_lock.py")] + (["--write"] if "--write" in argv else [])
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        runpy.run_path(sys.argv[0], run_name="__main__")
    res["cli"] = "exit 0"
except SystemExit as e:
    res["cli"] = f"exit {e.code}"
res["cli_out"] = buf.getvalue()[-4000:]           # round 8: the refusals name longer steps
print(json.dumps(res))
"""


def _tree_repo(tmp_path):
    """A git repository holding a copy of the locked tree (research/trading/long, livecal, src/fearsignal, config, the
    dev events, the test) and the repository's .gitignore, committed, with data/raw for the run lock; ``g`` runs git in
    it."""
    tree = tmp_path / "tree"
    root = cw_lock.ROOT
    for d in ("research/trading/long", "src/fearsignal", "config"):
        shutil.copytree(root / d, tree / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in (cw_lock.LIVECAL, "outputs/trading/long/CW/dev/events_CW1.csv", "tests/test_long_cw.py", ".gitignore"):
        (tree / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / f, tree / f)
    (tree / "data" / "raw").mkdir(parents=True)
    (tree / "data" / "raw" / "cw_run.lock").touch()     # the run lock, as in production
    g = lambda *a: _g(tree, *a)
    g("init", "-q")
    g("add", "-A")
    g("commit", "-qm", "the locked tree")
    return tree, g


def test_b6_1_index_flags_never_hide_an_edit_from_the_lock_checks(tmp_path):
    """B6-1: in a real repository holding the locked tree, child processes run CW's entry points as the operator does
    (src/ on PYTHONPATH): cw_lock.py --write, verify_lock, the read's preflight (which now also runs check_committed)
    and the tracker's command line (stopped at the data load). After the lock is written (cw_lock.py --write) and
    committed alone, and after a LOG.md commit, an output and a paper record commit on a side branch merged into HEAD
    (a merge commit), and a .venv inside the checkout, every check passes (no false refusal). Then, for cw_read.py,
    cw_paper.py, a src/fearsignal module and the dev run's CW1 events, each flagged assume-unchanged and then
    skip-worktree (git status shows nothing) and edited: --write, verify_lock, the preflight and the tracker refuse,
    writing nothing; with a lock written by hand over the edit and committed alone (what --write wrote before this
    fix), check_committed refuses the tracker too. cw_lock.dirty lists the flags."""
    tree, g = _tree_repo(tmp_path)
    script, out = tmp_path / "child.py", tmp_path / "paper"
    script.write_text(_B61_CHILD)
    env = {**os.environ, "PYTHONPATH": str(tree / "src")}

    def snapshot():
        return {str(f.relative_to(tree)): f.read_bytes() for f in sorted(tree.rglob("*"))
                if f.is_file() and "__pycache__" not in f.parts and ".git" not in f.relative_to(tree).parts}

    def child(*args):
        before = snapshot()
        r = subprocess.run([sys.executable, str(script), str(tree), str(out), *args], capture_output=True, text=True,
                           timeout=600, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
        assert snapshot() == before and not out.exists()    # nothing written
        return json.loads(r.stdout.splitlines()[-1])
    w = subprocess.run([sys.executable, str(tree / "research/trading/long/cw_lock.py"), "--write"], cwd=tree, env=env,
                       capture_output=True, text=True, timeout=600)
    assert w.returncode == 0 and "wrote" in w.stdout, w.stdout + w.stderr[-2000:]
    g("add", cw_lock.LOCK_REL)
    g("commit", "-qm", "the lock, alone")
    (tree / "research/trading/long/LOG.md").write_text("a log entry\n")
    g("add", "-A")
    g("commit", "-qm", "LOG.md")
    g("checkout", "-qb", "side")
    for f in ("outputs/trading/long/CW/paper/tickets.jsonl", "outputs/live/daily.json"):
        (tree / f).parent.mkdir(parents=True, exist_ok=True)
        (tree / f).write_text('{"id": "T:x"}\n')
    g("add", "-A")
    g("commit", "-qm", "a paper record and a daily output")
    g("checkout", "-q", "-")
    (tree / "outputs" / "trading" / "x.json").parent.mkdir(parents=True, exist_ok=True)
    (tree / "outputs" / "trading" / "x.json").write_text("{}\n")
    g("add", "-A")
    g("commit", "-qm", "another output")
    g("merge", "-q", "--no-ff", "-m", "a merge", "side")
    assert len(g("rev-parse", "HEAD^2").split()) == 1                       # HEAD is a merge commit
    (tree / ".venv" / "lib").mkdir(parents=True)
    (tree / ".venv" / "lib" / "x.py").write_text("X = 1\n")
    base = g("rev-parse", "HEAD").strip()
    got = child()
    assert {k: got[k] for k in ("verify_lock", "check_committed", "preflight", "cli")} == \
        {"verify_lock": "passes", "check_committed": "passes", "preflight": "passes", "cli": "exit 0"}, got
    assert got["tracker"] == "reached the data load", got
    lock0 = (tree / cw_lock.LOCK_REL).read_bytes()
    for i, rel in enumerate(("research/trading/long/cw_read.py", "research/trading/long/cw_paper.py",
                             "src/fearsignal/forecast.py", "outputs/trading/long/CW/dev/events_CW1.csv")):
        for flag in ("--assume-unchanged", "--skip-worktree"):
            f = tree / rel
            g("update-index", flag, "--", rel)
            f.write_bytes(f.read_bytes() + (b"\n# an edit\n" if rel.endswith(".py") else b"\n"))
            assert g("status", "--porcelain") == ""                            # git status shows nothing
            got = child("--write")
            assert got["cli"] == "exit 3" and got["cli_out"].startswith("refused:"), got
            assert (tree / cw_lock.LOCK_REL).read_bytes() == lock0
            for k in ("verify_lock", "preflight", "cli_out"):
                assert re.search(r"(uncommitted or untracked files|locked files have uncommitted changes).*"
                                 rf"(assume-unchanged|skip-worktree)[^)]*\) {re.escape(rel)}", got[k]), (k, got[k])
            assert got["tracker"] != "reached the data load" and re.search(
                r"differ from|src/fearsignal content hash|config files|config_files|not the lock", got["tracker"]), got
            if i % 2 == 0:              # a lock written by hand over the edit (as --write did before), committed alone
                doc = json.loads(lock0)
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                if rel.startswith("src/"):
                    doc["src_fearsignal_sha256"] = cw_lock.src_sha256(tree / "src" / "fearsignal")
                else:
                    doc["files" if rel in doc["files"] else "config_files"][rel] = h
                (tree / cw_lock.LOCK_REL).write_text(json.dumps(doc, indent=1) + "\n")
                g("commit", "-qm", "a lock over a flagged edit", "--", cw_lock.LOCK_REL)
                got = child()
                for k in ("verify_lock", "preflight"):
                    assert re.search(r"uncommitted or untracked files", got[k]), (k, got[k])
                assert re.search(r"HEAD does not hold the files|no committed revision", got["check_committed"]), got
                assert re.search(r"HEAD does not hold the files|no committed revision", got["tracker"]), got["tracker"]
                assert re.search(r"refused: .*(assume-unchanged|skip-worktree)", got["cli_out"]), got
            g("update-index", "--no-assume-unchanged", "--", rel)         # one flag per command: given together,
            g("update-index", "--no-skip-worktree", "--", rel)            # git clears only the first
            g("reset", "-q", "--hard", base)
            assert (tree / cw_lock.LOCK_REL).read_bytes() == lock0 and g("status", "--porcelain") == ""
            assert {x[:2] for x in g("ls-files", "-v").splitlines()} == {"H "}   # no flag left
    monkey = pytest.MonkeyPatch()
    try:                                                  # dirty() and not_committed() in-process, on the tree
        monkey.setattr(cw_lock, "ROOT", tree)
        monkey.setattr(cw_lock, "SRC", tree / "src" / "fearsignal")
        assert cw_lock.dirty() == [] and cw_lock.not_committed() == []
        g("update-index", "--assume-unchanged", "--", "research/trading/long/cw.py")
        g("update-index", "--skip-worktree", "--", "src/fearsignal/forecast.py")
        assert cw_lock.flagged() == [
            "h (assume-unchanged: git update-index --no-assume-unchanged) research/trading/long/cw.py",
            "S (skip-worktree: git update-index --no-skip-worktree) src/fearsignal/forecast.py"]
        g("update-index", "--assume-unchanged", "--", "src/fearsignal/forecast.py")      # both flags: one command each
        assert cw_lock.flagged()[1] == ("s (assume-unchanged and skip-worktree: git update-index --no-assume-unchanged; "
                                        "git update-index --no-skip-worktree) src/fearsignal/forecast.py")
        assert cw_lock.not_committed() == []              # flags alone: no content differs
        f = tree / "src" / "fearsignal" / "forecast.py"
        f.write_bytes(f.read_bytes() + b"\n")
        assert cw_lock.not_committed() == ["src/fearsignal"]
    finally:
        monkey.undo()


def test_vd6_2_a_checkout_writes_crlf_and_no_check_refuses_it(tmp_path, monkeypatch):
    """VD6-2: in a repository whose attributes make a checkout write CRLF (*.csv and *.py text eol=crlf), the files on
    disk are CRLF and their blobs LF. Hashing what a checkout writes (cw_lock.checkout_bytes, git cat-file --filters
    with the path), the lock of the files on disk passes check_committed, make_lock and not_committed refuse nothing,
    committed_src finds the code, and the read's code_at_git_head matches the hashes recorded; the raw blobs would
    differ. A filter git cannot apply (a required one that fails, or one whose program is missing) refuses, naming
    the file and its attribute. Without attributes (this repository) the bytes are the blobs'."""
    repo, src, relock = _lock_repo(tmp_path)
    (repo / ".gitattributes").write_text("*.csv text eol=crlf\n*.py text eol=crlf\n")
    _g(repo, "add", "-A")
    _g(repo, "commit", "-qm", "attributes")
    for f in [p for p in repo.rglob("*") if p.is_file() and p.suffix in (".py", ".csv") and ".git" not in p.parts]:
        f.unlink()
    _g(repo, "checkout", "--", ".")                     # what a checkout writes
    py = repo / "research" / "trading" / "long" / "cw.py"
    blob = subprocess.run(["git", "cat-file", "blob", "HEAD:research/trading/long/cw.py"], cwd=repo, check=True,
                          capture_output=True).stdout
    assert b"\r\n" in py.read_bytes() and b"\r\n" not in blob and py.read_bytes().replace(b"\r\n", b"\n") == blob
    assert _g(repo, "status", "--porcelain") == ""
    h = cw_lock.src_sha256(src)                         # a lock of the files on disk (CRLF), committed alone
    lockf = repo / cw_lock.LOCK_REL
    lockf.write_text(json.dumps({"files": {f: cw_lock.sha256(repo / f) for f in cw_lock.LOCKED},
                                 "src_fearsignal_sha256": h,
                                 "config_files": {f: cw_lock.sha256(repo / f) for f in cw_lock.CONFIG_LOCKED},
                                 "src_fearsignal_tree": cw_lock.git("rev-parse", "HEAD:src/fearsignal", cwd=repo).strip()}))
    _g(repo, "add", "-A")
    _g(repo, "commit", "-qm", "lock: over the checkout")
    assert hashlib.sha256(blob).hexdigest() != cw_lock.sha256(py)           # the raw blob would differ
    assert cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h == cw_lock.src_sha256(src)
    assert cw_lock.not_committed(repo) == [] and cw_lock.committed_src(h, repo) is not None
    assert cw_lock.committed_sha256(["research/trading/long/cw.py"], "HEAD", repo) == \
        {"research/trading/long/cw.py": hashlib.sha256(py.read_bytes()).hexdigest()}
    monkeypatch.setattr(cw_lock, "ROOT", repo)
    monkeypatch.setattr(cw_lock, "SRC", src)
    assert cw_lock.make_lock(now="2026-12-03T00:00:00Z")["src_fearsignal_sha256"] == h
    head = _g(repo, "rev-parse", "HEAD").strip()
    code = {k: (cw_lock.src_sha256(src) if k == "src_fearsignal" else hashlib.sha256((repo / p).read_bytes()).hexdigest())
            for k, p in cw_read.CODE_PATHS.items()}
    rep = cw_read.code_at_git_head([{"date": "2025-01-02", "code_sha256": code, "code": {"git_head": head}}], repo)
    assert rep["ok"] and rep["sessions_checked"] == 1 and rep["mismatches"] == []
    _g(repo, "config", "filter.req.smudge", "false")
    _g(repo, "config", "filter.req.required", "true")
    (repo / ".gitattributes").write_text("*.csv text eol=crlf\n*.py text eol=crlf\nresearch/trading/long/cw.py filter=req\n")
    with pytest.raises(cw_lock.Refused, match=r"git cannot write research/trading/long/cw\.py as a checkout would "
                                              r"\(blob [0-9a-f]{12}; attributes: .*filter: req.*\): .*fix git, or the filter"):
        cw_lock.committed_sha256(["research/trading/long/cw.py", "research/trading/long/cw_paper.py"], "HEAD", repo)
    _g(repo, "config", "filter.req.required", "false")
    _g(repo, "config", "filter.req.smudge", str(tmp_path / "no-such-program"))
    with pytest.raises(cw_lock.Refused, match=r"git cannot write research/trading/long/cw\.py as a checkout would"):
        cw_lock.check_committed(repo, lockf)
    monkeypatch.undo()
    files = ["research/trading/long/cw.py", "config/trading_long_cw.json", "tests/test_long_cw.py"]
    objs = cw_lock.git("rev-parse", *[f"HEAD:{f}" for f in files]).split()
    raw = {f: subprocess.run(["git", "cat-file", "blob", o], cwd=cw_lock.ROOT, check=True, capture_output=True).stdout
           for f, o in zip(files, objs)}
    assert cw_lock.checkout_bytes(zip(files, objs)) == raw          # this repository: the blobs' bytes
    assert cw_lock.git("check-attr", "-a", "--", *files) == ""


def test_r7d_1_eol_settings_switched_on_after_the_checkout_refuse_nothing(tmp_path, monkeypatch):
    """R7D-1: git's end-of-line settings outside the commit (core.autocrlf, .git/info/attributes, core.attributesFile),
    switched on after the checkout, leave the files on disk HEAD's blobs byte for byte while a checkout would now
    write CRLF. A file is HEAD's when its bytes are the blob's or a checkout's (cw_lock.checkout_pairs), so
    not_committed, check_committed, committed_src, make_lock and the read's code_at_git_head pass as without them. A
    filter that changes a locked file beyond end-of-line conversion (a local smudge filter hiding an edit from git
    status) refuses, naming the file."""
    repo, src, relock = _lock_repo(tmp_path)
    h = relock("first")
    lockf = repo / cw_lock.LOCK_REL
    lockf.write_text(json.dumps(json.loads(lockf.read_text()), indent=1) + "\n")    # lines, as cw_lock.py --write
    _g(repo, "commit", "-qm", "lock: as cw_lock.py --write writes it", "--", cw_lock.LOCK_REL)
    head = _g(repo, "rev-parse", "HEAD").strip()
    code = {k: (cw_lock.src_sha256(src) if k == "src_fearsignal" else hashlib.sha256((repo / p).read_bytes()).hexdigest())
            for k, p in cw_read.CODE_PATHS.items()}
    attrs, info = tmp_path / "attributes", repo / ".git" / "info" / "attributes"
    attrs.write_text("* text eol=crlf\n")
    info.parent.mkdir(exist_ok=True)
    cases = [(lambda: _g(repo, "config", "core.autocrlf", "true"), lambda: _g(repo, "config", "--unset", "core.autocrlf")),
             (lambda: info.write_text("* text=auto eol=crlf\n"), lambda: info.unlink()),
             (lambda: _g(repo, "config", "core.attributesFile", str(attrs)),
              lambda: _g(repo, "config", "--unset", "core.attributesFile"))]
    for on, off in cases:
        on()
        cw_lock._TREES.clear()
        getattr(cw_lock, "_TREE_PAIRS", {}).clear()       # the tree hashes under these settings
        for p in (cw_lock.LOCK_REL, "research/trading/long/cw.py"):                    # a checkout would write CRLF
            crlf = cw_lock.checkout_bytes([(p, f"HEAD:{p}")], repo)[p]
            assert b"\r\n" in crlf and crlf.replace(b"\r\n", b"\n") == (repo / p).read_bytes()
        assert _g(repo, "status", "--porcelain") == ""
        assert cw_lock.not_committed(repo) == []
        assert cw_lock.check_committed(repo, lockf)["src_fearsignal_sha256"] == h
        assert cw_lock.committed_src(h, repo) is not None
        rep = cw_read.code_at_git_head([{"date": "2025-01-02", "code_sha256": code, "code": {"git_head": head}}], repo)
        assert rep["ok"] and rep["sessions_checked"] == 1 and rep["mismatches"] == []
        with monkeypatch.context() as m:
            m.setattr(cw_lock, "ROOT", repo)
            m.setattr(cw_lock, "SRC", src)
            assert cw_lock.make_lock(now="2026-12-03T00:00:00Z")["src_fearsignal_sha256"] == h
        off()
    cw_lock._TREES.clear()
    getattr(cw_lock, "_TREE_PAIRS", {}).clear()
    f = repo / "research" / "trading" / "long" / "cw_dev.py"
    info.write_text("research/trading/long/cw_dev.py filter=hide\n")
    _g(repo, "config", "filter.hide.smudge", "sh -c 'cat; echo \"# a hidden edit\"'")
    _g(repo, "config", "filter.hide.clean", "grep -v '^# a hidden edit$'")
    f.unlink()
    _g(repo, "checkout", "--", "research/trading/long/cw_dev.py")
    assert f.read_bytes().endswith(b"# a hidden edit\n") and _g(repo, "status", "--porcelain") == ""
    for call in (lambda: cw_lock.not_committed(repo), lambda: cw_lock.check_committed(repo, lockf)):
        with pytest.raises(cw_lock.Refused, match=r"git's filters change research/trading/long/cw_dev\.py beyond "
                                                  r"end-of-line conversion \(blob [0-9a-f]{12}; attributes: filter: hide\)"):
            call()


_E_CHILD = """
import contextlib, io, json, runpy, sys
from pathlib import Path
repo, out, state = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(repo / "research" / "trading" / "long"), str(repo / "research" / "live")]
import pandas as pd
import cw_lock, cw_paper, cw_read
lock = state / "lock.json"
lock.write_text(json.dumps({"files": {f: cw_lock.sha256(f) for f in cw_lock.LOCKED},
                            "src_fearsignal_sha256": cw_lock.src_sha256(),
                            "config_files": {f: cw_lock.sha256(f) for f in cw_lock.CONFIG_LOCKED}}))
cw_lock.LOCK, cw_lock.RUN_LOCK = lock, state / "cw_run.lock"
res = {}


def outcome(f):
    try:
        f()
        return "passes"
    except cw_lock.Refused as e:
        return f"{type(e).__name__}: {e}"


calls = {"git": lambda: cw_lock.git("status"), "head": cw_lock.head, "dirty": cw_lock.dirty,
         "not_committed": cw_lock.not_committed, "make_lock": cw_lock.make_lock,
         "verify_lock": lambda: cw_lock.verify_lock(env_reason="a test"), "check_committed": cw_lock.check_committed,
         "countable_after": cw_lock.countable_after, "check_not_shallow": cw_lock.check_not_shallow,
         "committed_sha256": lambda: cw_lock.committed_sha256(["research/trading/long/cw.py"]),
         "checkout_bytes": lambda: cw_lock.checkout_bytes([("research/trading/long/cw.py", "HEAD:research/trading/long/cw.py")]),
         "committed_src": lambda: cw_lock.committed_src("0" * 64),
         "history": lambda: cw_paper.check_history(cw_paper.EXITS, ("exits", "retractions"), worktree=True),
         "tracker": lambda: cw_paper.main(["--out", str(out)]),
         "make_plan": lambda: cw_paper.make_plan(pd.DatetimeIndex(["2025-01-02"])),
         "code_at_git_head": lambda: cw_read.code_at_git_head([{"date": "2025-01-02", "code": {"git_head": "0" * 40}}]),
         "prior_reads": cw_read.prior_reads,
         "preflight": lambda: cw_read.preflight(pd.Timestamp("2030-01-02", tz="UTC"), None, "a test",
                                                pd.DatetimeIndex([]), None, {}, None)}
for k, f in calls.items():
    res[k] = outcome(f)
sys.argv = [str(repo / "research/trading/long/cw_lock.py"), "--write"]
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        runpy.run_path(sys.argv[0], run_name="__main__")
    res["cli"] = "exit 0"
except SystemExit as e:
    res["cli"] = f"exit {e.code}"
res["cli_out"] = buf.getvalue()
print(json.dumps(res))
"""


def test_e_git_missing_is_a_declared_refusal_in_a_child_process(tmp_path):
    """Round 7, E: with git missing (a child process whose PATH holds no git), every git call of cw_lock, cw_paper and
    cw_read refuses with "git is not installed or not on PATH: install it, then rerun" (cw_lock.GitMissing), never a
    traceback, and no caller reads it as an answer (the read's code_at_git_head, the declarations' history, the lock
    lookups); the tracker's command line and cw_lock.py --write print the refusal (exit 3), writing nothing."""
    state, out, script = tmp_path / "state", tmp_path / "paper", tmp_path / "child.py"
    state.mkdir()
    script.write_text(_E_CHILD)
    empty = tmp_path / "bin"
    empty.mkdir()
    lock0 = cw_lock.LOCK.read_bytes() if cw_lock.LOCK.exists() else None
    real = (cw_lock.ROOT / cw_lock.LOCK_REL).read_bytes()
    r = subprocess.run([sys.executable, str(script), str(cw_lock.ROOT), str(out), str(state)], capture_output=True,
                       text=True, timeout=600, env={**os.environ, "PATH": str(empty),
                                                    "PYTHONPATH": str(cw_lock.ROOT / "src")})
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.splitlines()[-1])
    msg = "GitMissing: git is not installed or not on PATH: install it, then rerun"
    for k, v in got.items():
        if k not in ("cli", "cli_out"):
            assert v == msg, (k, v)
    assert got["cli"] == "exit 3" and got["cli_out"] == "refused: git is not installed or not on PATH: install it, " \
                                                        "then rerun\n"
    assert not out.exists() and (cw_lock.ROOT / cw_lock.LOCK_REL).read_bytes() == real
    assert (cw_lock.LOCK.read_bytes() if cw_lock.LOCK.exists() else None) == lock0
    assert shutil.which("git", path=str(empty)) is None and shutil.which("git")


# ------------------------------------------------------------------------------------------ VC7-1
# A correction's fields nested about 1,000 levels deep: json's C encoder and decoder handle them, so correct() wrote
# them and the tracker read them, but the read's result is written by recursion (protocol.jsonable, json.dumps with
# indent), which Python's recursion limit stopped after the read's start record, on every rerun.

def _nest(d):
    x = "leaf"
    for _ in range(d):
        x = [x]
    return x


def test_vc7_1_correct_refuses_fields_nested_deeper_than_the_bound(crash_base, tmp_path):
    """VC7-1: correct() refuses, writing nothing, fields that nest objects and lists deeper than cw_paper.MAX_NEST
    levels (1,500 levels, and one level past the bound) in every file with rows, and writes fields at the bound.
    nests_deeper counts levels without recursing; correction_problems never raises, at 100,000 levels or for a
    structure that contains itself."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    M, now = cw_paper.MAX_NEST, _iso("2025-04-03 23:00")
    assert not cw_paper.nests_deeper({"note": "x"}, 1) and cw_paper.nests_deeper({"note": ["x"]}, 1)
    assert not cw_paper.nests_deeper("x", 0) and cw_paper.nests_deeper([], 0)
    assert cw_paper.nests_deeper(_nest(100_000), 5) and not cw_paper.nests_deeper({"note": _nest(M - 1)})
    before = _snapshot(out)
    names = [n for n in cw_paper.FILES if cw_paper.read_rows(out, n)]
    assert {"tickets", "fills", "marks"} <= set(names)
    for name in names:
        rid = cw_paper.read_rows(out, name)[0]["id"]
        for fields in ({"note": _nest(1500)}, {"note": _nest(M)}, {"a": {"b": _nest(M - 1)}}):
            with pytest.raises(cw_lock.Refused, match=rf"at most {M} levels deep.*nothing was written"):
                cw_paper.correct(out, name, rid, fields, "a test", now=now)
    assert _snapshot(out) == before
    loop = []
    loop.append(loop)
    for fields in ({"note": _nest(100_000)}, {"note": loop}):
        assert cw_paper.correction_problems("tickets", fields)
    t = cw_paper.read_rows(out, "tickets")[0]
    row = cw_paper.correct(out, "tickets", t["id"], {"note": _nest(M - 1)}, "a test at the bound", now=now)
    assert _rows(out, "tickets", True) == [row]


def test_vc7_1_a_deep_correction_row_never_stops_the_read(tmp_path, monkeypatch):
    """VC7-1, the read on a synthetic live-shaped record (VC5-1's setup): correction rows whose fields (and reason) nest
    1,500 levels deep, appended without correct() (be06ba4's and round 6's correct() wrote any fields; or a hand
    edit), in tickets.jsonl and crash_repairs.jsonl, never stop the read: it completes, and so does a rerun. It lists
    each such value as its JSON text cut to 4,000 characters, with the problem that makes the tracker skip the row; a
    correction at the bound is listed as written."""
    w = _consistent(_world(seed=1, end="2026-03-31"))   # synthetic sessions only
    monkeypatch.setattr(cw_read, "N_PLACEBO", 20)
    dev = tmp_path / "dev_events.csv"
    pd.DataFrame({"entry": pd.bdate_range("2024-01-03", periods=40, freq="W-WED"),
                  "excess_net": np.linspace(-0.05, 0.06, 40)}).to_csv(dev, index=False)
    monkeypatch.setattr(cw_read, "DEV_EVENTS", dev)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    S = smp["cohorts"][0]
    plan = cw_paper.make_plan(w.prices.dates, track_from=str(S.date()), countable_after=ca)
    paper, dates = tmp_path / "paper", w.prices.dates
    M = dates[dates.get_loc(S) + 5]
    _replay(w, paper, S, M, plan)
    pin, code = {"sha256": cw_lock.sha256(paper / cw_paper.PIN)}, cw_paper.code_sha256()
    close = w.prices.close
    for d in close.index[(close.index > M) & (close.index <= smp["last"])]:     # the record on, as _record writes it
        doc = {"date": str(d.date()), "raw_closes": {"raw_close": {c: float(v) for c, v in close.loc[d].items()}},
               "pinned_closes": pin, "code_sha256": code, "lock_sha256": cw_lock.sha256(cw_lock.LOCK),
               "code": {"environment": cw_lock.environment()}}
        (paper / f"session_{d.date()}.json").write_text(json.dumps(doc))
    t = next(r for r in cw_paper.read_rows(paper, "tickets") if r.get("action") == "buy")
    deep = {"id": f"C:{t['id']}:1", "corrects": t["id"], "fields": {"note": _nest(1500)}, "reason": _nest(1500),
            "code_sha256": code, "written_utc": "2026-01-02T00:00:00Z"}
    bound = {"id": f"C:{t['id']}:2", "corrects": t["id"], "fields": {"note": _nest(cw_paper.MAX_NEST - 1)},
             "reason": "at the bound", "code_sha256": code, "written_utc": "2026-01-02T00:00:00Z"}
    rep = {"id": "C:R:x:1", "corrects": "R:x", "fields": {"note": _nest(1500)}, "reason": "a test"}
    for name, rows in (("tickets", [deep, bound]), (cw_paper.REPAIRS, [rep])):
        with open(paper / f"{name}.jsonl", "ab") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows).encode())
    for k, (tag, reason) in enumerate((("a", None), ("b", "rerun after a test"))):
        for key, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                       ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
            monkeypatch.setattr(cw_read, key, v)
        got = cw_read.read(rerun_reason=reason, now=livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2 + k),
                           data=w, countable_after=ca, verify=False, paper=paper)
        rows = got["reported"]["tracker_corrections"]["rows"]
        assert [x["id"] for x in rows] == [deep["id"], bound["id"]]
        for x in (rows[0]["fields"], rows[0]["reason"]):
            assert isinstance(x, str) and len(x) <= 4000 and x.startswith(('{"note": [[[[', "[[[["))
        assert rows[0]["problems"] and f"at most {cw_paper.MAX_NEST} levels deep" in rows[0]["problems"][0]
        assert rows[1]["fields"] == bound["fields"] and rows[1]["problems"] == []
        rc = got["reported"]["tracker_crash_repairs"]["corrections"]
        assert [x["id"] for x in rc] == [rep["id"]] and isinstance(rc[0]["fields"], str)
    kinds = [json.loads(x)["kind"] for x in (tmp_path / "marker.jsonl").read_text().splitlines()]
    assert kinds == ["start", "complete", "start", "complete"]
    assert len(list((tmp_path / "pro").glob("read_*.json"))) == 2


# ------------------------------------------------------------------------------------------ round 8
# A: correction depth in every file, and the read's guard; C: damaged lines; D: correct()'s ids; E: arguments whose own
# methods raise; F: crash_repairs corrections listed; B: committed-by-content checks under eol settings and filters.

def test_r8_a_correct_refuses_every_depth_past_the_bound_in_every_file(crash_base, tmp_path):
    """A (VC7-1): correct() refuses fields nested one level past cw_paper.MAX_NEST, 1,500 levels and 9,994 levels (past
    the depth json.dumps writes) in each of the five files and crash_repairs.jsonl, writing nothing, with the depth
    problem (checked before json.dumps, which recurses); at the bound it writes, in each file."""
    plan, ctrl, base = crash_base
    out = _copy(base, tmp_path / "rec")
    M, now = cw_paper.MAX_NEST, _iso("2025-04-03 23:00")
    rep = {"id": "R:hand:0", "kind": "cut", "session": "2025-01-02"}            # a record to cite in crash_repairs
    cw_paper.append_rows(out, cw_paper.REPAIRS, [rep])
    ids = {n: (cw_paper.read_rows(out, n) or [{"id": f"X:none:{n}"}])[0]["id"] for n in cw_paper.FILES}
    ids[cw_paper.REPAIRS] = rep["id"]
    before = _snapshot(out)
    for name, rid in ids.items():
        for depth in (M + 1, 1500, 9994):
            fields = {"note": _nest(depth - 1)}                                 # the dict is the first level
            assert cw_paper.nests_deeper(fields) and cw_paper.correction_problems(name, fields)
            with pytest.raises(cw_lock.Refused, match=rf"at most {M} levels deep.*nothing was written"):
                cw_paper.correct(out, name, rid, fields, "a test", now=now)
    assert _snapshot(out) == before
    for name, rid in ids.items():
        if name in cw_paper.FILES and not cw_paper.read_rows(out, name):
            continue
        fields = {"note": _nest(M - 1)} if name != "fills" else {"note": "at the bound", "reason": None}
        row = cw_paper.correct(out, name, rid, fields, "a test at the bound", now=now)
        assert cw_paper.read_rows(out, name)[-1] == row and row["id"] == f"C:{rid}:1"


def test_r8_a_the_reads_guard_changes_nothing_when_nothing_is_deep(tmp_path, monkeypatch):
    """A (V7-4): the read's catch-all guard (cw_paper.bounded at the point its result is written, and at its marker)
    returns the very document it is given when nothing nests GUARD_NEST levels deep, so the result is byte for byte
    what it was without the guard: on the suite's live-shaped read, the result file equals the text written without
    the guard. A crash_repairs record nested 1,500 levels deep, and a session file's field of the wrong kind (a list
    for its git_head and its src hash), never stop the read: its result lists the record with the deep subtree as
    JSON text."""
    w = _consistent(_world(seed=1, end="2026-03-31"))   # synthetic sessions only
    monkeypatch.setattr(cw_read, "N_PLACEBO", 20)
    dev = tmp_path / "dev_events.csv"
    pd.DataFrame({"entry": pd.bdate_range("2024-01-03", periods=40, freq="W-WED"),
                  "excess_net": np.linspace(-0.05, 0.06, 40)}).to_csv(dev, index=False)
    monkeypatch.setattr(cw_read, "DEV_EVENTS", dev)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    S = smp["cohorts"][0]
    plan = cw_paper.make_plan(w.prices.dates, track_from=str(S.date()), countable_after=ca)
    paper, dates = tmp_path / "paper", w.prices.dates
    M = dates[dates.get_loc(S) + 5]
    _replay(w, paper, S, M, plan)
    pin, code = {"sha256": cw_lock.sha256(paper / cw_paper.PIN)}, cw_paper.code_sha256()
    close = w.prices.close
    for d in close.index[(close.index > M) & (close.index <= smp["last"])]:
        doc = {"date": str(d.date()), "raw_closes": {"raw_close": {c: float(v) for c, v in close.loc[d].items()}},
               "pinned_closes": pin, "code_sha256": code, "lock_sha256": cw_lock.sha256(cw_lock.LOCK),
               "code": {"environment": cw_lock.environment()}}
        (paper / f"session_{d.date()}.json").write_text(json.dumps(doc))
    seen, real = [], cw_paper.bounded
    monkeypatch.setattr(cw_paper, "bounded", lambda x, *a, **k: (seen.append((x, real(x, *a, **k))), seen[-1][1])[1])
    for key, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                   ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, key, v)
    now = livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2)
    got = cw_read.read(now=now, data=w, countable_after=ca, verify=False, paper=paper)
    assert len(seen) == 3 and all(a is b for a, b in seen)                  # start, result, completion: untouched
    path = next((tmp_path / "pro").glob("read_*.json"))
    assert path.read_text() == json.dumps(cw_read.protocol.jsonable(got), indent=1, default=str) + "\n"
    deep = {"id": "R:hand:deep", "kind": "cut", "session": "2099-01-02", "replaces_torn_record": _nest(1500)}
    cw_paper.append_rows(paper, cw_paper.REPAIRS, [deep])
    last = sorted(paper.glob("session_*.json"))[-1]
    doc = json.loads(last.read_text())
    doc["code"] = {**doc["code"], "git_head": ["not", "a", "commit"]}
    last.write_text(json.dumps(doc))
    seen.clear()
    got = cw_read.read(rerun_reason="a test", now=now + pd.Timedelta(hours=1), data=w, countable_after=ca, verify=False,
                       paper=paper)
    recs = got["reported"]["tracker_crash_repairs"]["records"]
    assert [r["id"] for r in recs][-1] == "R:hand:deep"
    written = json.loads(sorted((tmp_path / "pro").glob("read_*.json"))[-1].read_text())
    x = written["reported"]["tracker_crash_repairs"]["records"][-1]["replaces_torn_record"]
    assert isinstance(cw_paper.bounded(x), (list, str)) and '"[[[[' in json.dumps(x)
    nf = got["tracker_code"]["code_at_git_head"]["heads_not_found"]
    assert nf and nf[0]["git_head"].startswith("(not a string)")
    kinds = [json.loads(x)["kind"] for x in (tmp_path / "marker.jsonl").read_text().splitlines()]
    assert kinds == ["start", "complete", "start", "complete"]
    doc["code_sha256"] = {**doc["code_sha256"], "src_fearsignal": ["a", "list"]}       # a declared refusal, no TypeError
    last.write_text(json.dumps(doc))
    with pytest.raises(cw_lock.Refused, match=r"recorded code other than the lock's.*\(not a string\)"):
        cw_read.read(rerun_reason="a test", now=now + pd.Timedelta(hours=2), data=w, countable_after=ca, verify=False,
                     paper=paper)


# a buy ticket with every field a reader uses, in the kinds the tracker writes (round 9, C), for rows written by hand
_HAND_BUY = {"id": "T:1", "action": "buy", "variant": "CW1", "ticker": "NVDA", "signal_date": "2025-01-02",
             "data_through": "2025-04-03", "written_utc": "2025-01-02T21:31:00Z", "tier": 0, "slot": 0,
             "entry_open": "2025-01-03", "sample": "practice", "shares": 1, "inputs": {"beta": 1.0}}


def _hand_dir(tmp_path, name, rows, session="2025-04-03"):
    """A paper directory with one session file and the given rows, written by hand."""
    out = tmp_path / name
    out.mkdir(parents=True)
    (out / f"session_{session}.json").write_text(json.dumps({"date": session}))
    for n, rs in rows.items():
        (out / f"{n}.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in rs).encode())
    return out


def test_r8_d_correct_chooses_an_unused_id_and_refuses_what_it_did_not_write(tmp_path, monkeypatch):
    """D (VC7-3): a correction's id is C:<original id>:<k> with the first k no row of the file uses. P3: a row written
    by hand holds C:<AAA>:1 and cites another fill; P3b: one holds it with a list for corrects. Before, correct()
    counted the rows citing AAA (none), chose k = 1, append_rows skipped the row (its id was there) and correct()
    returned a row it never wrote. An original_id that is not a string (a list, as P5 passed) refuses before the run
    lock is taken, writing nothing; a row append_rows does not write refuses, naming its id."""
    now = _iso("2025-04-03 23:00")
    A, B = "F:CW1:2025-01-02:AAA", "F:CW1:2025-01-02:BBB"
    fa = {"id": A, "ticket_id": "T:1", "status": "entered", "date": "2025-01-03", "exit_planned": None,
          "data_through": "2025-04-03"}                     # round 9, C: with every field a reader uses (date)
    fb = {**fa, "id": B, "ticket_id": "T:2"}
    for tag, hand in (("p3", {"id": f"C:{A}:1", "corrects": B, "fields": {"note": "typo"}, "reason": "hand"}),
                      ("p3b", {"id": f"C:{A}:1", "corrects": [A], "fields": {"note": "x"}, "reason": "a list"})):
        out = _hand_dir(tmp_path, tag, {"fills": [fa, fb, hand]})
        row = cw_paper.correct(out, "fills", A, {"status": "not entered"}, "drop", now=now)
        assert row["id"] == f"C:{A}:2" and cw_paper.read_rows(out, "fills")[-1] == row
        assert {f["id"]: f["status"] for f in cw_paper.corrected(cw_paper.read_rows(out, "fills"))}[A] == "not entered"
        row = cw_paper.correct(out, "fills", A, {"note": "again"}, "a note", now=now)
        assert row["id"] == f"C:{A}:3" and cw_paper.read_rows(out, "fills")[-1] == row
    out = _hand_dir(tmp_path, "p5", {"fills": [fa]})
    before = _snapshot(out)
    with monkeypatch.context() as m:
        m.setattr(cw_lock, "run_lock", lambda what: (_ for _ in ()).throw(AssertionError("the run lock was taken")))
        for oid in (["F", "hand"], {"id": A}, None, 7):
            with pytest.raises(cw_lock.Refused, match=r"original_id .*: the id of the row it corrects, a string.*"
                                                      r"nothing was written"):
                cw_paper.correct(out, "fills", oid, {"note": "x"}, "a test", now=now)
    assert _snapshot(out) == before
    with monkeypatch.context() as m:
        m.setattr(cw_paper, "append_rows", lambda *a, **k: 0)
        with pytest.raises(cw_lock.Refused, match=rf"the correction C:{re.escape(A)}:1 was not written"):
            cw_paper.correct(out, "fills", A, {"note": "x"}, "a test", now=now)
    assert _snapshot(out) == before


class _RaisesEq:
    """An object whose __eq__, __hash__ and __repr__ raise."""
    def __eq__(self, o):
        raise RuntimeError("eq")

    def __hash__(self):
        raise RuntimeError("hash")

    def __repr__(self):
        raise RuntimeError("repr")


class _RaisesStr(str):
    """A str whose own methods raise."""
    def __eq__(self, o):
        raise RuntimeError("eq")

    def __hash__(self):
        raise RuntimeError("hash")

    def __format__(self, spec):
        raise RuntimeError("format")

    def strip(self, *a):
        raise RuntimeError("strip")


class _EqStr(str):
    """A str key (hashable) whose __eq__ raises."""
    __hash__ = str.__hash__

    def __eq__(self, o):
        raise RuntimeError("eq")


def _shared(n):
    """A list n levels deep whose items share references: 2**n paths, which a full walk, repr or json.dumps would never
    finish (round 8, E: correction_problems' and correct()'s work is bounded)."""
    a: list = []
    for _ in range(n):
        a = [a, a]
    return a


class _RaisesDict(dict):
    """A dict whose iteration raises."""
    def __iter__(self):
        raise RuntimeError("iter")

    def values(self):
        raise RuntimeError("values")

    def items(self):
        raise RuntimeError("items")


def test_r8_e_correction_problems_never_raises_and_correct_raises_only_refused(tmp_path):
    """E (VC7-4, R7A-1): correction_problems never raises and correct() raises only Refused, writing nothing then, for
    arbitrary Python values of the file name, original_id, fields and reason: lists, dicts, tuples, sets, bytes, None,
    booleans, NaN, huge integers (past the digits int-to-str writes), structures 100,000 levels deep or containing
    themselves, and objects whose __eq__, __hash__, __repr__, __format__ or iteration raise. A draw that is a valid
    correction is written, once."""
    loop = []
    loop.append(loop)
    odd = [None, True, False, 0, -1, 10 ** 400, 10 ** 5000, float("nan"), float("inf"), 1.5, "", " ", b"fills",
           ["fills"], {"a": 1}, ("fills",), {"fills"}, frozenset(), _RaisesEq(), _RaisesStr("fills"),
           _RaisesStr("note"), _nest(100_000), loop, object()]
    out = _hand_dir(tmp_path, "rec", {                      # round 9, C: rows with every field a reader uses
        "fills": [{"id": "F:1", "ticket_id": "T:1", "status": "entered", "date": "2025-01-03", "exit_planned": None,
                   "data_through": "2025-04-03"}],
        "tickets": [_HAND_BUY]})
    names = ["fills", "tickets", "crash_repairs", "nope"] + odd
    ids = ["F:1", "T:1", "F:nope"] + odd
    fieldss = ([{"note": "x"}, {"status": "not entered"}, {_EqStr("note"): "x"}, {"note": _RaisesStr("x")},
                _RaisesDict(note="x"), {"note": loop}, {"note": _nest(100_000)}, {"note": _shared(60)}, _shared(60)]
               + [{k: v} for v in odd for k in ("note", "status", "open_adj")] + odd)
    reasons = ["a test", "", "  ", _RaisesStr("why")] + odd
    rng = np.random.default_rng(8)
    pick = (lambda xs: xs[int(rng.integers(len(xs)))])
    wrote = 0
    for i in range(600):
        name, oid, fields, reason = pick(names), pick(ids), pick(fieldss), pick(reasons)
        if i % 7 == 0:                                   # valid-looking draws, often
            name, oid, reason = "fills", "F:1", "a test"
        p = cw_paper.correction_problems(name, fields)
        assert isinstance(p, list) and all(isinstance(x, str) for x in p)
        before = _snapshot(out)
        try:
            row = cw_paper.correct(out, name, oid, fields, reason, now=_iso("2025-04-03 23:00"))
        except cw_lock.Refused:
            assert _snapshot(out) == before
            continue
        wrote += 1
        after = _snapshot(out)
        assert type(name) in (str, _RaisesStr) and [k for k in after if after[k] != before.get(k)] == [f"{name}.jsonl"]
        assert cw_paper.read_rows(out, name)[-1] == row and not cw_paper.correction_problems(name, row["fields"])
        assert type(row["id"]) is str and type(row["reason"]) is str
    assert wrote


def test_r8_f_crash_repairs_corrections_are_listed_like_the_five_files(tmp_path):
    """F (R7A-2): the read lists crash_repairs.jsonl's correction rows as it lists the five files': file, id, corrects,
    fields, reason, written_utc, original_found (it cites a record's id), applied_by_tracker (false: the tracker applies
    none) and problems (cw_paper.correction_problems for crash_repairs). A correct() of a record is listed too."""
    R = "R:2025-04-03:tickets.jsonl.0.abc"
    rows = [{"id": R, "kind": "cut", "session": "2025-04-03", "file": "tickets.jsonl", "offset": 0, "ids": ["T:x"]},
            {"id": f"C:{R}:1", "corrects": R, "fields": {"note": "x"}, "reason": "a test", "written_utc": "w"},
            {"id": "C:R:nope:1", "corrects": "R:nope", "fields": {"note": "x"}, "reason": "a test"},
            {"id": f"C:{R}:2", "corrects": R, "fields": {"id": "R:other"}, "reason": "a test"},
            {"id": ["C", 5], "corrects": [R], "fields": "x", "reason": None}]
    out = _hand_dir(tmp_path, "rep", {cw_paper.REPAIRS: rows})
    got = cw_read.crash_repairs(out)
    assert [(x["id"], x["original_found"], x["applied_by_tracker"], bool(x["problems"])) for x in got["corrections"]] \
        == [(f"C:{R}:1", True, False, False), ("C:R:nope:1", False, False, False), (f"C:{R}:2", True, False, True),
            (["C", 5], False, False, True)]
    x = got["corrections"][0]
    assert {k: x[k] for k in ("file", "corrects", "fields", "reason", "written_utc", "problems")} == \
        {"file": "crash_repairs.jsonl", "corrects": R, "fields": {"note": "x"}, "reason": "a test", "written_utc": "w",
         "problems": []}
    assert got["corrections"][2]["problems"] == cw_paper.correction_problems(cw_paper.REPAIRS, {"id": "R:other"})
    assert [r["id"] for r in got["records"]] == [R] and got["records"][0]["n_ids_cut"] == 1
    row = cw_paper.correct(out, cw_paper.REPAIRS, R, {"note": "y"}, "a test", now=_iso("2025-04-03 23:00"))
    assert row["id"] == f"C:{R}:3"
    assert cw_read.crash_repairs(out)["corrections"][-1] == {**cw_read._correction(cw_paper.REPAIRS, row),
                                                            "original_found": True, "applied_by_tracker": False,
                                                            "problems": []}
    odd = {"id": "R:odd", "kind": "cut", "session": "2025-04-03", "ids": 7, "saved": ["x"], "sha256": "a"}
    cw_paper.append_rows(out, cw_paper.REPAIRS, [odd, {"id": "R:dir", "kind": "cut", "session": "2025-04-03",
                                                       "saved": cw_paper.REPAIRS}])
    (out / cw_paper.REPAIRS).mkdir()
    recs = cw_read.crash_repairs(out)["records"]
    assert [(r["id"], r["n_ids_cut"], r["saved_sha256_ok"]) for r in recs[1:]] == [("R:odd", None, False),
                                                                                  ("R:dir", 0, False)]
    # round 9, C: a record whose kind is a list, or without its session, is damaged (the tracker compares both)
    for i, bad in enumerate(({"id": "R:bad", "kind": ["pin"], "session": "2025-04-03"}, {"id": "R:bad", "kind": "cut"})):
        o = _copy(out, tmp_path / f"bad{i}")
        cw_paper.append_rows(o, cw_paper.REPAIRS, [bad])
        with pytest.raises(cw_lock.Refused, match=r"crash_repairs\.jsonl line 9 is not a row the tracker writes \(field "
                                                  + ("kind" if i == 0 else "session is missing")):
            cw_read.crash_repairs(o)


def _damaged_cases(base):
    """Hand-written rows (a02_adversarial.py's part hand, p02_handrows_tracker.py, p01_probes.py's P4) and round 8's: each
    (file, the line appended, the damaged field or None for a row every reader takes)."""
    tk = next(t for t in cw_paper.read_rows(base, "tickets") if t["action"] == "buy")
    held = next(f for f in cw_paper.read_rows(base, "fills") if f["status"] == "entered")
    R, j = cw_paper.REPAIRS, json.dumps
    return {
        "a02_fills_ticket_id_list": ("fills", j({**held, "id": "F:CW1:2099-01-01:HAND", "ticket_id": ["T", "x"]}), "ticket_id"),
        "a02_fills_ticket_id_dict": ("fills", j({**held, "id": "F:CW1:2099-01-01:HAND", "ticket_id": {"a": 1}}), "ticket_id"),
        "a02_tickets_closes_position_list": ("tickets", j({"id": "T:CW1:2099-01-01:HAND:sell", "variant": "CW1",
                                                           "action": "sell", "ticker": tk["ticker"], "signal_date":
                                                           "2025-01-02", "closes_position": ["x"]}), "closes_position"),
        "a02_tickets_buy_id_list": ("tickets", j({**tk, "id": ["T", "list"]}), "id"),
        "a02_exits_ticket_id_list": ("exits", j({"id": "X:CW1:2099-01-01:HAND", "ticket_id": ["x"]}), "ticket_id"),
        "a02_fills_data_through_list": ("fills", j({**held, "id": "F:CW1:2099-01-02:HAND", "data_through": ["2025-01-03"]}),
                                        "data_through"),
        "a02_divergences_kind_list": ("divergences", j({"id": "V:hand:1", "kind": ["held_not_rebought"],
                                                        "date": "2025-01-03"}), "kind"),          # round 9, C
        "a02_crash_repairs_kind_list": (R, j({"id": "R:hand:1", "kind": ["pin"]}), "kind"),   # round 9, C
        "a02_corr_fills_corrects_list": ("fills", j({"id": "C:hand:1", "corrects": ["F"], "fields": {"status": "not entered"}}),
                                         None),
        "a02_crash_repairs_pin_list_id": (R, j({"id": ["R", "x"], "kind": "pin_replaced", "session": "2025-01-02",
                                                "sha256": "a", "sha256_new": "b"}), "id"),
        "a02_tickets_sell_list_id": ("tickets", j({"id": ["T", "sell"], "variant": "CW1", "action": "sell", "ticker":
                                                   tk["ticker"], "signal_date": "2025-01-02", "closes_position": "T:none"}),
                                     "id"),
        "a02_corr_tickets_fields_list": ("tickets", j({"id": "C:hand:2", "corrects": tk["id"], "fields": ["x"]}), None),
        "p02_corr_list_id": ("tickets", j({"id": ["C", 1], "corrects": tk["id"], "fields": {"note": "x"}, "reason": "hand"}),
                             None),
        "p02_corr_list_id_action_buy": ("tickets", j({"id": ["C", 2], "corrects": tk["id"], "action": "buy",
                                                      "fields": {"note": "x"}, "reason": "hand"}), None),
        "p02_tickets_list_id_buy": ("tickets", j({"id": ["T", 3], "action": "buy", "variant": "CW1", "ticker": tk["ticker"],
                                                  "signal_date": "2025-01-02", "data_through": "2025-01-02"}), "id"),
        "p02_fills_list_ticket_id": ("fills", j({"id": "F:hand", "ticket_id": ["T", 4], "status": "entered",
                                                 "data_through": "2025-01-03"}), "ticket_id"),
        "p02_marks_list_data_through": ("marks", j({"id": "M:hand", "data_through": ["2025-01-03"]}), "data_through"),
        "p4_tickets_list_id_buy": ("tickets", j({"id": ["T", 1], "action": "buy", "variant": "CW1",
                                                 "data_through": "2025-04-03"}), "id"),
        "p4_tickets_dict_id_roll": ("tickets", j({"id": {"T": 2}, "action": "roll", "variant": "CW1"}), "id"),
        "p4_tickets_list_closes_position": ("tickets", j({"id": "T:x:sell", "action": "sell", "variant": "CW1",
                                                          "closes_position": ["T:1"], "data_through": "2025-04-03"}),
                                            "closes_position"),
        "p4_fills_list_ticket_id": ("fills", j({"id": "F:x", "ticket_id": ["T:1"], "status": "entered",
                                                "data_through": "2025-04-03"}), "ticket_id"),
        "p4_exits_list_ticket_id": ("exits", j({"id": "X:x", "ticket_id": ["T:1"], "data_through": "2025-04-03"}),
                                    "ticket_id"),
        "p4_marks_list_data_through": ("marks", j({"id": "M:x", "data_through": ["2025-04-03"]}), "data_through"),
        "r8_deep_line": ("tickets", '{"id": "T:deep", "note": ' + "[" * 100_000 + "]" * 100_000 + "}", "json cannot parse"),
        "r8_tickets_slot_list": ("tickets", j({**tk, "id": "T:CW1:2099-01-01:HAND:buy", "slot": [1]}), "slot"),
        "r8_fills_date_dict": ("fills", j({**held, "id": "F:CW1:2099-01-03:HAND", "date": {"d": 1}}), "date"),
        "r8_repairs_cites_list": (R, j({"id": "R:hand:2", "kind": "pin_replacement_not_made", "cites": ["x"]}), "cites"),
        "r8_deep_repair_of_the_session": (R, j({"id": "R:hand:3", "kind": "cut", "session": ROLL, "note": _nest(1500),
                                                "bytes": float("nan")}), None),
        # round 9, C: R8V-3's rows (a null signal_date, ticker or variant: a TypeError in every run) and a tier that is a
        # list; and, per file, a field of the wrong kind and a missing one that a reader uses
        "r9_tickets_signal_date_null": ("tickets", j({**tk, "id": "T:CW1:2099-01-01:HAND:buy", "signal_date": None}),
                                        "signal_date"),
        "r9_tickets_ticker_null": ("tickets", j({**tk, "id": "T:CW1:2099-01-02:HAND:buy", "ticker": None}), "ticker"),
        "r9_tickets_variant_null": ("tickets", j({**tk, "id": "T:CW1:2099-01-03:HAND:buy", "variant": None}), "variant"),
        "r9_tickets_tier_list": ("tickets", j({**tk, "id": "T:CW1:2099-01-04:HAND:buy", "tier": [1]}), "tier"),
        "r9_tickets_sample_missing": ("tickets", j({k: v for k, v in tk.items() if k != "sample"}
                                                   | {"id": "T:CW1:2099-01-05:HAND:buy"}), "sample is missing"),
        "r9_fills_exit_planned_number": ("fills", j({**held, "id": "F:CW1:2099-01-04:HAND", "exit_planned": 20250407}),
                                         "exit_planned"),
        "r9_fills_date_missing": ("fills", j({k: v for k, v in held.items() if k != "date"} | {"id": "F:CW1:2099-01-05:HAND"}),
                                  "date is missing"),
        "r9_marks_data_through_not_a_day": ("marks", j({"id": "M:hand:2", "data_through": "2025-02-30"}), "data_through"),
        "r9_marks_data_through_missing": ("marks", j({"id": "M:hand:3"}), "data_through is missing"),
        "r9_exits_ticket_id_null": ("exits", j({"id": "X:hand:2", "ticket_id": None, "data_through": ROLL}), "ticket_id"),
        "r9_exits_ticket_id_missing": ("exits", j({"id": "X:hand:3", "data_through": ROLL}), "ticket_id is missing"),
        "r9_divergences_date_number": ("divergences", j({"id": "V:hand:2", "kind": "late", "date": 20250403,
                                                         "data_through": ROLL}), "date"),
        "r9_divergences_ticker_missing": ("divergences", j({"id": "V:hand:3", "kind": "held_not_rebought", "date": ROLL,
                                                            "data_through": ROLL, "variant": "CW1", "signal_date": ROLL}),
                                          "ticker is missing"),
        "r9_repairs_session_number": (R, j({"id": "R:hand:4", "kind": "cut", "session": 7}), "session"),
        "r9_repairs_sha256_new_missing": (R, j({"id": "R:hand:5", "kind": "pin_replaced", "session": "2025-01-02",
                                                "sha256": "a"}), "sha256_new is missing"),
    }


def test_r8_c_damaged_lines_refuse_everywhere_and_hand_correction_rows_never_stop(cworld, crash_base, tmp_path):
    """C (V7-3, VC7-2): each hand-written line of a02_adversarial.py (part hand), p02_handrows_tracker.py and
    p01_probes.py's P4, and round 8's (a line nested 100,000 levels deep, which json cannot parse; a slot, a fill's date
    and a cites of the wrong kind), appended to the record through 2025-04-03, then the run of the roll day 2025-04-04,
    its dry run and its rerun, positions(), the read's corrections and crash_repairs, and correct():
    - a damaged line (an original row whose id is not a string, or whose KEYED field is neither a string nor null; a
      line json cannot parse) refuses each of them that reads its file, with the declared refusal naming the file, the
      line and the field, writing nothing; the runs and correct() parse every file first, so each refuses;
    - every other line (correction rows with a list id, list corrects, list fields or an action; a kind that is a list;
      a crash_repairs record of the session nested 1,500 deep with a NaN) stops nothing: the runs go through, the five
      files equal the control's apart from that line, the session file is written, and correct() writes.
    A control without hand-written lines: the same calls pass (the record of be06ba4's tracker: test_h)."""
    plan, ctrl, base = crash_base
    now = livecal.close_utc(pd.Timestamp(ROLL)) + pd.Timedelta(minutes=31)
    tk = next(t for t in cw_paper.read_rows(base, "tickets") if t["action"] == "buy")
    want = {n: [r for r in cw_paper.read_rows(ctrl, n) if r.get("data_through", ROLL) <= ROLL] for n in cw_paper.FILES}

    def calls(out):
        return {"dry_run": lambda: _run_at(cworld, out, ROLL, plan, minutes=31, dry_run=True),
                "run": lambda: _run_at(cworld, out, ROLL, plan, minutes=31),
                "rerun": lambda: _run_at(cworld, out, ROLL, plan, minutes=31),
                "positions": lambda: cw_paper.positions(out, plan),
                "corrections": lambda: cw_read.corrections(out),
                "crash_repairs": lambda: cw_read.crash_repairs(out),
                "correct": lambda: cw_paper.correct(out, "tickets", tk["id"], {"note": "x"}, "a test",
                                                    now=now + pd.Timedelta(hours=1))}
    ctl = _copy(base, tmp_path / "control")
    for k, f in calls(ctl).items():
        f()
    for n in cw_paper.FILES:
        assert _rows(ctl, n) == want[n], n
    for case, (name, line, field) in _damaged_cases(base).items():
        out = _copy(base, tmp_path / case)
        p = out / f"{name}.jsonl"
        n_line = (len(p.read_bytes().splitlines()) if p.exists() else 0) + 1
        with open(p, "ab") as fh:
            fh.write((line + "\n").encode())
        if field is not None:
            before = _snapshot(out)
            reads_it = {"dry_run": True, "run": True, "rerun": True, "correct": True,
                        "positions": name in ("tickets", "fills"), "corrections": name in cw_paper.FILES,
                        "crash_repairs": name == cw_paper.REPAIRS}
            for k, f in calls(out).items():
                if reads_it[k]:
                    with pytest.raises(cw_lock.Refused, match=rf"{re.escape(name)}\.jsonl line {n_line} is not a row the "
                                                              rf"tracker writes \(.*{re.escape(field)}.*\).*the file is "
                                                              rf"damaged.*restore {re.escape(name)}\.jsonl from a copy"):
                        f()
                else:
                    f()
                assert _snapshot(out) == before, (case, k)
            continue
        got = {k: f() for k, f in calls(out).items()}
        assert got["rerun"] == [] and got["run"] and got["correct"]["corrects"] == tk["id"], case
        hand = json.loads(line)
        for n in cw_paper.FILES:
            orig = [r for r in cw_paper.read_rows(out, n) if "corrects" not in r and not (n == name and r == hand)]
            assert orig == want[n], (case, n)
        assert (out / f"session_{ROLL}.json").exists()
        if case == "r8_deep_repair_of_the_session":
            rec = json.loads((out / f"session_{ROLL}.json").read_text())["crash_repair"]
            assert [r["id"] for r in rec] == ["R:hand:3"] and rec[0]["bytes"] is None and '[[[' in json.dumps(rec)


_R8_CHILD = """
import contextlib, io, json, runpy, sys
from pathlib import Path
tree, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(tree / "research" / "trading" / "long"), str(tree / "research" / "live")]
import pandas as pd
import cw_lock, cw_paper, cw_read
assert cw_lock.ROOT == tree.resolve(), cw_lock.ROOT


def no_data(closed):
    raise RuntimeError("reached the data load")


cw_paper.live_data = no_data                 # the tracker's command line stops here when every check passes
res = {}


def outcome(f):
    try:
        r = f()
        return r if isinstance(r, (list, bool)) else "passes"
    except (cw_lock.Refused, RuntimeError) as e:
        return str(e)


lk = json.loads((tree / cw_lock.LOCK_REL).read_text())
code = {k: (cw_lock.src_sha256() if k == "src_fearsignal" else cw_lock.sha256(tree / p))
        for k, p in cw_read.CODE_PATHS.items()}
res["not_committed"] = outcome(cw_lock.not_committed)
res["check_committed"] = outcome(cw_lock.check_committed)
res["committed_src"] = outcome(lambda: cw_lock.committed_src(lk["src_fearsignal_sha256"]) is not None)
res["verify_lock"] = outcome(lambda: cw_lock.verify_lock(env_reason="a test"))
res["preflight"] = outcome(lambda: cw_read.preflight(pd.Timestamp("2030-01-02", tz="UTC"), None, "a test",
                                                     pd.DatetimeIndex([]), None, {}, None))
res["code_at_git_head"] = outcome(lambda: cw_read.code_at_git_head(
    [{"date": "2025-01-02", "code_sha256": code, "code": {"git_head": cw_lock.head()}}])["ok"])
res["tracker_dry_run"] = outcome(lambda: cw_paper.main(["--out", str(out), "--dry-run"]))
sys.argv = [str(tree / "research/trading/long/cw_lock.py"), "--write"]
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        runpy.run_path(sys.argv[0], run_name="__main__")
    res["write"] = "exit 0"
except SystemExit as e:
    res["write"] = f"exit {e.code}"
res["write_out"] = buf.getvalue()[-4000:]
print(json.dumps(res))
"""

_R8_PASS = {"not_committed": [], "check_committed": "passes", "committed_src": True, "verify_lock": "passes",
            "preflight": "passes", "code_at_git_head": True, "tracker_dry_run": "reached the data load",
            "write": "exit 0"}


def _r8_child(tmp_path, tree, g):
    """Run _R8_CHILD on ``tree``: every check, the tracker's dry run (stopped at the data load) and cw_lock.py --write;
    the lock --write wrote (if it passed) is put back as it was. Returns the outcomes and whether anything else in the
    tree changed, or the paper directory was made."""
    script, out = tmp_path / "r8_child.py", tmp_path / "paper"
    script.write_text(_R8_CHILD)
    lockf = tree / cw_lock.LOCK_REL

    def snapshot():
        return {str(f.relative_to(tree)): f.read_bytes() for f in sorted(tree.rglob("*"))
                if f.is_file() and "__pycache__" not in f.parts and ".git" not in f.relative_to(tree).parts}
    before, lock0 = snapshot(), lockf.read_bytes()
    r = subprocess.run([sys.executable, str(script), str(tree), str(out)], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONPATH": str(tree / "src")})
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.splitlines()[-1])
    wrote = lockf.read_bytes() != lock0
    lockf.write_bytes(lock0)
    assert snapshot() == before and not out.exists()
    assert g("status", "--porcelain") == ""
    return got, wrote


def _relock(tree, g, msg, date=None):
    """cw_lock.py --write in a child process, then the lock committed alone (``date``: its author and committer date,
    round 9)."""
    w = subprocess.run([sys.executable, str(tree / "research/trading/long/cw_lock.py"), "--write"], cwd=tree,
                       env={**os.environ, "PYTHONPATH": str(tree / "src")}, capture_output=True, text=True, timeout=600)
    assert w.returncode == 0 and "wrote" in w.stdout, w.stdout + w.stderr[-2000:]
    _g(tree, "commit", "-qm", msg, "--", cw_lock.LOCK_REL, date=date)


def test_r8_b_eol_settings_and_attributes_pass_every_committed_check(tmp_path):
    """B (R7D-1, V7-2): in a repository holding the locked tree, child processes run every committed-by-content check
    (not_committed, check_committed, committed_src, verify_lock, the read's preflight, code_at_git_head), the tracker's
    command line dry run (stopped at the data load) and cw_lock.py --write, which all pass in each state a file on disk
    is HEAD's blob or its checkout form, differing by line endings only:
    - core.autocrlf=true set after an LF checkout; "* text=auto eol=crlf" in .git/info/attributes; "*.py text eol=crlf"
      in core.attributesFile (the files on disk stay the blobs, a checkout would write CRLF);
    - VD6-2's case: a committed .gitattributes (*.csv and *.py text eol=crlf), the files checked out again (CRLF), the
      lock of the files on disk written (cw_lock.py --write) and committed alone;
    - a committed .gitattributes with *.py, *.csv, *.md and *.json text eol=crlf, a fresh checkout (CRLF), then a
      re-lock committed alone: the lock --write writes is LF, its blob LF, a checkout CRLF."""
    tree, g = _tree_repo(tmp_path)
    _relock(tree, g, "the lock, alone")
    got, wrote = _r8_child(tmp_path, tree, g)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got
    info, attrs = tree / ".git" / "info" / "attributes", tmp_path / "attributes"
    attrs.write_text("*.py text eol=crlf\n")
    info.parent.mkdir(exist_ok=True)
    for on, off in ((lambda: g("config", "core.autocrlf", "true"), lambda: g("config", "--unset", "core.autocrlf")),
                    (lambda: info.write_text("* text=auto eol=crlf\n"), lambda: info.unlink()),
                    (lambda: g("config", "core.attributesFile", str(attrs)),
                     lambda: g("config", "--unset", "core.attributesFile"))):
        on()
        crlf = cw_lock.checkout_bytes([("research/trading/long/cw.py", "HEAD:research/trading/long/cw.py")], tree)
        assert b"\r\n" in crlf["research/trading/long/cw.py"]                   # a checkout would write CRLF
        got, wrote = _r8_child(tmp_path, tree, g)
        assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got
        off()
    for spec in ("*.csv text eol=crlf\n*.py text eol=crlf\n",                               # VD6-2's
                 "*.py text eol=crlf\n*.csv text eol=crlf\n*.md text eol=crlf\n*.json text eol=crlf\n"):
        (tree / ".gitattributes").write_text(spec)
        g("add", ".gitattributes")
        g("commit", "-qm", "attributes")
        for f in [p for p in tree.rglob("*") if p.is_file() and p.suffix in (".py", ".csv", ".md", ".json")
                  and ".git" not in p.relative_to(tree).parts and "__pycache__" not in p.parts]:
            f.unlink()
        g("checkout", "--", ".")                                                 # what a fresh checkout writes
        py = tree / "research" / "trading" / "long" / "cw.py"
        assert b"\r\n" in py.read_bytes() and g("status", "--porcelain") == ""
        _relock(tree, g, "the lock over the checkout, alone")
        lk = (tree / cw_lock.LOCK_REL).read_bytes()
        assert b"\r\n" not in lk and (b"\r\n" in (tree / "research/trading/long/CW.md").read_bytes()) == ("md" in spec)
        got, wrote = _r8_child(tmp_path, tree, g)
        assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, (spec, got)


def test_r8_b_filters_beyond_line_endings_refuse_every_committed_check(tmp_path):
    """B (R7D-2, V7-1): a filter that changes a locked file beyond end-of-line conversion refuses not_committed,
    check_committed, cw_lock.py --write (exit 3) and the tracker's command line, writing nothing, naming the file, the
    blob, its attributes and the step: R7D-2's smudge/clean pair hiding an edit of cw_dev.py from git status; V7-1's
    filter=hide on cw_paper.py; an ident attribute on a locked file holding the keyword ident expands, the file checked
    out under it. Once the attribute is removed and the file restored as RESTORE says (rm, then git checkout HEAD --),
    every check passes again. (The keyword is built at run time: this file holds none, round 9, B.)"""
    tree, g = _tree_repo(tmp_path)
    dev = tree / "research" / "trading" / "long" / "cw_dev.py"
    dev.write_bytes(dev.read_bytes() + b"# $" + b"Id$\n")                       # a locked file holding the keyword
    g("commit", "-qam", "an ident keyword")
    _relock(tree, g, "the lock, alone")
    info = tree / ".git" / "info" / "attributes"
    info.parent.mkdir(exist_ok=True)
    g("config", "filter.hide.smudge", "sh -c 'cat; echo \"# a hidden edit\"'")
    g("config", "filter.hide.clean", "grep -v '^# a hidden edit$'")
    for rel, attr in (("research/trading/long/cw_dev.py", "filter=hide"),           # R7D-2
                      ("research/trading/long/cw_paper.py", "filter=hide"),         # V7-1
                      ("research/trading/long/cw_dev.py", "ident")):
        info.write_text(f"{rel} {attr}\n")
        f = tree / rel
        f.unlink()
        g("checkout", "--", rel)
        assert g("status", "--porcelain") == ""                                  # git status shows nothing
        assert f.read_bytes() != subprocess.run(["git", "cat-file", "blob", f"HEAD:{rel}"], cwd=tree,
                                                capture_output=True).stdout
        got, wrote = _r8_child(tmp_path, tree, g)
        pat = (rf"git's filters change {re.escape(rel)} beyond end-of-line conversion \(blob [0-9a-f]{{12}}; attributes: "
               rf"[^)]*{re.escape(attr.split('=')[0])}[^)]*\): .*rm {re.escape(rel)}, then git checkout HEAD -- "
               rf"{re.escape(rel)}")
        for k in ("not_committed", "check_committed", "write_out"):
            assert re.search(pat, got[k]), (rel, attr, k, got[k])
        assert got["write"] == "exit 3" and got["write_out"].startswith("refused:") and not wrote, got
        assert got["tracker_dry_run"] != "reached the data load", got
        info.unlink()                                                            # the step the refusal names
        f.unlink()
        g("checkout", "HEAD", "--", rel)
        got, wrote = _r8_child(tmp_path, tree, g)
        assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, (rel, attr, got)


# ------------------------------------------------------------------------------------------ round 9
# A: what git is pointed at (replace refs, grafts, inherited GIT_* variables); B: ident set after an LF checkout; C: the
# kinds and forms of record fields (rows, session files, the pin) and blank lines; D: bounded work on shared references.

_R9_EXTRA = '''

def value(f):
    try:
        return f()
    except (cw_lock.Refused, RuntimeError) as e:
        return "refused: " + str(e)


res["countable_after"] = value(lambda: str(cw_lock.countable_after()))
res["lock_commits"] = value(cw_lock.lock_commits)
res["declaration_commit"] = value(cw_lock.declaration_commit)
res["head"] = value(cw_lock.head)
res["environ"] = sorted(k for k in os.environ if k in cw_lock.GIT_REDIRECT) + [os.environ.get("GIT_NO_REPLACE_OBJECTS")]
'''
_R9_CHILD = (_R8_CHILD.replace("import contextlib, io, json, runpy, sys", "import contextlib, io, json, os, runpy, sys")
             .replace('sys.argv = [str(tree / "research/trading/long/cw_lock.py"), "--write"]',
                      _R9_EXTRA + 'sys.argv = [str(tree / "research/trading/long/cw_lock.py"), "--write"]'))
_R9_LOOKUPS = ("countable_after", "lock_commits", "declaration_commit", "head")


def _r9_child(tmp_path, tree, env=None):
    """_R9_CHILD on ``tree`` (_R8_CHILD's checks, and the history lookups: countable_after, the lock commits, the
    declaration commit, HEAD) in a child process with the operator's environment: this process's without
    GIT_NO_REPLACE_OBJECTS (importing cw_lock set it here), with ``env`` added (a value None removes the variable). The
    lock --write wrote, if it passed, is put back as it was. Returns the outcomes and whether --write wrote; nothing
    else in the tree, its refs or its HEAD changed, no paper directory was made, and the child's own environment, once
    cw_lock was imported, held GIT_NO_REPLACE_OBJECTS=1 and no GIT_REDIRECT variable."""
    script, out = tmp_path / "r9_child.py", tmp_path / "paper"
    assert _R9_CHILD.count("def value") == 1 and "import contextlib, io, json, os" in _R9_CHILD
    script.write_text(_R9_CHILD)
    lockf = tree / cw_lock.LOCK_REL
    e = {k: v for k, v in os.environ.items() if k != "GIT_NO_REPLACE_OBJECTS"}
    e["PYTHONPATH"] = str(tree / "src")
    for k, v in (env or {}).items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v

    def snapshot():
        files = {str(f.relative_to(tree)): f.read_bytes() for f in sorted(tree.rglob("*"))
                 if f.is_file() and "__pycache__" not in f.parts and ".git" not in f.relative_to(tree).parts}
        refs = subprocess.run(["git", "for-each-ref"], cwd=tree, capture_output=True, text=True).stdout
        return files, refs, (tree / ".git" / "HEAD").read_bytes()
    before, lock0 = snapshot(), lockf.read_bytes()
    r = subprocess.run([sys.executable, str(script), str(tree), str(out)], capture_output=True, text=True, timeout=600,
                       env=e)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.splitlines()[-1])
    wrote = lockf.read_bytes() != lock0
    lockf.write_bytes(lock0)
    assert snapshot() == before and not out.exists()
    assert got["environ"] == ["1"], got["environ"]
    return got, wrote


def _gr(repo, *a, env=None) -> str:
    """git in ``repo`` as a test committer with replace refs honoured (without GIT_NO_REPLACE_OBJECTS, which importing
    cw_lock sets in this process): what the operator's own git shows. ``env``: variables added."""
    e = {k: v for k, v in os.environ.items() if k != "GIT_NO_REPLACE_OBJECTS"}
    e.update(env or {})
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                          cwd=repo, check=True, capture_output=True, text=True, env=e).stdout


def test_r9_a_replace_refs_change_nothing_any_check_sees(tmp_path):
    """A (R8V-1, v03_replace.py's route): an edit of cw_paper.py that the branch's history never holds, put in view by
    replacement objects. First git replace HEAD with a commit whose tree holds the edit (git status, replace refs
    honoured, shows nothing); then a lock recording the edit (round 8's cw_lock.py --write wrote it; it now exits 3),
    committed with plumbing in a commit L that holds HEAD's real files, and git replace L with a commit holding the
    edit (git status shows nothing, git show HEAD:cw_paper.py shows the edit). Child processes run as the operator
    does (no GIT_NO_REPLACE_OBJECTS in their environment) and judge the real objects in each state: not_committed lists
    cw_paper.py; verify_lock(require_clean=True), the read's preflight and the tracker's command line dry run refuse;
    code_at_git_head reports the mismatch; check_committed refuses the lock that records the edit; cw_lock.py --write
    exits 3; the history lookups give the real commits; nothing is written."""
    tree, g = _tree_repo(tmp_path)
    _relock(tree, g, "the lock, alone")
    got, wrote = _r9_child(tmp_path, tree)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got
    real = {k: got[k] for k in _R9_LOOKUPS}
    cwp, lk = "research/trading/long/cw_paper.py", cw_lock.LOCK_REL
    f = tree / cwp
    edited = f.read_bytes() + b"\n# held only by replacement objects\nHIDDEN = True\n"
    f.write_bytes(edited)
    _gr(tree, "add", cwp)
    head = real["head"]
    rh = _gr(tree, "commit-tree", _gr(tree, "write-tree").strip(), "-p", _gr(tree, "rev-parse", "HEAD^").strip(), "-m",
             "the lock, alone").strip()
    _gr(tree, "replace", head, rh)
    assert _gr(tree, "status", "--porcelain") == "" and "HIDDEN = True" in _gr(tree, "show", f"HEAD:{cwp}")
    got, wrote = _r9_child(tmp_path, tree)
    assert got["not_committed"] == [cwp] and got["code_at_git_head"] is False, got
    assert got["check_committed"] == "passes" and got["committed_src"] is True, got       # HEAD's lock, HEAD's files
    assert got["verify_lock"].startswith("uncommitted or untracked files") and cwp in got["verify_lock"], got
    assert got["preflight"] == got["verify_lock"], got
    assert got["tracker_dry_run"].startswith("the locked files differ from") and cwp in got["tracker_dry_run"], got
    assert got["write"] == "exit 3" and "locked files have uncommitted changes" in got["write_out"] and not wrote, got
    assert {k: got[k] for k in _R9_LOOKUPS} == real, got
    doc = json.loads((tree / lk).read_text())                  # the lock round 8's --write wrote over the edit
    doc["files"][cwp] = hashlib.sha256(edited).hexdigest()
    (tree / lk).write_text(json.dumps(doc, indent=1) + "\n")
    _gr(tree, "add", lk)
    t_edit = _gr(tree, "write-tree").strip()
    idx = {"GIT_INDEX_FILE": str(tmp_path / "replace.index")}
    _gr(tree, "--no-replace-objects", "read-tree", head, env=idx)
    blob = _gr(tree, "hash-object", "-w", lk).strip()
    _gr(tree, "--no-replace-objects", "update-index", "--add", "--cacheinfo", f"100644,{blob},{lk}", env=idx)
    t_real = _gr(tree, "--no-replace-objects", "write-tree", env=idx).strip()
    L = _gr(tree, "commit-tree", t_real, "-p", head, "-m", "the lock, alone").strip()
    L2 = _gr(tree, "commit-tree", t_edit, "-p", head, "-m", "the lock, alone").strip()
    _gr(tree, "replace", L, L2)
    _gr(tree, "update-ref", _gr(tree, "symbolic-ref", "HEAD").strip(), L)
    assert _gr(tree, "status", "--porcelain") == "" and "HIDDEN = True" in _gr(tree, "show", f"HEAD:{cwp}")
    got, wrote = _r9_child(tmp_path, tree)
    assert got["not_committed"] == [cwp] and got["code_at_git_head"] is False, got
    assert got["check_committed"].startswith(f"HEAD does not hold the files {lk} records") and cwp in \
        got["check_committed"], got
    assert got["verify_lock"].startswith("uncommitted or untracked files") and got["preflight"] == got["verify_lock"]
    assert got["tracker_dry_run"] == got["check_committed"], got                   # check_files passes, then this
    assert got["write"] == "exit 3" and not wrote, got
    assert got["head"] == L and got["lock_commits"] == real["lock_commits"] + [L], got
    assert {k: got[k] for k in ("countable_after", "declaration_commit")} == \
        {k: real[k] for k in ("countable_after", "declaration_commit")}, got


def test_r9_a_a_graft_changes_no_history_lookup_and_a_grafts_file_refuses(tmp_path):
    """A (round 8's unchecked routes): git replace --graft makes the re-lock commit (dated 2027-02-01) a root, so git log
    (replace refs honoured) shows it as the declaration commit and the first lock commit, and the countable start
    would move to its author time: every check passes and countable_after, the lock commits and the declaration commit
    stay the real ones. A grafts file (<git dir>/info/grafts, which git honours even with --no-replace-objects) refuses
    every history walk (check_committed, committed_src, verify_lock, the read's preflight, the tracker's command line,
    countable_after and the commit lookups), naming the file and the step (remove it), writing nothing; not_committed,
    code_at_git_head and cw_lock.py --write, which walk no history, pass. Once the file is removed, every check passes
    again with the real countable start."""
    tree, g = _tree_repo(tmp_path)
    _relock(tree, g, "the lock, alone", date="2027-02-01T00:00:00+00:00")
    got, wrote = _r9_child(tmp_path, tree)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got
    real = {k: got[k] for k in _R9_LOOKUPS}
    head = real["head"]
    assert len(real["lock_commits"]) == 2 and real["lock_commits"][-1] == head and real["declaration_commit"] != head
    assert pd.Timestamp(real["countable_after"]) < pd.Timestamp("2027-01-01", tz="UTC")
    _gr(tree, "replace", "--graft", head)
    assert _gr(tree, "rev-list", "HEAD").split() == [head]                                   # git's view: a root
    assert _gr(tree, "log", "--format=%H", "--", cw_lock.DECLARATION).split() == [head]
    got, wrote = _r9_child(tmp_path, tree)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got
    assert {k: got[k] for k in _R9_LOOKUPS} == real, got
    _gr(tree, "replace", "-d", head)
    grafts = tree.resolve() / ".git" / "info" / "grafts"
    grafts.parent.mkdir(exist_ok=True)
    grafts.write_text(f"{head}\n")
    got, wrote = _r9_child(tmp_path, tree)
    pat = rf"{re.escape(str(grafts))} is a grafts file: .*remove it \(rm {re.escape(str(grafts))};"
    for k in ("check_committed", "committed_src", "verify_lock", "preflight", "tracker_dry_run", *_R9_LOOKUPS[:3]):
        assert isinstance(got[k], str) and re.search(pat, got[k]), (k, got[k])
    assert got["not_committed"] == [] and got["code_at_git_head"] is True and got["write"] == "exit 0" and wrote, got
    grafts.unlink()                                                              # the step the refusal names
    got, wrote = _r9_child(tmp_path, tree)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote and {k: got[k] for k in _R9_LOOKUPS} == real, got


def test_r9_a_inherited_git_variables_pointing_elsewhere_change_nothing(tmp_path):
    """A (round 8's unchecked routes): GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE, GIT_OBJECT_DIRECTORY and
    GIT_ALTERNATE_OBJECT_DIRECTORIES pointing at another clone, whose HEAD commits an edit of cw_paper.py and a lock
    recording it, while the tracker runs from this checkout with that edit and that lock uncommitted (git status with
    those variables shows nothing): each check judges this checkout's own repository, not_committed lists cw_paper.py,
    check_committed, verify_lock, the read's preflight and the tracker's dry run refuse, --write exits 3, and nothing
    is written. The same variables while this checkout is clean at its committed lock, and GIT_INDEX_FILE alone naming
    an index that does not exist (round 8: every file staged as deleted, a false refusal), change nothing: every check
    passes, with this repository's HEAD and history."""
    tree, g = _tree_repo(tmp_path)
    _relock(tree, g, "the lock, alone")
    got, wrote = _r9_child(tmp_path, tree)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got
    real = {k: got[k] for k in _R9_LOOKUPS}
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(tree), str(other)], check=True, capture_output=True)
    cwp, lk = "research/trading/long/cw_paper.py", cw_lock.LOCK_REL
    orig, lock0 = (tree / cwp).read_bytes(), (tree / lk).read_bytes()
    edited = orig + b"\n# an edit only another clone commits\nHIDDEN = True\n"
    doc = json.loads(lock0)
    doc["files"][cwp] = hashlib.sha256(edited).hexdigest()
    hand = (json.dumps(doc, indent=1) + "\n").encode()
    (other / cwp).write_bytes(edited)
    (other / lk).write_bytes(hand)
    _g(other, "commit", "-qam", "the edit and its lock, in another clone")
    point = {"GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(tree), "GIT_INDEX_FILE": str(other / ".git" / "index"),
             "GIT_OBJECT_DIRECTORY": str(other / ".git" / "objects"),
             "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(other / ".git" / "objects")}
    got, wrote = _r9_child(tmp_path, tree, point)                   # this checkout clean: nothing changes
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote and {k: got[k] for k in _R9_LOOKUPS} == real, got
    (tree / cwp).write_bytes(edited)
    (tree / lk).write_bytes(hand)
    seen = subprocess.run(["git", "status", "--porcelain"], cwd=tree, capture_output=True, text=True,
                          env={**os.environ, **point}).stdout
    assert seen == ""                                               # what round 8's checks read
    got, wrote = _r9_child(tmp_path, tree, point)
    assert got["not_committed"] == [cwp] and got["code_at_git_head"] is False, got
    assert got["check_committed"].startswith(f"{lk} on disk is not HEAD's committed lock"), got
    assert got["verify_lock"].startswith("uncommitted or untracked files") and got["preflight"] == got["verify_lock"]
    assert got["tracker_dry_run"] == got["check_committed"] and got["write"] == "exit 3" and not wrote, got
    assert {k: got[k] for k in _R9_LOOKUPS} == real, got
    (tree / cwp).write_bytes(orig)
    (tree / lk).write_bytes(lock0)
    assert g("status", "--porcelain") == ""
    got, wrote = _r9_child(tmp_path, tree, {"GIT_INDEX_FILE": str(tmp_path / "no-such-index")})
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote and {k: got[k] for k in _R9_LOOKUPS} == real, got


def test_r9_a_the_harness_git_config_variables_change_nothing(tmp_path, monkeypatch):
    """A (a control): the variables kept, GIT_CONFIG_COUNT with GIT_CONFIG_KEY_<n> and GIT_CONFIG_VALUE_<n> as this
    harness sets them (credential.interactive=false and url.<base>.insteadOf), change nothing: a child process with
    them and one without any GIT_CONFIG_* variable give the same outcomes, every check passing. _git_env keeps them,
    drops every GIT_REDIRECT variable and sets GIT_NO_REPLACE_OBJECTS=1."""
    harness = {k: v for k, v in os.environ.items() if k.startswith("GIT_CONFIG")} or {
        "GIT_CONFIG_COUNT": "3", "GIT_CONFIG_KEY_0": "credential.interactive", "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "url.https://github.com/.insteadOf", "GIT_CONFIG_VALUE_1": "git@github.com:",
        "GIT_CONFIG_KEY_2": "url.https://github.com/.insteadOf", "GIT_CONFIG_VALUE_2": "ssh://git@github.com/"}
    tree, g = _tree_repo(tmp_path)
    _relock(tree, g, "the lock, alone")
    kept = _r9_child(tmp_path, tree, harness)
    none = _r9_child(tmp_path, tree, {k: None for k in harness})
    assert {k: kept[0][k] for k in _R8_PASS} == _R8_PASS and kept == none, (kept, none)
    for k, v in {**harness, **{k: "/elsewhere" for k in cw_lock.GIT_REDIRECT}}.items():
        monkeypatch.setenv(k, v)
    env = cw_lock._git_env()
    assert {k: env.get(k) for k in harness} == harness and not set(cw_lock.GIT_REDIRECT) & set(env)
    assert env["GIT_NO_REPLACE_OBJECTS"] == "1"


def test_r9_b_ident_set_after_an_lf_checkout_changes_no_check(tmp_path):
    """B (R8V-2): "* ident", "*.py ident" and "*.md ident" in .git/info/attributes after an LF checkout, with the keyword
    ident expands in a locked .py file (cw_dev.py) and in CW.md (whose text names it): a checkout would now write
    other bytes, but each file on disk is its blob, so every committed check (not_committed, check_committed,
    committed_src, verify_lock, the read's preflight, code_at_git_head) and the tracker's command line dry run pass and
    cw_lock.py --write exits 0. CW.md checked out again under "*.md ident" expands the keyword and stays refused (round
    8's known limit 4, declared), naming the step; after the step (the attribute removed, rm, git checkout HEAD --)
    every check passes. (The keyword is built at run time: this file holds none.)"""
    kw = b"$" + b"Id"
    tree, g = _tree_repo(tmp_path)
    dev = tree / "research" / "trading" / "long" / "cw_dev.py"
    dev.write_bytes(dev.read_bytes() + b"# " + kw + b"$\n")
    g("commit", "-qam", "an ident keyword in a locked file")
    _relock(tree, g, "the lock, alone")
    md = tree / cw_lock.DECLARATION
    assert kw + b"$" in md.read_bytes()
    info = tree / ".git" / "info" / "attributes"
    info.parent.mkdir(exist_ok=True)
    for spec, rel in (("* ident\n", "research/trading/long/cw_dev.py"), ("*.py ident\n", "research/trading/long/cw_dev.py"),
                      ("*.md ident\n", cw_lock.DECLARATION)):
        info.write_text(spec)
        co = cw_lock.checkout_bytes([(rel, f"HEAD:{rel}")], tree)[rel]
        assert kw + b": " in co and co != (tree / rel).read_bytes()             # a checkout would expand it
        got, wrote = _r8_child(tmp_path, tree, g)
        assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, (spec, got)
    md.unlink()
    g("checkout", "--", cw_lock.DECLARATION)                                    # a checkout under the attribute
    assert kw + b": " in md.read_bytes() and g("status", "--porcelain") == ""
    got, wrote = _r8_child(tmp_path, tree, g)
    rel = re.escape(cw_lock.DECLARATION)
    pat = rf"git's filters change {rel} beyond end-of-line conversion \(blob [0-9a-f]{{12}}; attributes: [^)]*ident[^)]*\)" \
          rf": .*rm {rel}, then git checkout HEAD -- {rel}"
    for k in ("not_committed", "check_committed", "write_out"):
        assert re.search(pat, got[k]), (k, got[k])
    assert got["write"] == "exit 3" and not wrote and got["tracker_dry_run"] != "reached the data load", got
    info.unlink()                                                                # the step the refusal names
    md.unlink()
    g("checkout", "HEAD", "--", cw_lock.DECLARATION)
    got, wrote = _r8_child(tmp_path, tree, g)
    assert {k: got[k] for k in _R8_PASS} == _R8_PASS and wrote, got


def _r9_session_slot(out):
    """A session file of ``out`` whose slot record has an index (a schedule day's), and its record."""
    for p in sorted(out.glob("session_*.json")):
        doc = json.loads(p.read_text())
        if isinstance(doc.get("slot"), dict) and "index" in doc["slot"]:
            return p, doc
    raise AssertionError("no session file with a slot")


def _r9_damage(out, case):
    """``out`` with one record file damaged as ``case`` says; returns (the file's name, the field the refusal names)."""
    if case in ("session_slot_index_string", "session_slot_index_missing"):
        p, doc = _r9_session_slot(out)
        if case == "session_slot_index_string":
            doc["slot"]["index"] = str(doc["slot"]["index"])
        else:
            del doc["slot"]["index"]
        p.write_text(json.dumps(doc, indent=1))
        return p.name, "slot.index" + (" is missing" if case.endswith("missing") else "")
    if case == "pin_close_string":                  # every session file then records this pin: it is the record's
        pin = json.loads((out / cw_paper.PIN).read_text())
        pin["raw_close"][0][0] = "12.5"
        (out / cw_paper.PIN).write_text(json.dumps(pin))
        sha = cw_lock.sha256(out / cw_paper.PIN)
        for p in sorted(out.glob("session_*.json")):
            doc = json.loads(p.read_text())
            doc["pinned_closes"] = {**doc["pinned_closes"], "sha256": sha}
            p.write_text(json.dumps(doc, indent=1))
        return cw_paper.PIN, "raw_close[0][0]"
    if case == "ticket_signal_date_null":           # R8V-3
        tk = next(t for t in cw_paper.read_rows(out, "tickets") if t["action"] == "buy")
        cw_paper.append_rows(out, "tickets", [{**tk, "id": "T:CW1:2099-01-01:HAND:buy", "signal_date": None}])
        return "tickets.jsonl", "signal_date"
    raise AssertionError(case)


def _r9_refusal(name, field):
    """The declared refusal of a damaged ``name`` (a ledger, a session file or the pin) naming ``field``."""
    what = {cw_paper.PIN: "the pin the tracker writes"}.get(name, "a session record the tracker writes"
                                                            if name.startswith("session_") else "a row the tracker writes")
    return rf"{re.escape(name)}( line \d+)? is not {what} \(.*{re.escape(field)}.*\).*the file is damaged.*restore " \
           rf"{re.escape(name)} from a copy"


def test_r9_c_a_session_file_or_the_pin_of_the_wrong_kind_refuses_where_it_is_read(cworld, crash_base, tmp_path):
    """C (R8V-1, R8V-3): a session file whose slot index is a string, one whose slot has no index, and a pin with a close
    that is a string (every session file records that pin, so it is the record's): each call that reads the file (the
    run of the roll day 2025-04-04, its dry run and its rerun, correct(), stopped(), session_records(), load_pin(),
    recorded_closes(), the read's harm_stop and crash_repairs, which checks the pin's chain against the first session
    file) refuses with the declared refusal naming the file, the field and the step, writing nothing; the calls that
    do not read it pass. The record as written (the control) passes every call."""
    plan, ctrl, base = crash_base
    now = livecal.close_utc(pd.Timestamp(ROLL)) + pd.Timedelta(minutes=31)
    tk = next(t for t in cw_paper.read_rows(base, "tickets") if t["action"] == "buy")

    def calls(out):
        return {"dry_run": lambda: _run_at(cworld, out, ROLL, plan, minutes=31, dry_run=True),
                "run": lambda: _run_at(cworld, out, ROLL, plan, minutes=31),
                "rerun": lambda: _run_at(cworld, out, ROLL, plan, minutes=31),
                "correct": lambda: cw_paper.correct(out, "tickets", tk["id"], {"note": "x"}, "a test",
                                                    now=now + pd.Timedelta(hours=1)),
                "stopped": lambda: cw_paper.stopped(out), "session_records": lambda: cw_paper.session_records(out),
                "load_pin": lambda: cw_paper.load_pin(out), "recorded_closes": lambda: cw_paper.recorded_closes(out),
                "harm_stop": lambda: cw_read.harm_stop(out), "crash_repairs": lambda: cw_read.crash_repairs(out),
                "positions": lambda: cw_paper.positions(out, plan), "corrections": lambda: cw_read.corrections(out)}
    ctl = _copy(base, tmp_path / "control")
    got = {k: f() for k, f in calls(ctl).items()}
    assert got["run"] and got["rerun"] == [] and got["correct"]["corrects"] == tk["id"] and got["stopped"] is None
    session_readers = {"dry_run", "run", "rerun", "correct", "stopped", "session_records", "load_pin", "recorded_closes",
                       "harm_stop", "crash_repairs"}
    pin_readers = {"dry_run", "run", "rerun", "correct", "load_pin", "recorded_closes"}
    for case in ("session_slot_index_string", "session_slot_index_missing", "pin_close_string"):
        out = _copy(base, tmp_path / case)
        name, field = _r9_damage(out, case)
        before = _snapshot(out)
        for k, f in calls(out).items():
            if k in (pin_readers if case.startswith("pin") else session_readers):
                with pytest.raises(cw_lock.Refused, match=_r9_refusal(name, field)):
                    f()
            else:
                f()
            assert _snapshot(out) == before, (case, k)


def _r9_live_paper(tmp_path, monkeypatch):
    """test_r8_a_the_reads_guard_changes_nothing_when_nothing_is_deep's synthetic live-shaped record: (world, sample,
    countable start, paper directory, the read's clock)."""
    w = _consistent(_world(seed=1, end="2026-03-31"))   # synthetic sessions only
    monkeypatch.setattr(cw_read, "N_PLACEBO", 20)
    dev = tmp_path / "dev_events.csv"
    pd.DataFrame({"entry": pd.bdate_range("2024-01-03", periods=40, freq="W-WED"),
                  "excess_net": np.linspace(-0.05, 0.06, 40)}).to_csv(dev, index=False)
    monkeypatch.setattr(cw_read, "DEV_EVENTS", dev)
    ca = "2024-03-01T00:00:00Z"
    smp = cw_read.sample(countable_after=ca)
    S = smp["cohorts"][0]
    plan = cw_paper.make_plan(w.prices.dates, track_from=str(S.date()), countable_after=ca)
    paper, dates = tmp_path / "paper", w.prices.dates
    M = dates[dates.get_loc(S) + 5]
    _replay(w, paper, S, M, plan)
    pin, code = {"sha256": cw_lock.sha256(paper / cw_paper.PIN)}, cw_paper.code_sha256()
    close = w.prices.close
    for d in close.index[(close.index > M) & (close.index <= smp["last"])]:
        doc = {"date": str(d.date()), "raw_closes": {"raw_close": {c: float(v) for c, v in close.loc[d].items()}},
               "pinned_closes": pin, "code_sha256": code, "lock_sha256": cw_lock.sha256(cw_lock.LOCK),
               "code": {"environment": cw_lock.environment()}}
        (paper / f"session_{d.date()}.json").write_text(json.dumps(doc))
    for key, v in (("OUT", tmp_path / "pro"), ("RUNLOG", tmp_path / "pro" / "RUNLOG.md"),
                   ("MARKER", tmp_path / "marker.jsonl"), ("COPIES", tmp_path / "copies")):
        monkeypatch.setattr(cw_read, key, v)
    return w, smp, ca, paper, livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2)


def test_r9_c_the_read_refuses_a_damaged_record_before_its_start_record(tmp_path, monkeypatch):
    """C (R8V-3, R8V-1), the read on the suite's synthetic live-shaped record: a tickets row with a null signal_date, a
    session file whose slot index is a string, and a pin with a close that is a string (every session file recording
    it) each refuse the read with the declared refusal naming the file, the field and the step, before its start
    record: no marker, run log or result is written, and the record is unchanged. The record as written (the control,
    whose session files hold NaN closes as json reads them) is read through."""
    w, smp, ca, paper, now = _r9_live_paper(tmp_path, monkeypatch)
    for case in ("ticket_signal_date_null", "session_slot_index_string", "pin_close_string"):
        out = _copy(paper, tmp_path / case)
        name, field = _r9_damage(out, case)
        before = _snapshot(out)
        with pytest.raises(cw_lock.Refused, match=_r9_refusal(name, field)):
            cw_read.read(now=now, data=w, countable_after=ca, verify=False, paper=out)
        assert _snapshot(out) == before and not (tmp_path / "marker.jsonl").exists()
        assert not (tmp_path / "pro").exists() and not (tmp_path / "copies").exists()
    doc = cw_read.read(now=now, data=w, countable_after=ca, verify=False, paper=paper)
    assert doc["decision"] and len(list((tmp_path / "pro").glob("read_*.json"))) == 1


_R9_CLI = """
import contextlib, io, json, sys
from pathlib import Path
tree = Path(sys.argv[1])
sys.path[:0] = [str(tree / "research" / "trading" / "long"), str(tree / "research" / "live")]
import cw_lock, cw_paper
assert cw_lock.ROOT == tree.resolve(), cw_lock.ROOT


class NoData:                         # the live data: never loaded; reached only past every record check
    def __getattr__(self, k):
        raise RuntimeError("reached past the record checks")


cw_paper.live_data = lambda closed: NoData()
res = {}
for d in sys.argv[2:]:
    for extra in ([], ["--dry-run"]):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                try:                          # the command line's own handling of a refusal (cw_paper.py, __main__)
                    sys.exit(cw_paper.main(["--out", d] + extra))
                except cw_lock.Refused as exc:
                    print("refused:", exc)
                    sys.exit(3)
        except SystemExit as e:
            code = e.code
        except RuntimeError as e:
            code = str(e)
        res[Path(d).name + "".join(" " + x for x in extra)] = [code, buf.getvalue()[-3000:]]
print(json.dumps(res))
"""


def test_r9_c_the_tracker_command_line_exits_3_on_a_damaged_record(crash_base, tmp_path):
    """C: the tracker's command line (live path, run and dry run) in a repository holding the locked tree and its
    committed lock, on a record with a tickets row whose signal_date is null (R8V-3), a session file whose slot index
    is a string, or a pin with a close that is a string, prints the declared refusal and exits 3, writing nothing; on
    the record as written it passes every record check and goes on (to the data, which this child never loads)."""
    plan, ctrl, base = crash_base
    tree, g = _tree_repo(tmp_path)
    _relock(tree, g, "the lock, alone")
    recs, want = [_copy(base, tmp_path / "as_written")], {}
    for case in ("ticket_signal_date_null", "session_slot_index_string", "pin_close_string"):
        out = _copy(base, tmp_path / case)
        want[case] = _r9_damage(out, case)
        recs.append(out)
    before = {r.name: _snapshot(r) for r in recs}
    script = tmp_path / "r9_cli.py"
    script.write_text(_R9_CLI)
    r = subprocess.run([sys.executable, str(script), str(tree), *map(str, recs)], capture_output=True, text=True,
                       timeout=600, env={**os.environ, "PYTHONPATH": str(tree / "src")})
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.splitlines()[-1])
    for k in ("as_written", "as_written --dry-run"):
        assert got[k][0] == "reached past the record checks", got[k]
    for case, (name, field) in want.items():
        for k in (case, f"{case} --dry-run"):
            assert got[k][0] == 3 and got[k][1].startswith("refused: "), got[k]
            assert re.search(_r9_refusal(name, field), got[k][1]), got[k]
    assert {r.name: _snapshot(r) for r in recs} == before
    assert g("status", "--porcelain") == ""


def test_r9_c_blank_lines_are_skipped_alike_by_read_rows_and_provisional_tail(tmp_path):
    """C: a blank or whitespace-only line, among the final rows or inside the provisional tail, is skipped by read_rows
    and by provisional_tail alike (provisional_tail refused it as damaged); the tail runs from the first provisional row
    to the end of the file, the blank lines in it cut with it, and the lines are numbered alike."""
    out = tmp_path / "rec"
    out.mkdir()
    (out / "session_2025-01-02.json").write_text(json.dumps({"date": "2025-01-02"}))
    m = [json.dumps({"id": f"M:{k}", "data_through": d}) for k, d in
         enumerate(("2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"), 1)]
    body = "\n".join([m[0], "", "   ", m[1], "\t", m[2], "", " ", m[3]]).encode() + b"\n"
    (out / "marks.jsonl").write_bytes(body)
    assert [r["id"] for r in cw_paper.read_rows(out, "marks")] == ["M:1", "M:2", "M:3", "M:4"]
    t = cw_paper.provisional_tail(out, "marks")
    start = body.index(m[2].encode())
    assert (t["offset"], t["bytes"], t["ids"], t["sessions"]) == (start, len(body) - start, ["M:3", "M:4"],
                                                                  ["2025-01-03"])
    (out / "marks.jsonl").write_bytes(body + b'{"id": "M:5", "data_through": 7}\n')    # numbered alike: line 10
    for f in (lambda: cw_paper.read_rows(out, "marks"), lambda: cw_paper.provisional_tail(out, "marks")):
        with pytest.raises(cw_lock.Refused, match=r"marks\.jsonl line 10 is not a row the tracker writes \(field "
                                                  r"data_through"):
            f()


_R9_D = """
import json, sys, time
sys.path[:0] = [sys.argv[1] + "/research/trading/long", sys.argv[1] + "/research/live"]
import cw_paper, cw_read


def shared(n):
    a = []
    for _ in range(n):
        a = [a, a]
    return a


loop1 = []
loop1.append(loop1)
loop2 = []
loop2.append(loop2)
loop2.append(loop2)
s40 = shared(40)
cases = {"nests_deeper(loop1)": lambda: cw_paper.nests_deeper(loop1),
         "bounded(loop1)": lambda: json.dumps(cw_paper.bounded(loop1))[:200],
         "bounded(loop2)": lambda: json.dumps(cw_paper.bounded(loop2))[:200],
         "bounded(shared(40)) is shared(40)": lambda: cw_paper.bounded(s40) is s40,
         "nests_deeper(shared(30))": lambda: cw_paper.nests_deeper(shared(30)),
         "nests_deeper(shared(40))": lambda: cw_paper.nests_deeper(s40),
         "holds_more(shared(40))": lambda: cw_paper.holds_more(s40),
         "correction_problems(shared(30))": lambda: cw_paper.correction_problems("fills", {"note": shared(30)}),
         "_listed(loop2)": lambda: cw_read._listed(loop2)[:200],
         "_listed(shared(40))": lambda: cw_read._listed(s40)[:200]}
res = {}
for k, f in cases.items():
    t0 = time.perf_counter()
    v = f()
    res[k] = [v, time.perf_counter() - t0]
print(json.dumps(res))
"""


def test_r9_d_bounded_work_on_shared_references_and_cycles(tmp_path):
    """D (R8V-1, lens diff; m01_bounded_dag.py's cases): cw_paper.nests_deeper, bounded, holds_more, correction_problems
    and the read's _listed walk each distinct container once and stop at a cycle, so each case takes well under a
    second (a child process, each call timed): a list containing itself once or twice, a list 40 levels deep whose
    items share references (2**40 paths), and one 30 levels deep. bounded returns a value json writes, and the very
    value it is given when nothing nests GUARD_NEST levels deep and nothing is reached twice on a path (shared(40):
    a DAG 40 levels deep); nests_deeper and holds_more count shared references as often as a tree would, and a cycle
    as deeper and larger than any bound."""
    script = tmp_path / "r9_d.py"
    script.write_text(_R9_D)
    r = subprocess.run([sys.executable, str(script), str(cw_lock.ROOT)], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(cw_lock.ROOT / "src")})
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.splitlines()[-1])
    assert all(t < 1.0 for _, t in got.values()), got
    v = {k: x for k, (x, _) in got.items()}
    assert v["nests_deeper(loop1)"] is True and v["nests_deeper(shared(30))"] is False
    assert v["nests_deeper(shared(40))"] is True and v["holds_more(shared(40))"] is True
    assert v["bounded(shared(40)) is shared(40)"] is True
    assert v["bounded(loop1)"].startswith("[") and v["bounded(loop2)"].startswith('["(a value with shared references')
    assert v["correction_problems(shared(30))"] == [f"fields must hold at most {cw_paper.MAX_VALUES} values (a "
                                                    f"correction replaces a few fields of one row)"]
    assert isinstance(v["_listed(loop2)"], str) and isinstance(v["_listed(shared(40))"], str)
