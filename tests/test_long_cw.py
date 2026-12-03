"""CW (research/trading/long/CW.md): the rule, execution timing, the gate series, the paper tracker and
the read's refusals, on synthetic worlds only (no real outcome is computed here). The tests named after a
review finding (VP-1..VP-10, F1..F4; round 2: A..G; round 3: A3..G3; round 4: A4..H4, after V3-*/V3C-*) cover the
fixes made before the first countable day (LOG.md).

No test depends on the date it runs or on the repository's live state: every clock is injected (the tracker's
and the read's ``now``), declared closures are none unless a test declares some, and the tracker's and the read's
record directories, the exits file and the reads the tracker consults are temporary (the module fixture
``_isolated``), and so are the declared re-scales and the run lock's file. The lock the tracker checks before every
run is one made from the files on disk, src/fearsignal's content hash and the static config files at the start; the
check itself is tested against a mismatched lock and a changed copy of src/fearsignal. The operational re-lock tests
build a real temporary git repository; nothing here writes into the repository."""

import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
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
        if t["action"] in ("sell", "roll"):
            closers.setdefault(t["closes_position"], []).append(t)
    for x in cw_paper.read_rows(out, "exits"):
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
        if t["action"] in ("buy", "roll"):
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
    g = doc["P_CW"]
    assert doc["decision"] == cw_read.decide(g["gate_t"], g["gate_mean"], g["event_mean"], g["gate_mean_25bps"],
                                             doc["IR_post"]["IR_post"])
    assert doc["completed_utc"] == doc["start"]["time_utc"] == livecal.iso(livecal.close_utc(smp["last"]) + pd.Timedelta(hours=2))
    assert all(m["time_utc"] == doc["completed_utc"] for m in marks)          # G: one injected clock
    assert doc["start"]["pinned_closes"]["sha256"] == cw_lock.sha256(paper / cw_paper.PIN)
    tc = doc["tracker_code"]                              # B: the code the session files recorded, with session ranges
    assert [(x["first"], x["last"]) for x in tc["cw_paper.py"]] == [(str(S.date()), str(smp["last"].date()))]
    assert set(tc) == {"lock_sha256", "cw_paper.py", "cw_lock.py", "livecal.py", "src_fearsignal", "environment",
                       "operational_relocks"} and tc["operational_relocks"] == []
    assert doc["reported"]["tracker_crash_repairs"] == {"n": 0, "by_kind": {}, "records": []}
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
    the session whose next session the tables do not cover. On the real tables that is 2028-12-29."""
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
    assert cw_paper.check_tables("2028-12-28") == pd.Timestamp("2028-12-29")
    with pytest.raises(cw_lock.Refused, match="extend them"):
        cw_paper.check_tables("2028-12-29")
    full = _plan_for(cworld)
    assert full.cal[-1] == pd.Timestamp("2028-12-29") and full.exit_open(len(full.cal) // cw.STEP, 126) is None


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

def _extend_tables(src, extra=b""):
    """An operational re-lock's change (CW.md 10.8, the first builder's record item 1) in a copy of src/fearsignal:
    2029 rows in calendar.NYSE_HOLIDAYS and forecast.HALF_DAYS, HALF_DAYS_COVER_THROUGH moved to 2029-12-31 (TABLES_FROM
    untouched), and the years in the docstring and the comment that describe the tables."""
    cal, fc = src / "trading" / "calendar.py", src / "forecast.py"
    t, f = cal.read_text(), fc.read_text()
    cal.write_text(t.replace('"2028-11-23", "2028-12-25",\n', '"2028-11-23", "2028-12-25",\n    # 2029\n'
                             '    "2029-01-01", "2029-01-15", "2029-02-19", "2029-03-30", "2029-05-28", "2029-06-19",\n'
                             '    "2029-07-04", "2029-09-03", "2029-11-22", "2029-12-25",\n', 1)
                   .replace("will not open, 2023-2028:", "will not open, 2023-2029:", 1))
    fc.write_text(f.replace('"2028-07-03", "2028-11-24"])', '"2028-07-03", "2028-11-24",\n'
                            '                            "2029-07-03", "2029-11-23", "2029-12-24"])', 1)
                  .replace('HALF_DAYS_COVER_THROUGH = pd.Timestamp("2028-12-31")',
                           'HALF_DAYS_COVER_THROUGH = pd.Timestamp("2029-12-31")', 1)
                  .replace("sessions, 2023-2028.", "sessions, 2023-2029.", 1))
    assert cal.read_text().count("2029-") == 10 and fc.read_text().count("2029-") == 4


def _lock_repo(tmp_path):
    """A real git repository with a copy of src/fearsignal; ``relock`` commits src, then a lock of it (with its
    src_fearsignal_tree), and returns the src hash."""
    repo = tmp_path / "repo"
    src = repo / "src" / "fearsignal"
    shutil.copytree(cw_lock.SRC, src, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (repo / "config").mkdir()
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
    h1 = relock("the 2029 tables")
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
    added); docstring and comment changes pass; a hash that no committed lock records refuses; a session after the
    sample's last is not checked."""
    w, smp, M = relock_case
    repo, src, relock = _lock_repo(tmp_path)
    monkeypatch.setattr(cw_lock, "SRC", src)
    old = cw_lock.src_contents(src)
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
             ("forecast.py", lambda: edit("forecast.py", b'pd.Timestamp("2029-12-31")',
                                          b'pd.Timestamp("2029-12-31") + pd.Timedelta(days=1)')),
             ("trading/calendar.py", lambda: edit("trading/calendar.py", b'    "2029-01-01",', b'    *["2029-01-01"],')),
             ("forecast.py", lambda: (src / "forecast.py").write_bytes((src / "forecast.py").read_bytes() + b"EXTRA = 1\n")),
             ("trading/extra.py", lambda: (src / "trading" / "extra.py").write_text("X = 1\n"))]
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
    _extend_tables(src)
    edit("trading/calendar.py", b"# 2029\n", b"# 2029 (NYSE, checked 2027-02-01)\n")
    edit("forecast.py", b"# live code refuses dates beyond this", b"# live code refuses dates beyond this (2029)")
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


def test_a4_table_changes_of_the_2029_extension(tmp_path):
    """The 2029 extension changes the three tables only (TABLES_FROM untouched); the module docstring and comments are
    not compared."""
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
    kill is replaced by the next record, which notes it."""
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
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(cw_lock, "LOCK", lock)
    good = _lock_doc()
    assert set(good["config_files"]) == {"config/frozen_v3.json", "config/trading_inputs.json"}
    for bad, msg in (({**good, "config_files": {**good["config_files"], "config/frozen_v3.json": "0" * 64}},
                      r"static config files differ .*changed: \['config/frozen_v3\.json'\]"),
                     ({k: v for k, v in good.items() if k != "config_files"}, "no config_files"),
                     ({**good, "config_files": {"config/frozen_v3.json": good["config_files"]["config/frozen_v3.json"]}},
                      r"not in the lock: \['config/trading_inputs\.json'\]")):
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
