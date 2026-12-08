"""research/layers_diag/f2_switch_size.py: the pre-sample measurement behind docs/LAYERS.md's declaration of
what F2's promotion switches. Synthetic fixtures under tmp_path only."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "research" / "live", ROOT / "research" / "layers_diag"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import f2_switch_size as S  # noqa: E402
from fearsignal.trading import calendar  # noqa: E402

TICK = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ"]


def _row(sym, date, timing, verified=True, year=2024, quarter=1):
    return {"symbol": sym, "year": year, "quarter": quarter, "eps": {"estimate": "1.0", "actual": None},
            "report": {"date": date, "timing": timing, "verified": verified}}


ROWS = [
    _row("AAA", "2023-10-11", "am", year=2023, quarter=4),   # before F2's window (2023-11-01)
    _row("AAA", "2023-11-08", "am"),                         # am on a session: that session
    _row("BBB", "2023-11-09", "pm"),                         # pm on a session: the next session
    _row("CCC", "2023-11-17", "pm"),                         # pm on a Friday: Monday
    _row("DDD", "2023-11-18", "am"),                         # a Saturday: the first session on or after it
    _row("EEE", "2023-11-18", "pm"),                         # pm on a Saturday: the first session on or after it
    _row("HHH", "2023-11-22", "pm"),                         # pm before Thanksgiving: 11-24
    _row("III", "2024-01-15", "am"),                         # a holiday: the next session
    _row("FFF", "2024-01-10", "am", verified=False, quarter=2),   # tentative, superseded by the verified row
    _row("FFF", "2024-01-17", "am", quarter=2),
    _row("GGG", "2024-02-07", "am", verified=False, quarter=3),   # tentative without a verified row: kept
    _row("ZZZ", "2024-02-08", "am"),                         # not in the universe
    _row("JJJ", "2026-11-24", "pm"),                         # after the cut: dropped as the calendar is read
]
EXPECTED = {"AAA": ["2023-10-11", "2023-11-08"], "BBB": ["2023-11-10"], "CCC": ["2023-11-20"],
            "DDD": ["2023-11-20"], "EEE": ["2023-11-20"], "HHH": ["2023-11-24"], "III": ["2024-01-16"],
            "FFF": ["2024-01-17"], "GGG": ["2024-02-07"]}


def _grid(start="2023-10-02", end="2024-06-28"):
    d = pd.bdate_range(start, end)
    return d[calendar.scheduled(d)]


def _long(grid, seed=7):
    rng = np.random.default_rng(seed)
    T, N = len(grid), len(TICK)
    q = np.clip(rng.lognormal(np.log(0.03), 0.8, (T, N)), 0.002, 0.6)
    x = rng.exponential(1.1, (T, N))
    x[rng.random((T, N)) < 0.02] = np.nan
    q[rng.random((T, N)) < 0.02] = np.nan
    for tk, days in EXPECTED.items():                 # every reaction stock-day is scored; two are hits
        for d in days:
            i, j = grid.get_loc(pd.Timestamp(d)), TICK.index(tk)
            x[i, j] = 3.5 if (tk, d) in {("AAA", "2023-11-08"), ("CCC", "2023-11-20")} else 0.4
            q[i - 1, j] = 0.05
    dd, tt = np.meshgrid(grid, TICK, indexing="ij")
    return pd.DataFrame({"date": dd.ravel(), "ticker": tt.ravel(), "x": x.ravel(), "q_next": q.ravel(),
                         "P_calm": 0.6, "P_stressed": 0.3, "P_panic": 0.1})


@pytest.fixture
def fx(tmp_path):
    grid = _grid()
    long = _long(grid)
    stock = tmp_path / "stock.csv.gz"
    long.to_csv(stock, index=False)
    market = tmp_path / "market.csv"
    rng = np.random.default_rng(11)
    pd.DataFrame({"M_pct": rng.normal(0.3, 1.0, len(grid))}, index=pd.Index(grid, name="date")).to_csv(market)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"universe": TICK}))
    cal = tmp_path / "calendar.json"
    cal.write_text(json.dumps({"fetched_utc": "2026-11-28T00:00:00Z", "rows": ROWS}))
    st = S.load_stock(stock)
    v = S.v3_wide(st, TICK)
    rows, info = S.load_calendar(cal)
    E = S.reaction_sessions(v["grid"], TICK, rows)
    f2 = S.FL.fit_f2(v, E)                            # the layer's own fit on the synthetic panel
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"params": {"p_E": f2["p_E"], "d_N": f2["d_N"]}, "fit": f2["fit"]}))
    paths = {"stock": stock, "market": market, "frozen": frozen, "calendar": cal, "spec": spec}
    return SimpleNamespace(tmp=tmp_path, grid=grid, long=long, v=v, E=E, rows=rows, cal_info=info, f2=f2,
                           paths=paths)


# --------------------------------------------------------------------------- refusals after 2026-11-23

def test_the_replay_refuses_targets_after_the_cut(fx):
    with pytest.raises(SystemExit) as e:
        S.replay(fx.v, fx.E, fx.f2["p_E"], fx.f2["d_N"], end="2026-11-24")
    assert e.value.code and "2026-11-24" in str(e.value.code)
    S.replay(fx.v, fx.E, fx.f2["p_E"], fx.f2["d_N"], end="2026-11-23")        # the cut itself is allowed

    late = {**fx.v, "grid": fx.v["grid"].append(pd.DatetimeIndex(["2026-11-24"]))}
    with pytest.raises(SystemExit):
        S.replay(late, fx.E, fx.f2["p_E"], fx.f2["d_N"])

    with pytest.raises(SystemExit):
        S.reaction_sessions(fx.v["grid"], TICK, [_row("AAA", "2026-11-24", "am")])


def test_inputs_with_a_row_after_the_cut_stop_the_run_and_nothing_is_written(fx):
    extra = fx.long.iloc[:1].assign(date=pd.Timestamp("2026-11-24"))
    bad = fx.tmp / "stock_late.csv.gz"
    pd.concat([fx.long, extra]).to_csv(bad, index=False)
    out = fx.tmp / "out.json"
    with pytest.raises(SystemExit) as e:
        S.main({**fx.paths, "stock": bad}, out=out)
    assert e.value.code and not out.exists()

    mk = pd.read_csv(fx.paths["market"], index_col=0, parse_dates=True)
    mk.loc[pd.Timestamp("2026-11-24")] = 0.0
    badm = fx.tmp / "market_late.csv"
    mk.to_csv(badm)
    with pytest.raises(SystemExit):
        S.main({**fx.paths, "market": badm}, out=out)
    assert not out.exists()


def test_calendar_rows_after_the_cut_are_dropped_as_it_is_read(fx):
    assert fx.cal_info == {"rows_read": len(ROWS), "rows_kept": len(ROWS) - 1, "dropped_dated_after_cut": 1,
                           "dropped_without_date": 0}
    assert all(pd.Timestamp(r["report"]["date"]) <= S.CUT for r in fx.rows)


# --------------------------------------------------------------------------- the replay is the layer's q_F2

def test_reaction_sessions_follow_the_repos_rule(fx):
    got = {tk: [str(d.date()) for d in fx.E.index[fx.E[tk].to_numpy(bool)]] for tk in TICK}
    assert {k: v for k, v in got.items() if v} == EXPECTED


def test_the_replay_reproduces_the_layer_formula(fx):
    pE, dN = fx.f2["p_E"], fx.f2["d_N"]
    P = S.replay(fx.v, fx.E, pE, dN)
    assert P.date.min() >= pd.Timestamp("2023-11-01") and P.date.max() <= pd.Timestamp("2024-06-28")
    want_e = {(tk, pd.Timestamp(d)) for tk, ds in EXPECTED.items() for d in ds if d >= "2023-11-01"}
    assert set(zip(P.ticker[P.e], P.date[P.e])) == want_e
    # the rule as docs/LAYERS.md:101-103 writes it, computed here independently
    q = P.q.to_numpy()
    want = np.where(P.e, pE, expit(logit(np.clip(q, 1e-6, 1 - 1e-6)) + dN))
    assert np.array_equal(P.q2.to_numpy(), want)
    # the live layer's own formula (research/live/layers.py, f2_q), one target at a time
    sp = {"params": {"p_E": pE, "d_N": dN}}
    for d, g in P.groupby("date"):
        g = g.set_index("ticker")
        fl = {"verified": {tk: [str(d.date())] for tk in g.index[g.e]}, "uncertain": {}}
        live = S.LY.f2_q(g.q, fl, str(d.date()), sp)
        assert np.array_equal(live.q_F2.to_numpy(float), g.q2.to_numpy(float))
        assert np.array_equal(live.reaction.to_numpy(bool), g.e.to_numpy(bool))


def test_the_replay_equals_the_layers_own_in_sample_replay(fx, monkeypatch):
    """layers._insample_f2 (which feeds F2's count line and drift monitor), pointed at the synthetic files."""
    FL, L = S.FL, S.LY
    monkeypatch.setattr(FL, "ST", fx.paths["stock"])
    monkeypatch.setattr(FL.frozen, "FROZEN_V3_PATH", fx.paths["frozen"])
    monkeypatch.setattr(FL.reaction_sessions, "__defaults__", (fx.paths["calendar"],))
    monkeypatch.setitem(L.SPEC, "F2", fx.paths["spec"])
    L._insample_f2.cache_clear()
    try:
        ref = L._insample_f2().reset_index(drop=True)
        hist = L.f2_history()
    finally:
        L._insample_f2.cache_clear()
    P = S.replay(fx.v, fx.E, fx.f2["p_E"], fx.f2["d_N"]).reset_index(drop=True)
    assert list(ref.date) == list(P.date) and list(ref.ticker) == list(P.ticker)
    assert np.array_equal(ref.q2.to_numpy(), P.q2.to_numpy())
    assert np.array_equal(ref.e.to_numpy(bool), P.e.to_numpy(bool))
    pd.testing.assert_frame_equal(hist, S.f2_pool(P))


def test_reaction_stock_days_flagged_only_by_an_unverified_row_are_listed(fx):
    doc = S.main(fx.paths, out=None)
    u = doc["replay"]["reaction_stock_days_from_unverified_rows_only"]
    # GGG's tentative row has no verified row for its quarter, so the repo's rule keeps it (the live layer
    # would keep raw q); FFF's tentative row is superseded by its verified row and flags nothing
    assert u["count"] == 1 and u["stock_days"] == [["2024-02-07", "GGG"]]


def test_half_days_stay_in_the_replay_and_the_pools_but_are_not_evaluated(fx):
    """The declared version keeps v3's raw q on a half-day, so nothing switches there."""
    doc = S.main(fx.paths, out=None)
    r, days = doc["replay"], doc["groups"]["days"]
    assert r["half_day_targets"] == ["2023-11-24"]                  # the fixture's only half-day target
    assert r["evaluated_sessions"] == r["sessions"] - 1 == days["all_days"]
    assert r["f2_pool_days"] == r["sessions"]                       # the pool keeps it, as layers.f2_history
    assert r["fit_block"]["reaction_stock_days"] == fx.f2["fit"]["reaction_stock_days"]   # HHH's included
    P = S.replay(fx.v, fx.E, fx.f2["p_E"], fx.f2["d_N"])
    report_dates = set(P.date[P.e]) - {pd.Timestamp("2023-11-24")}   # HHH reacts on the half-day
    assert pd.Timestamp("2023-11-24") in set(P.date[P.e])
    assert days["report_days"] == len(report_dates)
    assert days["report_days"] + days["non_report_days"] == days["all_days"]
    assert doc["switch"]["all_days"]["diff"]["days"] == r["evaluated_sessions"]
    assert doc["at_risk_top5"]["all_days"]["days"] == r["evaluated_sessions"]
    assert all(h["target"] != "2023-11-24" for h in doc["switch"]["heaviest_10_report_days"])
    for pv in ("leave_out_20", "full_pool"):
        for f in S.FORMS:
            assert doc["count_range"][pv][f]["all_days"]["days"] == r["evaluated_sessions"]
            assert doc["analog_window"][pv][f]["all_days"]["days"] == r["evaluated_sessions"]


def test_the_fit_block_is_reproduced_or_the_run_stops(fx):
    doc = S.main(fx.paths, out=None)
    assert doc["replay"]["reproduces_spec_fit"] is True
    spec = json.loads(fx.paths["spec"].read_text())
    spec["fit"]["reaction_hits"] += 1
    wrong = fx.tmp / "spec_wrong.json"
    wrong.write_text(json.dumps(spec))
    out = fx.tmp / "out.json"
    with pytest.raises(SystemExit):
        S.main({**fx.paths, "spec": wrong}, out=out)
    assert not out.exists()


# --------------------------------------------------------------------------- the count range's pieces

def test_similar_days_are_guards_own_in_both_branches():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2024-01-02", periods=300)
    pool = pd.DataFrame({"pred": rng.uniform(2, 8, 300), "real": rng.integers(0, 20, 300).astype(float)}, index=idx)
    days, real, fb = S.analog(5.0, pool, 134)                        # a full +-25% window
    assert not fb and len(days) >= S.guard.K_MIN
    want = pool[(pool.pred >= 3.75) & (pool.pred <= 6.25)]
    assert np.array_equal(np.sort(days), np.sort(pd.DatetimeIndex(want.index).as_unit("ns").asi8))
    days, real, fb = S.analog(30.0, pool, 25)                        # beyond the pool: the 40 nearest, capped
    assert fb and len(days) == S.guard.K_MIN and real.max() <= 25
    assert np.array_equal(real, S.guard.analog_counts(30.0, pool, 25)[0])


def test_crps_matches_its_definition():
    rng = np.random.default_rng(5)
    x = rng.integers(0, 30, 57).astype(float)
    for y in (0.0, 4.0, 13.0, 40.0):
        brute = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
        assert abs(S.crps(x, y) - brute) < 1e-12


# --------------------------------------------------------------------------- determinism

def test_the_output_is_deterministic_sorted_and_ends_with_a_newline(fx):
    a, b = fx.tmp / "a.json", fx.tmp / "b.json"
    S.main(fx.paths, out=a)
    S.main(fx.paths, out=b)
    text = a.read_text()
    assert a.read_bytes() == b.read_bytes()
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=1) + "\n"
    doc = json.loads(text)
    assert doc["cut"] == "2026-11-23" and doc["calendar"]["dropped_dated_after_cut"] == 1
    assert set(doc["count_range"]["leave_out_20"]) == {*S.FORMS, "paired_crps"}
    # every non-reaction q moves by the same increasing map, so a day without a report moves with d_N's sign
    nr, dN = doc["switch"]["non_report_days"]["diff"], doc["params"]["d_N"]
    assert (nr["min"] < 0 and nr["max"] < 0) if dN < 0 else (nr["min"] > 0 and nr["max"] > 0)
    assert doc["at_risk_top5"]["non_report_days"]["share_days_list_changed"] in (0.0, None)
