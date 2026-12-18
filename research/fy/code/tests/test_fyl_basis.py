"""Amendment A1, P8 (LIVE_LETF.md 21): the price basis of Robinhood day bars, on synthetic TECL-like and HIBL-like
cases. Robinhood's adjustment_type "split" bars are raw prices (split-adjusted); "all" bars are the same minus every
later distribution (additive). D_k is the step at ex-date k of (split close - all close). Total returns and barrier
comparisons are the fund's NAV total return of 6.7 (A1 as amended after the review, finding P8-1): a price X of
session s has the level level_{s-1}(close) x (X + D_s) / P_{s-1}, D_s = 0 off ex-dates."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fyl_basis as B
import fyl_common as C
import fyl_state as S

TOL = C.cfg()["rh"]["price_basis"]["dist_tol"]


def _bars(dates, close, spread=0.01):
    c = np.asarray(close, float)
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "open": c * (1 - spread / 2), "high": c * (1 + spread),
                         "low": c * (1 - spread), "close": c, "volume": 1000.0})


def _additive(split: pd.DataFrame, dists: dict) -> pd.DataFrame:
    """Robinhood's "all" bars: every price before an ex-date shifted down by that distribution."""
    a = split.copy()
    for d, D in dists.items():
        m = a["date"] < pd.Timestamp(d)
        for col in ("open", "high", "low", "close"):
            a.loc[m, col] = a.loc[m, col] - D
    for col in ("open", "high", "low", "close"):
        a[col] = a[col].round(6)
    return a


def _sessions(a, b):
    return [d for d in pd.bdate_range(a, b) if C.is_session(C.ds(d))]


DATES = _sessions("2026-11-02", "2026-12-17")
EX_TECL = "2026-12-10"
D_TECL = 19.561621                               # the size of TECL's 2026-12-10 distribution (Yahoo: 19.56)


def tecl_like():
    """Raw closes about 120 before the ex-date (the distribution is about 16% of the price), a 4% daily random walk."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.04, len(DATES))
    c = np.empty(len(DATES))
    c[0] = 118.0
    for i in range(1, len(DATES)):
        c[i] = c[i - 1] * (1 + r[i])
        if C.ds(DATES[i]) == EX_TECL:
            c[i] -= D_TECL                       # the price drops by the distribution at the open
    return _bars(DATES, c.round(6)), r


# --------------------------------------------------------------------------- distributions from the two bases

def test_tecl_like_distribution_is_the_step_of_split_minus_all():
    split, r = tecl_like()
    allb = _additive(split, {EX_TECL: D_TECL})
    D, why = B.dist_steps(split, allb)
    assert why is None and list(D.index) == [pd.Timestamp(EX_TECL)]
    assert abs(D.iloc[0] - D_TECL) < 2e-6
    # total returns on the split basis plus D are the true ones on every session, the ex-date included
    tr = B.tr_returns(B.with_dist(split, D))
    assert np.allclose(tr.to_numpy(), r[1:], atol=1e-6)
    # the additive basis is not a total return before the ex-date (the dry run's TECL 2026-11-20: -25.7% vs -21.5%)
    add = allb["close"].to_numpy()
    add_r = add[1:] / add[:-1] - 1
    i = DATES.index(pd.Timestamp("2026-11-20"))
    assert abs(add_r[i - 1] - r[i]) > 0.005


def test_several_ex_dates_and_one_after_the_last_bar():
    split, _ = tecl_like()
    d = {"2026-11-13": 0.42, EX_TECL: D_TECL, "2026-12-18": 1.25}          # the last one is after the bars (T)
    allb = _additive(split, d)
    D, why = B.dist_steps(split, allb)
    assert why is None
    assert {C.ds(k): round(v, 6) for k, v in D.items()} == {"2026-11-13": 0.42, EX_TECL: D_TECL}
    assert abs(B.pending_after(split, allb) - 1.25) < 2e-6


@pytest.mark.parametrize("case", ["increase", "ohlc", "dates"])
def test_inconsistent_bases_are_refused_never_used(case):
    split, _ = tecl_like()
    allb = _additive(split, {EX_TECL: D_TECL})
    if case == "increase":                       # the shift grows forward in time: not a distribution
        allb.loc[allb.index[5:], ["open", "high", "low", "close"]] -= 3.0
    elif case == "ohlc":                         # not the same shift on all four prices
        allb.loc[3, "high"] -= 1.0
    else:
        allb = allb.drop(index=7).reset_index(drop=True)
    D, why = B.dist_steps(split, allb)
    assert D is None and why


def test_combine_needs_both_bases_and_never_falls_back_to_all():
    split, _ = tecl_like()
    allb = _additive(split, {EX_TECL: D_TECL})
    got, why = B.combine({"TECL": split, "SPY": split}, {"TECL": allb, "QQQ": allb})
    assert set(got) == {"TECL"} and "dist" in got["TECL"]
    assert why == {"SPY": "no all bars", "QQQ": "no split bars"}


# --------------------------------------------------------------------------- the barrier basis: the NAV total return

def _lvl(a, d, i, x):
    return a[i] * (x + d[i])


def test_factors_keep_a_distribution_neutral_path_flat():
    c = np.array([100.0, 100.0, 84.0, 84.0])                   # D = 16 at index 2, no other move
    dist = np.array([0.0, 0.0, 16.0, 0.0])
    a, d = B.tr_affine(c, dist)
    X = np.array([_lvl(a, d, i, c[i]) for i in range(len(c))])
    assert np.allclose(X, 1.0)
    # from an entry on the ex-date itself, the distribution is not applied (k strictly after the entry)
    assert np.allclose(X[2:] / X[2], 1.0)
    # the first bar's own distribution is never applied: its close is the base
    a0, d0 = B.tr_affine(c[2:], dist[2:])
    assert d0[0] == 0.0 and np.isclose(_lvl(a0, d0, 0, c[2]), 1.0)


def test_levels_are_the_nav_total_return_on_and_after_an_ex_date():
    """Finding P8-1 of the review of A1: the event of the forecasts (6.7: F_t = F_{t-1} (1 + L r_t - k_t),
    distributions not modeled) is the fund's NAV total return, (P_k + D_k) / P_{k-1} compounded. A price X of the
    ex-date session k reads (X + D_k) / P_{k-1}, not X / (P_{k-1} - D_k) (A1's f_k = 1 - D_k / P_{k-1}, which reads a
    NAV move m as m / (1 - D_k / P_{k-1})), and every later level carries the distribution reinvested at k's close."""
    P0, D = 120.0, 19.561621                                    # TECL-like: D / P_{k-1} = 0.163
    m_hi, m_c = 0.085, 0.06                                     # the NAV moves of the ex-date session (high, close)
    H1, C1 = P0 * (1 + m_hi) - D, P0 * (1 + m_c) - D
    C2 = C1 * 1.04                                              # +4% the next session (no distribution)
    a, d = B.tr_affine(np.array([P0, C1, C2]), np.array([0.0, D, 0.0]))
    base = _lvl(a, d, 0, P0)
    assert np.isclose(_lvl(a, d, 1, H1) / base, 1 + m_hi)       # A1 read 1.1016: a false take-profit at +10%
    assert np.isclose(_lvl(a, d, 1, C1) / base, 1 + m_c)
    assert np.isclose(_lvl(a, d, 2, C2) / base, (1 + m_c) * 1.04)
    assert np.isclose(_lvl(a, d, 2, C1) / base, 1 + m_c)        # the next session's flat open
    assert abs(H1 / (P0 - D) - (1 + m_hi)) > 0.015               # the old reading, for the record
    # the close levels are the state's total returns (fyl_basis.tr_returns), compounded
    bars = pd.DataFrame({"date": pd.DatetimeIndex(DATES[:3]), "close": [P0, C1, C2], "dist": [0.0, D, 0.0]})
    tr = B.tr_returns(bars).to_numpy()
    assert np.allclose([_lvl(a, d, i, c) / base for i, c in ((1, C1), (2, C2))], np.cumprod(1 + tr))


# --------------------------------------------------------------------------- the merge compares like with like

def _yahoo(split: pd.DataFrame, dists: dict) -> pd.DataFrame:
    y = split[["date", "close"]].copy()
    y["dividend"] = [dists.get(C.ds(d), 0.0) for d in y["date"]]
    y["split"] = 1.0
    return y


def test_merge_tecl_like_no_source_conflict():
    split, r = tecl_like()
    allb = _additive(split, {EX_TECL: D_TECL})
    rh = B.with_dist(split, B.dist_steps(split, allb)[0])
    y = _yahoo(split, {EX_TECL: D_TECL})
    m = S.merge(y, rh, C.ds(DATES[-1]))
    assert "source_conflict" not in m["flags"] and m["agree"] == 1.0
    assert np.allclose(m["r"].to_numpy(), r[1:], atol=1e-6)


def test_merge_hibl_like_yahoo_without_the_distribution_takes_robinhoods_return():
    """HIBL: a distribution (5.76) missing from Yahoo's dividend column. Robinhood's step names it; the merge takes
    Robinhood's total return on that session (yahoo_dist_missing), and raises no source_conflict for it."""
    split, r = tecl_like()
    ex = C.ds(DATES[-6])                                         # not among the last 3 sessions
    c = split["close"].to_numpy().copy()
    i = DATES.index(pd.Timestamp(ex))
    c[i:] = c[i:] - 5.75765
    split = _bars(DATES, c.round(6))
    allb = _additive(split, {ex: 5.75765})
    rh = B.with_dist(split, B.dist_steps(split, allb)[0])
    y = _yahoo(split, {})                                        # Yahoo lacks it
    m = S.merge(y, rh, C.ds(DATES[-1]))
    assert "source_conflict" not in m["flags"] and "yahoo_dist_missing" in m["flags"]
    true = (c[i] + 5.75765) / c[i - 1] - 1
    assert abs(m["r"].loc[pd.Timestamp(ex)] - true) < 1e-6
    # the old basis (Robinhood "all" ratios against Yahoo's total returns) disagreed on every session before it
    old = S.merge(y, allb, C.ds(DATES[-1]))
    assert old["agree"] < 0.9


def test_merge_adr_dividend_net_of_withholding_is_not_missing_from_yahoo():
    """Review nit P8-2: an ADR's Robinhood step is the dividend net of withholding (TSM 2026-12-10: 0.837481 against
    Yahoo's gross 1.06, 21% withheld). Yahoo does not lack the dividend, so no yahoo_dist_missing; the amounts differ
    (yahoo_dist_differs). Yahoo's gross total return (the DEV basis) stays, and the two sources are compared on one
    amount: no source_conflict, with the ex-date among the last three sessions."""
    gross, net = 1.06, 0.837481
    rng = np.random.default_rng(5)
    c = 200.0 * np.cumprod(1 + rng.normal(0.0, 0.015, len(DATES)))
    ex = C.ds(DATES[-2])
    i = DATES.index(pd.Timestamp(ex))
    c[i:] = c[i:] - gross                                        # the price falls by the gross dividend
    split = _bars(DATES, c.round(6))
    allb = _additive(split, {ex: net})                           # Robinhood adjusts by the net amount
    rh = B.with_dist(split, B.dist_steps(split, allb)[0])
    y = _yahoo(split, {ex: gross})
    m = S.merge(y, rh, C.ds(DATES[-1]))
    assert "yahoo_dist_missing" not in m["flags"] and "yahoo_dist_differs" in m["flags"], m["flags"]
    assert "source_conflict" not in m["flags"] and m["agree"] == 1.0
    c = split["close"].to_numpy()                                # the stored (rounded) closes
    assert abs(m["r"].loc[pd.Timestamp(ex)] - ((c[i] + gross) / c[i - 1] - 1)) < 1e-12
    # Yahoo's dividend absent: missing, Robinhood's return (A1 P8, HIBL), never "differs"
    m2 = S.merge(_yahoo(split, {}), rh, C.ds(DATES[-1]))
    assert "yahoo_dist_missing" in m2["flags"] and "yahoo_dist_differs" not in m2["flags"]
    assert abs(m2["r"].loc[pd.Timestamp(ex)] - ((c[i] + net) / c[i - 1] - 1)) < 1e-6


# --------------------------------------------------------------------------- the am's calls fetch both bases

def test_am_plan_fetches_split_bars_beside_all_bars():
    import fyl_plan as PL
    funds = [f"F{i:03d}" for i in range(80)]
    calls = PL.am_calls("2026-12-18", funds, ["SPY", "QQQ"], ["NVDA"])
    h = [c for c in calls if c["k"].startswith("H")]
    s = [c for c in calls if c["k"].startswith("S")]
    assert [c["k"] for c in h] == ["H1", "H2"] and [c["k"] for c in s] == ["S1", "S2"]
    for a, b in zip(h, s):
        assert a["input"]["adjustment_type"] == "all" and b["input"]["adjustment_type"] == "split"
        assert {k: v for k, v in a["input"].items() if k != "adjustment_type"} == \
            {k: v for k, v in b["input"].items() if k != "adjustment_type"}
        assert b["required"] is True and b["tool"] == a["tool"]
    ks = [c["k"] for c in calls]
    assert ks.index("S2") < ks.index("IX")                      # one message: the plan's order


# --------------------------------------------------------------------------- resolution on the total-return basis

import fyl_resolve as RS                                        # noqa: E402
import fyl_world as W                                           # noqa: E402

RT = "2026-12-01"
RS_ = C.sessions_from(RT, 12)
LATE = C.at_ny("2026-12-28", "07:40")


def _save(ctx, day, name, adjustment, sym_rows, start):
    res = [{"symbol": s, "bars": [{"begins_at": f"{d}T00:00:00Z", "open_price": f"{o:.6f}", "high_price": f"{h:.6f}",
                                   "low_price": f"{lo:.6f}", "close_price": f"{c:.6f}", "session": "reg"}
                                  for d, o, h, lo, c in rows]} for s, rows in sym_rows.items()]
    p = ctx.rh_dir / day / f"{day}_am" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"tool": "get_equity_historicals",
                             "input": {"adjustment_type": adjustment, "start_time": start},
                             "data": {"data": {"results": res}, "guide": "g"}}))
    return p


def _am_saves(ctx, day, split_rows: dict, dists: dict, start=RT, bases=("all", "split")):
    """An am run's two historicals saves: "split" bars as given, "all" bars shifted down by every later distribution
    (Robinhood's additive basis)."""
    all_rows = {}
    for s, rows in split_rows.items():
        out = []
        for d, o, h, lo, c in rows:
            sh = sum(D for k, D in dists.get(s, {}).items() if k > d)
            out.append((d, o - sh, h - sh, lo - sh, c - sh))
        all_rows[s] = out
    if "all" in bases:
        _save(ctx, day, "H1_get_equity_historicals.json", "all", all_rows, start)
    if "split" in bases:
        _save(ctx, day, "S1_get_equity_historicals.json", "split", split_rows, start)


def _row(fid="r1", tk="AAA", tp=0.10, stop=0.15, hold=5):
    return {"forecast_id": fid, "ticker": tk, "entry_session": RT, "hold_eff": hold, "tp": tp, "stop": stop,
            "group": "broad", "underlying_key": "SPX", "earn_react": ""}


def _resolve(ctx, rows, now=LATE):
    return {o["forecast_id"]: o for o in RS.resolve(ctx, pd.DataFrame(rows), now=now, run_id="test")}


def _flat_from(i0, px, n=12):
    return [(RS_[i], px, px * 1.01, px * 0.99, px) for i in range(i0, n)]


def test_resolution_tecl_like_distribution_inside_the_hold(tmp_path):
    """Entry 100; +9.5% high on session 1 (no TP at 10%); a 16.00 distribution on session 3 (total return flat).
    On Robinhood's additive "all" basis the entry reads 84 and session 1's high 93.5: +11.3%, a false TP."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = [(RS_[0], 100.0, 100.5, 99.5, 100.0), (RS_[1], 101.0, 109.5, 100.0, 109.0),
            (RS_[2], 108.0, 108.5, 104.0, 105.0)] + _flat_from(3, 89.0)
    _am_saves(ctx, RS_[11], {"TCL": rows}, {"TCL": {RS_[3]: 16.0}})
    out = _resolve(ctx, [_row("t", "TCL")])
    assert (out["t"]["category"], out["t"]["exit_k"], out["t"]["src"]) == ("TIME", 5, "rh")
    assert "distribution_in_window" in out["t"]["flags"]


def test_resolution_several_ex_dates_in_one_hold(tmp_path):
    """Distributions of 10.00 (session 2) and 8.00 (session 4); total return flat after a +13% high on session 1
    (TP at 15% not reached). The additive basis (entry 82) reads +15.9%: a false TP; raw prices read a false STOP."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = [(RS_[0], 100.0, 100.5, 99.5, 100.0), (RS_[1], 101.0, 113.0, 100.0, 100.0),
            (RS_[2], 90.0, 90.5, 89.5, 90.0), (RS_[3], 90.0, 90.5, 89.5, 90.0)] + _flat_from(4, 82.0)
    _am_saves(ctx, RS_[11], {"TWO": rows}, {"TWO": {RS_[2]: 10.0, RS_[4]: 8.0}})
    out = _resolve(ctx, [_row("w", "TWO", tp=0.15, stop=0.15, hold=6)])
    assert (out["w"]["category"], out["w"]["exit_k"]) == ("TIME", 6)
    assert "distribution_in_window" in out["w"]["flags"]


def test_resolution_ex_date_on_the_entry_session_is_not_applied(tmp_path):
    """The entry close is already ex: no factor, no flag."""
    ctx = W.bare_ctx(tmp_path, LATE)
    before = C.session_before(RT)
    rows = [(before, 100.0, 100.5, 99.5, 100.0)] + _flat_from(0, 84.0)
    _am_saves(ctx, RS_[11], {"ENT": rows}, {"ENT": {RT: 16.0}}, start=before)
    out = _resolve(ctx, [_row("e", "ENT")])
    assert (out["e"]["category"], out["e"]["exit_k"]) == ("TIME", 5) and out["e"]["flags"] == ""


def test_resolution_ex_date_on_the_exit_session_is_applied(tmp_path):
    """A 20.00 distribution on session 5 (the last of the hold): the raw close 80 is not a stop (total return flat)."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = _flat_from(0, 100.0, 5) + _flat_from(5, 80.0)
    _am_saves(ctx, RS_[11], {"EXT": rows}, {"EXT": {RS_[5]: 20.0}})
    out = _resolve(ctx, [_row("x", "EXT")])
    assert (out["x"]["category"], out["x"]["exit_k"]) == ("TIME", 5)
    assert "distribution_in_window" in out["x"]["flags"]


def test_resolution_without_split_bars_waits_never_on_the_additive_basis(tmp_path):
    """Only the "all" save (the "split" call missing): no Robinhood basis. The row waits; once two final sessions
    have passed Yahoo's bars count (src yahoo), never Robinhood's additive bars."""
    rows = [(RS_[0], 100.0, 100.5, 99.5, 100.0), (RS_[1], 101.0, 109.5, 100.0, 109.0),
            (RS_[2], 108.0, 108.5, 104.0, 105.0)] + _flat_from(3, 89.0)
    early = C.at_ny(RS_[3], "07:40")
    ctx = W.bare_ctx(tmp_path, early)
    _am_saves(ctx, RS_[3], {"TCL": rows[:3]}, {"TCL": {}}, bases=("all",))
    assert _resolve(ctx, [_row("t", "TCL", hold=1)], now=early) == {}
    notes = {}                                              # the gap is reported, never silent
    RS.resolve(ctx, pd.DataFrame([_row("t", "TCL", hold=1)]), now=early, run_id="test", notes=notes)
    assert notes["basis_missing"] == {"TCL": "no split bars"}
    # later: Yahoo holds the bars with the distribution in its dividend column
    later = C.at_ny(RS_[11], "07:40")
    ctx2 = W.bare_ctx(tmp_path / "b", later)
    _am_saves(ctx2, RS_[11], {"TCL": rows}, {"TCL": {RS_[3]: 16.0}}, bases=("all",))
    recs = []
    for d, o, h, lo, c in rows:
        recs.append({"date": pd.Timestamp(d), "open": o, "high": h, "low": lo, "close": c, "adj_close": c,
                     "volume": 1e6, "dividend": 16.0 if d == RS_[3] else 0.0, "split": 1.0})
    ctx2.bars.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_parquet(ctx2.bars / "TCL.parquet", index=False)
    out = _resolve(ctx2, [_row("t", "TCL")], now=later)
    assert (out["t"]["category"], out["t"]["src"]) == ("TIME", "yahoo")


def test_basis_missing_names_saves_that_start_after_the_window(tmp_path):
    """Review nit P8-3: both bases were saved and hold the symbol, but the saves start after the row's entry: the
    reason says so, not "no all bars"."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = [(RS_[i], 50.0, 50.5, 49.5, 50.0) for i in range(2, 12)]
    _am_saves(ctx, RS_[11], {"LAT": rows}, {}, start=RS_[2])
    notes = {}
    RS.resolve(ctx, pd.DataFrame([_row("l", "LAT")]), now=LATE, run_id="test", notes=notes)
    assert notes["basis_missing"] == {"LAT": f"the saves start after {RT}"}
    notes = {}                                                  # one basis absent: the absent one is named
    ctx2 = W.bare_ctx(tmp_path / "b", LATE)
    _am_saves(ctx2, RS_[11], {"LAT": rows}, {}, start=RS_[2], bases=("split",))
    RS.resolve(ctx2, pd.DataFrame([_row("l", "LAT")]), now=LATE, run_id="test", notes=notes)
    assert notes["basis_missing"] == {"LAT": "no all bars"}


def test_resolution_hibl_like_yahoo_without_the_distribution_no_bar_conflict(tmp_path):
    """Robinhood's two bases show a 20.00 distribution on session 2 that Yahoo's dividend column lacks. Yahoo's levels
    take Robinhood's factor on the sessions Robinhood covers: no bar_conflict on the stop."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = _flat_from(0, 100.0, 2) + _flat_from(2, 80.0)
    _am_saves(ctx, RS_[11], {"HBL": rows}, {"HBL": {RS_[2]: 20.0}})
    recs = [{"date": pd.Timestamp(d), "open": o, "high": h, "low": lo, "close": c, "adj_close": c, "volume": 1e6,
             "dividend": 0.0, "split": 1.0} for d, o, h, lo, c in rows]
    ctx.bars.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_parquet(ctx.bars / "HBL.parquet", index=False)
    out = _resolve(ctx, [_row("h", "HBL")])
    assert (out["h"]["category"], out["h"]["exit_k"], out["h"]["src"]) == ("TIME", 5, "rh")
    assert "bar_conflict" not in out["h"]["flags"] and "distribution_in_window" in out["h"]["flags"]


def test_resolution_split_inside_the_hold_keeps_the_10_2_rules(tmp_path):
    """Robinhood's "split" bars are split-adjusted as of the call (a 1:10 reverse split on session 2 is invisible
    in them); Yahoo's split column flags split_in_window; a split without a ratio voids the row."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = _flat_from(0, 40.0)
    _am_saves(ctx, RS_[11], {"SPL": rows, "SPN": rows}, {})
    for tk, ratio in (("SPL", 0.1), ("SPN", 0.0)):
        recs = [{"date": pd.Timestamp(d), "open": o, "high": h, "low": lo, "close": c, "adj_close": c,
                 "volume": 1e6, "dividend": 0.0, "split": (ratio if d == RS_[2] else 1.0)} for d, o, h, lo, c in rows]
        ctx.bars.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(recs).to_parquet(ctx.bars / f"{tk}.parquet", index=False)
    out = _resolve(ctx, [_row("a", "SPL"), _row("b", "SPN")])
    assert out["a"]["category"] == "TIME" and "split_in_window" in out["a"]["flags"] and out["a"]["src"] == "rh"
    assert (out["b"]["category"], out["b"]["void_reason"]) == ("VOID", "split_without_ratio")


# --------------------------------------------------------------------------- ex-date sessions that move (finding P8-1)
#
# The distribution-neutral ex-dates above read the same on every convention. These ex-date sessions move: with
# D / P_{k-1} = 0.163 (TECL's 2026-12-10 amount, 19.56, on a price of 120), A1's f_k = 1 - D_k / P_{k-1} read a NAV
# move m as m / (1 - 0.163), which flips categories; the forecasts' event (6.7) is the NAV total return,
# (X + D_k) / P_{k-1} on the ex-date.

P0, DT = 120.0, 19.561621


def _ex_rows(hi_m, close_m, after=None):
    """Entry P0 on session 0; ex-date session 1 with NAV total-return moves hi_m (high) and close_m (close) over P0
    (raw prices = NAV prices minus D); then flat, or the raw bars ``after`` from session 2 on."""
    H1, C1 = P0 * (1 + hi_m) - DT, P0 * (1 + close_m) - DT
    rows = [(RS_[0], P0, P0 * 1.002, P0 * 0.998, P0), (RS_[1], C1, H1, C1 * 0.99, C1)]
    rows += after(C1) if after else [(RS_[i], C1, C1 * 1.001, C1 * 0.999, C1) for i in range(2, 12)]
    return rows


def _rise_after(C1):
    """Session 2 gains 22.5% on the raw price (no distribution), then flat."""
    C2 = C1 * 1.225
    return [(RS_[2], C1 * 1.01, C2 * 1.001, C1, C2)] + [(RS_[i], C2, C2 * 1.001, C2 * 0.999, C2) for i in range(3, 12)]


CASES = {                    # name: (rows, the NAV total-return category and exit, A1's reading)
    "tp_flip": (lambda: _ex_rows(0.085, 0.06), ("TIME", 5), ("TP", 1)),           # high +8.5%: no TP at +10%
    "stop_flip": (lambda: _ex_rows(-0.12, -0.13), ("TIME", 5), ("STOP", 1)),     # close -13%: no STOP at -15%
    "later_tp": (lambda: _ex_rows(-0.09, -0.10, _rise_after), ("TP", 2), ("TIME", 5)),  # 0.90 x 1.225 = 1.1025
}


def _ybars(ctx, tk, rows, dists):
    recs = [{"date": pd.Timestamp(d), "open": o, "high": h, "low": lo, "close": c, "adj_close": c, "volume": 1e6,
             "dividend": dists.get(d, 0.0), "split": 1.0} for d, o, h, lo, c in rows]
    ctx.bars.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_parquet(ctx.bars / f"{tk}.parquet", index=False)


@pytest.mark.parametrize("case", sorted(CASES))
def test_resolution_ex_date_move_rh_path_is_the_nav_total_return(tmp_path, case):
    """Robinhood's two bases (Yahoo holds the same bars and the distribution): the category is the NAV total
    return's, both sources agree on that basis (no bar_conflict)."""
    make, want, a1 = CASES[case]
    rows = make()
    ctx = W.bare_ctx(tmp_path, LATE)
    _am_saves(ctx, RS_[11], {"TCL": rows}, {"TCL": {RS_[1]: DT}})
    _ybars(ctx, "TCL", rows, {RS_[1]: DT})
    out = _resolve(ctx, [_row("t", "TCL")])["t"]
    assert (out["category"], out["exit_k"], out["src"]) == (*want, "rh"), (case, out, "A1 read", a1)
    assert "bar_conflict" not in out["flags"] and "distribution_in_window" in out["flags"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_resolution_ex_date_move_yahoo_path_is_the_nav_total_return(tmp_path, case):
    """No Robinhood save: Yahoo's bars count after two final sessions, with the distribution in its dividend column
    (the pre-fix Yahoo resolution compounded (close + dividend) / previous close at the closes, as here)."""
    make, want, _ = CASES[case]
    rows = make()
    ctx = W.bare_ctx(tmp_path, LATE)
    _ybars(ctx, "TCL", rows, {RS_[1]: DT})
    out = _resolve(ctx, [_row("y", "TCL")])["y"]
    assert (out["category"], out["exit_k"], out["src"]) == (*want, "yahoo"), (case, out)
    assert "distribution_in_window" in out["flags"]


@pytest.mark.parametrize("case", sorted(CASES))
def test_resolution_ex_date_move_on_yahoo_with_robinhoods_distribution(tmp_path, case):
    """HIBL-like: Yahoo's dividend column lacks the distribution; the am's two bases end on the ex-date (its bar is
    not settled in that call), so the ex-date and later sessions come from Yahoo with Robinhood's distribution on the
    session Robinhood covers (src rh+yahoo), on the NAV total-return basis."""
    make, want, _ = CASES[case]
    rows = make()
    ctx = W.bare_ctx(tmp_path, LATE)
    _am_saves(ctx, RS_[11], {"TCL": rows[:2]}, {"TCL": {RS_[1]: DT}})
    _ybars(ctx, "TCL", rows, {})
    out = _resolve(ctx, [_row("h", "TCL")])["h"]
    assert (out["category"], out["exit_k"], out["src"]) == (*want, "rh+yahoo"), (case, out)
    assert "bar_conflict" not in out["flags"] and "distribution_in_window" in out["flags"]


def test_resolution_entry_close_from_yahoo_stays_on_yahoo(tmp_path):
    """Robinhood's two bases hold no real bar of the entry session (say an interpolated bar, dropped): the entry close
    is Yahoo's, so the row is read on Yahoo's basis throughout (one basis from T). A1 mixed Yahoo's entry close with
    Robinhood's later bars and missed the distribution on Robinhood's first bar: a false STOP at session 1."""
    make, want, _ = CASES["stop_flip"]
    rows = make()
    ctx = W.bare_ctx(tmp_path, LATE)
    _am_saves(ctx, RS_[11], {"TCL": rows[1:]}, {"TCL": {RS_[1]: DT}})
    _ybars(ctx, "TCL", rows, {RS_[1]: DT})
    out = _resolve(ctx, [_row("y", "TCL")])["y"]
    assert (out["category"], out["exit_k"], out["src"]) == (*want, "yahoo"), out
    assert "distribution_in_window" in out["flags"]


def test_bar_conflict_compares_both_sources_on_the_nav_basis(tmp_path):
    """Robinhood's high on the ex-date reaches +10% on the NAV basis, Yahoo's (otherwise the same bars) does not:
    the sources straddle the limit, Robinhood's bar decides (TP) and the row is flagged bar_conflict."""
    ctx = W.bare_ctx(tmp_path, LATE)
    rows = _ex_rows(0.085, 0.06)
    rh = list(rows)
    d1, o1, h1, lo1, c1 = rh[1]
    rh[1] = (d1, o1, P0 * 1.105 - DT, lo1, c1)                  # NAV high +10.5% on Robinhood only
    _am_saves(ctx, RS_[11], {"TCL": rh}, {"TCL": {RS_[1]: DT}})
    _ybars(ctx, "TCL", rows, {RS_[1]: DT})
    out = _resolve(ctx, [_row("c", "TCL")])["c"]
    assert (out["category"], out["exit_k"], out["src"]) == ("TP", 1, "rh")
    assert "bar_conflict" in out["flags"]


# --------------------------------------------------------------------------- opt-in: the dry run's saves (read only)

def test_dry_run_saves_show_the_additive_basis():
    """Opt-in (FYL_DRYRUN_SAVES_CHECK=1): reads the dry run's Robinhood "all" saves (since 2026-12-18 15:25Z under
    outputs/fy_dryrun/2026-12-18_dryrun_rehearsal/live/rh/, moved there from outputs/fy_rehearsal/ before rehearsal 1,
    review HO-1) and Yahoo's TECL and HIBL bars (recent data), so it logs the read first. On the stored data the step
    of (Yahoo close - Robinhood "all" close) is TECL's 19.56 and HIBL's 5.76 at 2026-12-10, the shift is the same on
    all four prices, and the saves alone give no total-return basis (no "split" call): fyl_basis refuses them."""
    if os.environ.get("FYL_DRYRUN_SAVES_CHECK") != "1":
        pytest.skip("opt-in: reads recent Robinhood and Yahoo data; set FYL_DRYRUN_SAVES_CHECK=1")
    rel = Path("live") / "rh" / "2026-12-18" / "2026-12-18_am"
    cands = [C.REPO / "outputs" / "fy_dryrun" / "2026-12-18_dryrun_rehearsal" / rel,
             C.REPO / "outputs" / "fy_rehearsal" / rel]
    d = next((x for x in cands if x.exists()), cands[0])
    if not d.exists():
        pytest.skip("the dry run's saves are not on this disk")
    saves = sorted(d.glob("H*_get_equity_historicals.json"))
    ybars = [C.REPO / "data" / "raw" / "letf" / "bars" / f"{s}.parquet" for s in ("TECL", "HIBL")]
    files = []
    for p in saves + ybars:
        files.append([str(p.relative_to(C.REPO)), "2026-11-01", "2026-12-17", None, C.sha256_file(p)[:8]])
    C.append_jsonl(C.REPO / "research" / "fy" / "results" / "live_state_reads.jsonl", {
        "utc": C.iso(pd.Timestamp.now(tz="UTC")), "run_id": None,
        "reader": "tests/test_fyl_basis.py (opt-in, FYL_DRYRUN_SAVES_CHECK=1)", "code_sha": None,
        "purpose": "A1 P8 check: step of Yahoo close minus Robinhood all close for TECL and HIBL (no return computed)",
        "cap_sessions": None, "files": files})
    allb = {}
    for p in saves:
        allb.update(S.rh_bars(json.loads(p.read_text())))
    got, why = B.combine({}, allb)
    assert got == {} and set(why.values()) == {"no split bars"}
    for sym, size in (("TECL", 19.56), ("HIBL", 5.76)):
        y = pd.read_parquet(C.REPO / "data" / "raw" / "letf" / "bars" / f"{sym}.parquet")
        y["date"] = pd.to_datetime(y["date"])
        a = allb[sym]
        yy = y[y["date"].isin(a["date"])][["date", "open", "high", "low", "close"]].reset_index(drop=True)
        aa = a[a["date"].isin(yy["date"])].reset_index(drop=True)
        D, why1 = B.dist_steps(yy, aa, tol=0.02)               # Yahoo rounds; the step is what is checked
        assert why1 is None and [C.ds(x) for x in D.index] == ["2026-12-10"] and abs(D.iloc[0] - size) < 0.02
