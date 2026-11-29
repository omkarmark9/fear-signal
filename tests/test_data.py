import numpy as np
import pandas as pd
import pytest

from fearsignal import config, data, universe


def _long(dates, ticker="NVDA", close=100.0, factor=1.0):
    n = len(dates)
    return pd.DataFrame({
        "date": pd.DatetimeIndex(dates),
        "ticker": ticker,
        "adj_close": np.full(n, close * factor),
        "close": np.full(n, close),
        "low": np.full(n, close * 0.99),
    })


def test_era_rule_drops_pre_2023_rows():
    long = _long(pd.bdate_range("2022-12-20", "2023-01-10"))
    panel = data.to_panel(long)
    assert panel.dates.min() >= config.ERA_START


def test_assert_era_and_dev_raise():
    with pytest.raises(config.EraViolation):
        config.assert_era(pd.DatetimeIndex(["2022-12-30"]))
    with pytest.raises(config.HoldoutLocked):
        config.assert_dev(pd.DatetimeIndex(["2026-01-02"]))


def test_adjusted_low_uses_adjustment_factor():
    long = _long(pd.bdate_range("2023-01-03", "2023-01-06"), factor=0.9)
    panel = data.to_panel(long)
    np.testing.assert_allclose(panel.adj_low, 100 * 0.99 * 0.9)


def test_bad_bars_are_masked_on_all_fields():
    days = pd.bdate_range("2023-01-03", "2023-01-06")
    long = pd.concat([_long(days), _long(days, ticker="AMD")], ignore_index=True)   # AMD keeps the date a session
    long.loc[1, "low"] = 0.0
    panel = data.to_panel(long)
    j = panel.tickers.index("NVDA")
    assert len(panel.dates) == 4 and np.isnan(panel.close[1, j]) and np.isnan(panel.adj_close[1, j])


def test_trade_start_override_applied():
    assert universe.table().loc["OKLO", "trade_start"] == "2024-05-10"
    long = _long(pd.bdate_range("2024-05-01", "2024-05-20"), ticker="OKLO")
    panel = data.to_panel(long)
    assert panel.dates.min() == pd.Timestamp("2024-05-10")


def test_universe_has_no_duplicates_and_known_size():
    t = universe.tickers()
    assert len(t) == len(set(t)) == 134


def test_align_adjustment_basis_rescales_by_overlap_constant():
    d = _long(pd.bdate_range("2025-12-01", "2025-12-31"), factor=0.98)
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"), factor=0.97)
    out = data.align_adjustment_basis(d, h)
    np.testing.assert_allclose(out["adj_close"], 100 * 0.97)
    np.testing.assert_allclose(out["close"], d["close"])


def test_align_adjustment_basis_rejects_inconsistent_pulls():
    """Raw closes that disagree on more than half the overlap rows are another history."""
    d = _long(pd.bdate_range("2025-12-01", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    ov = pd.to_datetime(h["date"]) <= "2025-12-31"
    rng = np.random.default_rng(3)
    h.loc[ov, "close"] *= np.exp(0.02 * rng.standard_normal(int(ov.sum())))
    with pytest.raises(ValueError, match="raw closes differ"):
        data.align_adjustment_basis(d, h)


def test_a_corrected_raw_bar_in_the_overlap_aligns_and_is_noted():
    """Round 5: one corrected close or low (a cent, in a middle row or on the last row) must not stop
    every live run; the split factor is the other rows', and the bar is listed."""
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"), close=58.13)
    for day, field in (("2025-12-10", "close"), ("2025-12-31", "close"), ("2025-12-12", "low"), ("2025-12-31", "low")):
        h = _long(pd.bdate_range("2025-12-01", "2026-01-09"), close=58.13)
        m = pd.to_datetime(h["date"]) == day
        h.loc[m, field] += 0.01
        if field == "close":
            h.loc[m, "adj_close"] += 0.01
        notes = []
        out = data.align_adjustment_basis(d, h, notes=notes)
        np.testing.assert_allclose(out["close"], d["close"])
        assert any(n.get("corrected_bar_at") == day and n["field"] == field for n in notes), (day, field, notes)
        if field == "close" and day != "2025-12-31":               # an interior adjusted print is a corrected bar
            np.testing.assert_allclose(out["adj_close"], d["adj_close"])


def test_a_different_companys_history_still_refuses():
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    ov = pd.to_datetime(h["date"]) <= "2025-12-31"
    h.loc[ov, ["close", "adj_close", "low"]] = (h.loc[ov, ["close", "adj_close", "low"]].to_numpy()
                                                 * np.linspace(0.7, 1.3, int(ov.sum()))[:, None])
    with pytest.raises(ValueError, match="differ between pulls"):
        data.align_adjustment_basis(d, h)


def test_holdout_file_is_unreadable_without_a_committed_frozen_spec(tmp_path, monkeypatch):
    from fearsignal import frozen
    monkeypatch.setattr(frozen, "FROZEN_PATH", tmp_path / "frozen.json")
    monkeypatch.setattr(frozen.committed_spec_hash, "__defaults__", (tmp_path / "frozen.json",))
    with pytest.raises(config.HoldoutLocked):
        data.verify("holdout")
    with pytest.raises(config.HoldoutLocked):
        data.load_holdout_panel("0" * 64)


def test_align_adjustment_basis_handles_a_split_between_pulls():
    d = _long(pd.bdate_range("2025-12-01", "2025-12-31"), close=200.0, factor=0.98)
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"), close=100.0, factor=0.97)  # 2:1 split + dividend
    out = data.align_adjustment_basis(d, h)
    np.testing.assert_allclose(out["close"], 100.0)
    np.testing.assert_allclose(out["low"], 99.0)
    np.testing.assert_allclose(out["adj_close"], 100.0 * 0.97)
    # the adjusted low and returns are continuous across the pulls
    both = pd.concat([out, h[h["date"] > "2025-12-31"]])
    panel = data.to_panel(both)
    r = np.diff(np.log(panel.adj_close[:, 0]))
    np.testing.assert_allclose(r, 0.0, atol=1e-12)


def test_align_adjustment_basis_refuses_a_ticker_missing_from_the_overlap():
    d = pd.concat([_long(pd.bdate_range("2025-11-03", "2025-12-31")),
                   _long(pd.bdate_range("2025-11-03", "2025-11-28"), ticker="AMD")])
    h = pd.concat([_long(pd.bdate_range("2025-12-01", "2026-01-09")),
                   _long(pd.bdate_range("2026-01-05", "2026-01-09"), ticker="AMD")])
    with pytest.raises(ValueError, match="AMD"):
        data.align_adjustment_basis(d, h)


def test_align_adjustment_basis_is_identity_when_nothing_changed():
    d = _long(pd.bdate_range("2025-12-01", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    out = data.align_adjustment_basis(d, h)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), d.reset_index(drop=True))


def test_align_adjustment_basis_refuses_an_all_nan_overlap():
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    h.loc[pd.to_datetime(h["date"]) <= "2025-12-31", "close"] = np.nan
    with pytest.raises(ValueError, match="NVDA"):
        data.align_adjustment_basis(d, h)


def test_align_adjustment_basis_ignores_an_overlap_bar_one_pull_has_broken():
    """The SNDK 2026-11-23 case: a NaN close beside a stale low in the earlier pull, a good bar
    in the later one. The panel never uses the broken bar, so it must not block the alignment."""
    d = _long(pd.bdate_range("2025-12-01", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    i = d.index[d["date"] == pd.Timestamp("2025-12-15")][0]
    d.loc[i, ["close", "adj_close"]] = np.nan
    d.loc[i, "low"] = 74.87
    out = data.align_adjustment_basis(d, h)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), d.reset_index(drop=True))


def test_align_adjustment_basis_names_the_bar_that_differs():
    d = _long(pd.bdate_range("2025-12-01", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    h.loc[h["date"] == pd.Timestamp("2025-12-04"), "low"] *= 1.2
    notes = []
    data.align_adjustment_basis(d, h, notes=notes)                 # one low: a corrected bar, listed
    assert notes == [{"ticker": "NVDA", "field": "low", "corrected_bar_at": "2025-12-04",
                      "why": "the pulls disagree on this bar only; the split factor is the other rows'"}]
    h.loc[pd.to_datetime(h["date"]) <= "2025-12-17", "low"] *= 1.2  # most lows off the factor: refused, named
    with pytest.raises(ValueError, match="raw lows differ .* at NVDA 2025-12-04"):
        data.align_adjustment_basis(d, h)


def test_align_adjustment_basis_aligns_from_closes_when_one_pull_has_no_lows():
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"), factor=0.98)
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"), factor=0.97)
    h.loc[pd.to_datetime(h["date"]) <= "2025-12-31", "low"] = np.nan     # every overlap low missing
    out = data.align_adjustment_basis(d, h)
    np.testing.assert_allclose(out["adj_close"], 100 * 0.97)


def test_align_adjustment_basis_needs_two_usable_overlap_rows():
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    h.loc[(pd.to_datetime(h["date"]) <= "2025-12-31") & (pd.to_datetime(h["date"]) != "2025-12-15"), "close"] = np.nan
    with pytest.raises(ValueError, match="fewer than two usable overlap rows"):
        data.align_adjustment_basis(d, h)


def test_to_panel_drops_a_date_with_no_usable_bar():
    long = pd.concat([_long(pd.bdate_range("2024-03-01", "2024-03-08")),
                      _long(pd.bdate_range("2024-03-01", "2024-03-08"), ticker="AMD")])
    long.loc[pd.to_datetime(long["date"]) == "2024-03-05", ["adj_close", "close", "low"]] = np.nan
    panel = data.to_panel(long)
    assert pd.Timestamp("2024-03-05") not in panel.dates and len(panel.dates) == 5


def test_market_data_load_drops_a_date_with_no_usable_close(tmp_path):
    from fearsignal.trading import market_data
    days = pd.bdate_range("2024-03-01", "2024-03-08")
    rows = []
    for t in ("NVDA", "AMD"):
        rows.append(pd.DataFrame({"date": days, "ticker": t, "open": 10.0, "high": 11.0, "low": 9.0,
                                  "close": 10.0, "adj_close": 10.0, "volume": 1e6}))
    long = pd.concat(rows, ignore_index=True)
    long.loc[long["date"] == "2024-03-05", ["open", "high", "low", "close", "adj_close"]] = np.nan  # volume only
    f = tmp_path / "t.parquet"
    long.to_parquet(f, index=False)
    w = market_data.load(f)
    assert pd.Timestamp("2024-03-05") not in w["adj_close"].index and len(w["adj_close"]) == 5


def test_market_data_load_drops_a_closes_only_row_and_keeps_a_bar_without_high_or_low(tmp_path):
    """Round 5: the price cache drops a date on which no name has open, close and adjusted close (a
    holiday row with closes only); a date whose bars lack only high and low is a session."""
    from fearsignal.trading import market_data
    days = pd.bdate_range("2024-03-01", "2024-03-08")
    rows = [pd.DataFrame({"date": days, "ticker": t, "open": 10.0, "high": 11.0, "low": 9.0,
                          "close": 10.0, "adj_close": 10.0, "volume": 1e6}) for t in ("NVDA", "AMD")]
    long = pd.concat(rows, ignore_index=True)
    long.loc[long["date"] == "2024-03-05", ["open", "high", "low"]] = np.nan       # closes only
    long.loc[long["date"] == "2024-03-06", ["high", "low"]] = np.nan               # no high or low
    f = tmp_path / "t.parquet"
    long.to_parquet(f, index=False)
    w = market_data.load(f)
    assert pd.Timestamp("2024-03-05") not in w["adj_close"].index
    assert pd.Timestamp("2024-03-06") in w["adj_close"].index
    assert w["adj_open"].loc["2024-03-06", ["NVDA", "AMD"]].notna().all()


def test_live_tickets_ask_the_calendar_for_only_25_sessions():
    from fearsignal.trading import calendar, live
    assert live.FUTURE_SESSIONS == 25
    calendar.sessions(pd.DatetimeIndex(["2028-11-20"]), n_future=live.FUTURE_SESSIONS)   # still covered
    with pytest.raises(ValueError):
        calendar.sessions(pd.DatetimeIndex(["2028-11-27"]), n_future=live.FUTURE_SESSIONS)


def test_a_dividend_revised_inside_the_overlap_aligns_at_the_junction():
    """The vendor revised a dividend that went ex inside the overlap: one step in the adjusted
    ratio. The junction's constant is used, and the step is noted (round 4)."""
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"), factor=0.98)
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"), factor=0.98)
    h.loc[pd.to_datetime(h["date"]) < "2025-12-15", "adj_close"] *= 0.995      # the revised dividend, ex 12-15
    notes = []
    out = data.align_adjustment_basis(d, h, notes=notes)
    np.testing.assert_allclose(out["adj_close"], 100 * 0.98)                 # the junction's basis (1.0)
    assert notes and notes[0]["ticker"] == "NVDA" and notes[0]["adjusted_ratio_step_at"] == "2025-12-15"
    notes = []
    h2 = h.copy()
    h2.loc[pd.to_datetime(h2["date"]) == "2025-12-05", "adj_close"] *= 1.01    # one corrected print: no step
    out = data.align_adjustment_basis(d, h2, notes=notes)
    np.testing.assert_allclose(out["adj_close"], 100 * 0.98)
    assert any(n.get("corrected_bar_at") == "2025-12-05" for n in notes)
    h.loc[pd.to_datetime(h["date"]).between("2025-12-22", "2025-12-31"), "adj_close"] *= 1.01   # a second step
    notes = []
    out = data.align_adjustment_basis(d, h, notes=notes)           # round 6: listed, never refused
    np.testing.assert_allclose(out["adj_close"], 100 * 0.98 * 1.01)          # the junction's basis
    assert [n["adjusted_ratio_step_at"] for n in notes if "adjusted_ratio_step_at" in n] == ["2025-12-15", "2025-12-22"]


def _overlap(close=58.13):
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"), close=close, factor=0.98)
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"), close=close, factor=0.98)
    return d, h


def _bump(h, days, field_mult):
    m = pd.to_datetime(h["date"]).isin(pd.to_datetime(days))
    for f, k in field_mult.items():
        h.loc[m, f] = h.loc[m, f] * k
    return h


def test_revisions_that_span_several_overlap_rows_align_at_the_junction():
    """Round 6: two adjacent corrected bars, an ex-date the vendor moved, a corrected bar beside a revised
    dividend's step, or one on the first row: none can stop the read; the junction's constant is used."""
    price = {"close": 1.003, "adj_close": 1.003, "low": 1.003}
    cases = {
        "two adjacent corrected bars": lambda h: _bump(h, ["2025-12-10", "2025-12-11"], price),
        "an ex-date moved by two sessions": lambda h: _bump(h, ["2025-12-10", "2025-12-11"], {"adj_close": 0.995}),
        "a corrected bar beside a step": lambda h: _bump(_bump(h, pd.bdate_range("2025-12-01", "2025-12-12"),
                                                                {"adj_close": 0.995}), ["2025-12-11"], price),
        "a corrected first row and a step": lambda h: _bump(_bump(h, pd.bdate_range("2025-12-01", "2025-12-12"),
                                                                  {"adj_close": 0.995}), ["2025-12-01"], price),
    }
    for name, f in cases.items():
        d, h = _overlap()
        h = f(h)
        notes = []
        out = data.align_adjustment_basis(d, h, notes=notes)
        np.testing.assert_allclose(out["adj_close"], d["adj_close"], err_msg=name)    # the junction is unchanged
        assert notes, name


def test_a_new_basis_at_the_junction_is_the_junctions():
    """The later pull's last overlap rows on another raw basis (a split it applied only from 12-24):
    the junction's constant keeps the first return after the overlap the vendor's own."""
    d, h = _overlap(close=100.0)
    h = _bump(h, pd.bdate_range("2025-12-24", "2026-01-09"), {"close": 0.5, "adj_close": 0.5, "low": 0.5})
    out = data.align_adjustment_basis(d, h)
    both = pd.concat([out, h[pd.to_datetime(h["date"]) > "2025-12-31"]])
    r = np.diff(np.log(data.to_panel(both).adj_close[:, 0]))
    np.testing.assert_allclose(r, 0.0, atol=1e-12)


def test_a_junction_with_no_constant_refuses():
    d, h = _overlap()
    m = pd.to_datetime(h["date"]).between("2025-12-17", "2025-12-31")
    h.loc[m, "adj_close"] = h.loc[m, "adj_close"] * (1 + 4e-5 * np.arange(int(m.sum())))   # a drift, never a step
    with pytest.raises(ValueError, match="at the junction"):
        data.align_adjustment_basis(d, h)


def test_a_broken_bar_cannot_block_the_alignment():
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    i = d.index[d["date"] == pd.Timestamp("2025-12-15")][0]
    d.loc[i, "close"] = 101.0                                                 # a stale close ...
    d.loc[i, "low"] = np.nan                                                  # ... beside a missing low
    out = data.align_adjustment_basis(d, h)
    assert out["adj_close"].iloc[0] == pytest.approx(100.0)


def test_no_fully_usable_overlap_row_refuses():
    d = _long(pd.bdate_range("2025-11-03", "2025-12-31"))
    h = _long(pd.bdate_range("2025-12-01", "2026-01-09"))
    ov = pd.to_datetime(h["date"]) <= "2025-12-31"
    odd = ov & (np.arange(len(h)) % 2 == 0)
    h.loc[odd, "close"] = np.nan                                              # each row lacks a close ...
    h.loc[ov & ~odd, "adj_close"] = np.nan                                    # ... or an adjusted close
    with pytest.raises(ValueError, match="fewer than two usable overlap rows"):
        data.align_adjustment_basis(d, h)


def _rh_json(tmp_path, bars_by_symbol, name="b.json"):
    import json as _json
    doc = {"data": {"results": [
        {"symbol": s, "interval": "day", "bars": [
            {"begins_at": f"{d}T00:00:00Z", "close_price": f"{c:.6f}", "low_price": f"{lo:.6f}",
             **({"interpolated": True} if interp else {})}
            for d, c, lo, interp in bars]}
        for s, bars in bars_by_symbol.items()]}}
    p = tmp_path / name
    p.write_text(_json.dumps(doc))
    return p


def test_robinhood_long_parses_and_skips_interpolated(tmp_path):
    p = _rh_json(tmp_path, {"NVDA": [("2026-11-23", 100.0, 98.0, False), ("2026-11-24", 99.0, 97.0, True)]})
    df = data.robinhood_long([p])
    assert len(df) == 1 and df.loc[0, "close"] == df.loc[0, "adj_close"] == 100.0 and df.loc[0, "low"] == 98.0


def test_stitch_robinhood_scales_fills_and_refuses(tmp_path):
    past = _long(pd.bdate_range("2026-11-16", "2026-11-23"), close=100.0, factor=0.98)
    past.loc[past["date"] == pd.Timestamp("2026-11-20"), "close"] = np.nan        # broken vendor bar
    # the other vendor's basis is half (e.g. after a 2:1 split), fully adjusted
    rh = pd.DataFrame({"date": pd.bdate_range("2026-11-16", "2026-11-24"), "ticker": "NVDA",
                       "adj_close": 49.0, "close": 49.0, "low": 48.0})
    merged, rep = data.stitch_robinhood(past, rh, start_after="2026-11-23")
    m = merged.set_index("date")
    np.testing.assert_allclose(m.loc["2026-11-24", "adj_close"], 98.0)        # scaled to past basis
    np.testing.assert_allclose(m.loc["2026-11-24", "low"], 96.0)
    np.testing.assert_allclose(m.loc["2026-11-20", "close"], 98.0)            # broken bar filled
    assert rep["history_bars_filled"] == ["NVDA 2026-11-20"] and rep["new_sessions"] == ["2026-11-24"]
    bad = rh.copy()
    bad.loc[2, "adj_close"] = bad.loc[2, "close"] = 55.0                      # non-constant ratio
    with pytest.raises(ValueError, match="more than a constant"):
        data.stitch_robinhood(past, bad, start_after="2026-11-23")
    other = rh.assign(ticker="AMD")                                           # no overlap at all
    with pytest.raises(ValueError, match="AMD"):
        data.stitch_robinhood(past, pd.concat([rh, other]), start_after="2026-11-23")
