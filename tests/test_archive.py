import numpy as np
import pandas as pd
import pytest

from fearsignal import archive, universe
from fearsignal.trading import calendar

SEEDS = {"AAA": 0, "BBB": 1, "CCC": 2}


def _sessions(start, end):
    days = pd.bdate_range(start, end)
    return days[calendar.scheduled(days)]


@pytest.fixture
def arch(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(universe, "tickers", lambda: ["AAA", "BBB", "CCC"])
    monkeypatch.setattr(archive, "_now", lambda: pd.Timestamp("2031-01-02 12:00", tz="UTC"))  # every bar is final
    return tmp_path / "archive"


def _series(t, days, seed=0, scale=1.0):
    rng = np.random.default_rng(seed + SEEDS[t])
    px = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(days)))) * scale
    return pd.DataFrame({"date": days, "ticker": t, "adj_close": px, "close": px, "low": px * 0.99})


def _pull(end, tickers=("AAA", "BBB", "CCC"), start="2026-11-02", seed=0, scale=None):
    days = _sessions(start, end)
    return pd.concat([_series(t, days, seed, (scale or {}).get(t, 1.0)) for t in tickers], ignore_index=True)


def test_a_purged_ticker_is_restored_from_the_archive(arch):
    archive.update(_pull("2027-01-29"), "live")
    later = _pull("2027-03-31", tickers=("AAA", "CCC"))          # BBB is no longer served
    rep = archive.update(later, "live")
    assert rep["absent"] == ["BBB"] and (arch / "live" / "BBB.parquet").exists()
    merged, r = archive.merge(later, "live")
    assert r["from_archive"] == {"BBB": "absent from the pull"}
    b = merged[merged.ticker == "BBB"]
    assert pd.Timestamp(b.date.max()) == pd.Timestamp("2027-01-29") and len(b) > 60
    assert set(merged.ticker) == {"AAA", "BBB", "CCC"}


def test_one_revised_bar_never_freezes_the_archive(arch):
    """19 archived bars and one revised close: the pull is the vendor's word, and the archive moves on."""
    archive.update(_pull("2026-11-27"), "live")
    nxt = _pull("2026-11-30")
    i = nxt.index[(nxt.ticker == "AAA") & (nxt.date == pd.Timestamp("2026-11-20"))][0]
    nxt.loc[i, ["adj_close", "close"]] *= 1.03                   # a corrected print
    rep = archive.update(nxt, "live")
    assert rep["kept"] == [] and rep["filled"] == {}
    merged, r = archive.merge(nxt, "live")
    assert r["from_archive"] == {} and merged is nxt
    stored = pd.read_parquet(arch / "live" / "AAA.parquet")
    assert pd.Timestamp(stored.date.max()) == pd.Timestamp("2026-11-30")          # not frozen
    assert archive.update(_pull("2026-12-15"), "live")["kept"] == []             # later pulls are taken too


def test_a_provisional_bar_gives_way_to_the_final_one(arch):
    p1 = _pull("2026-11-30")
    p1.loc[p1.date == pd.Timestamp("2026-11-30"), ["adj_close", "close", "low"]] *= 0.97   # a mid-session reading
    archive.update(p1, "live")
    p2 = _pull("2026-12-01")
    assert archive.update(p2, "live")["kept"] == []
    stored = pd.read_parquet(arch / "live" / "AAA.parquet").set_index("date")
    want = p2[p2.ticker == "AAA"].set_index("date")
    assert stored.loc[pd.Timestamp("2026-11-30"), "close"] == want.loc[pd.Timestamp("2026-11-30"), "close"]


def test_a_truncated_history_is_filled_back_on_the_pulls_basis(arch):
    archive.update(_pull("2027-01-29"), "live")
    # the vendor now serves AAA only from 2026-12-15, after a dividend (adj x 0.98) and a 2:1 split
    later = _pull("2027-02-26")
    a = later.ticker == "AAA"
    later.loc[a, "adj_close"] *= 0.98 * 0.5
    later.loc[a, ["close", "low"]] *= 0.5
    later = later[~(a & (later.date < pd.Timestamp("2026-12-15")))].reset_index(drop=True)
    rep = archive.update(later, "live")
    assert rep["kept"] == [] and "AAA" in rep["filled"]
    merged, r = archive.merge(later, "live")
    assert set(r["from_archive"]) == {"AAA"} and "filled" in r["from_archive"]["AAA"]
    stored = pd.read_parquet(arch / "live" / "AAA.parquet").set_index("date")
    orig = _pull("2027-01-29").query("ticker == 'AAA'").set_index("date")
    d = pd.Timestamp("2026-11-10")
    assert stored.loc[d, "adj_close"] == pytest.approx(orig.loc[d, "adj_close"] * 0.98 * 0.5)
    assert stored.loc[d, "close"] == pytest.approx(orig.loc[d, "close"] * 0.5)
    r = np.diff(np.log(stored["adj_close"].to_numpy()))
    assert np.abs(r).max() < 0.06                                   # no jump where the bases meet
    m = merged[merged.ticker == "AAA"].set_index("date")
    assert m.loc[d, "adj_close"] == pytest.approx(stored.loc[d, "adj_close"])


def test_trade_volume_moves_against_a_split(arch):
    days = _sessions("2026-11-02", "2027-01-29")

    def ohlcv(t="AAA", scale=1.0, vol=1e6):
        b = _series(t, days)
        return b.assign(open=b.close * scale, high=b.close * scale, close=b.close * scale, low=b.low * scale,
                        volume=vol)[["date", "open", "high", "low", "close", "adj_close", "volume", "ticker"]]
    others = pd.concat([ohlcv("BBB"), ohlcv("CCC")], ignore_index=True)      # they keep every session
    archive.update(pd.concat([ohlcv(), others], ignore_index=True), "trade")
    later = ohlcv(scale=0.5, vol=2e6)                              # a 2:1 split, and AAA truncated
    later["adj_close"] *= 0.5
    later = pd.concat([later[later.date >= pd.Timestamp("2026-12-01")], others], ignore_index=True)
    archive.update(later, "trade")
    stored = pd.read_parquet(arch / "trade" / "AAA.parquet").set_index("date")
    assert stored.loc[pd.Timestamp("2026-11-10"), "volume"] == pytest.approx(2e6)
    assert stored.loc[pd.Timestamp("2026-11-10"), "open"] == pytest.approx(
        ohlcv().set_index("date").loc[pd.Timestamp("2026-11-10"), "open"] * 0.5)


def test_a_replaced_history_is_never_merged(arch):
    archive.update(_pull("2027-01-29"), "live")
    other = _pull("2027-01-29", seed=99)                           # another company's history, same dates
    mixed = pd.concat([_pull("2027-01-29", tickers=("AAA", "BBB")), other[other.ticker == "CCC"]],
                      ignore_index=True)
    rep = archive.update(mixed, "live")
    assert rep["kept"] == ["CCC"]
    merged, r = archive.merge(mixed, "live")
    assert set(r["from_archive"]) == {"CCC"} and "history replaced" in r["from_archive"]["CCC"]
    pd.testing.assert_series_equal(merged[merged.ticker == "CCC"]["close"].reset_index(drop=True),
                                   _pull("2027-01-29").query("ticker == 'CCC'")["close"].reset_index(drop=True))


def test_a_reused_symbol_with_no_shared_date_is_kept_out(arch):
    archive.update(_pull("2027-01-29"), "live")
    newco = _pull("2027-06-30", start="2027-04-01", tickers=("CCC",), seed=50)   # listed after the old one ended
    later = pd.concat([_pull("2027-06-30", tickers=("AAA", "BBB")), newco], ignore_index=True)
    rep = archive.update(later, "live")
    assert rep["kept"] == ["CCC"]
    stored = pd.read_parquet(arch / "live" / "CCC.parquet")
    assert pd.Timestamp(stored.date.max()) == pd.Timestamp("2027-01-29")


def test_merge_without_an_archive_is_the_identity(arch):
    p = _pull("2027-01-29")
    out, r = archive.merge(p, "trade")
    assert out is p and r == {"from_archive": {}}


def test_writes_are_atomic(arch):
    archive.update(_pull("2027-01-29"), "live")
    assert sorted(f.suffix for f in (arch / "live").iterdir()) == [".jsonl"] + [".parquet"] * 3


def test_a_dividend_revision_is_the_same_company(arch):
    """The vendor drops or revises dividend adjustments: raw closes do not move, so nothing is replaced."""
    archive.update(_pull("2027-01-29"), "live")
    rev = _pull("2027-02-05")
    a = rev.ticker == "AAA"
    rev.loc[a & (rev.date < pd.Timestamp("2026-12-15")), "adj_close"] *= 0.99   # a revised dividend, ex 12-15
    rev.loc[rev.ticker == "BBB", "adj_close"] = rev.loc[rev.ticker == "BBB", "close"] * 1.0   # adjustment dropped
    rep = archive.update(rev, "live")
    assert rep["kept"] == []
    merged, r = archive.merge(rev, "live")
    assert r["from_archive"] == {} and merged is rev


def test_one_or_two_shared_dates_are_not_enough(arch):
    archive.update(_pull("2027-01-29"), "live")
    newco = _pull("2027-06-30", start="2027-01-28", tickers=("CCC",), seed=50)    # shares 2 dates
    later = pd.concat([_pull("2027-06-30", tickers=("AAA", "BBB")), newco], ignore_index=True)
    assert archive.update(later, "live")["kept"] == ["CCC"]


def _ohlcv_pull(days, tickers=("AAA", "BBB", "CCC")):
    def one(t):
        b = _series(t, days)
        return b.assign(open=b.close, high=b.close, volume=1e6)[["date", "open", "high", "low", "close", "adj_close",
                                                                 "volume", "ticker"]]
    return pd.concat([one(t) for t in tickers], ignore_index=True)


def test_a_partial_bar_gives_way_to_an_archived_full_one(arch):
    days = _sessions("2026-11-02", "2027-01-29")

    def ohlcv(t):
        b = _series(t, days)
        return b.assign(open=b.close, high=b.close, volume=1e6)[["date", "open", "high", "low", "close", "adj_close",
                                                                 "volume", "ticker"]]
    full = pd.concat([ohlcv(t) for t in ("AAA", "BBB", "CCC")], ignore_index=True)
    archive.update(full, "trade")
    part = full.copy()
    hole = (part.ticker == "AAA") & part.date.isin(days[10:20])
    part.loc[hole, ["open", "high", "low", "close"]] = np.nan        # adjusted close kept, the rest blank
    merged, r = archive.merge(part, "trade")
    assert "AAA" in r["from_archive"]
    m = merged[(merged.ticker == "AAA") & merged.date.isin(days[10:20])]
    assert m["open"].notna().all() and len(m) == 10


def test_a_final_bar_without_a_high_or_low_is_used_as_served(arch):
    """The trading model reads no high or low: a final bar lacking them is the pull's, not the archive's
    (round 5: an archived provisional bar must never replace it)."""
    days = _sessions("2026-11-02", "2027-01-29")
    full = _ohlcv_pull(days)
    archive.update(full, "trade")
    part = full.copy()
    d = days[12]
    i = part.index[(part.ticker == "AAA") & (part.date == d)][0]
    part.loc[i, ["high", "low"]] = np.nan
    part.loc[i, "close"] *= 1.01
    part.loc[i, "adj_close"] *= 1.01
    merged, r = archive.merge(part, "trade")
    assert r["from_archive"] == {} and merged is part


def test_a_holiday_bar_is_never_archived_and_an_old_one_is_purged(arch):
    """Round 5: a placeholder on a day the exchange is closed is not archived, whatever the number of
    names that carry it; one already archived is purged, and the dates are logged."""
    hol = pd.Timestamp("2026-11-26")                               # Thanksgiving: no session
    base = _pull("2026-11-25")
    ph = base.groupby("ticker").tail(1).assign(date=hol)          # every name carries a placeholder
    rep = archive.update(pd.concat([base, ph], ignore_index=True), "live")
    assert rep["held_back"] == ["2026-11-26"]
    for tk in ("AAA", "BBB", "CCC"):
        assert hol not in set(pd.read_parquet(arch / "live" / f"{tk}.parquet").date)
    # an archive that already holds such a bar for every name (an older version stored it)
    for tk in ("AAA", "BBB", "CCC"):
        f = arch / "live" / f"{tk}.parquet"
        old = pd.read_parquet(f)
        pd.concat([old, old.tail(1).assign(date=hol)], ignore_index=True).to_parquet(f, index=False)
    clean = _pull("2026-11-30")
    merged, r = archive.merge(clean, "live")
    assert hol not in set(merged.date) and merged is clean
    rep = archive.update(clean, "live")
    assert rep["purged"] == {"AAA": 1, "BBB": 1, "CCC": 1}
    assert all(hol not in set(pd.read_parquet(arch / "live" / f"{tk}.parquet").date) for tk in ("AAA", "BBB", "CCC"))
    log = [__import__("json").loads(x) for x in (arch / "live" / "log.jsonl").read_text().splitlines()]
    assert any(x.get("ticker") == "AAA" and x.get("purged") == ["2026-11-26"] for x in log)


def test_a_vendor_wide_gap_on_a_session_is_still_filled(arch):
    archive.update(_pull("2026-12-15"), "live")
    gap = pd.Timestamp("2026-12-09")
    p = _pull("2026-12-31")
    p = p[p.date != gap].reset_index(drop=True)                     # the vendor drops a session for every name
    merged, r = archive.merge(p, "live")
    assert set(r["from_archive"]) == {"AAA", "BBB", "CCC"}
    assert (merged.date == gap).sum() == 3


def test_a_placeholder_on_an_unscheduled_closure_is_left_out_by_the_read_and_can_be_dropped(arch):
    shut = pd.Timestamp("2027-06-08")                              # a scheduled session the exchange did not hold
    p = _pull("2027-06-30")
    ph = p[p.date == pd.Timestamp("2027-06-07")].assign(date=shut)
    base = pd.concat([p[p.date != shut], ph], ignore_index=True)   # every name: a flat bar on the closure
    archive.update(base, "live")
    clean = _pull("2027-07-15")
    clean = clean[clean.date != shut].reset_index(drop=True)       # the vendor withdrew it
    merged, _ = archive.merge(clean, "live")
    assert (merged.date == shut).sum() == 3                       # indistinguishable from a vendor-wide gap ...
    merged, r = archive.merge(clean, "live", closed=[shut])
    assert (merged.date == shut).sum() == 0 and merged is clean    # ... unless the read declares the closure
    out = archive.drop_dates([shut], "NYSE closed 2027-06-08 (test)", kinds=("live",))
    assert out == {"live": 3}
    merged, r = archive.merge(clean, "live")
    assert (merged.date == shut).sum() == 0
    log = [__import__("json").loads(x) for x in (arch / "live" / "log.jsonl").read_text().splitlines()]
    assert log[-1]["action"] == "dates dropped by hand" and log[-1]["reason"].startswith("NYSE closed")
    with pytest.raises(ValueError):
        archive.drop_dates([shut], " ")


def test_nothing_is_served_after_the_pulls_last_session_and_nothing_there_is_purged(arch):
    """Round 5: a shorter pull neither serves later archived bars (the caches must end where the pulls
    end) nor purges them (it did not ask for those dates), even for a name it no longer serves."""
    archive.update(_pull("2026-12-15"), "live")
    short = _pull("2026-12-10", tickers=("AAA", "BBB"))           # an earlier end; CCC absent
    merged, r = archive.merge(short, "live")
    assert pd.Timestamp(merged.date.max()) == pd.Timestamp("2026-12-10")
    assert pd.Timestamp(merged[merged.ticker == "CCC"].date.max()) == pd.Timestamp("2026-12-10")
    rep = archive.update(short, "live")
    assert rep["purged"] == {}
    for tk in ("AAA", "BBB", "CCC"):
        assert pd.Timestamp(pd.read_parquet(arch / "live" / f"{tk}.parquet").date.max()) == pd.Timestamp("2026-12-15")


def test_a_provisional_bar_is_never_archived(arch):
    """A pull made before a session's close plus 30 minutes carries a mid-session bar: the pull is served
    as it is, but the archive does not store the bar, so a later shorter pull cannot serve it."""
    p = _pull("2026-11-30")
    p.loc[p.date == pd.Timestamp("2026-11-30"), ["adj_close", "close", "low"]] *= 0.97   # 15:00 New York
    rep = archive.update(p, "live", pulled_utc=pd.Timestamp("2026-11-30 20:00", tz="UTC"))
    assert rep["held_back"] == ["2026-11-30"]
    assert pd.Timestamp(pd.read_parquet(arch / "live" / "AAA.parquet").date.max()) == pd.Timestamp("2026-11-27")
    after = _pull("2026-11-27")                                   # an after-close refresh that ends a day early
    merged, r = archive.merge(after, "live")
    assert merged is after and pd.Timestamp(merged.date.max()) == pd.Timestamp("2026-11-27")
    rep = archive.update(_pull("2026-11-30"), "live", pulled_utc=pd.Timestamp("2026-11-30 21:31", tz="UTC"))
    assert rep["held_back"] == []


def _rev_pull(end, ticker="AAA", ex="2026-12-15", mult=0.99, start="2026-11-02"):
    p = _pull(end, start=start)
    a = p.ticker == ticker
    p.loc[a & (p.date < pd.Timestamp(ex)), "adj_close"] *= mult
    return p


def test_fills_take_the_dividend_factor_of_their_own_side_of_a_revised_ex_date(arch):
    """Round 5: the archive knew the dividend (its own adj/close factor steps at the ex-date), the vendor
    revised it, and the pull lacks the bars around the ex-date. Each fill takes its own side's factor."""
    ex = pd.Timestamp("2026-12-15")
    old = _pull("2027-01-29")
    a = old.ticker == "AAA"
    old.loc[a & (old.date < ex), "adj_close"] *= 0.99              # the dividend as first recorded
    archive.update(old, "live")
    new = _pull("2027-02-26")
    a = new.ticker == "AAA"
    new.loc[a & (new.date < ex), "adj_close"] *= 0.985             # revised
    hole = a & new.date.isin(_sessions("2026-12-10", "2026-12-18"))
    truth = new[hole].set_index("date")["adj_close"]
    new = new[~hole].reset_index(drop=True)
    merged, r = archive.merge(new, "live")
    m = merged[merged.ticker == "AAA"].set_index("date")["adj_close"]
    np.testing.assert_allclose(m.loc[truth.index].to_numpy(), truth.to_numpy(), rtol=1e-9)


def test_fills_before_the_first_shared_date_take_the_first_run(arch):
    """Round 5: the pull lacks a name's first days and a dividend revised ex among the next shared dates;
    the fills take the factor before the step, so the alignment sees one step, not two."""
    ex = pd.Timestamp("2026-11-06")
    old = _pull("2026-11-27")
    archive.update(old, "live")
    new = _pull("2026-12-04")
    a = new.ticker == "AAA"
    new.loc[a & (new.date < ex), "adj_close"] *= 0.995             # a dividend the vendor now records, ex 11-06
    hole = a & new.date.isin(_sessions("2026-11-02", "2026-11-04"))
    truth = new[hole].set_index("date")["adj_close"]
    new = new[~hole].reset_index(drop=True)
    merged, _ = archive.merge(new, "live")
    m = merged[merged.ticker == "AAA"].set_index("date")["adj_close"]
    np.testing.assert_allclose(m.loc[truth.index].to_numpy(), truth.to_numpy(), rtol=1e-9)


def test_a_corrected_shared_bar_is_not_a_dividend_step(arch):
    archive.update(_pull("2027-01-29"), "live")
    new = _pull("2027-02-26")
    a = new.ticker == "AAA"
    i = new.index[a & (new.date == pd.Timestamp("2026-12-11"))][0]
    new.loc[i, ["adj_close", "close"]] *= 1.01                     # a corrected print next to the gap
    hole = a & new.date.isin(_sessions("2026-12-14", "2026-12-16"))
    truth = _pull("2027-02-26")[hole.to_numpy()].set_index("date")["adj_close"]
    new = new[~hole].reset_index(drop=True)
    merged, _ = archive.merge(new, "live")
    m = merged[merged.ticker == "AAA"].set_index("date")["adj_close"]
    np.testing.assert_allclose(m.loc[truth.index].to_numpy(), truth.to_numpy(), rtol=1e-9)



def test_a_corrected_edge_bar_does_not_set_the_fills_factor(arch):
    """Round 6: the pull's last served bar for a name was corrected and its later bars are missing; the
    corrected print moved the raw close, so it is no dividend step, and the fills keep the factor."""
    archive.update(_pull("2027-01-29"), "live")
    new = _pull("2027-02-26")
    a = new.ticker == "AAA"
    new.loc[a & (new.date < pd.Timestamp("2026-12-15")), "adj_close"] *= 0.995        # a dividend now recorded
    truth = new[a & (new.date > pd.Timestamp("2027-01-15")) & (new.date <= pd.Timestamp("2027-01-29"))]
    new = new[~(a & (new.date > pd.Timestamp("2027-01-15")))].reset_index(drop=True)
    i = new.index[(new.ticker == "AAA") & (new.date == pd.Timestamp("2027-01-15"))][0]
    new.loc[i, ["adj_close", "close", "low"]] *= 1.01                                 # its last bar, corrected
    merged, _ = archive.merge(new, "live")
    m = merged[merged.ticker == "AAA"].set_index("date")
    want = truth.set_index("date")
    np.testing.assert_allclose(m.loc[want.index, "adj_close"].to_numpy(), want["adj_close"].to_numpy(), rtol=1e-9)


def test_departures_do_not_make_a_vendor_wide_gap_a_non_session(arch, monkeypatch):
    """Round 6: the vendor-wide clause counts the names the archive held just before a date, so names
    that left the market cannot keep a session the vendor dropped for everyone from being filled."""
    names = [f"N{i:02d}" for i in range(20)]
    monkeypatch.setattr(universe, "tickers", lambda: names)
    for i, t in enumerate(names):
        SEEDS.setdefault(t, 10 + i)
    days = _sessions("2026-11-02", "2026-12-31")
    full = pd.concat([_series(t, days if i >= 4 else days[days < pd.Timestamp("2026-12-01")])
                      for i, t in enumerate(names)], ignore_index=True)          # 4 of 20 names left on 11-30
    archive.update(full, "live")
    gap = pd.Timestamp("2026-12-15")
    p = full[full.date != gap].reset_index(drop=True)                            # the vendor drops a session for all
    merged, r = archive.merge(p, "live")
    assert (merged.date == gap).sum() == 16                                     # 16 of 20 = 80%, of the 16 alive = 100%


def test_merge_reports_sessions_served_only_from_the_archive(arch):
    archive.update(_pull("2026-12-15"), "live")
    gap = pd.Timestamp("2026-12-09")
    p = _pull("2026-12-31")
    p = p[p.date != gap].reset_index(drop=True)
    merged, r = archive.merge(p, "live")
    assert r["archive_only_sessions"] == ["2026-12-09"]
    assert "archive_only_sessions" not in archive.merge(_pull("2026-12-31"), "live")[1]
