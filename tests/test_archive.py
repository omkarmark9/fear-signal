import numpy as np
import pandas as pd
import pytest

from fearsignal import archive, universe

SEEDS = {"AAA": 0, "BBB": 1, "CCC": 2}


@pytest.fixture
def arch(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(universe, "tickers", lambda: ["AAA", "BBB", "CCC"])
    return tmp_path / "archive"


def _series(t, days, seed=0, scale=1.0):
    rng = np.random.default_rng(seed + SEEDS[t])
    px = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(days)))) * scale
    return pd.DataFrame({"date": days, "ticker": t, "adj_close": px, "close": px, "low": px * 0.99})


def _pull(end, tickers=("AAA", "BBB", "CCC"), start="2026-11-02", seed=0, scale=None):
    days = pd.bdate_range(start, end)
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
    days = pd.bdate_range("2026-11-02", "2027-01-29")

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


def test_a_partial_bar_gives_way_to_an_archived_full_one(arch):
    days = pd.bdate_range("2026-11-02", "2027-01-29")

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


def test_a_withdrawn_holiday_bar_is_never_put_back(arch):
    hol = pd.Timestamp("2026-11-26")                               # Thanksgiving: no session
    no_hol = lambda p: p[p.date != hol].reset_index(drop=True)
    archive.update(no_hol(_pull("2026-11-25")), "live")
    bogus = no_hol(_pull("2026-11-27"))
    extra = bogus[bogus.ticker == "AAA"].iloc[[-1]].assign(date=hol)  # one name, one placeholder bar
    archive.update(pd.concat([bogus, extra], ignore_index=True), "live")
    assert hol in set(pd.read_parquet(arch / "live" / "AAA.parquet").date)
    clean = no_hol(_pull("2026-11-30"))                            # the vendor withdrew it
    merged, r = archive.merge(clean, "live")
    assert hol not in set(merged.date)
    archive.update(clean, "live")
    assert hol not in set(pd.read_parquet(arch / "live" / "AAA.parquet").date)
