"""Tests for Amendment A12: the cached-scan fallback when Nasdaq's earnings calendar cannot be fetched. No network.

  python -m research.edge.tests_a12_nasdaq_fallback
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd

from . import live, livedata

ROWS = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"],
                     "report_date": ["2026-11-21", "2026-11-25", "2027-01-20"],
                     "timing": ["am", "pm", None], "eps_forecast": ["$1", "$2", "$3"], "n_ests": [3, 4, 5],
                     "fiscal_quarter": ["Oct/2026"] * 3, "source": ["nasdaq"] * 3})


def _fail(*a, **k):
    raise RuntimeError("nasdaq calendar failed for 2026-11-23")


def _ok(*a, **k):
    return ROWS.assign(report_date=pd.to_datetime(ROWS["report_date"]))


def _run(files, now_ny, t0, scan=_fail):
    """Call live.nasdaq_calendar with a temporary RAW holding `files` (name -> rows), a fixed NY now and a fake scan."""
    tmp = Path(tempfile.mkdtemp())
    saved = (live.RAW, live.ny_now, livedata.scan_earnings, livedata.RAW)
    try:
        (tmp / "earnings_next").mkdir(parents=True)
        for name, df in files.items():
            if isinstance(df, str):
                (tmp / "earnings_next" / name).write_text(df)
            else:
                df.to_csv(tmp / "earnings_next" / name, index=False)
        live.RAW, livedata.RAW = tmp, tmp
        live.ny_now = lambda: pd.Timestamp(now_ny)
        livedata.scan_earnings = scan
        return live.nasdaq_calendar(["AAA", "BBB", "CCC"], pd.Timestamp(t0))
    finally:
        live.RAW, live.ny_now, livedata.scan_earnings, livedata.RAW = saved
        shutil.rmtree(tmp)


def test_uses_newest_recent_cache_and_drops_rows_before_start():
    # t0 2026-12-17 -> window from 2026-11-22; the morning scan (from 11-21) made 06:53 NY on 12-17 qualifies
    files = {"nasdaq_20261217T115315Z_from20261121.csv": ROWS,
             "nasdaq_20261216T124120Z_from20261120.csv": ROWS.iloc[:1]}
    df, name = _run(files, "2026-12-17 21:15", "2026-12-17")
    assert name == "fallback:nasdaq_20261217T115315Z_from20261121.csv", name
    assert list(df["ticker"]) == ["BBB", "CCC"], df          # the 11-21 row is before the window's start
    assert pd.api.types.is_datetime64_any_dtype(df["report_date"])


def test_next_morning_still_qualifies():
    # the 06:35 am run on 12-18 (origin 12-17) can use the 12-17 morning scan
    files = {"nasdaq_20261217T115315Z_from20261121.csv": ROWS}
    df, name = _run(files, "2026-12-18 06:36", "2026-12-17")
    assert name.startswith("fallback:"), name


def _raises(files, now_ny, t0):
    try:
        _run(files, now_ny, t0)
    except RuntimeError:
        return True
    return False


def test_monday_after_a_friday_outage_and_after_christmas():
    # Mon 12-21 06:36 am run (origin Fri 12-18, window from 11-23) can still use Thursday morning's scan
    df, name = _run({"nasdaq_20261217T115315Z_from20261121.csv": ROWS}, "2026-12-21 06:36", "2026-12-18")
    assert name == "fallback:nasdaq_20261217T115315Z_from20261121.csv", name
    # Mon 12-28 am run (origin Thu 12-24, window from 11-29) can use the scan made on 12-24
    df, name = _run({"nasdaq_20261224T115315Z_from20261128.csv": ROWS}, "2026-12-28 06:36", "2026-12-24")
    assert name.startswith("fallback:"), name


def test_boundaries_made_date_and_window_start():
    # tonight: today 2026-12-17 (NY), start 2026-11-22 (origin 2026-12-17)
    now, t0 = "2026-12-17 21:15", "2026-12-17"
    # made exactly today - 7 days (12-10, 06:53 NY) is accepted; today - 8 days is not
    assert not _raises({"nasdaq_20261210T115315Z_from20261121.csv": ROWS}, now, t0)
    assert _raises({"nasdaq_20261209T115315Z_from20261121.csv": ROWS}, now, t0)
    # a scan made late on 12-09 NY time (03:00 UTC on 12-10) is dated 12-09 in New York: refused
    assert _raises({"nasdaq_20261210T030000Z_from20261121.csv": ROWS}, now, t0)
    # window starting exactly start - 10 days (11-12) is accepted; start - 11 days and start + 1 day are not
    assert not _raises({"nasdaq_20261217T115315Z_from20261112.csv": ROWS}, now, t0)
    assert _raises({"nasdaq_20261217T115315Z_from20261111.csv": ROWS}, now, t0)
    assert _raises({"nasdaq_20261217T115315Z_from20261123.csv": ROWS}, now, t0)
    # a scan made after today (clock skew) is never used
    assert _raises({"nasdaq_20261219T115315Z_from20261121.csv": ROWS}, now, t0)


def test_unreadable_or_empty_newest_scan_is_skipped():
    files = {"nasdaq_20261217T115315Z_from20261121.csv": "\n",
             "nasdaq_20261216T124120Z_from20261120.csv": ROWS}
    df, name = _run(files, "2026-12-17 21:15", "2026-12-17")
    assert name == "fallback:nasdaq_20261216T124120Z_from20261120.csv", name
    assert list(df["ticker"]) == ["BBB", "CCC"], df
    # only bad files: the scan's failure is raised
    assert _raises({"nasdaq_20261217T115315Z_from20261121.csv": "\n"}, "2026-12-17 21:15", "2026-12-17")


def test_no_cache_raises_and_success_is_unchanged():
    try:
        _run({}, "2026-12-17 21:15", "2026-12-17")
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    # a working scan is saved and returned under its own name, never as a fallback
    df, name = _run({"nasdaq_20261217T115315Z_from20261121.csv": ROWS}, "2026-12-17 21:15", "2026-12-17", scan=_ok)
    assert name.startswith("nasdaq_") and name.endswith("_from20261122.csv"), name
    assert len(df) == 3


def test_same_day_cache_with_the_right_tag_wins_over_a_scan():
    files = {"nasdaq_20261218T020000Z_from20261122.csv": ROWS}   # 21:00 NY on 12-17
    df, name = _run(files, "2026-12-17 21:15", "2026-12-17")
    assert name == "nasdaq_20261218T020000Z_from20261122.csv", name


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok", k)
    print(f"{n} tests passed")
