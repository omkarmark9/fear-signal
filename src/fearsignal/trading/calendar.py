"""NYSE sessions: full-day closures, closing times, and sessions after the last bar.

Past sessions come from the price index. Future ones are weekdays minus the
exchange's full-day closures. Early closes are still sessions.

``NYSE_HOLIDAYS`` lists every weekday the exchange did not or will not open, 2023-2028:
- 2026-2028: NYSE's published schedule (nyse.com/markets/hours-calendars, checked 2026-11-28);
- 2023-2025: the published holidays plus the 2025-01-09 national day of mourning. These are
  exactly the weekdays on which the vendor's 2023-2025 history has no bar.
The archive (archive.py) uses the table to tell a session from a day the exchange was closed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NYSE_HOLIDAYS = pd.to_datetime([
    # 2023 (from 2023-01-02, New Year's Day observed)
    "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29", "2023-06-19",
    "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25",
    # 2024
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19",
    "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    # 2025 (2025-01-09: the national day of mourning, an unscheduled closure)
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
    "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    # 2028 (New Year's Day falls on a Saturday and is not observed)
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19",
    "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
])
TABLES_FROM = pd.Timestamp("2023-01-02")    # the closure and early-close tables start here
SETTLE = pd.Timedelta(minutes=30)           # a session's daily bars are final this long after its close


def scheduled(dates) -> np.ndarray:
    """True where a date is a weekday the exchange opens on (not in NYSE_HOLIDAYS).

    Before TABLES_FROM or after the tables end, only the weekday rule applies."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    return np.asarray((d.day_of_week < 5) & ~d.isin(NYSE_HOLIDAYS), bool)


def close_utc(dates) -> pd.DatetimeIndex:
    """Each date's NYSE close in UTC: 16:00 New York, 13:00 on an early-close day."""
    from ..forecast import HALF_DAYS
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if d.tz is not None:
        d = d.tz_localize(None)
    hours = np.where(d.isin(HALF_DAYS), 13, 16)
    local = (d + pd.to_timedelta(hours, unit="h")).tz_localize("America/New_York")
    return local.tz_convert("UTC")


def final(dates, when) -> np.ndarray:
    """True where a date's bars were final at ``when`` (UTC): its close plus SETTLE had passed."""
    t = pd.Timestamp(when)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return np.asarray(close_utc(dates) + SETTLE <= t, bool)


def end_exclusive_now(now=None) -> str:
    """The first date a refresh must NOT include: the day after the latest session whose bars
    are final. Before today's close plus SETTLE that is today (New York), so a session in
    progress is never pulled; after it, tomorrow."""
    t = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    today = t.tz_convert("America/New_York").tz_localize(None).normalize()
    done = bool(scheduled([today])[0] and final([today], t)[0])
    return str((today + pd.Timedelta(days=1 if done else 0)).date())


def sessions(known: pd.DatetimeIndex, n_future: int = 80) -> pd.DatetimeIndex:
    """Known sessions followed by the next ``n_future`` exchange sessions.

    Refuses to extend past the end of the holiday and early-close tables, because a
    session there could be mis-dated or a half-day could go unflagged."""
    from ..forecast import HALF_DAYS_COVER_THROUGH
    last = known[-1]
    days = pd.bdate_range(last + pd.Timedelta(days=1), periods=n_future * 2)
    fut = days[~days.isin(NYSE_HOLIDAYS)][:n_future]
    if len(fut) and fut[-1] > min(HALF_DAYS_COVER_THROUGH, NYSE_HOLIDAYS.max() + pd.offsets.YearEnd(0)):
        raise ValueError("the NYSE holiday / early-close tables do not cover these sessions; extend them")
    return known.append(fut)


def offset(cal: pd.DatetimeIndex, day: pd.Timestamp, k: int) -> pd.Timestamp:
    """The session k sessions after ``day`` on calendar ``cal``."""
    i = int(cal.get_loc(pd.Timestamp(day)))
    return cal[i + k]
