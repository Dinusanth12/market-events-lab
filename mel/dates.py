"""Event dates that come from the calendar rather than from news."""
from __future__ import annotations

import datetime as dt

import pandas as pd


def thanksgiving(year: int) -> dt.date:
    """US Thanksgiving: the fourth Thursday of November."""
    d = dt.date(year, 11, 1)
    d += dt.timedelta(days=(3 - d.weekday()) % 7)
    return d + dt.timedelta(weeks=3)


def black_friday(year: int) -> dt.date:
    return thanksgiving(year) + dt.timedelta(days=1)


def cyber_monday(year: int) -> dt.date:
    return thanksgiving(year) + dt.timedelta(days=4)


def boxing_day(year: int) -> dt.date:
    return dt.date(year, 12, 26)


def first_on_or_after(index: pd.DatetimeIndex, day) -> int | None:
    """Position of the first trading day on or after `day` (None past the end of the data)."""
    i = int(index.searchsorted(pd.Timestamp(day)))
    return i if i < len(index) else None


def fridays(start: int, end: int, months: range = range(2, 11)) -> list[dt.date]:
    """Every Friday in the given months: the placebo pool for holiday-weekend studies."""
    out, d = [], dt.date(start, 1, 1)
    d += dt.timedelta(days=(4 - d.weekday()) % 7)
    while d.year <= end:
        if d.month in months:
            out.append(d)
        d += dt.timedelta(weeks=1)
    return out
