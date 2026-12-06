"""Pure calendar arithmetic helpers (no business-day logic here)."""

from __future__ import annotations

import calendar as _calendar
from datetime import date


_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    # table lookup: calendar.monthrange also computes a weekday we never need (hot path)
    if month == 2 and _calendar.isleap(year):
        return 29
    return _MONTH_DAYS[month - 1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_last_of_february(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def is_leap_year(year: int) -> bool:
    return _calendar.isleap(year)


def days_in_year(year: int) -> int:
    return 366 if is_leap_year(year) else 365


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    The day is clamped to the target month's length (Jan 31 + 1M = Feb 28/29).
    With ``end_of_month`` the result is always the last day of the target month;
    callers pass it only when the schedule anchor is itself a month end.
    """
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    last = days_in_month(year, month)
    return date(year, month, last if end_of_month else min(d.day, last))
