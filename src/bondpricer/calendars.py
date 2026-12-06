"""Business-day calendars and date-roll conventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = text.strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"F": "FOLLOWING", "MF": "MODIFIED_FOLLOWING", "P": "PRECEDING", "U": "UNADJUSTED",
                   "NONE": "UNADJUSTED"}
        try:
            return cls(aliases.get(key, key))
        except ValueError:
            raise ValueError(f"unknown business-day convention {text!r}") from None


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Saturday, Sunday

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        rolled = self._roll(d, +1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
            return self._roll(d, -1)
        return rolled

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d

    def _roll(self, d: date, step: int) -> date:
        for _ in range(366):  # a calendar with a full year of holidays is a data error
            d += timedelta(days=step)
            if self.is_business_day(d):
                return d
        raise ValueError(f"calendar {self.name!r} has no business day within a year of {d}")


NO_HOLIDAYS = HolidayCalendar("NONE", weekend=frozenset())
WEEKENDS_ONLY = HolidayCalendar("WEEKENDS")


class CalendarRegistry:
    """Named calendars; holiday lists can be loaded from market data."""

    def __init__(self) -> None:
        self._calendars: dict[str, HolidayCalendar] = {
            NO_HOLIDAYS.name: NO_HOLIDAYS,
            WEEKENDS_ONLY.name: WEEKENDS_ONLY,
        }

    def register(self, name: str, holidays: set[date]) -> None:
        self._calendars[name.upper()] = HolidayCalendar(name.upper(), frozenset(holidays))

    def get(self, name: str) -> HolidayCalendar:
        try:
            return self._calendars[name.strip().upper()]
        except KeyError:
            raise ValueError(f"unknown calendar {name!r}") from None
