"""Coupon schedule generation.

Dates are generated *backwards from maturity* (the market convention), each one
computed directly as ``maturity - k * step`` rather than by repeated stepping,
so a 31st-of-month anchor never drifts to the 28th after passing February.
Accrual dates stay unadjusted; only payment dates are rolled to business days.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .calendars import BusinessDayConvention, HolidayCalendar
from .dates import add_months, is_month_end
from .errors import TermSheetError


@dataclass(frozen=True, slots=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool


def generate_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    *,
    first_coupon: date | None = None,
    end_of_month: bool = True,
    calendar: HolidayCalendar,
    convention: BusinessDayConvention,
) -> tuple[Period, ...]:
    if maturity <= issue:
        raise TermSheetError(f"maturity {maturity} must be after issue {issue}")
    pay = lambda d: calendar.adjust(d, convention)  # noqa: E731

    if frequency == 0:  # zero-coupon: one accrual period, issue -> maturity
        return (Period(issue, maturity, pay(maturity), False),)

    step = 12 // frequency
    eom = end_of_month and is_month_end(maturity)
    stop = first_coupon if first_coupon is not None else issue
    if first_coupon is not None and not (issue < first_coupon <= maturity):
        raise TermSheetError("first_coupon_date must lie in (issue_date, maturity_date]")

    # grid holds maturity and every regular date strictly after ``stop``
    grid = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, eom)
        if d <= stop:
            break
        grid.append(d)
        k += 1
        if k > 12 * 200:  # 200-year guard against malformed input
            raise TermSheetError("schedule longer than 200 years")
    if first_coupon is not None:
        if first_coupon != maturity:
            if d != first_coupon:
                raise TermSheetError(
                    f"first_coupon_date {first_coupon} is not on the regular grid rolled back from "
                    f"maturity {maturity} (nearest grid date {d})"
                )
            grid.append(first_coupon)
        # issue -> first_coupon is regular only if it is exactly one step long
        first_regular = add_months(first_coupon, -step, eom) == issue
    else:
        first_regular = d == issue
    grid.append(issue)
    grid.reverse()  # issue, c1, c2, ..., maturity

    periods = []
    for i in range(len(grid) - 1):
        start, end = grid[i], grid[i + 1]
        stub = i == 0 and not first_regular
        periods.append(Period(start, end, pay(end), stub))
    return tuple(periods)
