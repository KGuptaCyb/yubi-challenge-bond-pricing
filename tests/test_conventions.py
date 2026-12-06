"""Day counts, calendars and schedules: unit tests, edge cases, QuantLib parity."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondpricer.calendars import BusinessDayConvention as BDC
from bondpricer.calendars import CalendarRegistry, HolidayCalendar
from bondpricer.dates import add_months
from bondpricer.daycount import (ISDA_DENOMINATOR, DayCount, days_30_360_us, isda_numerator,
                                 year_fraction)
from bondpricer.errors import TermSheetError

from .conftest import make_bond
from .ql_oracle import qdate

QL_DC = {
    DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),
    DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
    DayCount.ACT_360: ql.Actual360(),
    DayCount.ACT_365F: ql.Actual365Fixed(),
    DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
}

dates = st.dates(date(1990, 1, 1), date(2080, 12, 31))
month_ends = st.builds(lambda d: add_months(d, 0, True), dates)


# ------------------------------------------------------------------ day counts
@given(st.sampled_from(list(QL_DC)), st.one_of(dates, month_ends), st.one_of(dates, month_ends))
def test_day_count_matches_quantlib(dc, d1, d2):
    # ours is the correctly rounded exact rational; QuantLib sums floats over years (~1e-15 drift)
    d1, d2 = min(d1, d2), max(d1, d2)
    assert float(year_fraction(dc, d1, d2)) == pytest.approx(QL_DC[dc].yearFraction(qdate(d1), qdate(d2)),
                                                             abs=1e-13)


@pytest.mark.parametrize("d1,d2,expected", [
    (date(2008, 2, 15), date(2008, 5, 15), 90),
    (date(2007, 2, 28), date(2007, 3, 31), 30),  # last-of-Feb start counts as day 30
    (date(2008, 2, 29), date(2009, 2, 28), 360),  # both last-of-Feb
    (date(2010, 1, 31), date(2010, 3, 31), 60),
    (date(2010, 1, 30), date(2010, 3, 31), 60),
    (date(2010, 1, 29), date(2010, 3, 31), 62),  # D2=31 kept when D1 < 30
])
def test_30_360_us_rules(d1, d2, expected):
    assert days_30_360_us(d1, d2) == expected


@given(dates, dates)
def test_isda_integer_form_is_exact(d1, d2):
    d1, d2 = min(d1, d2), max(d1, d2)
    assert Fraction(isda_numerator(d1, d2), ISDA_DENOMINATOR) == year_fraction(DayCount.ACT_ACT_ISDA, d1, d2)


def test_icma_regular_period_is_exactly_one_over_f():
    # Feb-28 coupon of a bond paying on the 30th: the notional period must start Nov-30, not Nov-28
    yf = year_fraction(DayCount.ACT_ACT_ICMA, date(2015, 11, 30), date(2016, 2, 29),
                       anchor=date(2034, 5, 30), frequency=4, end_of_month=False)
    assert yf == Fraction(1, 4)


def test_icma_short_stub_by_hand():
    # one-period bond: issue 2017-05-18, maturity 2018-03-11, annual. Notional period
    # 2017-03-11..2018-03-11 has 365 days; the stub has 297. (QuantLib's schedule-based
    # ISMA counter cannot infer the notional period from a 2-date schedule; we follow Rule 251.)
    yf = year_fraction(DayCount.ACT_ACT_ICMA, date(2017, 5, 18), date(2018, 3, 11),
                       anchor=date(2018, 3, 11), frequency=1)
    assert yf == Fraction(297, 365)


def test_icma_long_stub_splits_across_notional_periods():
    # semiannual, anchor Jun-30: notional periods Jun30-Dec31 (184d) and Dec31-Jun30 (181d, 2027)
    yf = year_fraction(DayCount.ACT_ACT_ICMA, date(2026, 8, 10), date(2027, 6, 30),
                       anchor=date(2033, 12, 31), frequency=2, end_of_month=True)
    assert yf == Fraction(143, 2 * 184) + Fraction(181, 2 * 181)


def test_icma_needs_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2020, 1, 1), date(2020, 6, 1))


@pytest.mark.parametrize("text,dc", [("act/365", DayCount.ACT_365F), ("30/360", DayCount.THIRTY_360_US),
                                     ("ACT/ACT", DayCount.ACT_ACT_ICMA), ("act/act-isda", DayCount.ACT_ACT_ISDA)])
def test_day_count_aliases(text, dc):
    assert DayCount.parse(text) is dc


def test_unknown_day_count_rejected():
    with pytest.raises(ValueError):
        DayCount.parse("BUS/252")


# ------------------------------------------------------------------ calendars
CAL = HolidayCalendar("X", frozenset({date(2026, 12, 7), date(2026, 12, 31)}))


@pytest.mark.parametrize("d,conv,expected", [
    (date(2026, 12, 5), BDC.FOLLOWING, date(2026, 12, 8)),  # Sat -> Sun -> Mon holiday -> Tue
    (date(2026, 12, 5), BDC.PRECEDING, date(2026, 12, 4)),
    (date(2027, 1, 31), BDC.MODIFIED_FOLLOWING, date(2027, 1, 29)),  # would cross into Feb
    (date(2027, 1, 31), BDC.FOLLOWING, date(2027, 2, 1)),
    (date(2026, 12, 5), BDC.UNADJUSTED, date(2026, 12, 5)),
])
def test_business_day_adjustment(d, conv, expected):
    assert CAL.adjust(d, conv) == expected


def test_add_business_days_skips_weekends_and_holidays():
    assert CAL.add_business_days(date(2026, 12, 4), 1) == date(2026, 12, 8)
    assert CAL.add_business_days(date(2026, 12, 4), 0) == date(2026, 12, 4)


def test_calendar_registry():
    reg = CalendarRegistry()
    reg.register("demo", {date(2026, 1, 1)})
    assert not reg.get("DEMO").is_business_day(date(2026, 1, 1))
    with pytest.raises(ValueError):
        reg.get("nope")


# ------------------------------------------------------------------ schedules
def test_regular_semiannual_schedule():
    b = make_bond(issue=date(2020, 1, 15), maturity=date(2022, 1, 15))
    assert [p.accrual_end for p in b.schedule] == [date(2020, 7, 15), date(2021, 1, 15), date(2021, 7, 15),
                                                   date(2022, 1, 15)]
    assert not any(p.is_stub for p in b.schedule)


def test_end_of_month_anchor_does_not_drift():
    b = make_bond(issue=date(2028, 3, 31), maturity=date(2030, 3, 31), eom=True)
    assert [p.accrual_end for p in b.schedule] == [date(2028, 9, 30), date(2029, 3, 31), date(2029, 9, 30),
                                                   date(2030, 3, 31)]


def test_february_maturity_end_of_month():
    b = make_bond(issue=date(2027, 2, 28), maturity=date(2029, 2, 28), eom=True)
    assert b.schedule[0].accrual_end == date(2027, 8, 31)
    b2 = make_bond(issue=date(2027, 2, 28), maturity=date(2029, 2, 28), eom=False)
    assert b2.schedule[0].accrual_end == date(2027, 8, 28)


def test_short_first_stub():
    b = make_bond(issue=date(2026, 1, 20), maturity=date(2027, 6, 30))
    assert b.schedule[0].accrual_start == date(2026, 1, 20)
    assert b.schedule[0].accrual_end == date(2026, 6, 30)
    assert b.schedule[0].is_stub and not b.schedule[1].is_stub


def test_long_first_stub():
    b = make_bond(issue=date(2026, 8, 10), maturity=date(2033, 12, 31), first=date(2027, 6, 30))
    assert (b.schedule[0].accrual_start, b.schedule[0].accrual_end) == (date(2026, 8, 10), date(2027, 6, 30))
    assert b.schedule[0].is_stub


def test_off_grid_first_coupon_rejected():
    with pytest.raises(TermSheetError):
        make_bond(issue=date(2025, 1, 10), maturity=date(2030, 1, 10), first=date(2025, 5, 1))


def test_payment_dates_adjusted_accrual_dates_not():
    cal = HolidayCalendar("W")
    b = make_bond(issue=date(2025, 3, 15), maturity=date(2027, 3, 15), calendar=cal, bdc=BDC.FOLLOWING)
    p = [p for p in b.schedule if p.accrual_end == date(2026, 3, 15)][0]  # a Sunday
    assert p.payment_date == date(2026, 3, 16)


def test_zero_coupon_single_period():
    b = make_bond(coupon="0", freq=0)
    assert len(b.schedule) == 1


@pytest.mark.parametrize("kwargs", [
    dict(maturity=date(2019, 1, 1)),
    dict(freq=3),
    dict(coupon="-0.01"),
    dict(coupon="0.05", freq=0),
    dict(redemption="0"),
])
def test_invalid_term_sheets_rejected(kwargs):
    with pytest.raises(TermSheetError):
        make_bond(**kwargs)


@given(dates, st.integers(-600, 600), st.booleans())
def test_add_months_round_trip_bounds(d, n, eom):
    r = add_months(d, n, eom)
    assert (r.year * 12 + r.month) - (d.year * 12 + d.month) == n
    assert abs((r - d).days - n * 30.44) < 6 + abs(n) * 0.6 + 31 * eom
    assert r - timedelta(days=0) == r
