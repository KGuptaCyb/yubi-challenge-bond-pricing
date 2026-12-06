"""Shared fixtures and Hypothesis strategies.

Hypothesis runs derandomised (fixed seed) so the suite is reproducible: the
same commit always runs the same examples.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bondpricer.bond import Bond
from bondpricer.calendars import NO_HOLIDAYS, WEEKENDS_ONLY, BusinessDayConvention
from bondpricer.dates import add_months
from bondpricer.daycount import DayCount
from bondpricer.errors import TermSheetError

settings.register_profile(
    "ci", derandomize=True, deadline=None, max_examples=150,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
settings.load_profile("ci")


@st.composite
def bonds(draw, day_counts=tuple(DayCount), frequencies=(0, 1, 2, 4, 12), unadjusted=False,
          allow_first_coupon=True):
    freq = draw(st.sampled_from(frequencies))
    issue = draw(st.dates(date(1995, 1, 1), date(2045, 12, 31)))
    months = draw(st.integers(1, 480))
    maturity = add_months(issue, months) + timedelta(days=draw(st.integers(-20, 20)))
    if draw(st.booleans()):
        maturity = add_months(maturity, 0, end_of_month=True)
    if maturity <= issue + timedelta(days=5):
        maturity = issue + timedelta(days=30)
    first = None
    if freq and allow_first_coupon and draw(st.integers(0, 4)) == 0:
        step = 12 // freq
        k = draw(st.integers(1, max(1, months // step)))
        cand = add_months(maturity, -k * step, draw(st.booleans()))
        if issue < cand < maturity:
            first = cand
    coupon = Decimal(0) if freq == 0 else Decimal(draw(st.integers(0, 2000))) / Decimal(10000)
    try:
        return Bond(
            bond_id="B", coupon_rate=coupon, frequency=freq, issue_date=issue, maturity_date=maturity,
            day_count=draw(st.sampled_from(day_counts)), first_coupon_date=first,
            end_of_month=draw(st.booleans()), settlement_days=draw(st.integers(0, 2)),
            calendar=NO_HOLIDAYS if unadjusted else WEEKENDS_ONLY,
            business_day_convention=(BusinessDayConvention.UNADJUSTED if unadjusted
                                     else draw(st.sampled_from(list(BusinessDayConvention)))),
            redemption=Decimal(100),
        )
    except TermSheetError:
        from hypothesis import reject
        reject()


@st.composite
def bond_and_settlement(draw, **kw):
    b = draw(bonds(**kw))
    days = (b.maturity_date - b.issue_date).days
    settle = b.issue_date + timedelta(days=draw(st.integers(0, days - 1)))
    return b, settle


yields = st.floats(min_value=-0.02, max_value=0.30, allow_nan=False, allow_infinity=False)


def make_bond(coupon="0.05", freq=2, issue=date(2020, 1, 15), maturity=date(2030, 1, 15),
              dc=DayCount.THIRTY_360_US, first=None, eom=True, redemption="100", calendar=NO_HOLIDAYS,
              bdc=BusinessDayConvention.UNADJUSTED, bond_id="T", settlement_days=1) -> Bond:
    return Bond(bond_id, Decimal(coupon), freq, issue, maturity, dc, first_coupon_date=first,
                end_of_month=eom, calendar=calendar, business_day_convention=bdc,
                redemption=Decimal(redemption), settlement_days=settlement_days)
