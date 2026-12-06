"""Independent oracle: build the same bond in QuantLib and price it there.

QuantLib is a test-only dependency. It never feeds the engine; it only checks it.
"""

from __future__ import annotations

from datetime import date

import QuantLib as ql

from bondpricer.bond import Bond
from bondpricer.daycount import DayCount

_FREQ = {0: ql.Annual, 1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
_PERIOD = {1: ql.Period(ql.Annual), 2: ql.Period(ql.Semiannual), 4: ql.Period(ql.Quarterly),
           12: ql.Period(ql.Monthly)}


def qdate(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _day_counter(dc: DayCount, schedule: ql.Schedule | None):
    return {
        DayCount.THIRTY_360_US: lambda: ql.Thirty360(ql.Thirty360.USA),
        DayCount.THIRTY_E_360: lambda: ql.Thirty360(ql.Thirty360.European),
        DayCount.ACT_360: ql.Actual360,
        DayCount.ACT_365F: ql.Actual365Fixed,
        DayCount.ACT_ACT_ISDA: lambda: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: lambda: ql.ActualActual(ql.ActualActual.ISMA, schedule),
    }[dc]()


def ql_bond(bond: Bond):
    """Fixed-rate QuantLib bond with unadjusted dates (bond must use UNADJUSTED payments)."""
    schedule = ql.Schedule(
        qdate(bond.issue_date), qdate(bond.maturity_date), _PERIOD[bond.frequency],
        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward,
        bond.end_of_month,
        qdate(bond.first_coupon_date) if bond.first_coupon_date else ql.Date(),
    )
    dc = _day_counter(bond.day_count, schedule)
    qb = ql.FixedRateBond(0, 100.0, schedule, [float(bond.coupon_rate)], dc, ql.Unadjusted,
                          float(bond.redemption), qdate(bond.issue_date))
    return qb, dc


def ql_clean_price(bond: Bond, settlement: date, y: float) -> tuple[float, float]:
    qb, dc = ql_bond(bond)
    s = qdate(settlement)
    clean = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, _FREQ[bond.frequency], s)
    return clean, qb.accruedAmount(s)


def ql_risk(bond: Bond, settlement: date, y: float) -> tuple[float, float, float]:
    qb, dc = ql_bond(bond)
    rate = ql.InterestRate(y, dc, ql.Compounded, _FREQ[bond.frequency])
    s = qdate(settlement)
    mac = ql.BondFunctions.duration(qb, rate, ql.Duration.Macaulay, s)
    mod = ql.BondFunctions.duration(qb, rate, ql.Duration.Modified, s)
    conv = ql.BondFunctions.convexity(qb, rate, s)
    return mac, mod, conv
