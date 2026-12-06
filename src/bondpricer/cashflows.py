"""Exact cash-flow projection for a bond at a settlement date.

Everything here is a ``Fraction``. The output is the complete, rounding-free
description of what the bond pays and *when* in yield-compounding periods; both
the Decimal reference pricer and the float64 batch engine consume it, which is
what makes exact parity between the two testable.

Conventions (identical to Excel PRICE/YIELD and QuantLib BondFunctions):
  * coupon_i     = 100 * c * yf(start_i, end_i)            (yf uses the bond's day count;
                                                            for ACT/ACT-ICMA regular periods = 1/f)
  * accrued      = 100 * c * yf(start_k, settle)           (k = period containing settlement)
  * time to first flow  = yf(start_k, end_k) - yf(start_k, settle)
  * time between flows  = yf(start_i, end_i)
  * exponent_i   = f * (cumulative time)                   (compounding periods; f = 1 for zeros)
  * a flow on the settlement date belongs to the seller (excluded), so accrued restarts at 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from .bond import Bond
from .daycount import DayCount, year_fraction
from .dates import is_month_end
from .errors import SettlementError


@dataclass(frozen=True, slots=True)
class CashFlows:
    bond_id: str
    settlement: date
    frequency: int  # compounding periods per year
    payment_dates: tuple[date, ...]
    amounts: tuple[Fraction, ...]  # per 100 face; redemption merged into the last flow
    exponents: tuple[Fraction, ...]  # compounding periods from settlement
    curve_times: tuple[Fraction, ...]  # ACT/365F years from settlement to payment date
    accrued: Fraction  # per 100 face
    coupon_per_period: Fraction  # 100 * c / f, used for initial guesses and reporting


def accrual_fraction(bond: Bond, start: date, end: date) -> Fraction:
    """Year fraction for accrual between two dates of the bond.

    ACT/ACT-ICMA reference periods come from the schedule grid anchored at maturity.
    """
    if bond.day_count is DayCount.ACT_ACT_ICMA:
        eom = bond.end_of_month and is_month_end(bond.maturity_date)
        return year_fraction(
            bond.day_count, start, end,
            anchor=bond.maturity_date, frequency=bond.compounding_frequency, end_of_month=eom,
        )
    return year_fraction(bond.day_count, start, end)


def build_cashflows(bond: Bond, settlement: date) -> CashFlows:
    if settlement < bond.issue_date:
        raise SettlementError(f"settlement {settlement} is before issue {bond.issue_date}")
    if settlement >= bond.maturity_date:
        raise SettlementError(f"settlement {settlement} is on/after maturity {bond.maturity_date}")

    c = Fraction(bond.coupon_rate)
    f = bond.compounding_frequency
    redemption = Fraction(bond.redemption)

    dates: list[date] = []
    amounts: list[Fraction] = []
    exponents: list[Fraction] = []
    curve_times: list[Fraction] = []
    accrued = Fraction(0)
    t = Fraction(0)
    first = True

    for p in bond.schedule:
        if p.accrual_end <= settlement:
            continue  # already paid to the previous holder
        full = accrual_fraction(bond, p.accrual_start, p.accrual_end)
        if first:
            elapsed = (
                accrual_fraction(bond, p.accrual_start, settlement)
                if settlement > p.accrual_start else Fraction(0)
            )
            accrued = 100 * c * elapsed
            t += full - elapsed
            first = False
        else:
            t += full
        dates.append(p.payment_date)
        amounts.append(100 * c * full)
        exponents.append(f * t)
        curve_times.append(Fraction(max((p.payment_date - settlement).days, 0), 365))

    amounts[-1] += redemption
    return CashFlows(
        bond_id=bond.bond_id,
        settlement=settlement,
        frequency=f,
        payment_dates=tuple(dates),
        amounts=tuple(amounts),
        exponents=tuple(exponents),
        curve_times=tuple(curve_times),
        accrued=accrued,
        coupon_per_period=100 * c / f,
    )
