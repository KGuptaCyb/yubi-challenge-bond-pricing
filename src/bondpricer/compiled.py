"""Term-sheet compilation: the fast, settlement-independent part of cash-flow projection.

A bond's per-period accrual fractions and coupon amounts never change, only the
settlement date does. ``compile_bond`` computes them once per bond (lifetime
cacheable) using *integer* day counts — every float it stores is the correctly
rounded value of an exact rational (Python ``int / int`` true division is
correctly rounded) — so it matches the exact ``Fraction`` path in
:mod:`cashflows` to the last bit for the common conventions, at a fraction of
the cost.

``roll`` then projects a compiled bond to a settlement date with one exact
accrual computation and a few array slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction

import numpy as np

from .bond import Bond
from .cashflows import accrual_fraction
from .daycount import ISDA_DENOMINATOR, DayCount, days_30_360_us, days_30e_360, isda_numerator
from .errors import SettlementError

_FIXED_DENOMINATOR = {
    DayCount.THIRTY_360_US: (days_30_360_us, 360),
    DayCount.THIRTY_E_360: (days_30e_360, 360),
    DayCount.ACT_360: (lambda a, b: (b - a).days, 360),
    DayCount.ACT_365F: (lambda a, b: (b - a).days, 365),
    DayCount.ACT_ACT_ISDA: (isda_numerator, ISDA_DENOMINATOR),
}


@dataclass(frozen=True)
class CompiledBond:
    bond: Bond
    start_ord: np.ndarray  # accrual start, proleptic ordinal
    end_ord: np.ndarray  # accrual end
    pay_ord: np.ndarray  # payment date (business-day adjusted)
    amount: np.ndarray  # coupon per period, per 100 face
    cum: np.ndarray  # cumulative accrual fraction at each period end
    redemption: float
    frequency: int
    coupon: Fraction


def compile_bond(bond: Bond) -> CompiledBond:
    sched = bond.schedule
    c = Fraction(bond.coupon_rate)
    cp, cq = c.numerator, c.denominator
    f = bond.compounding_frequency
    amounts: list[float] = []
    cums: list[float] = []

    if bond.day_count in _FIXED_DENOMINATOR:
        days_fn, den = _FIXED_DENOMINATOR[bond.day_count]
        running = 0
        for p in sched:
            num = days_fn(p.accrual_start, p.accrual_end)
            running += num
            amounts.append(100 * cp * num / (cq * den))
            cums.append(running / den)
    elif bond.day_count is DayCount.ACT_ACT_ICMA and bond.frequency > 0 and not sched[0].is_stub:
        # every period is regular: accrual fraction is exactly 1/f.
        # (Not for zero-coupons: their single issue->maturity period spans many years.)
        for i in range(len(sched)):
            amounts.append(100 * cp / (cq * f))
            cums.append((i + 1) / f)
    elif bond.day_count is DayCount.ACT_ACT_ICMA and bond.frequency > 0:
        # first period is a stub (exact rational s = sp/sq); all later periods are exactly 1/f,
        # so cum_i = s + i/f = (sp*f + i*sq) / (sq*f): exact integers, one rounding each
        stub = accrual_fraction(bond, sched[0].accrual_start, sched[0].accrual_end)
        sp, sq = stub.numerator, stub.denominator
        amounts.append(float(100 * c * stub))
        cums.append(sp / sq)
        regular = 100 * cp / (cq * f)
        for i in range(1, len(sched)):
            amounts.append(regular)
            cums.append((sp * f + i * sq) / (sq * f))
    else:  # ICMA zero-coupon: one period, exact rational
        yf = accrual_fraction(bond, sched[0].accrual_start, sched[0].accrual_end)
        amounts.append(float(100 * c * yf))
        cums.append(float(yf))

    return CompiledBond(
        bond=bond,
        start_ord=np.array([p.accrual_start.toordinal() for p in sched], dtype=np.int64),
        end_ord=np.array([p.accrual_end.toordinal() for p in sched], dtype=np.int64),
        pay_ord=np.array([p.payment_date.toordinal() for p in sched], dtype=np.int64),
        amount=np.array(amounts),
        cum=np.array(cums),
        redemption=float(bond.redemption),
        frequency=f,
        coupon=c,
    )


def roll(cb: CompiledBond, settlement: date) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Project to ``settlement``: returns (amounts, exponents, curve_times, accrued)."""
    b = cb.bond
    if settlement < b.issue_date:
        raise SettlementError(f"settlement {settlement} is before issue {b.issue_date}")
    if settlement >= b.maturity_date:
        raise SettlementError(f"settlement {settlement} is on/after maturity {b.maturity_date}")
    s = settlement.toordinal()
    k = int(np.searchsorted(cb.end_ord, s, side="right"))  # first period ending after settlement
    start = b.schedule[k].accrual_start
    elapsed = accrual_fraction(b, start, settlement) if settlement > start else Fraction(0)
    base = cb.cum[k - 1] if k else 0.0
    exponents = cb.frequency * ((cb.cum[k:] - base) - float(elapsed))
    amounts = cb.amount[k:].copy()
    amounts[-1] += cb.redemption
    times = np.maximum(cb.pay_ord[k:] - s, 0) / 365.0
    return amounts, exponents, times, float(100 * cb.coupon * elapsed)
