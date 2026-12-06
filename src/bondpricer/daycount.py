"""Day-count conventions.

Every function returns an exact ``fractions.Fraction``: day counts are integers,
so year fractions are rationals and carry no rounding error into the cash-flow
layer. Floating point only appears in the discounting step.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, days_in_year, is_last_of_february


class DayCount(str, Enum):
    THIRTY_360_US = "30/360"  # SIA / NASD bond basis (Excel basis 0, QuantLib Thirty360.USA)
    THIRTY_E_360 = "30E/360"  # Eurobond basis (Excel basis 4)
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"  # needs the coupon schedule (reference periods)

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = text.strip().upper().replace(" ", "")
        try:
            return _ALIASES[key]
        except KeyError:
            raise ValueError(f"unknown day-count convention {text!r}") from None


_ALIASES = {
    "30/360": DayCount.THIRTY_360_US,
    "30/360US": DayCount.THIRTY_360_US,
    "30U/360": DayCount.THIRTY_360_US,
    "BONDBASIS": DayCount.THIRTY_360_US,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBOND": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360,
    "A/360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "A/365F": DayCount.ACT_365F,
    "ACT/ACT-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,  # bond-market default meaning
    "ACT/ACT-ISMA": DayCount.ACT_ACT_ICMA,
}


def days_30_360_us(d1: date, d2: date) -> int:
    """SIA 30/360 with the February end-of-month rules, applied in SIA order."""
    dd1, dd2 = d1.day, d2.day
    if is_last_of_february(d1):
        if is_last_of_february(d2):
            dd2 = 30
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def days_30e_360(d1: date, d2: date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


ISDA_DENOMINATOR = 365 * 366


def isda_numerator(d1: date, d2: date) -> int:
    """ACT/ACT-ISDA year fraction times 365*366: an exact integer (d1 <= d2)."""
    if d1.year == d2.year:
        return (d2 - d1).days * (ISDA_DENOMINATOR // days_in_year(d1.year))
    head = (date(d1.year + 1, 1, 1) - d1).days * (ISDA_DENOMINATOR // days_in_year(d1.year))
    tail = (d2 - date(d2.year, 1, 1)).days * (ISDA_DENOMINATOR // days_in_year(d2.year))
    return head + (d2.year - d1.year - 1) * ISDA_DENOMINATOR + tail


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, days_in_year(d1.year))
    head = Fraction((date(d1.year + 1, 1, 1) - d1).days, days_in_year(d1.year))
    tail = Fraction((d2 - date(d2.year, 1, 1)).days, days_in_year(d2.year))
    return head + (d2.year - d1.year - 1) + tail


def icma_year_fraction(
    start: date, end: date, anchor: date, frequency: int, end_of_month: bool
) -> Fraction:
    """ACT/ACT (ICMA Rule 251) year fraction from ``start`` to ``end``.

    Notional regular coupon periods of ``12/frequency`` months are laid out
    backwards from ``anchor``, which must be the schedule anchor (the bond's
    maturity), each date computed as ``anchor - k*step``. Anchoring on an
    individual coupon date instead is wrong: a Feb-28 coupon of a bond paying on
    the 30th would put the notional start on Nov-28 rather than Nov-30. Each
    notional period contributes ``overlap_days / (frequency * notional_days)``;
    this one rule covers regular periods, short and long stubs and partial accruals.
    """
    if start == end:
        return Fraction(0)
    if start > end:
        return -icma_year_fraction(end, start, anchor, frequency, end_of_month)
    months = 12 // frequency
    # jump close to the notional period containing ``end`` instead of walking from maturity
    months_back = (anchor.year - end.year) * 12 + (anchor.month - end.month)
    k = max(0, months_back // months - 1)
    p_end = add_months(anchor, -k * months, end_of_month)
    while p_end < end:  # anchor before end: walk notional periods forward
        k -= 1
        p_end = add_months(anchor, -k * months, end_of_month)
    total = Fraction(0)
    while True:
        p_start = add_months(anchor, -(k + 1) * months, end_of_month)
        lo, hi = max(start, p_start), min(end, p_end)
        if hi > lo:
            total += Fraction((hi - lo).days, frequency * (p_end - p_start).days)
        if p_start <= start:
            return total
        k += 1
        p_end = p_start


def year_fraction(
    dc: DayCount,
    start: date,
    end: date,
    *,
    anchor: date | None = None,
    frequency: int | None = None,
    end_of_month: bool = False,
) -> Fraction:
    """Exact year fraction between two dates under ``dc``.

    ``anchor``/``frequency``/``end_of_month`` are only used by ACT/ACT-ICMA.
    """
    if dc is DayCount.THIRTY_360_US:
        return Fraction(days_30_360_us(start, end), 360)
    if dc is DayCount.THIRTY_E_360:
        return Fraction(days_30e_360(start, end), 360)
    if dc is DayCount.ACT_360:
        return Fraction((end - start).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((end - start).days, 365)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if dc is DayCount.ACT_ACT_ICMA:
        if anchor is None or not frequency:
            raise ValueError("ACT/ACT-ICMA needs a reference period (anchor and frequency)")
        return icma_year_fraction(start, end, anchor, frequency, end_of_month)
    raise ValueError(f"unsupported day count {dc!r}")  # pragma: no cover
