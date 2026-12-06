"""Fixed-rate bond term sheet."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import cached_property

from .calendars import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from .daycount import DayCount
from .errors import TermSheetError
from .schedule import Period, generate_schedule

ALLOWED_FREQUENCIES = (0, 1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    """A fixed-coupon bullet bond. Prices are quoted per 100 of face value.

    ``coupon_rate`` and ``redemption`` are ``Decimal`` so a term sheet such as
    7.10% is represented exactly (0.071 is not representable in binary floats).
    ``frequency`` 0 means zero-coupon.
    """

    bond_id: str
    coupon_rate: Decimal
    frequency: int
    issue_date: date
    maturity_date: date
    day_count: DayCount
    first_coupon_date: date | None = None
    end_of_month: bool = True
    settlement_days: int = 1
    calendar: HolidayCalendar = field(default=WEEKENDS_ONLY)
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    redemption: Decimal = Decimal(100)

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise TermSheetError("bond_id is required")
        if self.frequency not in ALLOWED_FREQUENCIES:
            raise TermSheetError(f"frequency must be one of {ALLOWED_FREQUENCIES}, got {self.frequency}")
        if not self.coupon_rate.is_finite() or not Decimal(0) <= self.coupon_rate <= Decimal(1):
            raise TermSheetError(f"coupon_rate must be in [0, 1], got {self.coupon_rate}")
        if self.frequency == 0 and self.coupon_rate != 0:
            raise TermSheetError("zero-coupon bond (frequency 0) must have coupon_rate 0")
        if self.frequency == 0 and self.first_coupon_date is not None:
            raise TermSheetError("zero-coupon bond cannot have first_coupon_date")
        if self.maturity_date <= self.issue_date:
            raise TermSheetError(f"maturity {self.maturity_date} must be after issue {self.issue_date}")
        if not self.redemption.is_finite() or self.redemption <= 0:
            raise TermSheetError(f"redemption must be positive, got {self.redemption}")
        if not 0 <= self.settlement_days <= 30:
            raise TermSheetError(f"settlement_days must be in [0, 30], got {self.settlement_days}")
        _ = self.schedule  # validate the schedule eagerly (raises TermSheetError)

    @property
    def compounding_frequency(self) -> int:
        """Periods per year used for yield compounding (zero-coupons compound annually)."""
        return self.frequency or 1

    @property
    def months_per_period(self) -> int:
        return 12 // self.compounding_frequency

    @cached_property
    def schedule(self) -> tuple[Period, ...]:
        return generate_schedule(
            self.issue_date,
            self.maturity_date,
            self.frequency,
            first_coupon=self.first_coupon_date,
            end_of_month=self.end_of_month,
            calendar=self.calendar,
            convention=self.business_day_convention,
        )

    def settlement_date(self, trade_date: date) -> date:
        return self.calendar.add_business_days(trade_date, self.settlement_days)
