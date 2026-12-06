"""Seeded random term sheets and market data for stress tests and benchmarks.

Randomises every axis the engine claims to handle: day count, frequency
(including zero-coupons), stubs (short and long), end-of-month anchors,
business-day conventions, maturities from days to 40 years, coupons 0-15%
and yields from -2% to 25%.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from .bond import Bond
from .calendars import WEEKENDS_ONLY, BusinessDayConvention
from .dates import add_months, days_in_month
from .daycount import DayCount
from .errors import TermSheetError

_DC = list(DayCount)
_BDC = [BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING,
        BusinessDayConvention.UNADJUSTED, BusinessDayConvention.PRECEDING]


def random_bond(rng: random.Random, i: int, trade_date: date) -> Bond:
    while True:
        freq = rng.choices([0, 1, 2, 4, 12], weights=[5, 20, 50, 15, 10])[0]
        issue = trade_date - timedelta(days=rng.randrange(0, 15 * 365))
        maturity = trade_date + timedelta(days=rng.randrange(10, 40 * 365))
        if rng.random() < 0.25:  # month-end anchored maturity
            maturity = maturity.replace(day=days_in_month(maturity.year, maturity.month))
        first = None
        if freq and rng.random() < 0.15:  # explicit (often long) first coupon on the grid
            step = 12 // freq
            k = rng.randrange(1, 40)
            cand = add_months(maturity, -k * step, rng.random() < 0.5)
            if issue < cand < maturity and add_months(maturity, -k * step) == cand:
                first = cand
        coupon = Decimal(0) if freq == 0 else Decimal(rng.randrange(0, 1500)) / Decimal(10000)
        try:
            return Bond(
                bond_id=f"SYN{i:07d}", coupon_rate=coupon, frequency=freq, issue_date=issue,
                maturity_date=maturity, day_count=rng.choice(_DC), first_coupon_date=first,
                end_of_month=rng.random() < 0.7, settlement_days=rng.choice([0, 1, 1, 2]),
                calendar=WEEKENDS_ONLY, business_day_convention=rng.choice(_BDC),
            )
        except TermSheetError:
            continue  # e.g. first coupon off-grid after EOM adjustment: draw again


def random_bonds(n: int, seed: int, trade_date: date) -> list[Bond]:
    rng = random.Random(seed)
    return [random_bond(rng, i, trade_date) for i in range(n)]


def write_dataset(out: Path, n: int, seed: int, trade_date: date) -> list[Path]:
    rng = random.Random(seed + 1)
    bonds = random_bonds(n, seed, trade_date)
    out.mkdir(parents=True, exist_ok=True)
    bp, qp, cp = out / "bonds.csv", out / "quotes.csv", out / "curve.csv"
    with open(bp, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "coupon_rate", "frequency", "issue_date", "maturity_date", "day_count",
                    "first_coupon_date", "end_of_month", "settlement_days", "calendar",
                    "business_day_convention", "redemption"])
        for b in bonds:
            w.writerow([b.bond_id, b.coupon_rate, b.frequency, b.issue_date, b.maturity_date,
                        b.day_count.value, b.first_coupon_date or "", b.end_of_month, b.settlement_days,
                        b.calendar.name, b.business_day_convention.value, b.redemption])
    with open(qp, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "quote_type", "value"])
        for b in bonds:
            kind = rng.choice(["yield", "yield", "z_spread"])
            val = rng.uniform(-0.02, 0.25) if kind == "yield" else rng.uniform(0.0, 0.08)
            w.writerow([b.bond_id, kind, f"{val:.8f}"])
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["tenor_years", "par_yield"])
        for t, y in [(0.25, 0.056), (0.5, 0.0575), (1, 0.059), (2, 0.061), (3, 0.0625), (5, 0.0645),
                     (7, 0.066), (10, 0.067), (15, 0.069), (20, 0.07), (30, 0.0705), (40, 0.0705)]:
            w.writerow([t, y])
    return [bp, qp, cp]
