"""System invariants, property-tested over randomly generated term sheets.

Each test states one guarantee the engine makes for *every* valid bond,
settlement date and yield — not just the examples we thought of.
"""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bondpricer.compiled import compile_bond, roll
from bondpricer.curve import ZeroCurve
from bondpricer.daycount import DayCount
from bondpricer.engine import BatchPricer, CashFlowBook
from bondpricer.synthetic import random_bonds

from .conftest import bond_and_settlement, bonds, make_bond, yields


def pricer(b, s):
    return BatchPricer(CashFlowBook.from_bonds([b], [s]))


@given(bond_and_settlement(), yields)
def test_clean_plus_accrued_equals_dirty(bs, y):
    a = pricer(*bs).analytics_from_yield([y])
    assert a.clean[0] + a.accrued[0] == pytest.approx(a.dirty[0], abs=1e-12)


@given(bond_and_settlement())
def test_accrued_is_bounded_by_current_coupon(bs):
    b, s = bs
    a, _, _, acc = roll(compile_bond(b), s)
    current_coupon = a[0] - (float(b.redemption) if len(a) == 1 else 0.0)
    assert -1e-12 <= acc <= current_coupon + 1e-12


@given(bond_and_settlement(), yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex_in_yield(bs, y, h):
    pr = pricer(*bs)
    lo, mid, hi = (pr.dirty_from_yield([v])[0] for v in (y - h, y, y + h))
    assert lo > mid > hi
    assert lo + hi >= 2 * mid - 1e-9 * mid  # convexity (float tolerance)


@given(bond_and_settlement(), yields)
def test_yield_price_round_trip(bs, y):
    pr = pricer(*bs)
    dirty = pr.dirty_from_yield([y])
    y_back, ok = pr.yield_from_dirty(dirty)
    assert ok[0]
    assert y_back[0] == pytest.approx(y, abs=1e-10)


@given(bond_and_settlement(), yields)
def test_dv01_matches_finite_difference(bs, y):
    pr = pricer(*bs)
    a = pr.analytics_from_yield([y])
    h = 1e-6  # small bump: a 1bp central difference carries ~1e-5 relative truncation error on long bonds
    fd = (pr.dirty_from_yield([y - h])[0] - pr.dirty_from_yield([y + h])[0]) / (2 * h) * 1e-4
    assert a.dv01[0] == pytest.approx(fd, rel=1e-6, abs=1e-12)


@given(bond_and_settlement(), yields)
def test_duration_bounds(bs, y):
    b, s = bs
    pr = pricer(b, s)
    a = pr.analytics_from_yield([y])
    life = pr.book.E[-1] / pr.book.F[0]  # time to final flow in yield-convention years
    assert 0 <= a.macaulay_duration[0] <= life + 1e-12
    assert a.convexity[0] >= 0


@given(bonds(frequencies=(0,)), yields)
def test_zero_coupon_duration_equals_maturity(b, y):
    s = b.issue_date
    pr = pricer(b, s)
    a = pr.analytics_from_yield([y])
    assert a.macaulay_duration[0] == pytest.approx(pr.book.E[0], rel=1e-12)


@given(bonds(frequencies=(1, 2, 4, 12), day_counts=(DayCount.ACT_ACT_ICMA,), allow_first_coupon=False))
def test_pull_to_par_on_coupon_dates(b):
    """At yield = coupon, settling on a regular coupon date, a bond redeeming at 100 is worth exactly par.

    Holds identically only where every regular period is exactly 1/f years (ACT/ACT-ICMA).
    Under 30/360 US a Feb-28 -> Feb-28(leap year) period counts 358 days, so par is only approximate
    there — that is the convention (Excel and QuantLib agree), not an engine error."""
    regular = [p for p in b.schedule if not p.is_stub and p.accrual_end < b.maturity_date]
    assume(regular)
    s = regular[len(regular) // 2].accrual_end
    a = pricer(b, s).analytics_from_yield([float(b.coupon_rate)])
    assert a.clean[0] == pytest.approx(100.0, abs=1e-9)


@given(bond_and_settlement(frequencies=(1, 2, 4, 12)), yields)
def test_dirty_price_drops_by_the_coupon_across_a_payment(bs, y):
    b, _ = bs
    p = next((p for p in b.schedule if p.accrual_end < b.maturity_date
              and p.accrual_start + timedelta(days=1) < p.accrual_end), None)
    assume(p is not None and p.payment_date == p.accrual_end)
    before = p.accrual_end - timedelta(days=1)
    pb = pricer(b, before).dirty_from_yield([y])[0]
    pa = pricer(b, p.accrual_end).dirty_from_yield([y])[0]
    coupon = roll(compile_bond(b), before)[0][0]
    # one day of discounting separates the two: |difference - coupon| is tiny
    assert abs((pb - pa) - coupon) <= 0.002 * pb + 1e-9


@given(bond_and_settlement(), st.floats(-0.01, 0.10))
def test_zspread_round_trip(bs, z):
    curve = ZeroCurve([0.5, 2, 5, 10, 30], [0.055, 0.06, 0.064, 0.067, 0.07])
    pr = pricer(*bs)
    dirty = pr.dirty_from_curve(curve, [z])
    z_back, ok = pr.zspread_from_dirty(curve, dirty)
    assert ok[0] and z_back[0] == pytest.approx(z, abs=1e-10)


@given(st.floats(-0.01, 0.15), st.integers(0, 3000))
def test_flat_curve_equals_yield_pricing(r, offset):
    """An ACT/365F annual bond on a flat continuous curve r prices like yield e^r - 1:
    the curve path and the yield path are two independent implementations of one number."""
    b = make_bond("0.06", 1, date(2020, 3, 1), date(2035, 3, 1), dc=DayCount.ACT_365F)
    s = date(2020, 3, 1) + timedelta(days=offset)
    pr = pricer(b, s)
    via_curve = pr.dirty_from_curve(ZeroCurve([1.0], [r]), [0.0])[0]
    via_yield = pr.dirty_from_yield([np.expm1(r)])[0]
    assert via_curve == pytest.approx(via_yield, rel=1e-13)


# ------------------------------------------------------------------ determinism
def _hash(book, y):
    a = BatchPricer(book).analytics_from_yield(y)
    return hashlib.sha256(b"".join(x.tobytes() for x in (a.dirty, a.modified_duration, a.convexity))).hexdigest()


def test_bit_identical_reruns():
    bonds_ = random_bonds(500, seed=7, trade_date=date(2026, 12, 4))
    settles = [b.settlement_date(date(2026, 12, 4)) for b in bonds_]
    y = np.random.default_rng(1).uniform(-0.01, 0.2, len(bonds_))
    hashes = {_hash(CashFlowBook.from_bonds(bonds_, settles), y) for _ in range(3)}
    assert len(hashes) == 1


def test_result_independent_of_batch_composition():
    """A bond's numbers are bit-identical whether priced alone, in a batch, or in any order."""
    bonds_ = random_bonds(200, seed=11, trade_date=date(2026, 12, 4))
    settles = [b.settlement_date(date(2026, 12, 4)) for b in bonds_]
    y = np.random.default_rng(2).uniform(-0.01, 0.2, len(bonds_))
    full = BatchPricer(CashFlowBook.from_bonds(bonds_, settles)).analytics_from_yield(y)
    perm = np.random.default_rng(3).permutation(len(bonds_))
    shuffled = BatchPricer(CashFlowBook.from_bonds([bonds_[i] for i in perm], [settles[i] for i in perm])) \
        .analytics_from_yield(y[perm])
    np.testing.assert_array_equal(full.dirty[perm], shuffled.dirty)
    for i in (0, 57, 199):
        alone = BatchPricer(CashFlowBook.from_bonds([bonds_[i]], [settles[i]])).analytics_from_yield(y[i:i + 1])
        assert alone.dirty[0] == full.dirty[i]
        assert alone.convexity[0] == full.convexity[i]


def test_unattainable_prices_are_reported_not_clamped():
    b = make_bond()
    pr = BatchPricer(CashFlowBook.from_bonds([b] * 4, [date(2024, 1, 15)] * 4))
    y, ok = pr.yield_from_dirty([1e6, -1.0, float("nan"), 0.0])  # 1e6 > price even at -50% yield
    assert not ok.any() and np.isnan(y).all()


def test_stress_batch_all_converge():
    """10k random bonds x random yields: every yield solve converges and round-trips."""
    bonds_ = random_bonds(10_000, seed=99, trade_date=date(2026, 12, 4))
    settles = [b.settlement_date(date(2026, 12, 4)) for b in bonds_]
    pr = BatchPricer(CashFlowBook.from_bonds(bonds_, settles))
    y = np.random.default_rng(5).uniform(-0.05, 0.60, len(bonds_))
    dirty = pr.dirty_from_yield(y)
    y_back, ok = pr.yield_from_dirty(dirty)
    assert ok.all()
    # the solver's contract is in price space (1e-11 per 100 face); yield error is that over |dP/dy|,
    # which at 60% yields on long bonds is ~1e-9
    assert np.max(np.abs(pr.dirty_from_yield(y_back) - dirty)) < 1e-10
    assert np.max(np.abs(y_back - y)) < 1e-8
