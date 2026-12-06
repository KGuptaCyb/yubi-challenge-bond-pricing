"""Price/yield/risk correctness: published reference values, QuantLib parity,
fast-engine vs arbitrary-precision oracle parity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import assume, given

from bondpricer import reference as R
from bondpricer.cashflows import build_cashflows
from bondpricer.compiled import compile_bond, roll
from bondpricer.dates import add_months
from bondpricer.daycount import DayCount
from bondpricer.engine import BatchPricer, CashFlowBook
from bondpricer.errors import SettlementError

from .conftest import bond_and_settlement, make_bond, yields
from .ql_oracle import ql_clean_price, ql_risk


def engine_for(bond, settle):
    return BatchPricer(CashFlowBook.from_bonds([bond], [settle]))


# ------------------------------------------------------------ published values
def test_excel_price_documentation_example():
    # Microsoft's PRICE() example: settle 2008-02-15, maturity 2017-11-15, 5.75%, yield 6.5%, 30/360 semi
    b = make_bond("0.0575", 2, date(2007, 11, 15), date(2017, 11, 15))
    cf = build_cashflows(b, date(2008, 2, 15))
    assert R.analytics(cf, Decimal("0.065")).clean == pytest.approx(Decimal("94.63436162"), abs=Decimal("5e-9"))
    assert engine_for(b, date(2008, 2, 15)).analytics_from_yield([0.065]).clean[0] == pytest.approx(94.63436162,
                                                                                                    abs=5e-9)


def test_excel_yield_documentation_example():
    # Microsoft's YIELD() example: 5.75% due 2016-11-15, price 95.04287 -> 6.50%
    b = make_bond("0.0575", 2, date(2007, 11, 15), date(2016, 11, 15))
    pr = engine_for(b, date(2008, 2, 15))
    acc = pr.book.accrued[0]
    y, ok = pr.yield_from_dirty([95.04287 + acc])
    assert ok[0] and y[0] == pytest.approx(0.065, abs=5e-7)  # price is given to 5 dp only


def test_par_bond_on_coupon_date_prices_at_par():
    for dc in (DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA, DayCount.THIRTY_E_360):
        b = make_bond("0.0725", 2, date(2020, 1, 15), date(2030, 1, 15), dc=dc)
        a = R.analytics(build_cashflows(b, date(2024, 7, 15)), Decimal("0.0725"))
        assert a.clean == pytest.approx(Decimal(100), abs=Decimal("1e-40"))
        assert a.accrued == 0


def test_accrued_interest_by_hand():
    # 30/360, 7.10% semi, last coupon Oct-08, settle Dec-08: 60/360 * 7.10 = 1.18333...
    b = make_bond("0.0710", 2, date(2024, 4, 8), date(2034, 4, 8))
    assert float(build_cashflows(b, date(2026, 12, 8)).accrued) == pytest.approx(7.10 * 60 / 360, abs=1e-14)


def test_zero_coupon_closed_form():
    b = make_bond("0", 0, date(2024, 1, 15), date(2029, 1, 15), dc=DayCount.ACT_365F)
    s = date(2026, 12, 8)
    t = (b.maturity_date - s).days / 365
    a = engine_for(b, s).analytics_from_yield([0.064])
    assert a.dirty[0] == pytest.approx(100 / 1.064**t, rel=1e-14)
    assert a.macaulay_duration[0] == pytest.approx(t, rel=1e-14)


def test_settlement_on_coupon_date_excludes_that_coupon():
    b = make_bond("0.06", 2, date(2025, 6, 7), date(2029, 12, 7))
    cf = build_cashflows(b, date(2026, 12, 7))
    assert cf.accrued == 0
    assert cf.payment_dates[0] == date(2027, 6, 7)


def test_settlement_outside_life_rejected():
    b = make_bond()
    with pytest.raises(SettlementError):
        build_cashflows(b, b.maturity_date)
    with pytest.raises(SettlementError):
        roll(compile_bond(b), date(2019, 1, 1))


# ------------------------------------------------------------ QuantLib parity
def _quantlib_cannot_oracle(b) -> bool:
    """QuantLib's schedule-based ACT/ACT-ISMA counter cannot infer a notional period from a
    2-date schedule and throws for long first stubs. Those cases are verified by hand in
    test_conventions (test_icma_short_stub_by_hand, test_icma_long_stub_splits_across_notional_periods)."""
    if b.day_count is not DayCount.ACT_ACT_ICMA:
        return False
    first = b.schedule[0]
    long_stub = first.is_stub and add_months(first.accrual_end, -b.months_per_period) > first.accrual_start
    return len(b.schedule) == 1 or long_stub


@given(bond_and_settlement(unadjusted=True, frequencies=(1, 2, 4, 12)), yields)
def test_price_and_accrued_match_quantlib(bs, y):
    b, s = bs
    assume(not _quantlib_cannot_oracle(b))
    a = R.analytics(build_cashflows(b, s), Decimal(repr(y)))
    clean, accrued = ql_clean_price(b, s, y)
    assert float(a.accrued) == pytest.approx(accrued, abs=1e-10)
    assert float(a.clean) == pytest.approx(clean, abs=1e-9)


@given(bond_and_settlement(unadjusted=True, frequencies=(1, 2, 4, 12)), yields)
def test_risk_matches_quantlib(bs, y):
    b, s = bs
    assume(not _quantlib_cannot_oracle(b))
    a = engine_for(b, s).analytics_from_yield([y])
    mac, mod, conv = ql_risk(b, s, y)
    assert a.macaulay_duration[0] == pytest.approx(mac, rel=1e-9, abs=1e-12)
    assert a.modified_duration[0] == pytest.approx(mod, rel=1e-9, abs=1e-12)
    assert a.convexity[0] == pytest.approx(conv, rel=1e-8, abs=1e-10)


# ------------------------------------------------------------ fast vs exact
@given(bond_and_settlement())
def test_compiled_flows_equal_exact_rational_flows(bs):
    """The production fast path reproduces the exact Fraction projection."""
    b, s = bs
    cf = build_cashflows(b, s)
    a, e, t, acc = roll(compile_bond(b), s)
    assert len(a) == len(cf.amounts)
    np.testing.assert_allclose(a, [float(x) for x in cf.amounts], rtol=0, atol=1e-12)
    np.testing.assert_allclose(e, [float(x) for x in cf.exponents], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(t, [float(x) for x in cf.curve_times])
    assert acc == float(cf.accrued)  # single exact rational -> correctly rounded: bit equal


@given(bond_and_settlement(), yields)
def test_float_engine_matches_50_digit_oracle(bs, y):
    b, s = bs
    ref = R.analytics(build_cashflows(b, s), Decimal(repr(y)))
    a = engine_for(b, s).analytics_from_yield([y])
    assert a.dirty[0] == pytest.approx(float(ref.dirty), abs=1e-9, rel=1e-12)
    assert a.modified_duration[0] == pytest.approx(float(ref.modified_duration), rel=1e-10, abs=1e-12)
    assert a.convexity[0] == pytest.approx(float(ref.convexity), rel=1e-9, abs=1e-10)


@given(bond_and_settlement(), yields)
def test_reference_yield_solver_round_trip(bs, y):
    b, s = bs
    cf = build_cashflows(b, s)
    p = R.dirty_price(cf, Decimal(repr(y)))
    assert abs(R.yield_from_dirty(cf, p) - Decimal(repr(y))) < Decimal("1e-25")
