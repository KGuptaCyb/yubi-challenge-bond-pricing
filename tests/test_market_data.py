"""Market data: quote validation, curve construction, demand elasticity."""

from __future__ import annotations

import math
from datetime import date, datetime

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondpricer.curve import ZeroCurve
from bondpricer.demand import estimate_demand_elasticity
from bondpricer.errors import MarketDataError
from bondpricer.market import Quote, QuoteType, select_quotes

TD = date(2026, 12, 4)


def q(bond="A", kind=QuoteType.YIELD, v=0.07, at=None):
    return Quote(bond, kind, v, at)


# ------------------------------------------------------------------ quotes
@pytest.mark.parametrize("quote,code", [
    (q(v=float("nan")), "INVALID_QUOTE"),
    (q(v=float("inf")), "INVALID_QUOTE"),
    (q(kind=QuoteType.CLEAN_PRICE, v=-5), "QUOTE_OUT_OF_BOUNDS"),
    (q(kind=QuoteType.CLEAN_PRICE, v=0), "QUOTE_OUT_OF_BOUNDS"),
    (q(v=1.5), "QUOTE_OUT_OF_BOUNDS"),
    (q(kind=QuoteType.Z_SPREAD, v=-0.5), "QUOTE_OUT_OF_BOUNDS"),
    (q(at=datetime(2026, 11, 20)), "STALE_QUOTE"),
    (q(at=datetime(2026, 12, 5, 9)), "FUTURE_QUOTE"),
    (q(bond="GHOST"), "UNKNOWN_BOND"),
])
def test_bad_quotes_rejected_with_code(quote, code):
    chosen, rej = select_quotes([quote], {"A"}, TD)
    assert not chosen and [r.code for r in rej] == [code]


def test_latest_timestamp_wins():
    old, new = q(v=0.05, at=datetime(2026, 12, 3, 16)), q(v=0.06, at=datetime(2026, 12, 4, 10))
    chosen, rej = select_quotes([new, old], {"A"}, TD)
    assert chosen["A"].value == 0.06 and not rej


def test_ambiguous_duplicates_rejected():
    chosen, rej = select_quotes([q(v=0.05), q(v=0.06)], {"A"}, TD)
    assert not chosen and rej[0].code == "DUPLICATE_QUOTE"
    t = datetime(2026, 12, 4, 10)
    chosen, rej = select_quotes([q(v=0.05, at=t), q(v=0.06, at=t)], {"A"}, TD)
    assert not chosen and rej[0].code == "DUPLICATE_QUOTE"


def test_bad_quote_does_not_shadow_good_one():
    chosen, rej = select_quotes([q(v=float("nan")), q(v=0.06)], {"A"}, TD)
    assert chosen["A"].value == 0.06 and len(rej) == 1


# ------------------------------------------------------------------ curve
PAR_T = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
PAR_Y = [0.056, 0.0575, 0.059, 0.061, 0.0625, 0.0645, 0.066, 0.067, 0.069, 0.07, 0.0705]


def test_bootstrap_reprices_every_par_instrument():
    c = ZeroCurve.from_par_yields(PAR_T, PAR_Y, 2)
    for T, y in zip(PAR_T, PAR_Y):
        if T <= 0.5:
            assert c.discount(T) * (1 + y * T) == pytest.approx(1.0, abs=1e-14)
        else:
            t = np.arange(1, round(T * 2) + 1) / 2
            dfs = c.discount(t)
            assert y / 2 * dfs.sum() + dfs[-1] == pytest.approx(1.0, abs=1e-13)


@given(st.floats(-0.005, 0.12), st.lists(st.floats(-0.004, 0.006), min_size=2, max_size=7))
def test_bootstrap_round_trip_random_curves(level, steps):
    ys = list(np.cumsum([level] + steps))
    tenors = [1, 2, 3, 5, 7, 10, 20, 30][: len(ys)]
    c = ZeroCurve.from_par_yields(tenors, ys, 1)
    for T, y in zip(tenors, ys):
        dfs = c.discount(np.arange(1, T + 1))
        assert y * dfs.sum() + dfs[-1] == pytest.approx(1.0, abs=1e-12)


def test_discount_factors_positive_and_flat_extrapolated():
    c = ZeroCurve.from_par_yields(PAR_T, PAR_Y, 2)
    assert np.all(c.discount(np.linspace(0, 50, 200)) > 0)
    assert c.zero_rate(45.0) == c.zero_rate(30.0)


@pytest.mark.parametrize("t,r", [
    ([1, 1], [0.05, 0.05]), ([2, 1], [0.05, 0.05]), ([0, 1], [0.05, 0.05]),
    ([1, 2], [0.05, math.nan]), ([1], [2.0]), ([], []),
])
def test_malformed_curves_rejected(t, r):
    with pytest.raises(MarketDataError):
        ZeroCurve(t, r)


def test_inconsistent_par_curve_rejected():
    # 0% to 15y then 12.5% at 20y: the first 15 coupons alone exceed par, no discount curve fits
    with pytest.raises(MarketDataError, match="cannot bootstrap"):
        ZeroCurve.from_par_yields([1, 2, 3, 5, 7, 15, 20], [0, 0, 0, 0, 0, 0, 0.125], 1)


def test_par_tenor_off_coupon_grid_rejected():
    with pytest.raises(MarketDataError):
        ZeroCurve.from_par_yields([1, 2.3], [0.05, 0.06], 2)


# ------------------------------------------------------------------ demand elasticity
@pytest.mark.parametrize("true_e", [-4.0, -1.2, -0.3, 0.5])
def test_demand_elasticity_recovered_within_ci(true_e):
    rng = np.random.default_rng(int(abs(true_e) * 100))
    p = 100 * np.exp(rng.normal(0, 0.02, 400))
    qty = 1e6 * (p / 100) ** true_e * np.exp(rng.normal(0, 0.03, 400))
    est = estimate_demand_elasticity(p, qty)
    assert abs(est.elasticity - true_e) <= 3 * est.std_error  # 99.7% band; seeds are fixed
    assert est.ci_low < est.elasticity < est.ci_high
    assert est.ci_high - est.ci_low == pytest.approx(2 * 1.96 * est.std_error)


def test_demand_elasticity_not_identified():
    assert estimate_demand_elasticity([100, 101], [1, 2]) is None  # too few prints
    assert estimate_demand_elasticity([100] * 10, range(1, 11)) is None  # no price variation
    assert estimate_demand_elasticity([-1, 0, 100, 101, 102], [1, 1, 1, 1, 1]) is None  # bad prints dropped
