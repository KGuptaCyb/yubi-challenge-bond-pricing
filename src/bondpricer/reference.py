"""Arbitrary-precision scalar pricer (the oracle).

Uses ``decimal`` at 50 significant digits on the exact rational cash flows from
:mod:`bondpricer.cashflows`. It is ~1000x slower than the batch engine and is
used to (a) verify the float64 engine to ~1e-12 and (b) price single bonds
where an auditable, precision-first answer matters more than throughput.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction

from .cashflows import CashFlows
from .errors import ConvergenceError

PRECISION = 50
_CTX = Context(prec=PRECISION)

Y_LOWER = Decimal("-0.5")  # yield search bracket (annualised, compounded f times a year)
Y_UPPER = Decimal("5")


def D(x: Fraction | int | str | Decimal) -> Decimal:
    if isinstance(x, Fraction):
        return _CTX.divide(Decimal(x.numerator), Decimal(x.denominator))
    return Decimal(x)


@dataclass(frozen=True)
class ReferenceAnalytics:
    yield_: Decimal
    dirty: Decimal
    clean: Decimal
    accrued: Decimal
    macaulay_duration: Decimal  # years
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal  # price change per 100 face for 1bp, positive
    yield_elasticity: Decimal  # (dP/P) / (dy/y)


def _terms(cf: CashFlows, y: Decimal):
    f = Decimal(cf.frequency)
    base = 1 + y / f
    if base <= 0:
        raise ValueError("yield below -f is undefined")
    for a, e in zip(cf.amounts, cf.exponents):
        e_d = D(e)
        yield D(a), e_d, base ** (-e_d)


def dirty_price(cf: CashFlows, y: Decimal) -> Decimal:
    with localcontext(_CTX):
        return sum((a * df for a, _, df in _terms(cf, y)), Decimal(0))


def analytics(cf: CashFlows, y: Decimal) -> ReferenceAnalytics:
    with localcontext(_CTX):
        f = Decimal(cf.frequency)
        base = 1 + y / f
        p = s1 = s2 = Decimal(0)
        for a, e, df in _terms(cf, y):
            pv = a * df
            p += pv
            s1 += pv * e
            s2 += pv * e * (e + 1)
        accrued = D(cf.accrued)
        mac = s1 / (f * p)
        mod = mac / base
        conv = s2 / (f * f * base * base * p)
        return ReferenceAnalytics(
            yield_=y, dirty=p, clean=p - accrued, accrued=accrued,
            macaulay_duration=mac, modified_duration=mod, convexity=conv,
            dv01=mod * p / Decimal(10000), yield_elasticity=-mod * y,
        )


def yield_from_dirty(cf: CashFlows, dirty: Decimal, tol: Decimal = Decimal("1e-40")) -> Decimal:
    """Safeguarded Newton: Newton steps, falling back to bisection whenever a step
    leaves the bracket. Price is strictly decreasing in yield (all flows > 0),
    so the root is unique if it exists."""
    with localcontext(_CTX):
        lo, hi = Y_LOWER, Y_UPPER
        p_lo, p_hi = dirty_price(cf, lo), dirty_price(cf, hi)
        if not (p_hi <= dirty <= p_lo):
            raise ConvergenceError(f"price {dirty} outside the attainable range [{p_hi}, {p_lo}]")
        f = Decimal(cf.frequency)
        y = Decimal("0.05")
        for _ in range(500):
            p = s1 = Decimal(0)
            base = 1 + y / f
            for a, e, df in _terms(cf, y):
                p += a * df
                s1 += a * df * e
            g = p - dirty
            if abs(g) <= tol:
                return y
            if g > 0:
                lo = y
            else:
                hi = y
            deriv = -s1 / (f * base)
            y_new = y - g / deriv if deriv != 0 else (lo + hi) / 2
            if not (lo < y_new < hi):
                y_new = (lo + hi) / 2
            if abs(y_new - y) <= Decimal("1e-45"):
                return y_new
            y = y_new
        raise ConvergenceError("reference yield solver did not converge")
