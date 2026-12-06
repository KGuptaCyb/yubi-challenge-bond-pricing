"""Zero-coupon yield curve: construction from market par yields, and discounting.

Representation: knots ``(t_i, r_i)`` with ``r`` continuously compounded,
linear interpolation in ``r`` and flat extrapolation at both ends.
"""

from __future__ import annotations

import math

import numpy as np

from .errors import MarketDataError

MAX_ABS_RATE = 1.0


class ZeroCurve:
    def __init__(self, times, rates) -> None:
        t = np.asarray(times, dtype=float)
        r = np.asarray(rates, dtype=float)
        if t.ndim != 1 or t.size == 0 or t.size != r.size:
            raise MarketDataError("curve needs equal-length, non-empty tenor and rate arrays")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise MarketDataError("curve contains NaN/inf")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise MarketDataError("curve tenors must be positive and strictly increasing")
        if np.any(np.abs(r) > MAX_ABS_RATE):
            raise MarketDataError(f"curve rate outside +/-{MAX_ABS_RATE:.0%}")
        self.times = t
        self.rates = r

    def zero_rate(self, t):
        return np.interp(t, self.times, self.rates)

    def discount(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero_rate(t) * t)

    @classmethod
    def from_par_yields(cls, tenors, par_yields, frequency: int = 2) -> "ZeroCurve":
        """Bootstrap from par yields of bonds paying ``frequency`` coupons a year.

        Tenors up to one coupon period are money-market points (simple interest,
        ``df = 1/(1 + y t)``). Longer tenors must be a whole number of coupon
        periods; each par bond prices to exactly 1:
            sum_j (y/f) df(t_j) + df(T) = 1.
        Knots are solved left to right. The unknown rate enters through the
        interpolated discount factors between the previous knot and the new one,
        so each knot is a 1-D root find (monotone in r: bisection to 1e-15).
        """
        tenors = [float(x) for x in tenors]
        ys = [float(x) for x in par_yields]
        if len(tenors) != len(ys) or not tenors:
            raise MarketDataError("par curve needs equal-length, non-empty tenors and yields")
        if any(not math.isfinite(v) for v in tenors + ys):
            raise MarketDataError("par curve contains NaN/inf")
        if any(b <= a for a, b in zip(tenors, tenors[1:])) or tenors[0] <= 0:
            raise MarketDataError("par curve tenors must be positive and strictly increasing")
        if any(abs(y) > MAX_ABS_RATE for y in ys):
            raise MarketDataError("par yield outside +/-100%")

        knots_t: list[float] = []
        knots_r: list[float] = []
        period = 1.0 / frequency
        for T, y in zip(tenors, ys):
            if T <= period + 1e-12:
                df = 1.0 / (1.0 + y * T)
                if df <= 0:
                    raise MarketDataError(f"money-market point {T}y/{y} gives non-positive discount factor")
                knots_t.append(T)
                knots_r.append(-math.log(df) / T)
                continue
            n = round(T * frequency)
            if abs(n - T * frequency) > 1e-9:
                raise MarketDataError(f"tenor {T}y is not a whole number of {frequency}x/yr coupon periods")
            pay_t = np.arange(1, n + 1) / frequency

            def par_error(r: float) -> float:
                c = ZeroCurve(knots_t + [T], knots_r + [r])
                dfs = c.discount(pay_t)
                return float(y / frequency * dfs.sum() + dfs[-1] - 1.0)

            lo, hi = -MAX_ABS_RATE, MAX_ABS_RATE
            g_lo, g_hi = par_error(lo), par_error(hi)
            if g_lo * g_hi > 0:
                raise MarketDataError(f"cannot bootstrap tenor {T}y: no rate in +/-100% reprices par")
            for _ in range(200):  # bisection: robust and plenty fast for <100 knots
                mid = 0.5 * (lo + hi)
                g = par_error(mid)
                if g == 0 or hi - lo < 1e-16:
                    break
                if (g > 0) == (g_lo > 0):
                    lo, g_lo = mid, g
                else:
                    hi = mid
            knots_t.append(T)
            knots_r.append(0.5 * (lo + hi))
        return cls(knots_t, knots_r)
