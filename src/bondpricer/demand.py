"""Price elasticity of demand from trade prints.

The engine reports two different elasticities, because "price elasticity" means
two things on a bond desk:

* **Yield elasticity of price** (in :mod:`engine`): ``(dP/P)/(dy/y) = -D_mod * y``,
  how much the bond's price moves for a relative change in its yield.
* **Price elasticity of demand** (here): ``(dQ/Q)/(dP/P)``, how much investor demand
  (traded quantity) changes for a relative change in price. It is estimated from
  trade prints with the constant-elasticity model ``ln Q = a + e ln P + noise``
  fitted by OLS, with a t-distribution confidence interval for ``e``.

A desk uses the second one to size inventory and set the price at which a
retail allocation clears.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MIN_TRADES = 5

# two-sided 97.5% Student-t quantiles; beyond 30 dof the normal value is used
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120,
         17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
         25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t_quantile_975(dof: int) -> float:
    return _T975.get(dof, 1.96)


@dataclass(frozen=True)
class DemandElasticity:
    elasticity: float
    std_error: float
    ci_low: float
    ci_high: float
    n_trades: int
    r_squared: float


def estimate_demand_elasticity(prices, quantities) -> DemandElasticity | None:
    """OLS of ln(quantity) on ln(price). Returns ``None`` when the data cannot
    identify an elasticity (too few trades, non-positive values, or no price variation)."""
    p = np.asarray(prices, dtype=float)
    q = np.asarray(quantities, dtype=float)
    keep = np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)
    p, q = p[keep], q[keep]
    n = p.size
    if n < MIN_TRADES:
        return None
    x, y = np.log(p), np.log(q)
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 1e-18 * n:  # all trades at the same price: elasticity not identified
        return None
    beta = float(((x - xm) * (y - ym)).sum() / sxx)
    resid = y - (ym + beta * (x - xm))
    sse = float((resid**2).sum())
    syy = float(((y - ym) ** 2).sum())
    dof = n - 2
    se = math.sqrt(sse / dof / sxx)
    t = t_quantile_975(dof)
    return DemandElasticity(
        elasticity=beta, std_error=se, ci_low=beta - t * se, ci_high=beta + t * se,
        n_trades=n, r_squared=1.0 - sse / syy if syy > 0 else 1.0,
    )
