"""Market quote model and validation.

Bad market data is the most common production failure for a pricer, so every
quote passes explicit checks and failures become per-bond status codes rather
than exceptions that kill the batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum


class QuoteType(str, Enum):
    CLEAN_PRICE = "clean_price"  # per 100 face
    YIELD = "yield"  # decimal, compounded at the bond's coupon frequency
    Z_SPREAD = "z_spread"  # decimal, continuous, over the supplied zero curve


@dataclass(frozen=True)
class Quote:
    bond_id: str
    quote_type: QuoteType
    value: float
    as_of: datetime | None = None


@dataclass(frozen=True)
class QuoteLimits:
    min_price: float = 1e-6
    max_price: float = 1000.0
    min_yield: float = -0.10
    max_yield: float = 1.00
    min_spread: float = -0.10
    max_spread: float = 1.00
    max_age_days: int | None = 5


@dataclass(frozen=True)
class Rejection:
    bond_id: str
    code: str
    message: str


def validate_quote(q: Quote, trade_date: date, limits: QuoteLimits) -> Rejection | None:
    v = q.value
    if not math.isfinite(v):
        return Rejection(q.bond_id, "INVALID_QUOTE", f"non-finite value {v}")
    bounds = {
        QuoteType.CLEAN_PRICE: (limits.min_price, limits.max_price),
        QuoteType.YIELD: (limits.min_yield, limits.max_yield),
        QuoteType.Z_SPREAD: (limits.min_spread, limits.max_spread),
    }[q.quote_type]
    if not bounds[0] <= v <= bounds[1]:
        return Rejection(q.bond_id, "QUOTE_OUT_OF_BOUNDS",
                         f"{q.quote_type.value}={v} outside [{bounds[0]}, {bounds[1]}]")
    if q.as_of is not None:
        if q.as_of.date() > trade_date:
            return Rejection(q.bond_id, "FUTURE_QUOTE", f"as_of {q.as_of} is after trade date {trade_date}")
        if limits.max_age_days is not None and (trade_date - q.as_of.date()).days > limits.max_age_days:
            return Rejection(q.bond_id, "STALE_QUOTE",
                             f"as_of {q.as_of} older than {limits.max_age_days} days")
    return None


def select_quotes(
    quotes: list[Quote], known_ids: set[str], trade_date: date, limits: QuoteLimits = QuoteLimits()
) -> tuple[dict[str, Quote], list[Rejection]]:
    """Validate quotes and pick one per bond (latest ``as_of`` wins).

    Two quotes for one bond with no way to order them are ambiguous; we refuse
    to guess and reject the bond's quotes.
    """
    rejections: list[Rejection] = []
    by_bond: dict[str, list[Quote]] = {}
    for q in quotes:
        if q.bond_id not in known_ids:
            rejections.append(Rejection(q.bond_id, "UNKNOWN_BOND", "quote for a bond with no valid term sheet"))
            continue
        r = validate_quote(q, trade_date, limits)
        if r:
            rejections.append(r)
        else:
            by_bond.setdefault(q.bond_id, []).append(q)

    chosen: dict[str, Quote] = {}
    for bond_id, qs in by_bond.items():
        if len(qs) == 1:
            chosen[bond_id] = qs[0]
            continue
        if any(q.as_of is None for q in qs):
            rejections.append(Rejection(bond_id, "DUPLICATE_QUOTE", f"{len(qs)} quotes without timestamps"))
            continue
        qs = sorted(qs, key=lambda q: q.as_of)
        if qs[-1].as_of == qs[-2].as_of:
            rejections.append(Rejection(bond_id, "DUPLICATE_QUOTE", f"two quotes at {qs[-1].as_of}"))
            continue
        chosen[bond_id] = qs[-1]
    return chosen, rejections
