"""CSV loaders. Every loader returns (good records, per-row rejections) — a
malformed row is reported, never fatal to the batch."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .bond import Bond
from .calendars import BusinessDayConvention, CalendarRegistry
from .curve import ZeroCurve
from .daycount import DayCount
from .errors import MarketDataError, TermSheetError
from .market import Quote, QuoteType, Rejection


@dataclass(frozen=True)
class TermSheetRow:
    row_number: int
    bond_id: str
    bond: Bond | None
    error: str | None


def _read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(fh)]


def _date(s: str) -> date:
    return date.fromisoformat(s)


def _bool(s: str, default: bool) -> bool:
    if s == "":
        return default
    if s.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if s.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise ValueError(f"not a boolean: {s!r}")


def _decimal(s: str, field: str) -> Decimal:
    try:
        d = Decimal(s)
    except InvalidOperation:
        raise ValueError(f"{field}: not a number: {s!r}") from None
    if not d.is_finite():
        raise ValueError(f"{field}: must be finite")
    return d


def load_calendars(path: Path | None) -> CalendarRegistry:
    reg = CalendarRegistry()
    if path is None:
        return reg
    grouped: dict[str, set[date]] = {}
    for row in _read(path):
        grouped.setdefault(row["calendar"].upper(), set()).add(_date(row["date"]))
    for name, days in grouped.items():
        reg.register(name, days)
    return reg


def load_bonds(path: Path, calendars: CalendarRegistry) -> list[TermSheetRow]:
    out: list[TermSheetRow] = []
    seen: set[str] = set()
    for i, row in enumerate(_read(path), start=2):  # row 1 is the header
        bond_id = row.get("bond_id", "")
        try:
            if bond_id in seen:
                raise TermSheetError(f"duplicate bond_id {bond_id!r}")
            first = row.get("first_coupon_date", "")
            bond = Bond(
                bond_id=bond_id,
                coupon_rate=_decimal(row["coupon_rate"], "coupon_rate"),
                frequency=int(row["frequency"]),
                issue_date=_date(row["issue_date"]),
                maturity_date=_date(row["maturity_date"]),
                day_count=DayCount.parse(row["day_count"]),
                first_coupon_date=_date(first) if first else None,
                end_of_month=_bool(row.get("end_of_month", ""), True),
                settlement_days=int(row.get("settlement_days") or 1),
                calendar=calendars.get(row.get("calendar") or "WEEKENDS"),
                business_day_convention=BusinessDayConvention.parse(
                    row.get("business_day_convention") or "FOLLOWING"),
                redemption=_decimal(row.get("redemption") or "100", "redemption"),
            )
            seen.add(bond_id)
            out.append(TermSheetRow(i, bond_id, bond, None))
        except (TermSheetError, ValueError, KeyError) as exc:
            msg = f"missing column {exc}" if isinstance(exc, KeyError) else str(exc)
            out.append(TermSheetRow(i, bond_id or f"<row {i}>", None, msg))
    return out


def load_quotes(path: Path) -> tuple[list[Quote], list[Rejection]]:
    quotes, rejected = [], []
    for i, row in enumerate(_read(path), start=2):
        bond_id = row.get("bond_id", "") or f"<row {i}>"
        try:
            as_of = row.get("as_of", "")
            quotes.append(Quote(
                bond_id=bond_id,
                quote_type=QuoteType(row["quote_type"].strip().lower()),
                value=float(row["value"]),
                as_of=datetime.fromisoformat(as_of) if as_of else None,
            ))
        except (ValueError, KeyError) as exc:
            rejected.append(Rejection(bond_id, "INVALID_QUOTE", f"row {i}: {exc}"))
    return quotes, rejected


def load_curve(path: Path, par_frequency: int = 2) -> ZeroCurve:
    """``tenor_years,par_yield`` (bootstrapped) or ``tenor_years,zero_rate`` (continuous)."""
    rows = _read(path)
    if not rows:
        raise MarketDataError(f"curve file {path} is empty")
    try:
        tenors = [float(r["tenor_years"]) for r in rows]
        if "par_yield" in rows[0]:
            return ZeroCurve.from_par_yields(tenors, [float(r["par_yield"]) for r in rows], par_frequency)
        if "zero_rate" in rows[0]:
            return ZeroCurve(tenors, [float(r["zero_rate"]) for r in rows])
    except (KeyError, ValueError) as exc:
        raise MarketDataError(f"bad curve file {path}: {exc}") from None
    raise MarketDataError("curve file needs a par_yield or zero_rate column")


def load_trades(path: Path) -> dict[str, tuple[list[float], list[float]]]:
    out: dict[str, tuple[list[float], list[float]]] = {}
    for row in _read(path):
        try:
            p, q = float(row["price"]), float(row["quantity"])
        except (KeyError, ValueError):
            continue  # unusable print: skipped, the estimator reports n_trades
        prices, qty = out.setdefault(row.get("bond_id", ""), ([], []))
        prices.append(p)
        qty.append(q)
    return out
