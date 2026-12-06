"""End-to-end batch job: term sheets + quotes (+ curve, trades) -> analytics.

Every input bond produces exactly one output row, in input order, with a
``status`` of ``OK`` or a stable error code. Failures are isolated per bond.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .compiled import compile_bond, roll
from .curve import ZeroCurve
from .demand import estimate_demand_elasticity
from .engine import BatchPricer, CashFlowBook
from .errors import PricingError
from .io import TermSheetRow
from .market import Quote, QuoteLimits, QuoteType, Rejection, select_quotes

OUTPUT_COLUMNS = [
    "bond_id", "status", "message", "settlement_date", "quote_type", "quote_value",
    "clean_price", "dirty_price", "accrued_interest", "yield", "z_spread",
    "macaulay_duration", "modified_duration", "convexity", "dv01", "yield_elasticity",
    "demand_elasticity", "demand_elasticity_ci_low", "demand_elasticity_ci_high", "demand_n_trades",
]


@dataclass
class PipelineResult:
    rows: list[dict] = field(default_factory=list)
    quote_rejections: list[Rejection] = field(default_factory=list)

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return counts


def run_pipeline(
    term_sheets: list[TermSheetRow],
    quotes: list[Quote],
    trade_date: date,
    *,
    curve: ZeroCurve | None = None,
    trades: dict[str, tuple[list[float], list[float]]] | None = None,
    limits: QuoteLimits = QuoteLimits(),
    pre_rejected: list[Rejection] | None = None,
) -> PipelineResult:
    result = PipelineResult(quote_rejections=list(pre_rejected or []))
    rows: dict[str, dict] = {}
    order: list[str] = []

    # Output rows are keyed by bond_id for valid bonds (unique: the loader rejects duplicates)
    # and by input row number for rejected term sheets, so a bad row that repeats a valid
    # bond's id can never overwrite that bond's result.
    def row(key) -> dict:
        if key not in rows:
            bond_id = key if isinstance(key, str) else key[1]
            rows[key] = {c: "" for c in OUTPUT_COLUMNS} | {"bond_id": bond_id, "status": "OK"}
            order.append(key)
        return rows[key]

    def fail(key, code: str, msg: str) -> None:
        r = row(key)
        if r["status"] == "OK":
            r["status"], r["message"] = code, msg

    valid = [ts for ts in term_sheets if ts.bond is not None]
    for ts in term_sheets:
        if ts.bond is None:
            fail(("invalid", ts.bond_id, ts.row_number), "INVALID_TERM_SHEET", ts.error or "")
        else:
            row(ts.bond_id)

    chosen, rejections = select_quotes(quotes, {ts.bond_id for ts in valid}, trade_date, limits)
    result.quote_rejections.extend(rejections)
    for rj in result.quote_rejections:
        # a rejected quote only fails the bond if no other valid quote survived
        if rj.bond_id in rows and rj.bond_id not in chosen:
            fail(rj.bond_id, rj.code, rj.message)

    # ---- build exact cash flows for every bond that can be priced
    ids: list[str] = []
    parts: list[tuple] = []
    freqs: list[int] = []
    accrued: list[float] = []
    flow_quotes: list[Quote] = []
    for ts in valid:
        b = ts.bond
        r = row(b.bond_id)
        settle = b.settlement_date(trade_date)
        r["settlement_date"] = settle.isoformat()
        if r["status"] != "OK":
            continue
        q = chosen.get(b.bond_id)
        if q is None:
            fail(b.bond_id, "NO_QUOTE", "no valid market quote")
            continue
        r["quote_type"], r["quote_value"] = q.quote_type.value, _fmt(q.value)
        if q.quote_type is QuoteType.Z_SPREAD and curve is None:
            fail(b.bond_id, "NO_CURVE", "z_spread quote but no curve supplied")
            continue
        try:
            a, e, t, ai = roll(compile_bond(b), settle)
        except PricingError as exc:
            fail(b.bond_id, exc.code, str(exc))
            continue
        ids.append(b.bond_id)
        parts.append((a, e, t))
        freqs.append(b.compounding_frequency)
        accrued.append(ai)
        flow_quotes.append(q)

    if ids:
        book = CashFlowBook.assemble(ids, parts, freqs, accrued)
        _price_batch(book, flow_quotes, curve, row, fail, limits)

    # ---- demand elasticity from trade prints (independent of quote status)
    for bond_id, (prices, qty) in (trades or {}).items():
        if bond_id not in rows:
            continue
        est = estimate_demand_elasticity(prices, qty)
        r = rows[bond_id]
        r["demand_n_trades"] = str(len(prices))
        if est is not None:
            r["demand_elasticity"] = _fmt(est.elasticity)
            r["demand_elasticity_ci_low"] = _fmt(est.ci_low)
            r["demand_elasticity_ci_high"] = _fmt(est.ci_high)

    result.rows = [rows[b] for b in order]
    return result


def _price_batch(cfm: CashFlowBook, quotes, curve, row, fail, limits: QuoteLimits) -> None:
    pricer = BatchPricer(cfm)
    n = cfm.n
    qtype = np.array([q.quote_type.value for q in quotes])
    qval = np.array([q.value for q in quotes], dtype=float)

    # 1. turn every quote into a dirty price
    dirty = np.full(n, np.nan)
    y = np.full(n, np.nan)
    is_y = qtype == QuoteType.YIELD.value
    is_p = qtype == QuoteType.CLEAN_PRICE.value
    is_z = qtype == QuoteType.Z_SPREAD.value
    if is_y.any():
        idx = np.flatnonzero(is_y)
        y[idx] = qval[idx]
        dirty[idx] = BatchPricer(cfm.take(idx)).dirty_from_yield(qval[idx])
    if is_p.any():
        dirty[is_p] = qval[is_p] + cfm.accrued[is_p]
    if is_z.any():
        idx = np.flatnonzero(is_z)
        dirty[idx] = BatchPricer(cfm.take(idx)).dirty_from_curve(curve, qval[idx])

    # 2. solve yields for price / spread quotes
    need = np.flatnonzero(~is_y)
    ok = np.ones(n, dtype=bool)
    if need.size:
        ys, conv = BatchPricer(cfm.take(need)).yield_from_dirty(dirty[need])
        y[need] = ys
        ok[need] = conv

    # 3. full analytics at the yield; z-spread against the curve
    an = pricer.analytics_from_yield(np.where(ok, y, 0.0))
    z = np.full(n, np.nan)
    if curve is not None:
        z, _ = pricer.zspread_from_dirty(curve, np.where(ok, an.dirty, np.nan))
        z[is_z] = qval[is_z]  # quoted spread is the input: report it exactly

    for i, bond_id in enumerate(cfm.bond_ids):
        if not ok[i]:
            fail(bond_id, "NO_CONVERGENCE",
                 f"no yield in [-50%, 500%] reproduces dirty price {dirty[i]:.6f}")
            continue
        if not limits.min_yield <= y[i] <= limits.max_yield:
            # e.g. a fat-fingered price: mathematically solvable, economically implausible
            fail(bond_id, "IMPLIED_YIELD_OUT_OF_BOUNDS",
                 f"quote implies yield {y[i]:.4%}, outside [{limits.min_yield:.0%}, {limits.max_yield:.0%}]")
            continue
        r = row(bond_id)
        r.update({
            "clean_price": _fmt(an.clean[i]),
            "dirty_price": _fmt(an.dirty[i]),
            "accrued_interest": _fmt(an.accrued[i]),
            "yield": _fmt(an.yield_[i]),
            "z_spread": _fmt(z[i]) if np.isfinite(z[i]) else "",
            "macaulay_duration": _fmt(an.macaulay_duration[i]),
            "modified_duration": _fmt(an.modified_duration[i]),
            "convexity": _fmt(an.convexity[i]),
            "dv01": _fmt(an.dv01[i]),
            "yield_elasticity": _fmt(an.yield_elasticity[i]),
        })


def _fmt(x: float) -> str:
    return f"{float(x):.10f}"


def write_results(result: PipelineResult, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.csv"
    with open(res_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(result.rows)
    rej_path = out_dir / "rejected_quotes.csv"
    with open(rej_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "code", "message"])
        for rj in result.quote_rejections:
            w.writerow([rj.bond_id, rj.code, rj.message])
    return res_path, rej_path
