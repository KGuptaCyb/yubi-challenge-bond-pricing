"""Benchmark: throughput, latency percentiles, accuracy vs the Decimal oracle,
speed-up vs a naive per-bond Python loop, and a determinism check."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from . import reference
from .cashflows import build_cashflows
from .curve import ZeroCurve
from .compiled import compile_bond
from .engine import BatchPricer, CashFlowBook
from .synthetic import random_bonds

TRADE_DATE = date(2026, 12, 4)


def _best_of(fn, repeats: int = 5) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _naive_dirty(bonds) -> list[float]:
    """Baseline: a straightforward per-bond, per-flow Python loop over the same flows."""
    return [sum(a * (1 + y / f) ** (-e) for a, e in zip(amts, exps)) for amts, exps, f, y in bonds]


def run_benchmark(n: int = 100_000, seed: int = 42, out: Path | None = None) -> dict:
    rng = np.random.default_rng(seed)
    bonds = random_bonds(n, seed, TRADE_DATE)

    settles = [b.settlement_date(TRADE_DATE) for b in bonds]
    t0 = time.perf_counter()
    compiled = [compile_bond(b) for b in bonds]
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    cfm = CashFlowBook.from_compiled(compiled, settles)
    t_build = time.perf_counter() - t0
    sample = random.Random(seed).sample(range(n), min(n, 300))
    flows = {i: build_cashflows(bonds[i], settles[i]) for i in sample}  # exact path, for the oracle

    pricer = BatchPricer(cfm)
    y = rng.uniform(-0.02, 0.25, n)
    t_price = _best_of(lambda: pricer.analytics_from_yield(y))
    an = pricer.analytics_from_yield(y)
    t_solve = _best_of(lambda: pricer.yield_from_dirty(an.dirty), 3)
    y_back, conv = pricer.yield_from_dirty(an.dirty)
    curve = ZeroCurve.from_par_yields([0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40],
                                      [0.0575, 0.059, 0.061, 0.0625, 0.0645, 0.066, 0.067, 0.069, 0.07,
                                       0.0705, 0.0705])
    t_z = _best_of(lambda: pricer.zspread_from_dirty(curve, an.dirty), 3)

    # naive loop baseline on a subsample
    k = min(n, 5_000)
    naive_in = [(cfm.A[cfm.offsets[i]:cfm.offsets[i + 1]].tolist(), cfm.E[cfm.offsets[i]:cfm.offsets[i + 1]].tolist(),
                 cfm.F[i], y[i]) for i in range(k)]
    t_naive = _best_of(lambda: _naive_dirty(naive_in), 1) * (n / k)

    # single-bond latency (one tick for one bond through the vectorised path)
    one = BatchPricer(cfm.take(np.array([0])))
    lat = []
    for i in range(2_000):
        yy = np.array([0.05 + 1e-6 * i])
        t1 = time.perf_counter_ns()
        one.analytics_from_yield(yy)
        lat.append(time.perf_counter_ns() - t1)
    lat_us = np.percentile(np.array(lat) / 1e3, [50, 99, 99.9])

    # accuracy vs the 50-digit Decimal oracle (exact rational cash flows) on a random sample
    max_price_err = max_yield_err = 0.0
    for i in sample:
        ref = reference.dirty_price(flows[i], Decimal(repr(float(y[i]))))
        max_price_err = max(max_price_err, abs(float(ref) - float(an.dirty[i])))
        max_yield_err = max(max_yield_err, abs(float(y_back[i]) - float(y[i])))

    # determinism: two independent runs, identical bytes
    h = [hashlib.sha256(BatchPricer(CashFlowBook.from_compiled(compiled, settles)).analytics_from_yield(y)
                        .dirty.tobytes()).hexdigest() for _ in range(2)]

    report = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "system": platform.system(), "cpus": os.cpu_count()},
        "n_bonds": n, "seed": seed, "trade_date": TRADE_DATE.isoformat(),
        "max_flows_per_bond": int(np.diff(cfm.offsets).max()),
        "total_cash_flows": int(cfm.A.size),
        "compile_seconds": round(t_compile, 4),
        "settlement_roll_seconds": round(t_build, 4),
        "price_and_risk_seconds": round(t_price, 5),
        "price_and_risk_bonds_per_sec": round(n / t_price),
        "yield_solve_seconds": round(t_solve, 5),
        "yield_solve_bonds_per_sec": round(n / t_solve),
        "yield_solve_converged_pct": round(100.0 * conv.mean(), 4),
        "zspread_solve_bonds_per_sec": round(n / t_z),
        "naive_python_loop_bonds_per_sec": round(n / t_naive),
        "vectorised_speedup_vs_naive": round(t_naive / t_price, 1),
        "single_bond_latency_us": {"p50": round(lat_us[0], 2), "p99": round(lat_us[1], 2),
                                   "p99_9": round(lat_us[2], 2)},
        "max_abs_dirty_err_vs_decimal_per100": max_price_err,
        "max_abs_yield_roundtrip_err": max_yield_err,
        "deterministic": h[0] == h[1],
    }
    _print(report)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"benchmark -> {out}")
    return report


def _print(r: dict) -> None:
    lat = r["single_bond_latency_us"]
    lines = [
        ("bonds / cash flows", f"{r['n_bonds']:,} / {r['total_cash_flows']:,}"),
        ("compile term sheets", f"{r['compile_seconds']:.2f} s (once per bond lifetime)"),
        ("roll to settlement date", f"{r['settlement_roll_seconds']:.2f} s (once per day)"),
        ("price + full risk, vectorised", f"{r['price_and_risk_bonds_per_sec']:,} bonds/s"),
        ("naive per-bond Python loop", f"{r['naive_python_loop_bonds_per_sec']:,} bonds/s "
                                       f"(engine is {r['vectorised_speedup_vs_naive']}x faster)"),
        ("yield from price (Newton+bisect)", f"{r['yield_solve_bonds_per_sec']:,} bonds/s, "
                                             f"{r['yield_solve_converged_pct']}% converged"),
        ("z-spread from price", f"{r['zspread_solve_bonds_per_sec']:,} bonds/s"),
        ("single-bond latency", f"p50 {lat['p50']} us, p99 {lat['p99']} us, p99.9 {lat['p99_9']} us"),
        ("max |float - Decimal oracle|", f"{r['max_abs_dirty_err_vs_decimal_per100']:.2e} per 100 face"),
        ("max yield round-trip error", f"{r['max_abs_yield_roundtrip_err']:.2e}"),
        ("bit-identical reruns", str(r["deterministic"])),
    ]
    for k, v in lines:
        print(f"  {k:<38} {v}")
