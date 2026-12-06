"""Command line.

    python -m bondpricer run                       # sample data end to end + quick benchmark
    python -m bondpricer price --bonds ... --quotes ... --trade-date 2026-12-04 [--curve ...]
    python -m bondpricer generate --n 100000 --out data/bench
    python -m bondpricer bench --n 100000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from . import __version__
from .io import load_bonds, load_calendars, load_curve, load_quotes, load_trades
from .market import QuoteLimits
from .pipeline import run_pipeline, write_results

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample"


def _price(args) -> int:
    t0 = time.perf_counter()
    calendars = load_calendars(Path(args.holidays) if args.holidays else None)
    term_sheets = load_bonds(Path(args.bonds), calendars)
    quotes, bad_quotes = load_quotes(Path(args.quotes))
    curve = load_curve(Path(args.curve), args.curve_frequency) if args.curve else None
    trades = load_trades(Path(args.trades)) if args.trades else None
    limits = QuoteLimits(max_age_days=args.max_quote_age_days)
    result = run_pipeline(term_sheets, quotes, date.fromisoformat(args.trade_date), curve=curve,
                          trades=trades, limits=limits, pre_rejected=bad_quotes)
    res_path, rej_path = write_results(result, Path(args.out))
    elapsed = time.perf_counter() - t0
    _print_table(result.rows)
    print(f"\n{len(result.rows)} bonds in {elapsed * 1000:.1f} ms  status: {json.dumps(result.status_counts())}")
    print(f"results -> {res_path}\nrejected quotes -> {rej_path}")
    return 0


def _print_table(rows: list[dict]) -> None:
    cols = [("bond_id", 18), ("status", 22), ("clean_price", 11), ("accrued_interest", 9),
            ("yield", 9), ("z_spread", 9), ("modified_duration", 9), ("convexity", 9), ("dv01", 8)]
    heads = {"accrued_interest": "accrued", "modified_duration": "mod_dur", "clean_price": "clean"}
    print("  ".join(heads.get(c, c).ljust(w) for c, w in cols))
    for r in rows:
        cells = []
        for c, w in cols:
            v = r.get(c, "")
            if v and c in ("yield", "z_spread"):
                v = f"{float(v) * 100:.4f}%"
            elif v and c not in ("bond_id", "status"):
                v = f"{float(v):.4f}"
            cells.append(str(v)[:w].ljust(w))
        print("  ".join(cells))


def _run(args) -> int:
    d = Path(args.data)
    print(f"bondpricer {__version__} — pricing sample data in {d}\n")
    ns = argparse.Namespace(
        bonds=d / "bonds.csv", quotes=d / "quotes.csv", curve=d / "curve.csv", trades=d / "trades.csv",
        holidays=d / "holidays.csv", trade_date=args.trade_date, out=args.out, curve_frequency=2,
        max_quote_age_days=5,
    )
    _price(ns)
    if not args.skip_bench:
        from .bench import run_benchmark
        print("\nBenchmark (synthetic random term sheets, seed 42):")
        run_benchmark(n=args.bench_n, seed=42, out=Path(args.out) / "benchmark.json")
    return 0


def _generate(args) -> int:
    from .synthetic import write_dataset
    paths = write_dataset(Path(args.out), n=args.n, seed=args.seed, trade_date=date.fromisoformat(args.trade_date))
    print("\n".join(str(p) for p in paths))
    return 0


def _bench(args) -> int:
    from .bench import run_benchmark
    run_benchmark(n=args.n, seed=args.seed, out=Path(args.out) if args.out else None)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondpricer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("price", help="price a portfolio from CSV files")
    p.add_argument("--bonds", required=True)
    p.add_argument("--quotes", required=True)
    p.add_argument("--trade-date", required=True)
    p.add_argument("--curve")
    p.add_argument("--curve-frequency", type=int, default=2)
    p.add_argument("--trades")
    p.add_argument("--holidays")
    p.add_argument("--max-quote-age-days", type=int, default=5)
    p.add_argument("--out", default="out")
    p.set_defaults(fn=_price)

    r = sub.add_parser("run", help="end-to-end demo on the bundled sample data")
    r.add_argument("--data", default=str(SAMPLE))
    r.add_argument("--trade-date", default="2026-12-04")
    r.add_argument("--out", default="out")
    r.add_argument("--bench-n", type=int, default=50_000)
    r.add_argument("--skip-bench", action="store_true")
    r.set_defaults(fn=_run)

    g = sub.add_parser("generate", help="write a random synthetic dataset")
    g.add_argument("--n", type=int, default=10_000)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--trade-date", default="2026-12-04")
    g.add_argument("--out", default="data/bench")
    g.set_defaults(fn=_generate)

    b = sub.add_parser("bench", help="throughput / latency benchmark")
    b.add_argument("--n", type=int, default=100_000)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--out")
    b.set_defaults(fn=_bench)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
