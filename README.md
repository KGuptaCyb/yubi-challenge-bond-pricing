# Yubi Engineering Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput pricing engine for fixed-rate bonds. It takes term
sheets and market quotes (yields, clean prices or z-spreads over a bootstrapped zero
curve) and produces clean/dirty price, accrued interest, yield, z-spread, Macaulay and
modified duration, convexity, DV01, yield elasticity of price, and the price elasticity
of demand estimated from trade prints.

It agrees with Excel `PRICE()`/`YIELD()`, with QuantLib, and with its own 50-digit
arbitrary-precision oracle (to 1e-13 per 100 face). It prices and risks **1.28 M bonds/s**
on one laptop core, and identical inputs always produce bit-identical outputs.

## Run it (one command)

```bash
docker build -t yubi-bond-pricer . && docker run --rm yubi-bond-pricer
```

or, without Docker (Python 3.12):

```bash
make run
```

Both install pinned dependencies, run the full test suite, price the sample portfolio
in `data/sample/` and run a 50,000-bond benchmark. `make run` takes ~60 s from a clean
checkout on an Apple M1. The Docker build runs the tests too, so if any invariant fails, no image is built.

Price your own data (any CSVs in the formats below):

```bash
make price DATA=path/to/dir TRADE_DATE=2026-12-04
# or: PYTHONPATH=src python -m bondpricer price --bonds b.csv --quotes q.csv --curve c.csv --trade-date 2026-12-04
```

Stress it with unseen random data: `python -m bondpricer generate --n 100000 --seed 7 --out data/bench`.

## Architecture and execution flow

```
 bonds.csv ─► io.load_bonds ─► Bond (validated term sheet) ─► schedule.generate_schedule
                                         │                        (backward from maturity, EOM,
                                         │                         stubs, business-day rolls)
                                         ▼
                          ┌── cashflows.build_cashflows   exact Fractions ──► reference.py
                          │   (the specification)                            50-digit Decimal oracle
                          │                                                       ▲ parity tests
                          └── compiled.compile_bond  once per bond lifetime        │
                              integer day counts, correctly-rounded floats         │
                                         │                                         │
                              compiled.roll  once per settlement date              │
                                         ▼                                         │
 quotes.csv ─► market.select_quotes ─► engine.CashFlowBook (flat CSR arrays) ─► engine.BatchPricer
 curve.csv  ─► curve.ZeroCurve.from_par_yields (bootstrap)    │   vectorised NumPy kernels:
 trades.csv ─► demand.estimate_demand_elasticity              │   price+risk, yield solve, z-spread
                                                              ▼
                                    pipeline.run_pipeline ─► out/results.csv, out/rejected_quotes.csv
```

The work is staged by how often each input changes:

| Stage | Runs | Cost (100k bonds, 5.6M cash flows) |
|---|---|---|
| `compile_bond`: schedule, per-period accruals and coupons | once per bond lifetime | 7.9 s (cacheable) |
| `roll`: project to a settlement date | once per day | 2.0 s |
| `BatchPricer`: price + full risk for a quote tick | every tick | 78 ms (1.28 M bonds/s) |

| Module | Responsibility |
|---|---|
| `dates`, `daycount`, `calendars` | Exact calendar arithmetic. Day counts return `Fraction`s: 30/360 US (SIA, with Feb EOM rules), 30E/360, ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA (Rule 251 notional periods). Business-day calendars with holiday files; Following / Modified Following / Preceding / Unadjusted |
| `bond`, `schedule` | Validated term sheet (`Decimal` coupon, so 7.10% is exact). Schedules roll back from maturity with each date computed directly (no 31st→28th drift); short and long first stubs; zero-coupons |
| `cashflows` | The specification: exact rational cash flows, accrued interest and compounding exponents (Excel/QuantLib conventions, documented in the module) |
| `reference` | 50-digit `Decimal` pricer and yield solver, used as the oracle |
| `compiled`, `engine` | Production path: integer-exact compilation, CSR flat layout, vectorised safeguarded-Newton solvers for yield and z-spread |
| `curve` | Zero curve bootstrapped from par yields (exactly reprices every input instrument); rejects inconsistent curves |
| `market` | Quote validation: bounds, NaN, stale, future-dated, duplicates, unknown bonds |
| `demand` | Price elasticity of demand: log-log OLS with t confidence interval |
| `pipeline`, `cli` | Batch job; every input bond gets exactly one output row with a status code |

## Inputs

| File | Columns |
|---|---|
| `bonds.csv` | `bond_id, coupon_rate` (decimal), `frequency` (0 = zero-coupon, 1, 2, 4, 12), `issue_date, maturity_date, day_count`, optional `first_coupon_date, end_of_month, settlement_days, calendar, business_day_convention, redemption` |
| `quotes.csv` | `bond_id, quote_type` (`yield` / `clean_price` / `z_spread`), `value`, optional `as_of` (ISO timestamp; latest wins) |
| `curve.csv` | `tenor_years, par_yield` (bootstrapped, semiannual by default) or `tenor_years, zero_rate` (continuous) |
| `trades.csv` | `bond_id, price, quantity` |
| `holidays.csv` | `calendar, date` |

## Outputs (`out/results.csv`)

One row per input bond, in input order. `status` is `OK` or one of:
`INVALID_TERM_SHEET, INVALID_SETTLEMENT, NO_QUOTE, INVALID_QUOTE, QUOTE_OUT_OF_BOUNDS,
STALE_QUOTE, FUTURE_QUOTE, DUPLICATE_QUOTE, NO_CURVE, NO_CONVERGENCE,
IMPLIED_YIELD_OUT_OF_BOUNDS`. Prices are per 100 face; yields and spreads are decimals;
durations are in years; DV01 is per 100 face per basis point.

## Tests

`make test`: 100 tests in ~20 s, property-based ones derandomised so every run is identical.

* `test_conventions.py`: day counts vs QuantLib across random date pairs, 30/360 Feb rules, ICMA stubs by hand, calendars, schedules (EOM, drift, stubs, invalid term sheets)
* `test_pricing.py`: Excel `PRICE`/`YIELD` documentation examples, QuantLib parity for price, accrued, duration and convexity, fast path vs exact `Fraction` path, float engine vs 50-digit oracle
* `test_invariants.py`: clean + accrued = dirty; accrued is bounded by the current coupon; price is strictly decreasing and convex in yield; yield→price→yield round trip; DV01 matches a finite difference; duration bounds; pull to par; the coupon drop across a payment date; z-spread round trip; flat curve equals yield pricing; bit-identical reruns; results independent of batch order and size; a 10k-bond stress test
* `test_market_data.py`: quote validation, curve bootstrap round trip, demand elasticity recovery
* `test_end_to_end.py`: the sample run, byte-identical output files, garbage rows isolated, unseen generated data through the public CLI, fat-finger detection

See [SUBMISSION.md](SUBMISSION.md) for the design rationale, benchmarks and trade-offs.
