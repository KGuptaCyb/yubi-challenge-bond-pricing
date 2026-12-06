**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Khushi Gupta
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCY10036
**GitHub Repository Link:** https://github.com/KGuptaCyb/yubi-challenge-bond-pricing
**Target Commit Hash:** `c8f6a8ceeb1a0002734baaef242336bb08fc13b6`

### 1. Problem Definition
Price fixed-rate bonds exactly as the market does (day counts, stubs, end-of-month rules, calendars, settlement lags) for a large book, quickly and with identical answers on every run. "Price elasticity" has two readings, and both are delivered: price sensitivity to yield (duration, convexity, DV01, yield elasticity) and investor demand response to price, estimated from trade prints.

### 2. Solution Approach
1. Supply term sheets, quotes (yield, clean price or z-spread), an optional par curve, trades and holidays as CSVs.
2. One command validates everything. A bad row gets a status code and never aborts the batch.
3. Each bond gets one output row: prices, accrued interest, yield, z-spread, risk and demand elasticity.

**Trade-offs:** two implementations. An exact `Fraction`/50-digit `Decimal` path is the specification and a float64 NumPy path is production, with parity tests binding them. NumPy over Rust: the workload is data-parallel, and Python keeps the conventions reviewable. Refuse rather than guess: ambiguous quotes, inconsistent curves and implausible implied yields are rejected.

### 3. User Interface
CLI, CSV in and out (fits batch jobs), with a printed status table.

### 4. System Architecture & Technical Approach
Dirty price `P = Σ aᵢ(1+y/f)^(−eᵢ)`, with `eᵢ` the compounding periods to flow `i` (Excel/QuantLib convention); risk measures are analytic sums. Yield and z-spread use **safeguarded Newton**: each bond keeps a bracket and bisects when Newton leaves it. Price is monotone, so convergence is guaranteed and unattainable prices are reported, never clamped.

Work is staged by change frequency:
* **Compile** (once per bond lifetime): integer day counts give correctly rounded floats.
* **Roll** (once per settlement date): array slicing.
* **Price** (every tick): fused NumPy passes over a **flat CSR layout**, with per-bond `np.add.reduceat`. A dense matrix would be ~85% padding.

The zero curve is bootstrapped from par yields.

### 5. Invariants, Concurrency & Edge Conditions
Property-tested over random term sheets:
* clean + accrued = dirty; 0 ≤ accrued ≤ current coupon
* Price strictly decreasing and convex in yield; round trips for yield and z-spread; DV01 equals the finite difference
* Exact par at yield = coupon (ICMA); the dirty price drops by the coupon across a payment
* **Determinism:** bit-identical reruns, and a bond's result is identical alone, batched or shuffled
* One row per input bond; bad rows are isolated

Single-threaded by design: no shared state and a fixed reduction order are what make results deterministic.

Edge cases: coupon-date settlement, holidays, Feb-29/31st anchors, stubs, zero-coupons, negative and 60% yields, stale/duplicate/NaN quotes, inconsistent curves, fat-finger prices.

### 6. Empirical Benchmarks
Apple M1, 1 core, Python 3.12, NumPy 2.5.5; 100,000 seeded random bonds (all conventions, 10 days–40 years, 5.6M flows).

| Metric | Result |
|---|---|
| Price + full risk | **1,278,925 bonds/s** (24× naive loop) |
| Yield from price | 143,155 bonds/s, 100% converged |
| Z-spread from price | 61,233 bonds/s |
| Single-bond latency | p50 17.5 µs, p99 20.3 µs |
| Max error vs 50-digit oracle | 1.1e-13 per 100 face |
| Excel `PRICE` doc example | 94.634361621 (expected 94.63436162) |

Also verified against QuantLib (price, accrued, duration, convexity).

### 7. Trade-Off Analysis & Scalability Limits
Float64 plus a Decimal oracle, not Decimal everywhere (~1000× slower). Cached compiled schedules trade memory for speed.

**At 10× scale** (1M bonds, 56M flows):
1. **Compile** (~80 s, single-threaded): compile incrementally on term-sheet change, persist, and parallelise across processes; bonds are independent.
2. **Pricing passes** touch ~1.3 GB each: shard bonds across workers and route ticks to the affected shard.
3. **The yield solve** iterates the whole book: compact the active set and warm-start from the previous tick.

Out of scope: callable, floating-rate and ex-coupon bonds; multi-curve setups.

### 8. AI Assistance Audit Log
**Tool:** Claude (Opus 5.5) via Claude Code, for code, tests and docs. The verification layers caught these flaws:
1. **ICMA reference periods.** Notional periods were anchored on each coupon's end date, so a 28-Feb coupon of a 30th-paying bond got a 28-Nov start. *Found by* QuantLib parity. *Fix:* anchor to maturity, as ICMA Rule 251 specifies.
2. **Zero-coupon shortcut.** "Every ICMA period is 1/f" was applied to zero-coupons, giving a price error of 284. *Found by* the oracle check in the benchmark. *Fix:* coupon bonds only.
3. **Duplicate IDs.** A rejected duplicate row overwrote the original bond's result. *Found by* the isolation test. *Fix:* key rejected rows by row number.
4. **Wrong invariant.** Exact par at yield = coupon under 30/360 is false, because Feb-28 to Feb-28 of a leap year counts 358 days. *Fix:* the invariant is scoped to ICMA, with the reason documented.
