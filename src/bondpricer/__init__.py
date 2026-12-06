"""bondpricer — deterministic, high-throughput fixed-income pricing engine.

Layers (each depends only on the ones above it):

    dates / daycount / calendars   exact calendar arithmetic (integers and Fractions)
    bond / schedule                term-sheet model and coupon schedule generation
    cashflows                      exact rational cash-flow projection for a settlement date
    reference                      arbitrary-precision (Decimal) scalar pricer: the oracle
    engine                         vectorised float64 batch pricer: the production path
    curve / market / demand        market data: zero curves, quote validation, demand elasticity
    pipeline / cli                 end-to-end batch job and command line
"""

__version__ = "1.0.0"
