"""Typed errors. Each carries a stable machine-readable ``code`` that ends up in
the output file's ``status`` column, so one bad instrument never aborts a batch."""


class PricingError(Exception):
    code = "PRICING_ERROR"


class TermSheetError(PricingError):
    code = "INVALID_TERM_SHEET"


class SettlementError(PricingError):
    code = "INVALID_SETTLEMENT"


class MarketDataError(PricingError):
    code = "INVALID_MARKET_DATA"


class ConvergenceError(PricingError):
    code = "NO_CONVERGENCE"
