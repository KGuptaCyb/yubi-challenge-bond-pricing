"""Vectorised float64 batch pricing engine (the production path).

Data layout
-----------
Cash flows of all bonds are stored *flat* (CSR-style): one entry per real cash
flow, ``offsets[i]:offsets[i+1]`` being bond ``i``'s slice and ``row[j]`` the
bond of flow ``j``. A dense ``(n_bonds, max_flows)`` matrix would be ~85% zero
padding on a realistic book (a 40y monthly bond has 480 flows, the average
bond ~57), so the flat layout does ~7x less arithmetic.

Pipeline
--------
1. ``compile_bond``  once per bond lifetime (term sheet -> per-period arrays)
2. ``CashFlowBook.from_bonds``  once per settlement date (array slicing)
3. ``BatchPricer`` kernels  per market tick: a few fused NumPy passes over the
   flat arrays, then a segmented sum (``np.add.reduceat``) per bond.

Determinism: kernels are fixed sequences of elementwise ops and segmented
sums whose order depends only on the input layout. No threads, no randomness:
identical inputs give bit-identical outputs (asserted by the test suite).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .bond import Bond
from .cashflows import CashFlows
from .compiled import CompiledBond, compile_bond, roll

Y_LOWER = -0.5  # yield bracket, annualised and compounded f times a year
Y_UPPER = 5.0
Z_LOWER = -0.5  # z-spread bracket, continuously compounded
Z_UPPER = 5.0
PRICE_TOL = 1e-11  # per 100 face
STEP_TOL = 1e-15
MAX_ITER = 100


@dataclass(frozen=True)
class CashFlowBook:
    bond_ids: tuple[str, ...]
    offsets: np.ndarray  # (n+1,) int64
    row: np.ndarray  # (n_flows,) bond index of each flow
    A: np.ndarray  # (n_flows,) amount per 100 face
    E: np.ndarray  # (n_flows,) exponent in compounding periods
    T: np.ndarray  # (n_flows,) ACT/365F years to payment (curve discounting)
    F: np.ndarray  # (n,) compounding frequency
    accrued: np.ndarray  # (n,)

    @property
    def n(self) -> int:
        return len(self.bond_ids)

    @property
    def starts(self) -> np.ndarray:
        return self.offsets[:-1]

    def segment_sum(self, x: np.ndarray) -> np.ndarray:
        """Per-bond sums of a flat per-flow array (every bond has >= 1 flow)."""
        return np.add.reduceat(x, self.starts)

    # ---------------------------------------------------------------- builders
    @classmethod
    def assemble(cls, ids, parts, F, accrued) -> "CashFlowBook":
        counts = np.array([len(p[0]) for p in parts], dtype=np.int64)
        offsets = np.zeros(len(parts) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        return cls(
            bond_ids=tuple(ids),
            offsets=offsets,
            row=np.repeat(np.arange(len(parts), dtype=np.int64), counts),
            A=np.concatenate([p[0] for p in parts]) if parts else np.zeros(0),
            E=np.concatenate([p[1] for p in parts]) if parts else np.zeros(0),
            T=np.concatenate([p[2] for p in parts]) if parts else np.zeros(0),
            F=np.asarray(F, dtype=float),
            accrued=np.asarray(accrued, dtype=float),
        )

    @classmethod
    def from_compiled(cls, compiled: list[CompiledBond], settlements: list[date]) -> "CashFlowBook":
        parts, acc = [], []
        for cb, s in zip(compiled, settlements):
            a, e, t, ai = roll(cb, s)
            parts.append((a, e, t))
            acc.append(ai)
        return cls.assemble([cb.bond.bond_id for cb in compiled], parts,
                             [cb.frequency for cb in compiled], acc)

    @classmethod
    def from_bonds(cls, bonds: list[Bond], settlements: list[date]) -> "CashFlowBook":
        return cls.from_compiled([compile_bond(b) for b in bonds], settlements)

    @classmethod
    def from_cashflows(cls, flows: list[CashFlows]) -> "CashFlowBook":
        """From the exact rational projection (used to cross-check the fast path)."""
        parts = [(np.array([float(x) for x in cf.amounts]), np.array([float(x) for x in cf.exponents]),
                  np.array([float(x) for x in cf.curve_times])) for cf in flows]
        return cls.assemble([cf.bond_id for cf in flows], parts, [cf.frequency for cf in flows],
                             [float(cf.accrued) for cf in flows])

    def take(self, idx) -> "CashFlowBook":
        idx = np.asarray(idx, dtype=np.int64)
        parts = [(self.A[self.offsets[i]:self.offsets[i + 1]], self.E[self.offsets[i]:self.offsets[i + 1]],
                  self.T[self.offsets[i]:self.offsets[i + 1]]) for i in idx]
        return self.assemble([self.bond_ids[i] for i in idx], parts, self.F[idx], self.accrued[idx])


@dataclass(frozen=True)
class Analytics:
    yield_: np.ndarray
    dirty: np.ndarray
    clean: np.ndarray
    accrued: np.ndarray
    macaulay_duration: np.ndarray  # years
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray  # per 100 face, for a 1bp fall in yield
    yield_elasticity: np.ndarray  # (dP/P)/(dy/y)


class BatchPricer:
    def __init__(self, book: CashFlowBook) -> None:
        self.book = book

    # ---------------------------------------------------------------- yield space
    def _pv(self, y: np.ndarray) -> np.ndarray:
        b = self.book
        # (1 + y/f)^-E as exp(-E * log1p(y/f)): log1p keeps precision for small y
        return b.A * np.exp(-b.E * np.log1p(y / b.F)[b.row])

    def dirty_from_yield(self, y) -> np.ndarray:
        return self.book.segment_sum(self._pv(np.asarray(y, dtype=float)))

    def analytics_from_yield(self, y) -> Analytics:
        b = self.book
        y = np.asarray(y, dtype=float)
        pv = self._pv(y)
        pve = pv * b.E
        p = b.segment_sum(pv)
        s1 = b.segment_sum(pve)
        s2 = b.segment_sum(pve * (b.E + 1.0))
        base = 1.0 + y / b.F
        mac = s1 / (b.F * p)
        mod = mac / base
        conv = s2 / (b.F * b.F * base * base * p)
        return Analytics(
            yield_=y, dirty=p, clean=p - b.accrued, accrued=b.accrued.copy(),
            macaulay_duration=mac, modified_duration=mod, convexity=conv,
            dv01=mod * p / 1e4, yield_elasticity=-mod * y,
        )

    def yield_from_dirty(self, dirty) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised safeguarded Newton. Returns (yield, converged_mask).

        Price is strictly decreasing in yield, so each bond has at most one root.
        Each bond keeps its own bracket [lo, hi]; a Newton step that leaves the
        bracket is replaced by bisection, so convergence is guaranteed for any
        price attainable inside [Y_LOWER, Y_UPPER]. Bonds outside that range
        are reported unconverged (NaN), never silently clamped.
        """
        b = self.book
        F = b.F

        def value_and_slope(y):
            pv = self._pv(y)
            return b.segment_sum(pv), -b.segment_sum(pv * b.E) / (F * (1.0 + y / F))

        def guess(target):
            # yield of a single flow of all remaining cash paid at the last date
            total = b.segment_sum(b.A)
            e_last = b.E[b.offsets[1:] - 1]
            return F * ((total / target) ** (1.0 / np.maximum(e_last, 1e-9)) - 1.0)

        return _solve_monotone(np.asarray(dirty, dtype=float), self.dirty_from_yield, value_and_slope,
                               guess, Y_LOWER, Y_UPPER, b.n)

    # ---------------------------------------------------------------- curve space
    def dirty_from_curve(self, curve, z) -> np.ndarray:
        b = self.book
        z = np.asarray(z, dtype=float)
        return b.segment_sum(b.A * np.exp(-(curve.zero_rate(b.T) + z[b.row]) * b.T))

    def zspread_from_dirty(self, curve, dirty) -> tuple[np.ndarray, np.ndarray]:
        """Constant continuously-compounded spread over the zero curve that reprices each bond."""
        b = self.book
        base = b.A * np.exp(-curve.zero_rate(b.T) * b.T)  # constant across iterations

        def price(z):
            return b.segment_sum(base * np.exp(-z[b.row] * b.T))

        def value_and_slope(z):
            pv = base * np.exp(-z[b.row] * b.T)
            return b.segment_sum(pv), -b.segment_sum(pv * b.T)

        return _solve_monotone(np.asarray(dirty, dtype=float), price, value_and_slope,
                               lambda target: np.zeros(b.n), Z_LOWER, Z_UPPER, b.n)


def _solve_monotone(target, price_fn, value_and_slope, guess_fn, lower, upper, n):
    """Solve price(x) = target for every bond, price strictly decreasing in x."""
    x = np.full(n, np.nan)
    p_max = price_fn(np.full(n, lower))
    p_min = price_fn(np.full(n, upper))
    feasible = np.isfinite(target) & (target > 0) & (target <= p_max) & (target >= p_min)
    safe_target = np.where(feasible, target, 1.0)

    with np.errstate(all="ignore"):
        xx = np.nan_to_num(guess_fn(safe_target), nan=0.05, posinf=0.05, neginf=0.05)
    xx = np.clip(xx, lower + 1e-6, upper - 1e-6)
    lo = np.full(n, lower)
    hi = np.full(n, upper)
    done = ~feasible

    for _ in range(MAX_ITER):
        if done.all():
            break
        p, slope = value_and_slope(xx)
        g = p - safe_target
        lo = np.where(g > 0, xx, lo)  # price too high -> rate too low
        hi = np.where(g <= 0, xx, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_new = xx - g / slope
        bad = ~np.isfinite(x_new) | (x_new <= lo) | (x_new >= hi)
        x_new = np.where(bad, 0.5 * (lo + hi), x_new)
        hit = np.abs(g) <= PRICE_TOL
        small = np.abs(x_new - xx) <= STEP_TOL * (1.0 + np.abs(xx))
        x_new = np.where(hit, xx, x_new)
        xx = np.where(done, xx, x_new)
        done = done | hit | small

    converged = feasible & done
    # a final check rather than trusting the step criterion: residual must be tiny
    resid = np.abs(price_fn(np.where(converged, xx, 0.0)) - safe_target)
    converged &= resid <= 1e-9
    x[converged] = xx[converged]
    return x, converged
