"""Regenerate data/sample/trades.csv: synthetic trade prints with a known
constant price elasticity of demand per bond, plus multiplicative noise.
Deterministic (seeded); run: python scripts/make_sample_trades.py"""

import csv
import math
import random
from pathlib import Path

TRUE_ELASTICITY = {"GSEC-7.10-2034": -1.2, "CORP-AAA-8.50-2030": -2.5, "NCD-MONTHLY-2028": -4.0,
                   "HIGH-YIELD-2029": -0.6}
REF_PRICE = {"GSEC-7.10-2034": 102.5, "CORP-AAA-8.50-2030": 103.0, "NCD-MONTHLY-2028": 100.75,
             "HIGH-YIELD-2029": 101.6}


def main() -> None:
    rng = random.Random(2026)
    out = Path(__file__).resolve().parents[1] / "data" / "sample" / "trades.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "price", "quantity"])
        for bond_id, e in TRUE_ELASTICITY.items():
            for _ in range(60):
                p = REF_PRICE[bond_id] * math.exp(rng.gauss(0, 0.01))
                q = 5_000_000 * (p / REF_PRICE[bond_id]) ** e * math.exp(rng.gauss(0, 0.05))
                w.writerow([bond_id, f"{p:.4f}", f"{q:.0f}"])
        w.writerow(["NO-QUOTE-2030", "99.5", "1000000"])  # too few prints: not identified


if __name__ == "__main__":
    main()
