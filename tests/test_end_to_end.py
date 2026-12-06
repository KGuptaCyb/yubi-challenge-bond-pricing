"""End-to-end: the sample dataset through the CLI, failure isolation, determinism."""

from __future__ import annotations

import csv
import shutil
from datetime import date
from pathlib import Path

import pytest

from bondpricer.cli import main
from bondpricer.io import load_bonds, load_calendars, load_quotes
from bondpricer.pipeline import OUTPUT_COLUMNS, run_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"

EXPECTED_STATUS = {
    "STALE-QUOTE-2032": "STALE_QUOTE",
    "NO-QUOTE-2030": "NO_QUOTE",
    "BAD-PRICE-2031": "QUOTE_OUT_OF_BOUNDS",
    "MATURED-2026": "INVALID_SETTLEMENT",
    "BAD-TERMS-2020": "INVALID_TERM_SHEET",
    "BAD-FIRSTCPN-2030": "INVALID_TERM_SHEET",
    "UNREACHABLE-PRICE-2027": "NO_CONVERGENCE",
}


def _run_cli(out: Path) -> list[dict]:
    assert main(["run", "--data", str(SAMPLE), "--out", str(out), "--skip-bench"]) == 0
    with open(out / "results.csv") as fh:
        return list(csv.DictReader(fh))


def test_sample_run_statuses(tmp_path):
    rows = _run_cli(tmp_path)
    with open(SAMPLE / "bonds.csv") as fh:
        input_ids = [r["bond_id"] for r in csv.DictReader(fh)]
    assert [r["bond_id"] for r in rows] == input_ids  # one row per input bond, input order
    assert list(rows[0]) == OUTPUT_COLUMNS
    for r in rows:
        assert r["status"] == EXPECTED_STATUS.get(r["bond_id"], "OK"), r
        if r["status"] == "OK":
            assert float(r["dirty_price"]) == pytest.approx(float(r["clean_price"]) + float(r["accrued_interest"]),
                                                            abs=1e-9)
            assert r["z_spread"] != ""


def test_sample_run_specific_values(tmp_path):
    rows = {r["bond_id"]: r for r in _run_cli(tmp_path)}
    g = rows["GSEC-7.10-2034"]
    assert g["settlement_date"] == "2026-12-08"  # T+1 rolls over the 2026-12-07 holiday
    assert float(g["accrued_interest"]) == pytest.approx(7.10 * 60 / 360, abs=1e-9)
    assert float(rows["CPN-ON-SETTLE-2029"]["accrued_interest"]) == 0
    assert float(rows["HIGH-YIELD-2029"]["yield"]) == pytest.approx(0.135)  # latest quote wins
    assert float(rows["CORP-AAA-8.50-2030"]["z_spread"]) == pytest.approx(0.0125)
    nc = rows["NCD-MONTHLY-2028"]  # generated with true elasticity -4.0
    assert float(nc["demand_elasticity_ci_low"]) < -4.0 < float(nc["demand_elasticity_ci_high"])
    assert float(nc["demand_elasticity"]) < -1.0  # demand clearly elastic


def test_output_is_byte_identical_across_runs(tmp_path):
    _run_cli(tmp_path / "a")
    _run_cli(tmp_path / "b")
    assert (tmp_path / "a" / "results.csv").read_bytes() == (tmp_path / "b" / "results.csv").read_bytes()


def test_garbage_rows_do_not_affect_other_bonds(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(SAMPLE, data)
    with open(data / "bonds.csv", "a") as fh:
        fh.write("JUNK-1,abc,2,2020-01-01,2030-01-01,30/360,,true,1,WEEKENDS,FOLLOWING,100\n")
        fh.write("JUNK-2,0.05,2,not-a-date,2030-01-01,30/360,,true,1,WEEKENDS,FOLLOWING,100\n")
        fh.write("JUNK-3,0.05,2,2020-01-01,2030-01-01,BUS/252,,true,1,WEEKENDS,FOLLOWING,100\n")
        fh.write("GSEC-7.10-2034,0.05,2,2020-01-01,2030-01-01,30/360,,true,1,WEEKENDS,FOLLOWING,100\n")
    with open(data / "quotes.csv", "a") as fh:
        fh.write("JUNK-1,yield,0.05,\nGSEC-7.30-2053,bogus_type,1,\nUST-4.25-2035,yield,not-a-number,\n")
    base = {r["bond_id"]: r for r in _run_cli(tmp_path / "base")}
    assert main(["run", "--data", str(data), "--out", str(tmp_path / "dirty"), "--skip-bench"]) == 0
    with open(tmp_path / "dirty" / "results.csv") as fh:
        dirty_rows = list(csv.DictReader(fh))
    junk = {r["bond_id"]: r["status"] for r in dirty_rows if r["bond_id"].startswith("JUNK")}
    assert junk == {"JUNK-1": "INVALID_TERM_SHEET", "JUNK-2": "INVALID_TERM_SHEET", "JUNK-3": "INVALID_TERM_SHEET"}
    dup = [r for r in dirty_rows if r["bond_id"] == "GSEC-7.10-2034"]
    assert [r["status"] for r in dup] == ["OK", "INVALID_TERM_SHEET"]  # duplicate rejected, original intact
    by_id = {}
    for r in dirty_rows:
        by_id.setdefault(r["bond_id"], r)
    for bond_id, r in base.items():
        if r["status"] == "OK":
            assert by_id[bond_id] == r, bond_id  # unparseable extra quotes did not change a valid bond


def test_unseen_dataset_via_price_command(tmp_path):
    """Generated out-of-sample data through the public `price` command."""
    assert main(["generate", "--n", "2000", "--seed", "123", "--out", str(tmp_path / "gen")]) == 0
    g = tmp_path / "gen"
    assert main(["price", "--bonds", str(g / "bonds.csv"), "--quotes", str(g / "quotes.csv"),
                 "--curve", str(g / "curve.csv"), "--trade-date", "2026-12-04", "--out", str(tmp_path / "o")]) == 0
    with open(tmp_path / "o" / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2000
    assert all(r["status"] == "OK" for r in rows)


def test_fat_finger_price_flagged(tmp_path):
    """999 on a 6y 5% bond is solvable (about -35% yield) but implausible: flagged, not published."""
    from bondpricer.market import Quote, QuoteType
    from bondpricer.io import TermSheetRow
    from .conftest import make_bond
    b = make_bond(issue=date(2024, 1, 15), maturity=date(2032, 1, 15), bond_id="FAT")
    res = run_pipeline([TermSheetRow(2, "FAT", b, None)], [Quote("FAT", QuoteType.CLEAN_PRICE, 999.0)],
                       date(2026, 12, 4))
    assert res.rows[0]["status"] == "IMPLIED_YIELD_OUT_OF_BOUNDS"
    assert res.rows[0]["clean_price"] == ""


def test_pipeline_api_directly():
    cals = load_calendars(SAMPLE / "holidays.csv")
    sheets = load_bonds(SAMPLE / "bonds.csv", cals)
    quotes, bad = load_quotes(SAMPLE / "quotes.csv")
    res = run_pipeline(sheets, quotes, date(2026, 12, 4), pre_rejected=bad)
    # without a curve, the z_spread-quoted bonds cannot be priced
    assert res.status_counts()["NO_CURVE"] == 2
