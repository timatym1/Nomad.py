#!/usr/bin/env python3
"""Validate the DS-13 forecast and complete business submission contracts."""
from __future__ import annotations

from pathlib import Path

from business_contract import (
    load_business_scoring_forecast,
    load_official_forecast,
    read_csv_table,
    validate_business_outputs,
)
from runtime_config import get_data_dir

ROOT = Path(__file__).resolve().parents[1]
DATA = get_data_dir()
SUBMISSION = ROOT / "submission"


def read_rows(path: Path):
    return read_csv_table(path)[1]


def main() -> int:
    test_pairs = read_rows(DATA / "test_pairs.csv")
    forecast = load_official_forecast(
        SUBMISSION / "forecast.csv",
        test_pairs,
        SUBMISSION / "forecast_diagnostics_ds13.json",
    )
    outlets = read_rows(DATA / "outlets.csv")
    skus = read_rows(DATA / "skus.csv")
    business_scoring = load_business_scoring_forecast(
        SUBMISSION / "business_scoring_forecast.csv",
        outlets,
        skus,
        SUBMISSION / "forecast_diagnostics_ds13.json",
    )
    for pair, prediction in forecast.items():
        if abs(prediction - business_scoring[pair]) > 1e-8:
            raise ValueError(f"Official test forecast differs from full scoring matrix: {pair}")

    result = validate_business_outputs(
        read_rows(SUBMISSION / "plan.csv"),
        read_rows(SUBMISSION / "categories.csv"),
        outlets,
        skus,
        read_rows(DATA / "shipments_monthly.csv"),
        read_rows(DATA / "val_pairs.csv"),
        max_new_per_rep=15,
    )
    print("PASS — DS-13 forecast checksum, schema, row order and values")
    print(f"Official forecast pairs: {len(forecast):,}")
    print(f"Full-matrix DS-13 scores: {len(business_scoring):,}")
    print("PASS — placement exclusions, rep ownership, 15-per-rep cap and min_pack")
    print("PASS — category matrix coverage and key-account labels")
    for key, value in result.items():
        print(f"{key}: {value:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
