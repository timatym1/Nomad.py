#!/usr/bin/env python3
"""Validate the final METRIX forecast against the original test-pair contract."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLUMNS = ["outlet_id", "sku_id", "units_per_month"]
MODEL_FILES = [
    "catboost_rmse_final.cbm",
    "catboost_mae_final.cbm",
    "catboost_hurdle_classifier_final.cbm",
    "catboost_positive_demand_final.cbm",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--forecast", type=Path, default=ROOT / "submission" / "forecast.csv")
    parser.add_argument("--skip-model-check", action="store_true",
                        help="Skip checking the four saved CatBoost model files.")
    args = parser.parse_args()

    test_path = args.data / "test_pairs.csv"
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing test-pair file: {test_path}")
    if not args.forecast.is_file():
        raise FileNotFoundError(f"Missing forecast file: {args.forecast}")

    test = pd.read_csv(test_path)
    forecast = pd.read_csv(args.forecast)

    required_pair_columns = ["outlet_id", "sku_id"]
    for column in required_pair_columns:
        if column not in test.columns:
            raise ValueError(f"test_pairs.csv is missing required column: {column}")
    if forecast.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(
            f"Forecast schema mismatch. Expected {EXPECTED_COLUMNS}, "
            f"received {forecast.columns.tolist()}"
        )
    if len(test) != 4000:
        raise ValueError(f"Expected 4,000 test pairs; found {len(test)}")
    if len(forecast) != len(test):
        raise ValueError(f"Forecast has {len(forecast)} rows; expected {len(test)}")

    expected_pairs = test[required_pair_columns].reset_index(drop=True)
    actual_pairs = forecast[required_pair_columns].reset_index(drop=True)
    if expected_pairs.isna().any().any() or actual_pairs.isna().any().any():
        raise ValueError("Outlet/SKU identifiers must not contain missing values")
    if expected_pairs.duplicated().any():
        raise ValueError("Source test_pairs.csv contains duplicate outlet-SKU pairs")
    if actual_pairs.duplicated().any():
        raise ValueError("Forecast contains duplicate outlet-SKU pairs")
    if not actual_pairs.equals(expected_pairs):
        mismatch = actual_pairs.ne(expected_pairs).any(axis=1)
        first = int(np.flatnonzero(mismatch.to_numpy())[0])
        raise ValueError(
            "Forecast pair order/content differs from test_pairs.csv; "
            f"first mismatch at zero-based row {first}"
        )

    values = pd.to_numeric(forecast["units_per_month"], errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Forecast contains NaN or infinite predictions")
    if (values < 0).any():
        raise ValueError("Forecast contains negative predictions")

    if not args.skip_model_check:
        missing = [
            name for name in MODEL_FILES
            if not (ROOT / "submission" / name).is_file()
            or (ROOT / "submission" / name).stat().st_size == 0
        ]
        if missing:
            raise FileNotFoundError(f"Missing/empty final model artifacts: {missing}")

    diagnostics_path = ROOT / "submission" / "forecast_diagnostics_ds13.json"
    if diagnostics_path.is_file():
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        if diagnostics.get("test_rows") != len(forecast):
            raise ValueError("Forecast diagnostics test_rows does not match forecast.csv")
        if diagnostics.get("validation_target_used_in_features") is not False:
            raise ValueError("Diagnostics do not confirm target-leakage protection")

    print("PASS — forecast contract validated")
    print(f"Rows: {len(forecast):,}")
    print(f"Unique outlet-SKU pairs: {len(actual_pairs.drop_duplicates()):,}")
    print(f"Prediction range: {values.min():.6f} .. {values.max():.6f}")
    print(f"Prediction mean: {values.mean():.6f}")
    print(f"SHA-256: {sha256(args.forecast)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
