#!/usr/bin/env python3
"""Validate the final METRIX forecast, feature manifest and model artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from business_contract import load_business_scoring_forecast
from catboost import CatBoostClassifier, CatBoostRegressor
from submission_contract import (
    validate_diagnostics,
    validate_feature_manifest,
    validate_forecast,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLUMNS = ["outlet_id", "sku_id", "units_per_month"]
MODEL_FILES = {
    "catboost_rmse_final.cbm": CatBoostRegressor,
    "catboost_mae_final.cbm": CatBoostRegressor,
    "catboost_hurdle_classifier_final.cbm": CatBoostClassifier,
    "catboost_positive_demand_final.cbm": CatBoostRegressor,
}


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--forecast", type=Path, default=ROOT / "submission" / "forecast.csv")
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help="Skip loading the four saved CatBoost model artifacts.",
    )
    args = parser.parse_args()

    test_path = args.data / "test_pairs.csv"
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing test-pair file: {test_path}")
    if not args.forecast.is_file():
        raise FileNotFoundError(f"Missing forecast file: {args.forecast}")

    test = pd.read_csv(test_path)
    forecast = pd.read_csv(args.forecast)
    values = validate_forecast(test, forecast)

    feature_manifest = load_json(
        ROOT / "reports" / "features_temporal" / "feature_manifest.json"
    )
    feature_columns, categorical_columns, numeric_columns = (
        validate_feature_manifest(feature_manifest)
    )

    diagnostics = load_json(ROOT / "submission" / "forecast_diagnostics_ds13.json")
    validate_diagnostics(
        diagnostics,
        forecast_rows=len(forecast),
        feature_count=len(feature_columns),
        categorical_count=len(categorical_columns),
    )

    forecast_hash = sha256_file(args.forecast)
    expected_hash = diagnostics.get("forecast_sha256")
    if not expected_hash or forecast_hash != expected_hash:
        raise ValueError("Forecast SHA-256 does not match the DS-13 diagnostics")

    outlets = pd.read_csv(args.data / "outlets.csv").to_dict(orient="records")
    skus = pd.read_csv(args.data / "skus.csv").to_dict(orient="records")
    business_scoring_path = ROOT / "submission" / "business_scoring_forecast.csv"
    business_scoring = load_business_scoring_forecast(
        business_scoring_path,
        outlets,
        skus,
        ROOT / "submission" / "forecast_diagnostics_ds13.json",
    )
    test_keys = [
        (str(row.outlet_id), str(row.sku_id))
        for row in test.itertuples(index=False)
    ]
    scoring_test_values = np.asarray(
        [business_scoring[key] for key in test_keys], dtype=float
    )
    if not np.allclose(scoring_test_values, values, rtol=0, atol=1e-8):
        raise ValueError("Official test forecast differs from the full-matrix DS-13 subset")

    if not args.skip_model_check:
        for name, model_class in MODEL_FILES.items():
            path = ROOT / "submission" / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing/empty final model artifact: {path}")
            model = model_class()
            model.load_model(str(path))
            model_feature_count = len(model.feature_names_)
            if model_feature_count != len(feature_columns):
                raise ValueError(
                    f"{name} has {model_feature_count} features; "
                    f"expected {len(feature_columns)}"
                )

    print("PASS — forecast, feature manifest, diagnostics and model artifacts validated")
    print(f"Rows: {len(forecast):,}")
    unique_pairs = forecast[["outlet_id", "sku_id"]].drop_duplicates().shape[0]
    print(f"Unique outlet-SKU pairs: {unique_pairs:,}")
    print(
        f"Features: {len(feature_columns)} "
        f"({len(numeric_columns)} numeric, {len(categorical_columns)} categorical)"
    )
    print(f"Prediction range: {values.min():.6f} .. {values.max():.6f}")
    print(f"Prediction mean: {values.mean():.6f}")
    print(f"SHA-256: {forecast_hash}")
    print(f"Full-matrix scoring rows: {len(business_scoring):,}")
    print(f"Business scoring SHA-256: {diagnostics['business_scoring_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
