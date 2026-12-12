#!/usr/bin/env python3
"""Validate the final METRIX forecast, feature manifest and model artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLUMNS = ["outlet_id", "sku_id", "units_per_month"]
MODEL_FILES = {
    "catboost_rmse_final.cbm": CatBoostRegressor,
    "catboost_mae_final.cbm": CatBoostRegressor,
    "catboost_hurdle_classifier_final.cbm": CatBoostClassifier,
    "catboost_positive_demand_final.cbm": CatBoostRegressor,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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

    feature_manifest = load_json(
        ROOT / "reports" / "features_temporal" / "feature_manifest.json"
    )
    feature_columns = feature_manifest.get("feature_columns", [])
    categorical_columns = feature_manifest.get("categorical_columns", [])
    numeric_columns = feature_manifest.get("numeric_columns", [])
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Feature manifest has missing or duplicate feature columns")
    if set(numeric_columns).intersection(categorical_columns):
        raise ValueError("Feature manifest numeric/categorical columns overlap")
    if set(numeric_columns).union(categorical_columns) != set(feature_columns):
        raise ValueError("Feature manifest does not classify every feature exactly once")
    if feature_manifest.get("feature_count") != len(feature_columns):
        raise ValueError("Feature manifest feature_count is inconsistent")
    if feature_manifest.get("numeric_feature_count") != len(numeric_columns):
        raise ValueError("Feature manifest numeric_feature_count is inconsistent")
    if feature_manifest.get("categorical_feature_count") != len(categorical_columns):
        raise ValueError("Feature manifest categorical_feature_count is inconsistent")
    if feature_manifest.get("validation_target_used_in_features") is not False:
        raise ValueError("Feature manifest does not confirm validation-target isolation")
    if feature_manifest.get("target_used_in_temporal_features") is not False:
        raise ValueError("Feature manifest does not confirm temporal-target isolation")

    diagnostics = load_json(ROOT / "submission" / "forecast_diagnostics_ds13.json")
    if diagnostics.get("test_rows") != len(forecast):
        raise ValueError("Forecast diagnostics test_rows does not match forecast.csv")
    if diagnostics.get("feature_count") != len(feature_columns):
        raise ValueError("Forecast diagnostics feature_count does not match feature manifest")
    if diagnostics.get("categorical_features") != len(categorical_columns):
        raise ValueError("Forecast diagnostics categorical count does not match feature manifest")
    if diagnostics.get("test_order_matches_source") is not True:
        raise ValueError("Diagnostics do not confirm source test-pair order")
    if diagnostics.get("validation_target_used_in_features") is not False:
        raise ValueError("Diagnostics do not confirm target-leakage protection")
    weights = diagnostics.get("final_weights", {})
    if not np.isclose(
        float(weights.get("ds12_base", np.nan)) + float(weights.get("hurdle", np.nan)),
        1.0,
    ):
        raise ValueError("Final blend weights must be present and sum to 1.0")

    forecast_hash = sha256(args.forecast)
    expected_hash = diagnostics.get("forecast_sha256")
    if not expected_hash or forecast_hash != expected_hash:
        raise ValueError("Forecast SHA-256 does not match the DS-13 diagnostics")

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
    print(f"Unique outlet-SKU pairs: {len(actual_pairs.drop_duplicates()):,}")
    print(
        f"Features: {len(feature_columns)} "
        f"({len(numeric_columns)} numeric, {len(categorical_columns)} categorical)"
    )
    print(f"Prediction range: {values.min():.6f} .. {values.max():.6f}")
    print(f"Prediction mean: {values.mean():.6f}")
    print(f"SHA-256: {forecast_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
