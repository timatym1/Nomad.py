"""Pure validation helpers for the METRIX forecast submission."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ["outlet_id", "sku_id", "units_per_month"]
PAIR_COLUMNS = ["outlet_id", "sku_id"]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_forecast(
    test: pd.DataFrame,
    forecast: pd.DataFrame,
    expected_rows: int = 4000,
) -> np.ndarray:
    """Validate forecast schema, keys, ordering and numeric predictions."""
    missing = [column for column in PAIR_COLUMNS if column not in test.columns]
    if missing:
        raise ValueError(f"test_pairs.csv is missing required columns: {missing}")
    if forecast.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(
            f"Forecast schema mismatch. Expected {EXPECTED_COLUMNS}, "
            f"received {forecast.columns.tolist()}"
        )
    if len(test) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} test pairs; found {len(test):,}")
    if len(forecast) != len(test):
        raise ValueError(
            f"Forecast has {len(forecast):,} rows; expected {len(test):,}"
        )

    expected_pairs = test[PAIR_COLUMNS].reset_index(drop=True)
    actual_pairs = forecast[PAIR_COLUMNS].reset_index(drop=True)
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
    return values


def validate_feature_manifest(manifest: dict) -> tuple[list[str], list[str], list[str]]:
    """Validate feature names, their numeric/categorical partition and leakage flags."""
    feature_columns = manifest.get("feature_columns", [])
    categorical_columns = manifest.get("categorical_columns", [])
    numeric_columns = manifest.get("numeric_columns", [])

    for name, columns in (
        ("feature_columns", feature_columns),
        ("categorical_columns", categorical_columns),
        ("numeric_columns", numeric_columns),
    ):
        if not isinstance(columns, list) or any(not isinstance(item, str) for item in columns):
            raise ValueError(f"Feature manifest {name} must be a list of strings")

    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Feature manifest has missing or duplicate feature columns")
    if len(categorical_columns) != len(set(categorical_columns)):
        raise ValueError("Feature manifest has duplicate categorical columns")
    if len(numeric_columns) != len(set(numeric_columns)):
        raise ValueError("Feature manifest has duplicate numeric columns")
    if set(numeric_columns).intersection(categorical_columns):
        raise ValueError("Feature manifest numeric/categorical columns overlap")
    if set(numeric_columns).union(categorical_columns) != set(feature_columns):
        raise ValueError("Feature manifest does not classify every feature exactly once")
    if manifest.get("feature_count") != len(feature_columns):
        raise ValueError("Feature manifest feature_count is inconsistent")
    if manifest.get("numeric_feature_count") != len(numeric_columns):
        raise ValueError("Feature manifest numeric_feature_count is inconsistent")
    if manifest.get("categorical_feature_count") != len(categorical_columns):
        raise ValueError("Feature manifest categorical_feature_count is inconsistent")
    if manifest.get("validation_target_used_in_features") is not False:
        raise ValueError("Feature manifest does not confirm validation-target isolation")
    if manifest.get("target_used_in_temporal_features") is not False:
        raise ValueError("Feature manifest does not confirm temporal-target isolation")
    return feature_columns, categorical_columns, numeric_columns


def validate_diagnostics(
    diagnostics: dict,
    forecast_rows: int,
    feature_count: int,
    categorical_count: int,
) -> None:
    """Validate diagnostics metadata and blend weights."""
    if diagnostics.get("test_rows") != forecast_rows:
        raise ValueError("Forecast diagnostics test_rows does not match forecast.csv")
    if diagnostics.get("feature_count") != feature_count:
        raise ValueError("Forecast diagnostics feature_count does not match feature manifest")
    if diagnostics.get("categorical_features") != categorical_count:
        raise ValueError(
            "Forecast diagnostics categorical count does not match feature manifest"
        )
    if diagnostics.get("test_order_matches_source") is not True:
        raise ValueError("Diagnostics do not confirm source test-pair order")
    if diagnostics.get("validation_target_used_in_features") is not False:
        raise ValueError("Diagnostics do not confirm target-leakage protection")

    forecast_hash = diagnostics.get("forecast_sha256")
    if (
        not isinstance(forecast_hash, str)
        or len(forecast_hash) != 64
        or any(character not in "0123456789abcdef" for character in forecast_hash)
    ):
        raise ValueError("Forecast diagnostics must contain a valid lowercase SHA-256 digest")

    weights = diagnostics.get("final_weights", {})
    try:
        base_weight = float(weights["ds12_base"])
        hurdle_weight = float(weights["hurdle"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Final blend weights are missing or non-numeric") from exc
    weight_values = np.asarray([base_weight, hurdle_weight], dtype=float)
    if (
        not np.isfinite(weight_values).all()
        or (weight_values < 0).any()
        or (weight_values > 1).any()
        or not np.isclose(weight_values.sum(), 1.0)
    ):
        raise ValueError("Final blend weights must be within [0, 1] and sum to 1.0")
