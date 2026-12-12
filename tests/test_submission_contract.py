from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from submission_contract import (  # noqa: E402
    validate_diagnostics,
    validate_feature_manifest,
    validate_forecast,
    sha256_file,
)


@pytest.fixture
def pairs() -> pd.DataFrame:
    return pd.DataFrame({"outlet_id": [10, 20], "sku_id": [101, 202]})


@pytest.fixture
def forecast(pairs: pd.DataFrame) -> pd.DataFrame:
    result = pairs.copy()
    result["units_per_month"] = [1.5, 2.75]
    return result


@pytest.fixture
def manifest() -> dict:
    return {
        "feature_columns": ["amount", "group"],
        "numeric_columns": ["amount"],
        "categorical_columns": ["group"],
        "feature_count": 2,
        "numeric_feature_count": 1,
        "categorical_feature_count": 1,
        "validation_target_used_in_features": False,
        "target_used_in_temporal_features": False,
    }


@pytest.fixture
def diagnostics() -> dict:
    return {
        "test_rows": 2,
        "feature_count": 2,
        "categorical_features": 1,
        "test_order_matches_source": True,
        "validation_target_used_in_features": False,
        "final_weights": {"ds12_base": 0.75, "hurdle": 0.25},
        "forecast_sha256": "a" * 64,
    }


def test_valid_forecast_returns_numeric_values(pairs, forecast):
    np.testing.assert_allclose(validate_forecast(pairs, forecast, expected_rows=2), [1.5, 2.75])


def test_forecast_rejects_wrong_schema(pairs, forecast):
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_forecast(pairs, forecast.rename(columns={"sku_id": "product_id"}), 2)


def test_forecast_rejects_row_count_mismatch(pairs, forecast):
    with pytest.raises(ValueError, match="Expected 3 test pairs"):
        validate_forecast(pairs, forecast, expected_rows=3)


def test_forecast_rejects_duplicate_pairs(pairs, forecast):
    duplicated = pd.concat([pairs.iloc[[0]], pairs.iloc[[0]]], ignore_index=True)
    duplicated_forecast = forecast.copy()
    duplicated_forecast.loc[1, ["outlet_id", "sku_id"]] = [10, 101]
    with pytest.raises(ValueError, match="duplicate"):
        validate_forecast(duplicated, duplicated_forecast, expected_rows=2)


def test_forecast_rejects_pair_order_change(pairs, forecast):
    with pytest.raises(ValueError, match="order/content"):
        validate_forecast(pairs, forecast.iloc[::-1].reset_index(drop=True), 2)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, "not-a-number"])
def test_forecast_rejects_non_finite_predictions(pairs, forecast, bad_value):
    invalid = forecast.copy()
    invalid["units_per_month"] = invalid["units_per_month"].astype(object)
    invalid.loc[0, "units_per_month"] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_forecast(pairs, invalid, 2)


def test_forecast_rejects_negative_predictions(pairs, forecast):
    invalid = forecast.copy()
    invalid.loc[0, "units_per_month"] = -0.01
    with pytest.raises(ValueError, match="negative"):
        validate_forecast(pairs, invalid, 2)


def test_valid_feature_manifest(manifest):
    features, categorical, numeric = validate_feature_manifest(manifest)
    assert features == ["amount", "group"]
    assert categorical == ["group"]
    assert numeric == ["amount"]


def test_manifest_rejects_unclassified_feature(manifest):
    invalid = {**manifest, "numeric_columns": []}
    with pytest.raises(ValueError, match="does not classify"):
        validate_feature_manifest(invalid)


def test_manifest_rejects_feature_leakage(manifest):
    invalid = {**manifest, "target_used_in_temporal_features": True}
    with pytest.raises(ValueError, match="temporal-target isolation"):
        validate_feature_manifest(invalid)


def test_valid_diagnostics(diagnostics):
    validate_diagnostics(diagnostics, 2, 2, 1)


@pytest.mark.parametrize(
    "weights",
    [
        {"ds12_base": 0.8, "hurdle": 0.3},
        {"ds12_base": float("nan"), "hurdle": 0.25},
        {"ds12_base": 0.75},
        {"ds12_base": -0.1, "hurdle": 1.1},
        {"ds12_base": 1.2, "hurdle": -0.2},
    ],
)
def test_diagnostics_reject_invalid_blend_weights(diagnostics, weights):
    invalid = {**diagnostics, "final_weights": weights}
    with pytest.raises(ValueError, match="blend weights"):
        validate_diagnostics(invalid, 2, 2, 1)


def test_diagnostics_rejects_row_mismatch(diagnostics):
    with pytest.raises(ValueError, match="test_rows"):
        validate_diagnostics(diagnostics, 3, 2, 1)



@pytest.mark.parametrize("bad_hash", [None, "abc", "A" * 64, "g" * 64])
def test_diagnostics_rejects_missing_or_malformed_forecast_hash(diagnostics, bad_hash):
    invalid = {**diagnostics, "forecast_sha256": bad_hash}
    with pytest.raises(ValueError, match="SHA-256"):
        validate_diagnostics(invalid, 2, 2, 1)


def test_sha256_file_matches_standard_digest(tmp_path):
    import hashlib

    artifact = tmp_path / "forecast.csv"
    artifact.write_bytes(b"metrix-forecast")
    assert sha256_file(artifact) == hashlib.sha256(b"metrix-forecast").hexdigest()
