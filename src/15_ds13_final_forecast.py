#!/usr/bin/env python3
"""Build the official DS-13 forecast and full-universe optimizer scores."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from submission_contract import sha256_file
from runtime_config import get_data_dir, get_thread_count

THREAD_COUNT = get_thread_count()

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "reports" / "features_temporal"
DATA = get_data_dir()
OUT = ROOT / "submission"
OUT.mkdir(exist_ok=True)

train = pd.read_csv(FEATURES / "validation_features.csv")
test = (
    pd.read_csv(FEATURES / "test_features.csv")
    .sort_values("pair_row_id")
    .reset_index(drop=True)
)
all_pairs = (
    pd.read_csv(FEATURES / "all_features.csv")
    .sort_values("pair_row_id")
    .reset_index(drop=True)
)
test_pairs = pd.read_csv(DATA / "test_pairs.csv").reset_index(drop=True)
outlets = pd.read_csv(DATA / "outlets.csv")
skus = pd.read_csv(DATA / "skus.csv")
manifest = json.loads(
    (FEATURES / "feature_manifest.json").read_text(encoding="utf-8")
)

columns = manifest["feature_columns"]
categorical = manifest["categorical_columns"]
numeric = [column for column in columns if column not in categorical]

expected_all_rows = len(outlets) * len(skus)
if len(train) != 2000 or len(test) != 4000:
    raise ValueError("Expected 2,000 labelled rows and 4,000 test rows")
if len(all_pairs) != expected_all_rows:
    raise ValueError(
        f"Full scoring matrix has {len(all_pairs)} rows; expected {expected_all_rows}"
    )
if not test[["outlet_id", "sku_id"]].equals(test_pairs[["outlet_id", "sku_id"]]):
    raise ValueError("Temporal test features do not preserve test_pairs.csv order")
if manifest.get("validation_target_used_in_features") is not False:
    raise ValueError("Feature manifest does not confirm validation-target isolation")
if manifest.get("target_used_in_temporal_features") is not False:
    raise ValueError("Temporal features must confirm target isolation")

X_train = train[columns].copy()
X_test = test[columns].copy()
X_all = all_pairs[columns].copy()

for frame in (X_train, X_test, X_all):
    for column in categorical:
        frame[column] = frame[column].fillna("__MISSING__").astype(str)
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

medians = X_train[numeric].median().fillna(0.0)
for frame in (X_train, X_test, X_all):
    frame[numeric] = frame[numeric].fillna(medians)

target = train.units_per_month.to_numpy(float)
base_test_predictions = []
base_all_predictions = []

# DS-12 incumbent base ensemble.
for name, loss, iterations in (
    ("rmse", "RMSE", 240),
    ("mae", "MAE", 245),
):
    model = CatBoostRegressor(
        iterations=iterations,
        depth=6,
        learning_rate=0.035,
        loss_function=loss,
        eval_metric="MAE",
        random_seed=42,
        l2_leaf_reg=5,
        verbose=False,
        allow_writing_files=False,
        thread_count=THREAD_COUNT,
    )
    model.fit(X_train, np.log1p(target), cat_features=categorical, verbose=False)

    test_prediction = np.expm1(model.predict(X_test)).clip(0, None)
    all_prediction = np.expm1(model.predict(X_all)).clip(0, None)
    if not np.isfinite(test_prediction).all() or not np.isfinite(all_prediction).all():
        raise ValueError(f"{name} model produced non-finite predictions")

    model.save_model(str(OUT / f"catboost_{name}_final.cbm"))
    base_test_predictions.append(test_prediction)
    base_all_predictions.append(all_prediction)

base_test = 0.60 * base_test_predictions[0] + 0.40 * base_test_predictions[1]
base_all = 0.60 * base_all_predictions[0] + 0.40 * base_all_predictions[1]

# Hurdle component: P(target > 0) × E[target | target > 0].
classifier = CatBoostClassifier(
    iterations=180,
    depth=5,
    learning_rate=0.035,
    loss_function="Logloss",
    eval_metric="AUC",
    l2_leaf_reg=7,
    random_seed=42,
    verbose=False,
    allow_writing_files=False,
    thread_count=THREAD_COUNT,
    auto_class_weights="Balanced",
)
classifier.fit(
    X_train,
    (target > 0).astype(int),
    cat_features=categorical,
    verbose=False,
)

positive_indices = np.flatnonzero(target > 0)
positive_regressor = CatBoostRegressor(
    iterations=240,
    depth=6,
    learning_rate=0.035,
    loss_function="RMSE",
    l2_leaf_reg=5,
    random_seed=43,
    verbose=False,
    allow_writing_files=False,
    thread_count=THREAD_COUNT,
)
positive_regressor.fit(
    X_train.iloc[positive_indices],
    np.log1p(target[positive_indices]),
    cat_features=categorical,
    verbose=False,
)

positive_probability_test = classifier.predict_proba(X_test)[:, 1]
positive_probability_all = classifier.predict_proba(X_all)[:, 1]
conditional_test = np.expm1(positive_regressor.predict(X_test)).clip(0, None)
conditional_all = np.expm1(positive_regressor.predict(X_all)).clip(0, None)
hurdle_test = positive_probability_test * conditional_test
hurdle_all = positive_probability_all * conditional_all

# Cross-fitted selection retained the 25% hurdle blend weight.
final_test = 0.75 * base_test + 0.25 * hurdle_test
final_all = 0.75 * base_all + 0.25 * hurdle_all

# Official 4,000-row forecast.
forecast = test[["outlet_id", "sku_id"]].copy()
forecast["units_per_month"] = final_test
forecast_path = OUT / "forecast.csv"

# Preserve DS-12 forecast for exact rollback.
backup_path = OUT / "forecast_ds12_backup.csv"
if forecast_path.exists() and not backup_path.exists():
    shutil.copy2(forecast_path, backup_path)

forecast.to_csv(forecast_path, index=False, float_format="%.8f", lineterminator="\n")
forecast_check = pd.read_csv(forecast_path)
if (
    len(forecast_check) != 4000
    or forecast_check.duplicated(["outlet_id", "sku_id"]).any()
    or not forecast_check[["outlet_id", "sku_id"]].equals(
        test_pairs[["outlet_id", "sku_id"]]
    )
):
    raise ValueError("Generated official forecast violates the test-pair contract")
if not np.isfinite(forecast_check.units_per_month).all() or (
    forecast_check.units_per_month < 0
).any():
    raise ValueError("Generated official forecast contains invalid predictions")

# Full 120,000-row DS-13 scoring artifact for categories and placement optimization.
business_scoring = all_pairs[["outlet_id", "sku_id"]].copy()
business_scoring["units_per_month"] = final_all
business_scoring_path = OUT / "business_scoring_forecast.csv"
business_scoring.to_csv(
    business_scoring_path,
    index=False,
    float_format="%.8f",
    lineterminator="\n",
)
business_check = pd.read_csv(business_scoring_path)

expected_pairs = pd.MultiIndex.from_product(
    [outlets["outlet_id"], skus["sku_id"]],
    names=["outlet_id", "sku_id"],
)
actual_pairs = pd.MultiIndex.from_frame(
    business_check[["outlet_id", "sku_id"]]
)
if (
    len(business_check) != expected_all_rows
    or business_check.duplicated(["outlet_id", "sku_id"]).any()
    or not actual_pairs.equals(expected_pairs)
):
    raise ValueError("Full business scoring artifact does not cover the outlet-SKU matrix")
if not np.isfinite(business_check.units_per_month).all() or (
    business_check.units_per_month < 0
).any():
    raise ValueError("Full business scoring artifact contains invalid predictions")

# The official test forecast must be exactly the matching subset of the full matrix.
all_lookup = business_check.set_index(["outlet_id", "sku_id"])["units_per_month"]
test_index = pd.MultiIndex.from_frame(test_pairs[["outlet_id", "sku_id"]])
matching_all = all_lookup.reindex(test_index).to_numpy(float)
if not np.isfinite(matching_all).all() or not np.allclose(
    matching_all,
    forecast_check.units_per_month.to_numpy(float),
    rtol=0,
    atol=1e-8,
):
    raise ValueError("Official forecast differs from the matching full-matrix DS-13 scores")

# Persist model artifacts before writing diagnostics as the completed-run marker.
classifier.save_model(str(OUT / "catboost_hurdle_classifier_final.cbm"))
positive_regressor.save_model(str(OUT / "catboost_positive_demand_final.cbm"))

summary = {
    "stage": "DS-13 final cross-fitted DS12+hurdle blend",
    "base_model": "60% CatBoost log-RMSE + 40% CatBoost log-MAE",
    "hurdle_model": "P(target>0) * positive-only CatBoost log-RMSE",
    "final_weights": {"ds12_base": 0.75, "hurdle": 0.25},
    "hurdle_classifier_iterations": 180,
    "positive_regressor_iterations": 240,
    "training_rows": len(train),
    "positive_training_rows": len(positive_indices),
    "zero_training_rows": int((target == 0).sum()),
    "test_rows": len(forecast_check),
    "business_scoring_rows": len(business_check),
    "feature_count": len(columns),
    "categorical_features": len(categorical),
    "prediction_summary": {
        "min": float(forecast_check.units_per_month.min()),
        "median": float(forecast_check.units_per_month.median()),
        "mean": float(forecast_check.units_per_month.mean()),
        "p95": float(forecast_check.units_per_month.quantile(0.95)),
        "max": float(forecast_check.units_per_month.max()),
    },
    "business_scoring_summary": {
        "min": float(business_check.units_per_month.min()),
        "median": float(business_check.units_per_month.median()),
        "mean": float(business_check.units_per_month.mean()),
        "p95": float(business_check.units_per_month.quantile(0.95)),
        "max": float(business_check.units_per_month.max()),
    },
    "test_order_matches_source": True,
    "validation_target_used_in_features": False,
    "rollback_file": backup_path.name,
    "forecast_sha256": sha256_file(forecast_path),
    "business_scoring_sha256": sha256_file(business_scoring_path),
}
(OUT / "forecast_diagnostics_ds13.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
