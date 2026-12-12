#!/usr/bin/env python3
"""DS-10: train the selected CatBoost model on all labelled pairs and create forecast.csv.

The model configuration is fixed from DS-08/DS-09 grouped OOF experiments.
No test labels are used. Output order follows test_pairs.csv via pair_row_id.
"""
from __future__ import annotations
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRegressor

SEED = 42
ITERATIONS = 450
DEPTH = 6
LEARNING_RATE = 0.035
L2_LEAF_REG = 5.0
KEYS = ["outlet_id", "sku_id"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="reports/features")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--iterations", type=int, default=ITERATIONS)
    args = ap.parse_args()
    feat_dir, data_dir, out_dir = Path(args.features), Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(feat_dir / "validation_features.csv")
    test = pd.read_csv(feat_dir / "test_features.csv")
    manifest = json.loads((feat_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    test_pairs = pd.read_csv(data_dir / "test_pairs.csv")
    val_pairs = pd.read_csv(data_dir / "val_pairs.csv")
    target = "units_per_month"
    features = manifest["feature_columns"]
    cats = manifest["categorical_columns"]
    nums = [c for c in features if c not in cats]

    # Structural and leakage checks before training.
    assert len(train) == len(val_pairs) == 2000, (len(train), len(val_pairs))
    assert len(test) == len(test_pairs) == 4000, (len(test), len(test_pairs))
    assert not train.duplicated(KEYS).any() and not test.duplicated(KEYS).any()
    assert not val_pairs.duplicated(KEYS).any() and not test_pairs.duplicated(KEYS).any()
    assert set(train.columns).issuperset(features + [target])
    assert set(test.columns).issuperset(features + ["pair_row_id"])
    assert not manifest.get("validation_target_used_in_features", True)
    assert train[target].notna().all() and (train[target] >= 0).all()
    assert set(map(tuple, train[KEYS].to_numpy())) == set(map(tuple, val_pairs[KEYS].to_numpy()))
    assert set(map(tuple, test[KEYS].to_numpy())) == set(map(tuple, test_pairs[KEYS].to_numpy()))

    # Keep test order deterministic and identical to the original case file.
    test = test.sort_values("pair_row_id").reset_index(drop=True)
    test_pairs = test_pairs.reset_index(drop=True)
    assert test[KEYS].equals(test_pairs[KEYS]), "Feature/test pair order does not match test_pairs.csv"

    X_train = train[features].copy()
    X_test = test[features].copy()
    for frame in (X_train, X_test):
        for col in cats:
            frame[col] = frame[col].fillna("__MISSING__").astype(str)
        for col in nums:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    # Imputation is fitted on all labelled rows only.
    medians = X_train[nums].median().fillna(0.0)
    X_train[nums] = X_train[nums].fillna(medians)
    X_test[nums] = X_test[nums].fillna(medians)
    assert not X_train[nums].isna().any().any()
    assert not X_test[nums].isna().any().any()

    model = CatBoostRegressor(
        iterations=args.iterations, depth=DEPTH, learning_rate=LEARNING_RATE,
        loss_function="MAE", eval_metric="MAE", random_seed=SEED,
        l2_leaf_reg=L2_LEAF_REG, verbose=False, allow_writing_files=False,
        thread_count=-1,
    )
    y = train[target].astype(float).to_numpy()
    model.fit(X_train, np.log1p(y), cat_features=cats, verbose=False)
    pred_log = np.asarray(model.predict(X_test), dtype=float)
    pred = np.expm1(pred_log)
    pred = np.clip(pred, 0.0, None)
    if not np.isfinite(pred).all():
        raise ValueError("Model generated NaN/Inf predictions")

    forecast = test[KEYS].copy()
    forecast[target] = pred
    forecast.to_csv(out_dir / "forecast.csv", index=False, float_format="%.8f")

    # Reload and validate the exact artifact that will be submitted.
    check = pd.read_csv(out_dir / "forecast.csv")
    assert list(check.columns) == KEYS + [target]
    assert len(check) == 4000 and not check.duplicated(KEYS).any()
    assert check[KEYS].equals(test_pairs[KEYS])
    assert np.isfinite(check[target]).all() and (check[target] >= 0).all()
    assert check[target].notna().all()

    model.save_model(str(out_dir / "catboost_final.cbm"))
    diagnostics = {
        "stage": "DS-10 final forecast",
        "model": "CatBoostRegressor",
        "config": {"iterations": args.iterations, "depth": DEPTH,
                   "learning_rate": LEARNING_RATE, "loss_function": "MAE on log1p(target)",
                   "l2_leaf_reg": L2_LEAF_REG, "random_seed": SEED},
        "training_rows": int(len(train)), "test_rows": int(len(test)),
        "feature_count": int(len(features)), "categorical_feature_count": int(len(cats)),
        "test_order_matches_source": True,
        "validation_target_used_in_features": False,
        "prediction_summary": {
            "min": float(check[target].min()), "p25": float(check[target].quantile(.25)),
            "median": float(check[target].median()), "mean": float(check[target].mean()),
            "p75": float(check[target].quantile(.75)), "p95": float(check[target].quantile(.95)),
            "max": float(check[target].max()), "zero_count": int((check[target] == 0).sum()),
        },
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "catboost": catboost.__version__},
        "forecast_sha256": sha256(out_dir / "forecast.csv"),
    }
    (out_dir / "forecast_metadata.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")

    by_group = test[["group"]].copy()
    by_group[target] = check[target].to_numpy()
    group_summary = by_group.groupby("group", dropna=False)[target].agg(
        pairs="size", mean="mean", median="median", total="sum").reset_index()
    group_summary.to_csv(out_dir / "forecast_by_sku_group.csv", index=False)

    report = [
        "# DS-10 — Final test forecast", "",
        "## Model", "- CatBoostRegressor; 450 iterations, depth 6, learning rate 0.035.",
        "- Target: `log1p(units_per_month)`; inverse transform: `expm1`.",
        "- Training: all 2,000 labelled validation pairs; test labels were not used.",
        "- Features: 57; categorical: 6. Numeric missing values imputed with training medians.",
        "- Model selection basis: DS-08 GroupKFold benchmark and DS-09 ensemble comparison; CatBoost retained because blending did not improve all key metrics.",
        "", "## Output validation", "- 4,000 rows; unique outlet-SKU pairs; no missing/non-finite/negative predictions.",
        "- Column order: `outlet_id, sku_id, units_per_month`.",
        "- Pair order checked against the original `data/test_pairs.csv`.",
        "- No post-hoc rounding or minimum-pack clipping applied: this is a demand forecast, not a placement decision.",
        "", "## Prediction distribution", "| Metric | Value |", "|---|---:|"
    ]
    for k, v in diagnostics["prediction_summary"].items():
        report.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    report += ["", "## SKU group diagnostics", group_summary.to_markdown(index=False), "",
               f"Forecast SHA-256: `{diagnostics['forecast_sha256']}`", ""]
    (out_dir / "forecast_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    print(f"DS-10 complete: {out_dir.resolve() / 'forecast.csv'}")

if __name__ == "__main__":
    main()
