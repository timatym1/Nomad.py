#!/usr/bin/env python3
"""DS-07: grouped cross-validation and leakage-safe cross-fitted calibration."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold
from catboost import CatBoostRegressor

SEED = 42

def prepare(df, cols, cats, medians=None):
    X = df[cols].copy()
    for c in cats:
        X[c] = X[c].fillna("__MISSING__").astype(str)
    nums = [c for c in cols if c not in cats]
    for c in nums:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    if medians is None:
        medians = X[nums].median()
    X[nums] = X[nums].fillna(medians)
    return X, medians

def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    return {
        "n": int(len(y)),
        "log_mae": float(np.mean(np.abs(np.log1p(pred) - np.log1p(y)))),
        "wape": float(np.abs(y - pred).sum() / max(y.sum(), 1e-9)),
        "within_30pct": float((np.abs(y-pred) <= .30*np.maximum(y, 1)).mean()),
        "actual_mean": float(y.mean()),
        "prediction_mean": float(pred.mean()),
        "actual_sum": float(y.sum()),
        "prediction_sum": float(pred.sum()),
    }

def fit_factor(y, pred):
    # Optimize a single multiplicative factor on log-MAE, using OOF data only.
    result = minimize_scalar(
        lambda z: np.mean(np.abs(np.log1p(np.clip(pred*np.exp(z), 0, None))-np.log1p(y))),
        bounds=(-1.5, 1.5), method="bounded"
    )
    return float(np.exp(result.x))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="reports/features")
    ap.add_argument("--out", default="reports/cv_calibration")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=1400)
    ap.add_argument("--depth", type=int, default=6)
    args = ap.parse_args()

    fd, out = Path(args.features), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(fd / "validation_features.csv")
    manifest = json.loads((fd / "feature_manifest.json").read_text(encoding="utf-8"))
    cols, cats = manifest["feature_columns"], manifest["categorical_columns"]
    y = val["units_per_month"].to_numpy(float)
    groups = val["outlet_id"].to_numpy()
    if pd.Series(groups).nunique() < args.folds:
        raise ValueError("Number of unique outlets is smaller than the requested CV folds.")

    splitter = GroupKFold(n_splits=args.folds)
    oof = np.full(len(val), np.nan)
    fold_id = np.full(len(val), -1)
    fold_rows = []
    splits = list(splitter.split(val, y, groups))
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        tr, va = val.iloc[tr_idx], val.iloc[va_idx]
        assert set(tr.outlet_id).isdisjoint(set(va.outlet_id))
        Xtr, medians = prepare(tr, cols, cats)
        Xva, _ = prepare(va, cols, cats, medians)
        model = CatBoostRegressor(
            iterations=args.iterations, depth=args.depth, learning_rate=.035,
            loss_function="MAE", eval_metric="MAE", random_seed=SEED,
            l2_leaf_reg=5.0, verbose=False, allow_writing_files=False,
            thread_count=-1
        )
        model.fit(
            Xtr, np.log1p(tr["units_per_month"].to_numpy(float)),
            cat_features=cats,
            eval_set=(Xva, np.log1p(va["units_per_month"].to_numpy(float))),
            early_stopping_rounds=120, verbose=False
        )
        pred = np.expm1(model.predict(Xva)).clip(0, None)
        oof[va_idx] = pred
        fold_id[va_idx] = fold
        fold_rows.append({
            "fold": fold, "train_rows": len(tr), "valid_rows": len(va),
            "train_outlets": int(tr.outlet_id.nunique()),
            "valid_outlets": int(va.outlet_id.nunique()),
            "best_iteration": int(model.get_best_iteration()),
            **metrics(va["units_per_month"], pred)
        })

    if np.isnan(oof).any():
        raise RuntimeError("Some rows did not receive out-of-fold predictions.")

    # Cross-fitted calibration: factor for each fold is learned from other folds only.
    calibrated = np.zeros_like(oof)
    factor_rows = []
    for fold in range(1, args.folds + 1):
        valid_mask = fold_id == fold
        calibration_mask = fold_id != fold
        factor = fit_factor(y[calibration_mask], oof[calibration_mask])
        calibrated[valid_mask] = oof[valid_mask] * factor
        factor_rows.append({
            "applied_to_fold": fold, "calibration_rows": int(calibration_mask.sum()),
            "factor": factor
        })

    scored = val[["outlet_id", "sku_id", "group", "type",
                  "is_key_account", "is_new_outlet_90d", "units_per_month"]].copy()
    scored["fold"] = fold_id
    scored["oof_prediction"] = oof
    scored["cross_fitted_calibrated_prediction"] = calibrated
    scored.to_csv(out / "oof_predictions.csv", index=False)

    fold_df = pd.DataFrame(fold_rows)
    factor_df = pd.DataFrame(factor_rows)
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    factor_df.to_csv(out / "cross_fitted_calibration_factors.csv", index=False)

    segment_rows = []
    for name, mask in {
        "all": np.ones(len(val), dtype=bool),
        "key_accounts": val.is_key_account.eq(1).to_numpy(),
        "non_key_accounts": val.is_key_account.eq(0).to_numpy(),
        "new_outlets_90d": val.is_new_outlet_90d.eq(1).to_numpy(),
        "existing_outlets": val.is_new_outlet_90d.eq(0).to_numpy(),
    }.items():
        if mask.any():
            segment_rows.append({
                "segment": name, "raw": metrics(y[mask], oof[mask]),
                "cross_fitted_calibrated": metrics(y[mask], calibrated[mask])
            })
    summary = {
        "seed": SEED, "split": f"GroupKFold({args.folds}) by outlet_id",
        "feature_count": len(cols), "categorical_feature_count": len(cats),
        "raw_oof_metrics": metrics(y, oof),
        "cross_fitted_calibrated_metrics": metrics(y, calibrated),
        "fold_metrics": fold_rows, "calibration_factors": factor_rows,
        "segments": segment_rows,
        "interpretation": (
            "Calibration is cross-fitted: each fold's factor is estimated from "
            "OOF predictions in all other folds. It is not fitted on that fold's labels."
        )
    }
    (out / "cv_calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = [
        "# DS-07 — Grouped Cross-Validation & Calibration",
        "",
        f"- Split: GroupKFold({args.folds}) by outlet_id",
        f"- Features: {len(cols)} ({len(cats)} categorical)",
        f"- OOF Log-MAE: {summary['raw_oof_metrics']['log_mae']:.4f}",
        f"- OOF WAPE: {summary['raw_oof_metrics']['wape']:.2%}",
        f"- OOF within ±30%: {summary['raw_oof_metrics']['within_30pct']:.2%}",
        f"- Cross-fitted calibrated Log-MAE: {summary['cross_fitted_calibrated_metrics']['log_mae']:.4f}",
        f"- Cross-fitted calibrated WAPE: {summary['cross_fitted_calibrated_metrics']['wape']:.2%}",
        "",
        "## Fold metrics",
        "",
        fold_df.to_markdown(index=False),
        "",
        "## Calibration factors",
        "",
        factor_df.to_markdown(index=False),
        "",
        "## Segment metrics",
        "",
        "| Segment | N | Raw Log-MAE | Calibrated Log-MAE | Raw WAPE |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in segment_rows:
        raw, cal = row["raw"], row["cross_fitted_calibrated"]
        report.append(f"| {row['segment']} | {raw['n']} | {raw['log_mae']:.4f} | {cal['log_mae']:.4f} | {raw['wape']:.2%} |")
    report += [
        "",
        "## Decision",
        "",
        "Do not apply a global calibration factor automatically. Keep the raw CatBoost "
        "forecast as the current candidate unless cross-fitted calibration improves "
        "the primary metric and does not harm important segments.",
        "",
        "The validation set contains few key-account examples; segment conclusions "
        "for KA are indicative, not statistically stable.",
    ]
    (out / "cv_calibration_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({
        "raw_oof": summary["raw_oof_metrics"],
        "calibrated_oof": summary["cross_fitted_calibrated_metrics"],
        "out": str(out)
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
