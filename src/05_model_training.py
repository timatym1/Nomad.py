#!/usr/bin/env python3
"""DS-05: leakage-aware baseline comparison and CatBoost model for METRIX.

A holdout split is made by outlet_id, not by rows, to avoid the same outlet
appearing in both train and holdout. The final candidate is refit on all val_pairs.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor

KEYS = ["outlet_id", "sku_id"]
SEED = 42


def score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    log_mae = float(np.mean(np.abs(np.log1p(y_pred) - np.log1p(y_true))))
    wape = float(np.abs(y_true - y_pred).sum() / max(y_true.sum(), 1e-9))
    within_30 = float((np.abs(y_true - y_pred) <= 0.30 * np.maximum(y_true, 1)).mean())
    return {"log_mae": log_mae, "wape": wape, "within_30pct": within_30,
            "mae_units": float(mean_absolute_error(y_true, y_pred))}


def median_lookup(train: pd.DataFrame, hold: pd.DataFrame, by: list[str], fallback: float):
    med = train.groupby(by)["units_per_month"].median()
    keys = pd.MultiIndex.from_frame(hold[by]) if len(by) > 1 else hold[by[0]]
    vals = med.reindex(keys)
    return np.asarray(vals.fillna(fallback), dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="reports/features")
    ap.add_argument("--out", default="reports/model")
    ap.add_argument("--iterations", type=int, default=1200)
    args = ap.parse_args()
    feat_dir, out = Path(args.features), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_all = pd.read_csv(feat_dir / "validation_features.csv")
    test = pd.read_csv(feat_dir / "test_features.csv")
    manifest = json.loads((feat_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    target = "units_per_month"
    feature_cols = manifest["feature_columns"]
    cat_cols = manifest["categorical_columns"]

    # Group split by outlet, preventing the same outlet from crossing train/holdout.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, ho_idx = next(splitter.split(train_all, groups=train_all["outlet_id"]))
    tr = train_all.iloc[tr_idx].copy()
    ho = train_all.iloc[ho_idx].copy()
    assert set(tr.outlet_id).isdisjoint(set(ho.outlet_id))

    y_tr = tr[target].astype(float).to_numpy()
    y_ho = ho[target].astype(float).to_numpy()
    global_median = float(np.median(y_tr))
    sku_group = tr.groupby("group")[target].median().to_dict()
    sku_medians = tr.groupby("sku_id")[target].median().to_dict()
    group_pred = ho["group"].map(sku_group).fillna(global_median).to_numpy()
    sku_pred = ho["sku_id"].map(sku_medians).fillna(pd.Series(group_pred, index=ho.index)).to_numpy()

    # CatBoost handles categorical columns directly; no target encoding is performed.
    X_tr = tr[feature_cols].copy()
    X_ho = ho[feature_cols].copy()
    X_test = test[feature_cols].copy()
    for frame in (X_tr, X_ho, X_test):
        for c in cat_cols:
            frame[c] = frame[c].fillna("__MISSING__").astype(str)
        for c in frame.columns:
            if c not in cat_cols:
                frame[c] = pd.to_numeric(frame[c], errors="coerce")
    # Numeric imputation parameters come from training fold only.
    numeric_cols = [c for c in feature_cols if c not in cat_cols]
    medians = X_tr[numeric_cols].median()
    X_tr[numeric_cols] = X_tr[numeric_cols].fillna(medians)
    X_ho[numeric_cols] = X_ho[numeric_cols].fillna(medians)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(medians)

    model = CatBoostRegressor(
        iterations=args.iterations, depth=6, learning_rate=0.035,
        loss_function="MAE", eval_metric="MAE", random_seed=SEED,
        l2_leaf_reg=5.0, verbose=False, allow_writing_files=False,
    )
    model.fit(X_tr, np.log1p(y_tr), cat_features=cat_cols,
              eval_set=(X_ho, np.log1p(y_ho)), early_stopping_rounds=100,
              verbose=False)
    pred_log = model.predict(X_ho)
    pred_cat = np.expm1(pred_log).clip(0, None)

    # Segment checks; KA sample is small and must be interpreted cautiously.
    # Segment metadata is already present in the engineered feature matrix;
    # no second hard-coded data path is needed here.
    ho_meta = ho[["is_key_account", "is_new_outlet_90d"]].copy()
    segments = {}
    for name, mask in {
        "non_key_accounts": ho_meta["is_key_account"].eq(0).to_numpy(),
        "key_accounts": ho_meta["is_key_account"].eq(1).to_numpy(),
        "new_outlets_90d": ho_meta["is_new_outlet_90d"].eq(1).to_numpy(),
    }.items():
        if mask.sum():
            segments[name] = {"n": int(mask.sum()), **score(y_ho[mask], pred_cat[mask])}

    results = {
        "seed": SEED,
        "split": "GroupShuffleSplit by outlet_id; holdout=20% of outlet groups",
        "train_rows": int(len(tr)), "holdout_rows": int(len(ho)),
        "train_unique_outlets": int(tr.outlet_id.nunique()),
        "holdout_unique_outlets": int(ho.outlet_id.nunique()),
        "outlet_overlap": int(len(set(tr.outlet_id) & set(ho.outlet_id))),
        "target_train_median": global_median,
        "baselines": {
            "global_median": score(y_ho, np.full(len(ho), global_median)),
            "group_median": score(y_ho, group_pred),
            "sku_median": score(y_ho, sku_pred),
        },
        "catboost_holdout": score(y_ho, pred_cat),
        "catboost_best_iteration": int(model.get_best_iteration()),
        "segments": segments,
        "feature_count": int(len(feature_cols)),
        "categorical_feature_count": int(len(cat_cols)),
        "note": "Validation is small and only 18 KA labels exist overall; KA metrics on the holdout are unstable. Holdout is for model selection, not the hidden leaderboard.",
    }
    (out / "model_evaluation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Refit selected CatBoost configuration on all 2,000 labelled pairs for candidate forecasts.
    X_all = train_all[feature_cols].copy()
    X_test_all = test[feature_cols].copy()
    for frame in (X_all, X_test_all):
        for c in cat_cols:
            frame[c] = frame[c].fillna("__MISSING__").astype(str)
        for c in numeric_cols:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").fillna(medians[c])
    final_model = CatBoostRegressor(
        iterations=max(200, model.get_best_iteration() + 1), depth=6,
        learning_rate=0.035, loss_function="MAE", random_seed=SEED,
        l2_leaf_reg=5.0, verbose=False, allow_writing_files=False,
    )
    final_model.fit(X_all, np.log1p(train_all[target].astype(float)), cat_features=cat_cols, verbose=False)
    test_pred = np.expm1(final_model.predict(X_test_all)).clip(0, None)
    forecast = test[["outlet_id", "sku_id", "pair_row_id"]].copy()
    forecast["units_per_month"] = test_pred
    forecast.sort_values("pair_row_id").drop(columns="pair_row_id").to_csv(out / "forecast_catboost_candidate.csv", index=False)
    final_model.save_model(str(out / "catboost_candidate.cbm"))

    report = [
        "# DS-05 — Model training and validation", "",
        f"- Train rows: **{len(tr):,}**; holdout rows: **{len(ho):,}**.",
        f"- Unique outlets train/holdout: **{tr.outlet_id.nunique()} / {ho.outlet_id.nunique()}**.",
        f"- Outlet overlap: **{results['outlet_overlap']}** (must be zero).", "",
        "## Holdout metrics", "Metric: mean absolute difference between `log1p(prediction)` and `log1p(actual)`; lower is better.",
        "", "| Model | Log-MAE | WAPE | Within ±30% |", "|---|---:|---:|---:|"
    ]
    for name, met in [*results["baselines"].items(), ("catboost", results["catboost_holdout"])]:
        report.append(f"| {name} | {met['log_mae']:.4f} | {met['wape']:.4f} | {met['within_30pct']:.3f} |")
    report += ["", f"Best iteration: **{results['catboost_best_iteration']}**.",
               "", "## Segment checks", "```json", json.dumps(segments, ensure_ascii=False, indent=2), "```",
               "", "## Important caveat", results["note"],
               "", "## Candidate output", "`forecast_catboost_candidate.csv` is an intermediate candidate, not yet the final official submission. Compare data variants and inspect errors before promoting it to `forecast.csv`."]
    (out / "model_report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"DS-05 complete: {out.resolve()}")

if __name__ == "__main__":
    main()
