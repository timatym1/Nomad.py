# DS-08 — Model Benchmark

- GroupKFold: 5 folds grouped by outlet_id
- Target: log1p(units_per_month)
- Same validation rows and folds for every algorithm.

## Overall OOF metrics

| model                |   log_mae |     wape |   within_30pct |   prediction_mean |
|:---------------------|----------:|---------:|---------------:|------------------:|
| CatBoost             |  0.569761 | 0.619506 |         0.3055 |           8.77076 |
| LightGBM             |  0.583177 | 0.65134  |         0.297  |           9.73448 |
| HistGradientBoosting |  0.58775  | 0.654466 |         0.2925 |           9.83619 |
| XGBoost              |  0.5878   | 0.645347 |         0.2895 |           8.80106 |

## Decision

Best by Log-MAE: **CatBoost**. Treat this as a model-selection result on the available validation set, not a guarantee of hidden-test performance.
