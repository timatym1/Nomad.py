# DS-09 — Ensemble & Advanced Optimization

- Source: `reports/model_benchmark/oof_predictions_all_models.csv`
- OOF predictions from DS-08; folds reconstructed with GroupKFold by `outlet_id`.
- Fixed blend grid is exploratory; cross-fitted weights are selected on 4 folds and evaluated on the held-out fold.
- Metric: mean absolute error on `log1p(units_per_month)`; predictions clipped at zero.

## Prediction correlation

|                      |   CatBoost |   LightGBM |   XGBoost |   HistGradientBoosting |
|:---------------------|-----------:|-----------:|----------:|-----------------------:|
| CatBoost             |   1        |   0.909895 |  0.927942 |               0.904003 |
| LightGBM             |   0.909895 |   1        |  0.949958 |               0.989018 |
| XGBoost              |   0.927942 |   0.949958 |  1        |               0.946023 |
| HistGradientBoosting |   0.904003 |   0.989018 |  0.946023 |               1        |

## Absolute log-error correlation

|                      |   CatBoost |   LightGBM |   XGBoost |   HistGradientBoosting |
|:---------------------|-----------:|-----------:|----------:|-----------------------:|
| CatBoost             |   1        |   0.887864 |  0.952019 |               0.889886 |
| LightGBM             |   0.887864 |   1        |  0.914272 |               0.968588 |
| XGBoost              |   0.952019 |   0.914272 |  1        |               0.921444 |
| HistGradientBoosting |   0.889886 |   0.968588 |  0.921444 |               1        |

## Best cross-fitted results

| strategy                                         |   log_mae |     wape |   within_30pct |   prediction_mean |
|:-------------------------------------------------|----------:|---------:|---------------:|------------------:|
| Cross-fitted tuned CatBoost+LightGBM             |  0.569063 | 0.621589 |         0.3045 |           9.0063  |
| Cross-fitted tuned CatBoost+XGBoost              |  0.569761 | 0.619506 |         0.3055 |           8.77076 |
| CatBoost reference                               |  0.569761 | 0.619506 |         0.3055 |           8.77076 |
| Cross-fitted tuned CatBoost+HistGradientBoosting |  0.570046 | 0.621496 |         0.3    |           8.93075 |

## Segment diagnostics

Segment metrics are descriptive only. No group/KA-specific model or weights are trained; subgroup sizes and stability do not justify extra parameters.

## Decision

Best exploratory candidate: **Cross-fitted tuned CatBoost+LightGBM**. It improves on CatBoost in cross-fitted OOF Log-MAE; retain CatBoost as fallback and verify on the final hidden test before deployment.

## Caution

OOF blend selection is still model selection on the available validation set. The cross-fitted estimate reduces weight-selection leakage, but does not guarantee hidden-test performance. Fixed-grid scores must not be presented as an unbiased final estimate.
