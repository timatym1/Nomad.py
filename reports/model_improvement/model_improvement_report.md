# DS-11 — Model improvement

- GroupKFold: 5 folds grouped by outlet_id; same folds and target for both feature sets.
- Original features: 57; temporal features: 99.
- Final refit iterations: 240.

## Fair out-of-fold comparison

| feature_set   |   feature_count |   mean_best_iteration |   log_mae |     wape |   within_30pct |   mae_units |   prediction_mean |   actual_mean |   prediction_sum |   actual_sum |
|:--------------|----------------:|----------------------:|----------:|---------:|---------------:|------------:|------------------:|--------------:|-----------------:|-------------:|
| original      |              57 |                 243.8 |  0.570617 | 0.617455 |          0.299 |     8.53029 |           8.99602 |       13.8153 |          17992   |      27630.5 |
| temporal      |              99 |                 240.4 |  0.563688 | 0.610024 |          0.307 |     8.42764 |           9.03337 |       13.8153 |          18066.7 |      27630.5 |

## Change versus original feature set
- Log-MAE: 0.5706 → 0.5637 (+0.0069; lower is better).
- WAPE: 61.75% → 61.00% (+0.74 percentage points; lower is better).
- Within ±30%: 29.90% → 30.70% (+0.80 percentage points; higher is better).

## New feature families
- Outlet, SKU and outlet×SKU-group positive shipments over the latest 1, 3 and 6 months.
- Recent return volumes and recent activity counts.
- Smoothed shipment velocity ratios (1v3 and 3v6 months).
- Months since last observed shipment for outlet and SKU.

## Decision
Temporal features + CatBoost with RMSE on log1p target are selected as the improved candidate because all three reported metrics improve on the same grouped folds.
This is a modest, measured improvement—not a guarantee of hidden-test performance. The validation set is only 2,000 pairs and the 5-fold OOF score remains the honest estimate.

## Segment metrics

| segment          |    n |   log_mae |     wape |   within_30pct |   mae_units |   prediction_mean |   actual_mean |   prediction_sum |   actual_sum |
|:-----------------|-----:|----------:|---------:|---------------:|------------:|------------------:|--------------:|-----------------:|-------------:|
| all              | 2000 |  0.563688 | 0.610024 |       0.307    |     8.42764 |           9.03337 |       13.8153 |         18066.7  |      27630.5 |
| new_outlets      |  300 |  0.610695 | 0.62992  |       0.266667 |     8.29709 |           7.34511 |       13.1717 |          2203.53 |       3951.5 |
| existing_outlets | 1700 |  0.555392 | 0.606704 |       0.314118 |     8.45068 |           9.3313  |       13.9288 |         15863.2  |      23679   |
| key_accounts     |   18 |  0.869237 | 0.71754  |       0.333333 |   220.364   |         113.435   |      307.111  |          2041.84 |       5528   |
| non_key_accounts | 1982 |  0.560913 | 0.583134 |       0.306761 |     6.50289 |           8.08522 |       11.1516 |         16024.9  |      22102.5 |

## Output
- `submission/forecast.csv` and `submission/forecast_improved.csv` contain the improved candidate. Keep `forecast_baseline_ds10.csv` for comparison.
- `submission/catboost_improved.cbm` is the refitted model.