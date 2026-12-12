# Forecast methodology — DS-11 improved candidate

## Objective
Predict `units_per_month` for 4,000 outlet–SKU placement pairs. The source records are shipments into outlets, not consumer sell-out; forecasts should therefore be interpreted as expected replenishment/shipments rather than direct point-of-sale demand.

## Data and leakage controls
- Historical shipment window ends 2026-11-29.
- Validation contains 2,000 labelled outlet–SKU pairs; test contains 4,000 unlabelled pairs.
- Historical positive shipments and returns are kept as separate quantities.
- Validation target values are never used to build historical features.
- All model comparisons use the same five `GroupKFold` folds grouped by `outlet_id`, so the same outlet does not appear in both training and validation within a fold.

## Model
- CatBoostRegressor, depth 6, learning rate 0.035, L2 leaf regularization 5, seed 42.
- Target transform: `log1p(units_per_month)`.
- Loss: RMSE on transformed target.
- Final refit: all 2,000 labelled rows, 240 iterations (rounded mean best iteration across temporal-feature folds).
- Features: 99 total, including 42 added temporal/recency features.

## Added temporal features
- Positive shipment totals over latest 1, 3 and 6 months for outlet, SKU and outlet×SKU group.
- Recent activity and return-volume indicators.
- Smoothed 1-vs-3 and 3-vs-6 month shipment velocity ratios.
- Months since last observed shipment for outlet and SKU.

## Grouped out-of-fold results

| Feature set | Features | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ |
|---|---:|---:|---:|---:|
| Original | 57 | 0.570617 | 61.7455% | 29.90% |
| Temporal | 99 | **0.563688** | **61.0024%** | **30.70%** |

All three metrics improve on identical folds. The change is meaningful but modest: Log-MAE improves by 0.00693, WAPE by 0.74 percentage points, and within-±30% by 0.80 percentage points. These are cross-validation estimates, not hidden-test scores.

## Remaining risks
- New outlets (n=300): Log-MAE 0.6107, WAPE 62.99%, within ±30% 26.67%.
- Key accounts (n=18): the validation sample is too small for a stable segment conclusion; the observed metrics are volatile and should not drive a separate model.
- The target is shipment-based, not sell-out. A model cannot remove uncertainty caused by stock availability, ordering cadence, promotions, or retailer inventory that is not present in the source data.

## Output
`forecast.csv` contains 4,000 nonnegative predictions in the exact order of `test_pairs.csv`, with columns `outlet_id,sku_id,units_per_month`. Predictions are not rounded or adjusted to `min_pack`; that belongs to the business placement-plan logic.
