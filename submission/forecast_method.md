# Final forecast methodology — DS-13

## 1. Objective and target

Estimate units_per_month for the 4,000 pairs in data/test_pairs.csv and for the complete outlet × SKU universe used by the optimizer. The target represents distributor shipments into outlets, not point-of-sale sell-out.

## 2. Data and leakage controls

- 2,000 labelled validation pairs and 4,000 unlabelled test pairs.
- Historical feature cutoff: 2026-11-29.
- Positive shipments and returns are represented separately in temporal aggregates.
- Validation targets are not used to construct temporal features.
- Model comparisons use five GroupKFold folds grouped by outlet_id.
- Fold imputers are fitted on each training partition and applied to that fold's validation partition.
- Hidden test labels are unavailable; hidden-test accuracy is not claimed.

## 3. Selected DS-13 model

The final blend is:

- **75% DS-12 base ensemble:** 60% CatBoost log-target RMSE + 40% CatBoost log-target MAE.
- **25% hurdle component:** CatBoost estimates P(units_per_month > 0); a positive-only CatBoost regressor estimates the conditional positive quantity. Hurdle estimate = probability × conditional quantity.

Regressors use log1p(units_per_month); predictions are transformed back with expm1 and constrained to be non-negative. The hurdle blend weight was selected through cross-fitting.

The same trained models and imputation statistics generate:
- 4,000 rows in forecast.csv.
- 120,000 rows in business_scoring_forecast.csv.

The official forecast is checked against the matching subset of the full scoring matrix. Both artifacts have separate SHA-256 digests in forecast_diagnostics_ds13.json.

## 4. Out-of-fold comparison

| Candidate | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ |
|---|---:|---:|---:|
| DS-12 base ensemble | 0.562002 | 60.9524% | 31.10% |
| **DS-13 cross-fitted blend** | **0.560361** | **60.9037%** | **31.75%** |
| DS-14 advanced candidate (not selected) | 0.559047 | 60.5680% | 31.70% |

DS-13 was retained under the strict all-metrics-improve rule. DS-14 improved Log-MAE and WAPE but reduced Within ±30% from 31.75% to 31.70%, so it was not selected. The DS-13 gain over DS-12 is modest.

## 5. Known limitations

- High-volume validation pairs are underpredicted: for the 68 pairs with target 50+, actual mean was 147.76 versus predicted mean 41.85.
- Chain outlets: actual mean 307.11 versus predicted mean 105.37.
- New outlets: actual mean 13.17 versus predicted mean 7.43.
- The data does not include outlet inventory, stock-outs, promotions or sell-out. These unobserved factors limit forecast accuracy.

## 6. Submission integrity

forecast.csv must contain exactly 4,000 unique pairs in test-pair order. business_scoring_forecast.csv must cover the full outlet × SKU Cartesian matrix exactly once. Predictions must be finite and non-negative. Neither artifact is rounded or clipped to min_pack.

The generator writes both SHA-256 digests only after saving all model artifacts. The submission validator checks both digests, schemas, pair coverage, test-subset equality, feature manifest and CatBoost artifacts.
