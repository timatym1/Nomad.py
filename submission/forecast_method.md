# Final forecast methodology — DS-13

## 1. Objective and target interpretation

Estimate `units_per_month` for 4,000 outlet–SKU pairs in the test set. The source records are shipments **into outlets**, not point-of-sale sell-out. The output must therefore be interpreted as a shipment/replenishment estimate, not direct consumer demand.

The forecasting workstream produces the expected quantity only. Pack-size rules, placement limits, commercial constraints and candidate exclusions belong to the downstream placement optimizer.

## 2. Data and leakage controls

- Labelled validation pairs: 2,000.
- Unlabelled test pairs: 4,000.
- Historical feature cutoff: 2026-11-29.
- Positive shipments and returns are represented separately in temporal aggregates.
- Validation target values are not used to construct historical/temporal features.
- Model comparisons use five `GroupKFold` folds grouped by `outlet_id`, keeping each outlet entirely within one side of each fold.
- Imputation statistics are fitted on each fold's training partition and then applied to that fold's validation partition.
- Reported metrics are out-of-fold estimates. Hidden-test performance is unknown because hidden labels are unavailable.

## 3. Selected model: DS-13 cross-fitted blend

The final forecast combines two components:

1. **75% DS-12 base ensemble**
   - 60% CatBoost log-target RMSE model (240 iterations).
   - 40% CatBoost log-target MAE model (245 iterations).
2. **25% hurdle component**
   - CatBoost classifier estimates the probability that `units_per_month > 0` (180 iterations).
   - A positive-only CatBoost regressor estimates shipment quantity conditional on a positive target (240 iterations).
   - Hurdle estimate = predicted positive probability × predicted positive-only quantity.

All regressors use `log1p(units_per_month)` as the training target and predictions are transformed back with `expm1`, then constrained to be non-negative. The hurdle blend weight was selected through cross-fitting: each held-out fold's weight was selected using the other four folds.

The production feature manifest contains 99 features, including 6 categorical features. The final models are refitted on all 2,000 labelled pairs before predicting the 4,000 test pairs.

## 4. Out-of-fold model comparison

| Candidate | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ |
|---|---:|---:|---:|
| DS-12 base ensemble | 0.562002 | 60.9524% | 31.10% |
| **DS-13 cross-fitted blend (selected)** | **0.560361** | **60.9037%** | **31.75%** |
| DS-14 advanced candidate (not selected) | 0.559047 | 60.5680% | 31.70% |

DS-13 was retained under the strict selection rule requiring improvement across all tracked metrics. DS-14 improved Log-MAE and WAPE but reduced Within ±30% from 31.75% to 31.70%; it therefore did not satisfy that rule. The DS-13 improvement over DS-12 is modest, not a guarantee of hidden-test performance.

## 5. Known error patterns and limitations

- High-volume pairs are underpredicted. In the validation target band of 50+ units, 68 pairs had an actual mean of 147.76 versus a predicted mean of 41.85.
- Chain outlets show a material underprediction pattern: actual mean 307.11 versus predicted mean 105.37.
- New outlets have limited history; the observed segment means were 13.17 actual versus 7.43 predicted.
- Small segment sizes make segment-level conclusions uncertain. Do not tune to a small segment without a leakage-safe validation design.
- Shipment history does not expose outlet inventory, stock-outs, promotions, ordering cadence or final sell-out. These unobserved factors limit forecast accuracy.

## 6. Submission contract

`submission/forecast.csv` must contain exactly 4,000 rows and these columns, in this order:

`outlet_id, sku_id, units_per_month`

Every pair must be unique and appear in exactly the same order as `data/test_pairs.csv`. Predictions must be finite and non-negative. Keep the model's numeric output; do not round it or clip it to `min_pack`.

The final diagnostics file records the forecast SHA-256 digest. Run the following commands from the repository root after generating a new forecast:

```powershell
python src/15_ds13_final_forecast.py
python src/16_validate_ds13.py
python src/21_validate_submission.py
pytest -q
```

A successful validation confirms artifact integrity and submission structure. It does not establish hidden-test accuracy or guarantee a competition result.
