# Final research — model selection and forecast

## Objective

Predict average monthly shipments (`units_per_month`) for Jan–Feb 2027 for all 4,000 test outlet-SKU pairs. The target is shipments into outlets, not consumer sell-out.

## Evaluation protocol

- Five-fold GroupKFold grouped by outlet_id; all candidates use identical folds.
- Fold-local numeric imputation; categorical vocabularies for LightGBM are fitted on training fold only.
- Candidate predictions are made out-of-fold.
- Blend weights are selected on four folds and applied to the fifth; no held-out fold labels are used for its blend weight.
- Promotion requires simultaneous improvement in Log-MAE, WAPE and Within ±30% over DS-13.

## Model comparison

| Model | Weight strategy | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ | Mean prediction |
|---|---|---:|---:|---:|---:|
| DS13_incumbent | baseline | 0.560361 | 60.9037% | 31.75% | 8.834 |
| catboost_huber_log | 0.00,0.00,0.00,0.00,0.00 | 0.560361 | 60.9037% | 31.75% | 8.834 |
| catboost_quantile_log | 0.00,0.00,0.00,0.00,0.00 | 0.560361 | 60.9037% | 31.75% | 8.834 |
| catboost_mae_log | 0.00,0.00,0.00,0.00,0.00 | 0.560361 | 60.9037% | 31.75% | 8.834 |
| lightgbm_l1_log | 0.00,0.00,0.00,0.00,0.00 | 0.560361 | 60.9037% | 31.75% | 8.834 |
| lightgbm_huber_log | 0.00,0.00,0.00,0.00,0.00 | 0.560361 | 60.9037% | 31.75% | 8.834 |
| catboost_quantile_log | standalone | 0.568108 | 62.3638% | 31.05% | 8.612 |
| catboost_mae_log | standalone | 0.568108 | 62.3638% | 31.05% | 8.612 |
| lightgbm_huber_log | standalone | 0.572762 | 63.5371% | 29.55% | 9.086 |
| lightgbm_l1_log | standalone | 0.572948 | 64.2381% | 29.75% | 8.397 |
| catboost_huber_log | standalone | 0.585304 | 64.1215% | 28.60% | 8.753 |

## Promotion decision

Decision: **retain_ds13**.
Selected model: **DS13_incumbent**.
DS-13 incumbent: Log-MAE 0.560361; WAPE 60.9037%; Within ±30% 31.75%.
Selected OOF: Log-MAE 0.560361; WAPE 60.9037%; Within ±30% 31.75%.

No candidate is promoted unless all three metrics improve under cross-fitted evaluation. OOF metrics are internal estimates, not hidden-test results.
