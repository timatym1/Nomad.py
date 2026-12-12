# DS-07 — Grouped Cross-Validation & Calibration

- Split: GroupKFold(5) by outlet_id
- Features: 57 (6 categorical)
- OOF Log-MAE: 0.5692
- OOF WAPE: 61.91%
- OOF within ±30%: 30.50%
- Cross-fitted calibrated Log-MAE: 0.5712
- Cross-fitted calibrated WAPE: 62.08%

## Fold metrics

|   fold |   train_rows |   valid_rows |   train_outlets |   valid_outlets |   best_iteration |   n |   log_mae |     wape |   within_30pct |   actual_mean |   prediction_mean |   actual_sum |   prediction_sum |
|-------:|-------------:|-------------:|----------------:|----------------:|-----------------:|----:|----------:|---------:|---------------:|--------------:|------------------:|-------------:|-----------------:|
|      1 |         1600 |          400 |             235 |              58 |              406 | 400 |  0.613449 | 0.664436 |         0.2875 |       18.8775 |           9.47248 |       7551   |          3788.99 |
|      2 |         1600 |          400 |             235 |              58 |              365 | 400 |  0.539693 | 0.592906 |         0.32   |       11.4975 |           9.28119 |       4599   |          3712.48 |
|      3 |         1600 |          400 |             234 |              59 |              234 | 400 |  0.558487 | 0.616468 |         0.2975 |       14.8462 |           8.06934 |       5938.5 |          3227.74 |
|      4 |         1600 |          400 |             234 |              59 |              600 | 400 |  0.568643 | 0.626407 |         0.31   |       11.8038 |           7.97999 |       4721.5 |          3191.99 |
|      5 |         1600 |          400 |             234 |              59 |              238 | 400 |  0.565605 | 0.569238 |         0.31   |       12.0512 |           8.9981  |       4820.5 |          3599.24 |

## Calibration factors

|   applied_to_fold |   calibration_rows |   factor |
|------------------:|-------------------:|---------:|
|                 1 |               1600 |  1.00049 |
|                 2 |               1600 |  1.01859 |
|                 3 |               1600 |  0.96091 |
|                 4 |               1600 |  1.01995 |
|                 5 |               1600 |  1.02623 |

## Segment metrics

| Segment | N | Raw Log-MAE | Calibrated Log-MAE | Raw WAPE |
|---|---:|---:|---:|---:|
| all | 2000 | 0.5692 | 0.5712 | 61.91% |
| key_accounts | 18 | 1.0009 | 1.0016 | 74.78% |
| non_key_accounts | 1982 | 0.5653 | 0.5673 | 58.69% |
| new_outlets_90d | 300 | 0.6490 | 0.6545 | 65.93% |
| existing_outlets | 1700 | 0.5551 | 0.5565 | 61.24% |

## Decision

Do not apply a global calibration factor automatically. Keep the raw CatBoost forecast as the current candidate unless cross-fitted calibration improves the primary metric and does not harm important segments.

The validation set contains few key-account examples; segment conclusions for KA are indicative, not statistically stable.