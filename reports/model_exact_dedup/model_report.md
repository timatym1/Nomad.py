# DS-05 — Model training and validation

- Train rows: **1,621**; holdout rows: **379**.
- Unique outlets train/holdout: **234 / 59**.
- Outlet overlap: **0** (must be zero).

## Holdout metrics
Metric: mean absolute difference between `log1p(prediction)` and `log1p(actual)`; lower is better.

| Model | Log-MAE | WAPE | Within ±30% |
|---|---:|---:|---:|
| global_median | 0.8078 | 0.8161 | 0.237 |
| group_median | 0.7500 | 0.7904 | 0.235 |
| sku_median | 0.6996 | 0.7655 | 0.230 |
| catboost | 0.5651 | 0.6200 | 0.309 |

Best iteration: **784**.

## Segment checks
```json
{
  "non_key_accounts": {
    "n": 374,
    "log_mae": 0.5606184337975376,
    "wape": 0.5765444958307663,
    "within_30pct": 0.31016042780748665,
    "mae_units": 6.334281640023045
  },
  "key_accounts": {
    "n": 5,
    "log_mae": 0.8974997895935035,
    "wape": 0.7150508966376179,
    "within_30pct": 0.2,
    "mae_units": 268.85913713574433
  },
  "new_outlets_90d": {
    "n": 64,
    "log_mae": 0.5517291090365393,
    "wape": 0.553785199561274,
    "within_30pct": 0.3125,
    "mae_units": 6.943947228873787
  }
}
```

## Important caveat
Validation is small and only 18 KA labels exist overall; KA metrics on the holdout are unstable. Holdout is for model selection, not the hidden leaderboard.

## Candidate output
`forecast_catboost_candidate.csv` is an intermediate candidate, not yet the final official submission. Compare data variants and inspect errors before promoting it to `forecast.csv`.