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
| catboost | 0.5689 | 0.6322 | 0.296 |

Best iteration: **640**.

## Segment checks
```json
{
  "non_key_accounts": {
    "n": 374,
    "log_mae": 0.5636309021356471,
    "wape": 0.5788177141109978,
    "within_30pct": 0.29411764705882354,
    "mae_units": 6.359256650486872
  },
  "key_accounts": {
    "n": 5,
    "log_mae": 0.9600424511534905,
    "wape": 0.7489878119619325,
    "within_30pct": 0.4,
    "mae_units": 281.61941729768665
  },
  "new_outlets_90d": {
    "n": 64,
    "log_mae": 0.5587832586802355,
    "wape": 0.5743235321846573,
    "within_30pct": 0.28125,
    "mae_units": 7.201478665284179
  }
}
```

## Important caveat
Validation is small and only 18 KA labels exist overall; KA metrics on the holdout are unstable. Holdout is for model selection, not the hidden leaderboard.

## Candidate output
`forecast_catboost_candidate.csv` is an intermediate candidate, not yet the final official submission. Compare data variants and inspect errors before promoting it to `forecast.csv`.