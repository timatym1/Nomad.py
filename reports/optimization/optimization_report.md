# DS-12 — Objective and hyperparameter search

All candidates were evaluated on identical GroupKFold(5) splits grouped by outlet_id. Imputation medians were fitted inside each training fold. Target was log1p(units_per_month).

## Results

| config      | loss   |   depth |   l2 |   learning_rate |   mean_best_iteration |   log_mae |     wape |   within_30pct |   mae_units |   pred_mean | beats_ds11_all_metrics   |
|:------------|:-------|--------:|-----:|----------------:|----------------------:|----------:|---------:|---------------:|------------:|------------:|:-------------------------|
| rmse_d6_250 | RMSE   |       6 |    5 |           0.035 |                 240.4 |  0.563688 | 0.610024 |         0.307  |     8.42764 |     9.03337 | False                    |
| mae_d6_250  | MAE    |       6 |    5 |           0.035 |                 245.2 |  0.564484 | 0.613966 |         0.3115 |     8.48209 |     8.66137 | False                    |

## Selection rule
A candidate is eligible only if it improves Log-MAE, WAPE and within-30% simultaneously against DS-11. Otherwise retain DS-11 temporal CatBoost.

Eligible candidates: 0 / 2.