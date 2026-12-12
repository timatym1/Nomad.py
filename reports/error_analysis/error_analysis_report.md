# DS-06 — Error analysis and controlled model tuning

- Train/holdout: **1621 / 379** rows.
- Outlet overlap: **0**.
- Selected configuration: **depth6**.

## Model comparison

| Model | Depth | Best iteration | Log-MAE | WAPE | Within ±30% |
|---|---:|---:|---:|---:|---:|
| depth4 | 4 | 462 | 0.5734 | 0.6391 | 0.296 |
| depth6 | 6 | 640 | 0.5689 | 0.6322 | 0.296 |
| depth8 | 8 | 738 | 0.5712 | 0.6529 | 0.282 |

## Error-analysis files
- `errors_by_group.csv`: качество по товарным группам.
- `errors_by_sku.csv`: качество по каждому SKU.
- `errors_by_outlet_type.csv`: качество по формату точки.
- `errors_by_segment.csv`: KA / non-KA / новые точки.
- `feature_importance.csv`: важность признаков выбранной модели.
- `top_100_errors.csv`: 100 наиболее сложных прогнозов.

## Ограничения
Only 18 KA labels exist across all validation; segment metrics for KA are unstable. Hyperparameters are compared on one fixed holdout and require confirmation with grouped cross-validation.

Важно: выбор конфигурации на одном holdout может подстроиться под него. Перед финальной фиксацией следует проверить результат на нескольких GroupKFold-разбиениях по outlet_id.