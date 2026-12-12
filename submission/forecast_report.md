# DS-10 — Final test forecast

## Model
- CatBoostRegressor; 450 iterations, depth 6, learning rate 0.035.
- Target: `log1p(units_per_month)`; inverse transform: `expm1`.
- Training: all 2,000 labelled validation pairs; test labels were not used.
- Features: 57; categorical: 6. Numeric missing values imputed with training medians.
- Model selection basis: DS-08 GroupKFold benchmark and DS-09 ensemble comparison; CatBoost retained because blending did not improve all key metrics.

## Output validation
- 4,000 rows; unique outlet-SKU pairs; no missing/non-finite/negative predictions.
- Column order: `outlet_id, sku_id, units_per_month`.
- Pair order checked against the original `data/test_pairs.csv`.
- No post-hoc rounding or minimum-pack clipping applied: this is a demand forecast, not a placement decision.

## Prediction distribution
| Metric | Value |
|---|---:|
| min | 0.3199 |
| p25 | 3.5397 |
| median | 6.2200 |
| mean | 8.3328 |
| p75 | 10.1963 |
| p95 | 21.7581 |
| max | 119.5679 |
| zero_count | 0 |

## SKU group diagnostics
| group                |   pairs |     mean |   median |   total |
|:---------------------|--------:|---------:|---------:|--------:|
| Импульс              |     800 | 10.6665  |  9.19397 | 8533.21 |
| Корма для животных   |     800 |  6.56358 |  3.72715 | 5250.87 |
| Напитки и энергетики |     800 | 11.0471  |  8.19375 | 8837.67 |
| Снеки                |     800 |  7.71288 |  6.11959 | 6170.31 |
| Шоколад плиточный    |     800 |  5.67389 |  4.24087 | 4539.12 |

Forecast SHA-256: `f96c3801d1d4e54b5157fb44765accfd6b96aa60a9fd721f62751757497ab432`
