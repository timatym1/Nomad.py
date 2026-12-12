# metrix — рабочая папка участника №1 (Data Science & Forecasting)

## Шаг 1. Распакуйте исходный архив

В корне проекта должна появиться папка `data/` с CSV-файлами кейса.

## Шаг 2. Установите зависимости

```bash
python -m pip install pandas numpy
```

## Шаг 3. Запустите первичный аудит

Из корня проекта:

```bash
python src/01_data_audit.py --data data --out reports
```

Будут созданы:
- `reports/data_audit.md` — короткий отчёт;
- `reports/data_audit.json` — полный отчёт для дальнейшей обработки.

## Правила работы

1. Не удаляйте строки только потому, что они выглядят необычно: сначала выясните их смысл.
2. Не используйте информацию из будущего относительно даты постановки (начало декабря 2026).
3. `shipments.csv` — отгрузки в точку, а не продажи с полки.
4. `val_pairs.csv` разрешено использовать для обучения и самопроверки; пары из него нельзя включать в `action=new`.
5. Все эксперименты фиксируйте с seed и сравнивайте на одних и тех же парах.

## Шаг 4. Запустить EDA

```bash
python src/02_eda.py --data data --out reports/eda
```

## Шаг 5. Запустить DS-03: очистка и сверка

```bash
python src/03_cleaning.py --data data --out reports/cleaning
```

Скрипт не выбирает единственный «правильный» вариант данных и не удаляет строки молча. Он создаёт три сопоставимые версии истории:
- `pair_history_raw.csv` — все исходные строки;
- `pair_history_exact_dedup.csv` — удалены только полностью идентичные строки;
- `pair_history_monthly.csv` — агрегаты из предоставленного `shipments_monthly.csv`.

Скрипт также создаёт отчёт `cleaning_report.md`, JSON-сводку и файлы для проверки повторяющихся ключей и тестовых пар.

## DS-04 — Feature Engineering

Build leakage-aware feature matrices for the labelled validation pairs and hidden test pairs:

```bash
python src/04_feature_engineering.py --data data --out reports/features --variant raw
```

Optional robustness variant (removes only exact duplicate rows before aggregation):

```bash
python src/04_feature_engineering.py --data data --out reports/features_exact_dedup --variant exact_dedup
```

Outputs: `validation_features.csv`, `test_features.csv`, `feature_manifest.json`, and `feature_report.md`.
The validation target is appended only after features are computed. Historical shipment quantities and returns are separated before monthly aggregation.

## DS-05 — Model training and validation

```bash
python src/05_model_training.py --features reports/features --out reports/model
```

The script compares global, SKU-group, and SKU medians with CatBoost. The holdout is split by `outlet_id` to prevent the same outlet from appearing in both training and holdout. It then refits CatBoost on all labelled validation pairs and writes an intermediate test forecast candidate. Do not submit the candidate until data variants and segment errors have been reviewed.

For a robustness comparison, run feature engineering with exact full-row duplicates removed, then train the same grouped holdout model:

```bash
python src/04_feature_engineering.py --data data --out reports/features_exact_dedup --variant exact_dedup
python src/05_model_training.py --features reports/features_exact_dedup --out reports/model_exact_dedup
```


## DS-07 — Grouped Cross-Validation & Calibration

Run five-fold GroupKFold by `outlet_id`:

```bash
python src/07_cross_validation_calibration.py --features reports/features --out reports/cv_calibration
```

The script produces:
- `reports/cv_calibration/oof_predictions.csv`
- `reports/cv_calibration/fold_metrics.csv`
- `reports/cv_calibration/cross_fitted_calibration_factors.csv`
- `reports/cv_calibration/cv_calibration_summary.json`
- `reports/cv_calibration/cv_calibration_report.md`

Calibration is cross-fitted: each fold's multiplicative correction is estimated from out-of-fold predictions in the other folds, not from its own labels. The raw model remains the candidate unless calibration improves the primary metric without harming important segments.


## DS-08 — Model Benchmark

Compare CatBoost, LightGBM, XGBoost and HistGradientBoosting on identical GroupKFold splits grouped by `outlet_id`:

```bash
python src/08_model_benchmark.py --features reports/features --out reports/model_benchmark
```

Outputs:
- `reports/model_benchmark/benchmark_summary.csv`
- `reports/model_benchmark/fold_model_metrics.csv`
- `reports/model_benchmark/oof_predictions_all_models.csv`
- `reports/model_benchmark/benchmark_report.md`

All models predict `log1p(units_per_month)` and are compared on the same out-of-fold rows. The current benchmark uses compact fixed configurations as a fair first comparison, not exhaustive hyperparameter tuning.

## DS-09 — Ensemble & Advanced Optimization

Run after DS-08: `python src/09_ensemble_optimization.py`. The script analyzes prediction/error correlations, fixed blend grids, and leakage-aware cross-fitted blend weights using the same GroupKFold-by-outlet OOF predictions. Outputs are written to `reports/ensemble/`. Segment diagnostics are descriptive; subgroup-specific models/weights are intentionally not fitted without adequate sample size and evidence.

## DS-10 — Final Forecast & Submission Artifact

After DS-04 feature matrices and DS-08/DS-09 model selection are complete, build the final forecast:

```bash
python src/10_final_forecast.py --features reports/features --data data --out submission
```

The script fits the selected CatBoost configuration on all 2,000 labelled validation pairs and predicts all 4,000 hidden test pairs. It writes:
- `submission/forecast.csv` — submission-ready columns `outlet_id,sku_id,units_per_month`;
- `submission/catboost_final.cbm` — trained model;
- `submission/forecast_metadata.json` — configuration, versions, distribution checks and SHA-256;
- `submission/forecast_by_sku_group.csv` — prediction diagnostics by SKU group;
- `submission/forecast_report.md` — reproducibility and validation report.

The script checks pair coverage, uniqueness, source row order, finite/nonnegative predictions, and absence of target leakage in the feature manifest. Predictions are not rounded or clipped to `min_pack`: minimum-pack economics belong to the placement-plan stage, not demand forecasting.
