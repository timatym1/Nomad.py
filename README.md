# Кейс metrix: куда поставить товар и сколько он продаст

Хакатон XCELERATE, 12–13 декабря 2026. Полный текст кейса — в case.md.

## Команда и участники

- [@timatym1](https://github.com/timatym1)
- [@iskrapower](https://github.com/iskrapower)
- [@Ciph3rWrAyth](https://github.com/Ciph3rWrAyth)

## Архитектура решения

Решение использует один финальный DS-13 прогноз для двух задач:

1. **Официальный forecast** — 4 000 строк для data/test_pairs.csv.
2. **Optimizer scoring matrix** — 120 000 прогнозов для полного пространства «точка × SKU». Бизнес-оптимизатор использует эти же DS-13 оценки для категорий и ранжирования новых размещений.

Official forecast обязан совпадать с соответствующими 4 000 строками full scoring matrix. Оба артефакта защищены SHA-256. main.py проверяет их согласованность и не перезаписывает прогнозы.

## Установка и полный запуск

Требуется 64-bit Python 3.11. Команды выполняются из корня репозитория в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt

# Опционально: ограничить число потоков CatBoost (по умолчанию 4)
$env:METRIX_THREADS = "2"

# 1. Base features для validation, test и полной матрицы outlet × SKU
python src/04_feature_engineering.py --data data --out reports/features

# 2. Temporal features и leakage-safe GroupKFold(outlet_id)
python src/11_model_improvement.py --root .

# 3. Финальный DS-13 forecast для test и 120k full-matrix scoring
python src/15_ds13_final_forecast.py

# 4. Проверка forecast, full matrix, checksums и CatBoost artifacts
python src/21_validate_submission.py

# 5. Категории, plan и управленческие отчёты
python main.py

# 6. Полная проверка бизнес-ограничений и интеграции
python src/22_validate_business_outputs.py

# 7. Browser engine для Playwright (один раз на машине)
python -m playwright install chromium

# 8. Unit + browser regression tests
pytest -q
```

Тесты проверяют бизнес-контракты, целостность forecast, точное сопоставление всех outlet × SKU прогнозов, принадлежность точек торговым представителям и основные сценарии сайта в Chromium. Включены негативные сценарии: недоступный JSON, пустые данные и нулевые графики.

Полный запуск включает обучение моделей. Если запускается только main.py, до него должны существовать валидные DS-13 forecast, full-matrix scoring и diagnostics.

DS-11 сохраняет экспериментальный прогноз только в `submission/forecast_improved.csv` и не изменяет официальный `submission/forecast.csv`. Параметр `METRIX_THREADS` управляет числом потоков CatBoost одновременно в DS-11 и DS-13; для маломощного ноутбука можно установить `1` или `2`.

## Выходные файлы

| Файл | Назначение |
|---|---|
| submission/forecast.csv | Официальный DS-13 прогноз для 4 000 test-пар |
| submission/business_scoring_forecast.csv | DS-13 прогноз для всех 120 000 outlet-SKU пар; используется optimizer |
| submission/categories.csv | Категория каждой пары «точка × SKU» |
| submission/plan.csv | Рекомендации current / new / do_not_sell |
| submission/business_report.csv | Сводка новых размещений по SKU |
| submission/rep_report.csv | Сводка по торговым представителям |
| submission/supervisor_report.csv | Сводка по супервайзерам |
| submission/method.md | Автоматически обновляемое описание решения |
| submission/forecast_diagnostics_ds13.json | Метаданные моделей и SHA-256 обоих прогнозных артефактов |

## Данные

Синтетическая выгрузка дистрибьютора за 12 месяцев: 1 декабря 2025 — 29 ноября 2026.

- outlets.csv — точки, формат, площадь, местность, KA и закреплённый ТП.
- skus.csv — товары, группы, цена, вес и минимальная партия min_pack.
- reps.csv — торговые представители и супервайзеры.
- shipments.csv / shipments_monthly.csv — отгрузки и возвраты.
- val_pairs.csv — 2 000 размеченных новых пар для обучения и проверки.
- test_pairs.csv — 4 000 пар для официального прогноза.

Цель — прогнозировать **отгрузки в точку**, а не продажи с полки. Месяц без отгрузки сам по себе не доказывает отсутствие спроса.

## Submission contract

- Forecast schema строго: outlet_id, sku_id, units_per_month.
- Forecast содержит все test-пары ровно один раз и в исходном порядке.
- Full scoring matrix покрывает каждую комбинацию outlet × SKU ровно один раз.
- Official forecast совпадает с соответствующим subset full scoring matrix.
- Все прогнозы конечные и неотрицательные.
- Новые рекомендации исключают пары с историей и val_pairs.csv.
- Каждая новая пара относится к своему ТП.
- Не более 15 новых размещений на одного ТП.
- Для новой постановки 2 × units_per_month >= min_pack.
- Категории покрывают полную матрицу; KA имеют отдельную категорию; P1–P4 сбалансированы.

Валидация этих правил запускается командой python src/22_validate_business_outputs.py.

## Оценка кейса

Автоматические 45 баллов:
- S1 — прогноз новых постановок: 20%.
- S2 — точность категорий: 10%.
- S3 — польза рекомендаций: 15%.

Жюри — ещё 55 баллов: анализ ошибок, объяснимость категорий и рекомендаций, польза для ТП/супервайзера и защита. Подробные критерии находятся в case.md.

Метрики cross-validation — это оценки на validation, а не результат на скрытых test labels. Hidden-test accuracy заранее неизвестна.
