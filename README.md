# METRIX — Participant 1: Data Science & Forecasting

> **Branch:** `data-science`  
> **Forecast target:** `units_per_month` for 4,000 outlet–SKU pairs  
> **Forecast horizon:** January–February 2027  
> **Selected candidate:** DS-13 (75% DS-12 ensemble + 25% hurdle component)

## 1. Project scope

This repository contains the forecasting workstream for the METRIX case:

- data audit, exploratory analysis and cleaning;
- leakage-aware feature engineering;
- grouped validation by `outlet_id`;
- model benchmarking and cross-fitted ensemble selection;
- final test forecast and reproducibility diagnostics;
- handoff contract for the placement-optimization workstream.

**Important interpretation:** `shipments.csv` records shipments into outlets. It is not point-of-sale sell-out data. The model estimates replenishment/shipments, not final consumer demand.

## 2. Repository layout

```text
data/                 Case CSV files
src/                  Reproducible analysis and modeling scripts
reports/              Audit, EDA, CV, model and error-analysis outputs
submission/
  forecast.csv        Final 4,000-row forecast
  forecast_method.md  Forecast methodology
  forecast_report.md  Earlier DS-10 report (historical reference)
  FORECAST_HANDOFF.md Contract for participant 2
  *.cbm               Final CatBoost model artifacts
requirements.txt      Python dependencies
```

## 3. Environment setup (Windows / VS Code)

Use **64-bit Python 3.11**. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands through the VS Code terminal using the selected `.venv` interpreter, or use `.venv\Scripts\python.exe` directly.

Check the environment:

```powershell
python --version
python -c "import pandas, numpy, catboost, sklearn; print('environment OK')"
```

## 4. Reproducing the research

Run commands from the repository root. The data files are already in `data/`.

### 4.1 Audit, EDA and cleaning

```powershell
python src/01_data_audit.py --data data --out reports
python src/02_eda.py --data data --out reports/eda
python src/03_cleaning.py --data data --out reports/cleaning
```

Cleaning preserves the raw history and creates comparison outputs. Do not remove rows merely because a document/SKU key repeats; only exact duplicate rows are treated as exact duplicates.

### 4.2 Feature engineering

```powershell
python src/04_feature_engineering.py --data data --out reports/features --variant raw
python src/04_feature_engineering.py --data data --out reports/features_temporal --variant raw
```

The temporal feature matrix is the input used by the selected DS-13 workflow. It contains recent 1/3/6-month activity, shipment and return summaries, velocity and recency signals. Validation targets are not used to construct features.

### 4.3 Model experiments

The numbered scripts preserve the experiment history. They are not all required to regenerate the selected final forecast. In particular, the final DS-13 artifact depends on the temporal feature files and the cross-fitted DS-12/DS-13 research outputs already stored in `reports/`.

For a full research rerun, execute the relevant scripts in order and inspect each report before proceeding:

```powershell
python src/05_model_training.py --features reports/features --out reports/model
python src/07_cross_validation_calibration.py --features reports/features --out reports/cv_calibration
python src/08_model_benchmark.py --features reports/features --out reports/model_benchmark
python src/09_ensemble_optimization.py
python src/11_model_improvement.py --iterations 250
python src/12_objective_hyperparam_search.py
python src/13_final_blend_forecast.py
python src/14_ds13_advanced_models.py
```

Some scripts are computationally expensive. The research artifacts in `reports/` document the completed experiments; rerunning them is not necessary just to consume the final CSV.

### 4.4 Regenerate and validate the selected DS-13 forecast

```powershell
python src/15_ds13_final_forecast.py
python src/16_validate_ds13.py
python src/21_validate_submission.py
```

The forecast script refits the selected models on all 2,000 labelled validation pairs and predicts the 4,000 test pairs. It saves model artifacts and `submission/forecast_diagnostics_ds13.json`.

> Run the forecast-generation command only when you intend to replace the current `submission/forecast.csv`. The script preserves the existing forecast as a DS-12 rollback file if that backup does not already exist.

## 5. Final model and validation

The selected forecast is a cross-fitted DS-13 blend:

- **75% DS-12 base:** 60% CatBoost log-RMSE + 40% CatBoost log-MAE;
- **25% hurdle component:** estimated probability of positive demand multiplied by the positive-only demand estimate;
- **99 features**, including 6 categorical features;
- final fit uses 2,000 labelled pairs; inference uses 4,000 test pairs.

Five-fold `GroupKFold` splits are grouped by `outlet_id`. Blend weights are selected using the other four folds and evaluated on the held-out fold.

| Candidate | Log-MAE ↓ | WAPE ↓ | Within ±30% ↑ |
|---|---:|---:|---:|
| DS-12 | 0.562002 | 60.9524% | 31.10% |
| **DS-13 cross-fitted blend** | **0.560361** | **60.9037%** | **31.75%** |

These are internal out-of-fold estimates, **not hidden-test scores**. The improvement is modest. See `reports/ds13/DS13_report.md` and `reports/final_research/FINAL_DECISION.md` for the experiment and selection rationale.

Known limitations:
- high-demand pairs are underpredicted; the 50+ target band is small;
- new outlets have less history and higher uncertainty;
- key-account validation sample size is too small for a separate reliable model;
- shipment history does not reveal retailer inventory, promotions or sell-out.

## 6. Submission schema

`submission/forecast.csv` must contain exactly:

| Column | Meaning |
|---|---|
| `outlet_id` | Outlet identifier |
| `sku_id` | SKU identifier |
| `units_per_month` | Non-negative average monthly shipment forecast |

The file must contain 4,000 unique pairs in exactly the same order as `data/test_pairs.csv`. Keep full numeric precision. Do not round predictions or clip them to `min_pack`; pack-size and placement decisions belong to the optimization stage.

Run `python src/21_validate_submission.py` before sharing the file.

## 7. Participant 2 integration

Join the forecast to the placement candidates using **both** `outlet_id` and `sku_id`, with a one-to-one validation. Do not join by row number.

For a two-month expected quantity, derive `expected_units_2m = 2 * units_per_month`. Use that value in the placement economics/min-pack feasibility logic. Do not overwrite the original forecast or apply min-pack clipping in this workstream.

Placement constraints (such as the per-representative placement cap and exclusions for already-shipped or validation pairs) must be enforced by the placement optimizer, not by the forecasting model. Full interface details: [submission/FORECAST_HANDOFF.md](submission/FORECAST_HANDOFF.md).

## 8. Reproducibility and integrity

- Fixed random seeds are specified in the training scripts.
- Feature imputation is fitted from training data in cross-validation.
- The final forecast validator checks schema, row count, pair order, uniqueness, finite values and non-negativity.
- Hidden-test accuracy cannot be verified without the hidden labels.
- Do not claim that the model is “error-free” or guaranteed to win; report the measured validation results and limitations.

## 9. Key files

- `reports/final_research/FINAL_DECISION.md` — final model decision and limitations.
- `reports/ds13/DS13_report.md` — DS-13 experiment details.
- `submission/forecast_method.md` — methodology.
- `submission/FORECAST_HANDOFF.md` — downstream integration contract.
- `src/21_validate_submission.py` — final submission QA.
