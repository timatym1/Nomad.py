# Forecast handoff — Participant 1 → Participant 2

## Source of truth

Use `submission/forecast.csv` from the `data-science` branch.

Schema:
- `outlet_id`: outlet key
- `sku_id`: SKU key
- `units_per_month`: predicted average monthly shipments for Jan–Feb 2027

There must be one row per test pair. Join using the composite key `(outlet_id, sku_id)`; never rely on CSV row position.

## Safe integration example

```python
import pandas as pd

forecast = pd.read_csv("submission/forecast.csv")
candidates = pd.read_csv("your_placement_candidates.csv")

keys = ["outlet_id", "sku_id"]
if forecast.duplicated(keys).any():
    raise ValueError("Forecast keys are not unique")

plan_input = candidates.merge(
    forecast,
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True,
)

if (plan_input["_merge"] != "both").any():
    missing = plan_input.loc[plan_input["_merge"] != "both", keys]
    raise ValueError(f"Missing forecast for {len(missing)} placement candidates")

plan_input = plan_input.drop(columns="_merge")
plan_input["expected_units_2m"] = 2.0 * plan_input["units_per_month"]
```

## Business rules belong in the optimizer

- Keep `units_per_month` unchanged as the model output.
- Use `expected_units_2m = 2 * units_per_month` when the business rule asks for expected quantity over both months.
- Compare the two-month expected quantity with `min_pack` in the optimizer's feasibility/penalty logic.
- Do not round the model forecast or replace it with `min_pack`.
- Enforce the maximum new placements per representative in the placement optimizer.
- Exclude already-shipped outlet-SKU pairs and validation pairs from new-placement recommendations.
- Keep forecast uncertainty visible; the validation results show material underprediction in the high-demand segment and weaker performance for new outlets.

## Validation before handoff

From repository root:

```bash
python src/21_validate_submission.py
```

The validator checks the exact output schema, 4,000-row count, source-pair order, uniqueness, finite/non-negative predictions, final model files and leakage metadata (when present).
