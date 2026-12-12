# DS-13 forecast handoff — official forecast + optimizer matrix

## Official source of truth

- submission/forecast.csv: 4,000 official test pairs.
- submission/business_scoring_forecast.csv: full 120,000-row outlet × SKU matrix used by categories and placement ranking.
- submission/forecast_diagnostics_ds13.json: SHA-256 digests and model metadata for both files.

The official 4,000-row forecast must equal the matching subset of the full scoring matrix. Both files use the same final DS-13 models and preprocessing. Join by composite key (outlet_id, sku_id), not by row position.

## Component boundaries

- DS-13 owns the official forecast and the full-matrix scoring artifact.
- The business optimizer owns categories, current/stale classification, candidate exclusions and representative allocation.
- The optimizer must use the DS-13 full-matrix scores; do not replace them with the old median baseline.
- main.py validates both checksums and the test-subset equality. It must never overwrite either scoring artifact.

## Business constraints

- Preserve units_per_month as the model output.
- For two-month pack feasibility, calculate expected_units_2m = 2 * units_per_month.
- Enforce expected_units_2m >= min_pack for a new placement using the exported two-decimal quantity.
- Exclude pairs already present in shipment history.
- Exclude every pair in val_pairs.csv.
- Assign each placement only to the representative responsible for that outlet.
- Limit new placements to 15 per representative.
- Do not round the official forecast or clip it to min_pack.

## Validation

From repository root:

```powershell
python src/21_validate_submission.py
python main.py
python src/22_validate_business_outputs.py
pytest -q
```

The integrated validator checks both DS-13 digests, full matrix coverage, official forecast subset equality, duplicate plan pairs, rep ownership, new-placement exclusions, min-pack feasibility, per-rep limits, current/stale thresholds and balanced category coverage.
