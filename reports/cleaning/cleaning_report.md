# DS-03 — Data cleaning and reconciliation

## Decision
No single cleaned source is declared the winner. Three parallel histories are exported: raw rows, exact-duplicate-removed rows, and supplied monthly aggregates.

## Audit results
- Raw rows: **578,239**
- Exact duplicate rows removed in variant 2: **2,854**
- Rows remaining in exact-dedup variant: **575,385**
- Rows with negative units: **2,218**; zero units: **757**
- Repeated-key groups: **2,940**; extra rows beyond the first: **2,941**
- Shipment units (positive `отгрузка` only): **24,469,771**
- Signed return units: **-35,624**
- Raw and monthly pair-level units reconcile: **True**
- Raw and monthly pair-level amounts reconcile: **True**
- Test pairs with positive historical shipments: **0**

## Exported datasets
- `pair_history_raw.csv`: all raw records, with shipments and returns separated in aggregation.
- `pair_history_exact_dedup.csv`: exact full-row duplicates removed only.
- `pair_history_monthly.csv`: aggregation of the supplied monthly file.
- `pair_history_raw_vs_exact_dedup.csv`: pair-level impact of exact deduplication.
- `repeated_document_keys_for_review.csv`: repeated document keys retained for manual inspection.
- `test_pair_history_review.csv`: historical exceptions among test pairs.

## Important methodological rules
1. Do not deduplicate on `(doc_id, date, outlet_id, sku_id)` because repeated keys may contain distinct values.
2. Keep returns separate from positive shipments. Compare net and shipment-only features during modeling.
3. Do not interpret a month without a shipment as zero consumer demand.
4. Choose the winning data variant only after comparing validation performance on the same split.