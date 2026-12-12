# metrix — EDA report (diagnostic, no automatic cleaning)

## 1. Dataset overview

- Outlets: **3,000**; SKUs: **40**; reps: **30**.
- Shipment rows: **578,239**; unique documents: **86,863**; historical outlet-SKU pairs: **47,420**.
- Shipment period: **2025-12-01 — 2026-11-29**.
- Validation pairs: **2,000**; test pairs: **4,000**.

## 2. Shipment quality and semantics

- Exact duplicate rows: **2,854**.
- Extra rows repeated on (doc_id, date, outlet_id, sku_id): **2,941** across **2,940** groups.
- Repeated document-key groups with conflicting units/amount/doc_type: **87**.
- Negative units: **2,218**; zero units: **757**.
- Document types: {'отгрузка': 576015, 'возврат': 2224}.
- Do not deduplicate by the document key blindly: some repeated keys have differing values. Inspect `duplicate_doc_keys.csv`.
- `shipments_monthly.csv` reconciliation: {"monthly_rows_raw_aggregated": 338871, "monthly_rows_provided": 338871, "merge_status": {"both": 338871, "left_only": 0, "right_only": 0}, "units_mismatch_rows": 0, "amount_mismatch_rows": 0}.

## 3. Outlet and SKU structure

### Outlet types
| type           |   outlets |
|:---------------|----------:|
| магазин у дома |      1380 |
| продуктовый    |       592 |
| киоск          |       274 |
| АЗС            |       256 |
| кафе           |       202 |
| супермаркет    |       151 |
| сеть           |       145 |

### Locality
| locality   |   outlets |
|:-----------|----------:|
| город      |      2398 |
| пригород   |       411 |
| село       |       191 |

- Key accounts: **145**; non-null opened_at: **293**.
- Outlets per rep: min **100**, max **100**, mean **100.0**.
### SKU groups
| group                |   sku_count |   price_min |   price_median |   price_max |   weight_min |   weight_max |   min_pack_min |   min_pack_max |
|:---------------------|------------:|------------:|---------------:|------------:|-------------:|-------------:|---------------:|---------------:|
| Импульс              |          10 |         260 |            405 |         690 |        0.014 |         0.05 |             12 |             30 |
| Корма для животных   |           7 |         290 |            590 |        1890 |        0.06  |         3    |              4 |             26 |
| Напитки и энергетики |           8 |         190 |            435 |         690 |        0.21  |         1.55 |              6 |             27 |
| Снеки                |           7 |         250 |            450 |         850 |        0.04  |         0.18 |             12 |             20 |
| Шоколад плиточный    |           8 |         450 |            740 |        2900 |        0.05  |         0.2  |              6 |             20 |

## 4. Historical pair behaviour

- Pairs with positive net shipped units: **47,358**; zero net: **62**; negative net: **0**.
- Active months per historical pair: median **8.0**, mean **7.15**.
- A month without shipment is not evidence of zero consumer sales; ordering cadence is irregular per case description.

## 5. Validation target distribution

- Mean: **13.82**; median: **6.50**; max: **1463.5**; zero targets: **54**.
### By product group
| group                |   count |     mean |   median |      std |   min |    max |
|:---------------------|--------:|---------:|---------:|---------:|------:|-------:|
| Импульс              |     400 | 12.5463  |      9   |  12.6119 |     0 |   92   |
| Корма для животных   |     400 | 20.09    |      3.5 | 105.831  |     0 | 1463.5 |
| Напитки и энергетики |     400 | 15.5875  |      8   |  23.738  |     0 |  190.5 |
| Снеки                |     400 | 10.9738  |      6.5 |  16.451  |     0 |  201   |
| Шоколад плиточный    |     400 |  9.87875 |      4.5 |  20.4394 |     0 |  263   |

### By outlet type
| type           |   count |      mean |   median |       std |   min |    max |
|:---------------|--------:|----------:|---------:|----------:|------:|-------:|
| АЗС            |     176 |  16.0199  |      5   |  27.4816  |   0   |  172   |
| кафе           |     125 |   5.864   |      4   |   6.27668 |   0   |   36   |
| киоск          |     255 |   6.00784 |      3.5 |   7.42601 |   0   |   48   |
| магазин у дома |     967 |   9.96019 |      6.5 |  12.8609  |   0   |  190.5 |
| продуктовый    |     366 |  11.9795  |      7.5 |  13.8624  |   0   |  133   |
| сеть           |      18 | 307.111   |    134   | 415.932   |  27.5 | 1463.5 |
| супермаркет    |      93 |  32.2796  |     21.5 |  35.6531  |   2.5 |  229.5 |

### By locality
| locality   |   count |    mean |   median |      std |   min |    max |
|:-----------|--------:|--------:|---------:|---------:|------:|-------:|
| город      |    1549 | 13.6207 |      6.5 |  42.8675 |     0 | 1334   |
| пригород   |     357 | 10.5378 |      6.5 |  13.7873 |     0 |  126   |
| село       |      94 | 29.4681 |      7   | 150.971  |     0 | 1463.5 |

- Validation is balanced by product group (check the exported table); network/key-account observations have a much wider scale and should be handled separately.

## 6. Split and join integrity

```json
{
  "unknown_outlet_ids_in_shipments": 0,
  "unknown_sku_ids_in_shipments": 0,
  "unknown_rep_ids_in_outlets": 0,
  "duplicate_outlet_ids": 0,
  "duplicate_sku_ids": 0,
  "duplicate_rep_ids": 0,
  "val_test_overlap": 0,
  "duplicate_val_pairs": 0,
  "duplicate_test_pairs": 0,
  "val_pairs_with_historical_pair": 0,
  "test_pairs_with_historical_pair": 3
}
```

## 7. Modeling implications / next decisions

1. Keep raw shipment rows; compare exact-dedup, raw, and monthly aggregate variants as separate experiments rather than choosing silently.
2. Treat returns separately and test at least net units vs shipment-only units; do not assume negative units are ordinary sales.
3. Handle key accounts separately or with explicit scale features; their target distribution differs substantially.
4. Use temporal features carefully: no data after 2026-11-29 is available for forecasting at the beginning of Dec 2026.
5. Use log1p target modeling and report the case metric, WAPE, and ±30% accuracy; inspect errors by group, outlet type, locality, and new outlets.
6. Investigate the test-history exceptions in `test_pair_history_check.csv` before final feature construction.
