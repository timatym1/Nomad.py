from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {
    "outlets.csv": {"outlet_id", "type", "area_m2", "checkouts", "district", "locality", "is_key_account", "opened_at", "rep_id"},
    "skus.csv": {"sku_id", "name", "group", "price_kzt", "weight_kg", "min_pack"},
    "reps.csv": {"rep_id", "rep_name", "supervisor_id"},
    "shipments.csv": {"doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"},
    "shipments_monthly.csv": {"month", "outlet_id", "sku_id", "units", "amount_kzt"},
    "val_pairs.csv": {"outlet_id", "sku_id", "units_per_month"},
    "test_pairs.csv": {"outlet_id", "sku_id"},
}


def read_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    path = data_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")
    df = pd.read_csv(path)
    missing = REQUIRED[filename] - set(df.columns)
    if missing:
        raise ValueError(f"В {filename} отсутствуют колонки: {sorted(missing)}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Первичный аудит данных кейса metrix")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Путь к папке data")
    parser.add_argument("--out", type=Path, default=Path("reports"), help="Папка для отчётов")
    args = parser.parse_args()
    data_dir = args.data
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {name: read_csv(data_dir, name) for name in REQUIRED}
    outlets = tables["outlets.csv"]
    skus = tables["skus.csv"]
    reps = tables["reps.csv"]
    shipments = tables["shipments.csv"].copy()
    monthly = tables["shipments_monthly.csv"]
    val_pairs = tables["val_pairs.csv"]
    test_pairs = tables["test_pairs.csv"]

    shipments["date"] = pd.to_datetime(shipments["date"], errors="coerce")
    monthly["month"] = monthly["month"].astype(str)

    # Referential integrity
    outlet_ids, sku_ids, rep_ids = set(outlets.outlet_id), set(skus.sku_id), set(reps.rep_id)
    shipment_bad_outlets = int((~shipments.outlet_id.isin(outlet_ids)).sum())
    shipment_bad_skus = int((~shipments.sku_id.isin(sku_ids)).sum())
    outlet_bad_reps = int((~outlets.rep_id.isin(rep_ids)).sum())
    val_bad_outlets = int((~val_pairs.outlet_id.isin(outlet_ids)).sum())
    val_bad_skus = int((~val_pairs.sku_id.isin(sku_ids)).sum())
    test_bad_outlets = int((~test_pairs.outlet_id.isin(outlet_ids)).sum())
    test_bad_skus = int((~test_pairs.sku_id.isin(sku_ids)).sum())

    pair_cols = ["outlet_id", "sku_id"]
    val_set = set(map(tuple, val_pairs[pair_cols].itertuples(index=False, name=None)))
    test_set = set(map(tuple, test_pairs[pair_cols].itertuples(index=False, name=None)))

    exact_duplicate_rows = int(shipments.duplicated(keep="first").sum())
    starter_key = ["doc_id", "sku_id", "units", "doc_type"]
    starter_key_duplicates = int(shipments.duplicated(starter_key, keep="first").sum())
    monthly_duplicate_keys = int(monthly.duplicated(["month", "outlet_id", "sku_id"]).sum())

    positive_shipments = shipments[(shipments.doc_type == "отгрузка") & (shipments.units > 0)]
    negative_units = int((shipments.units < 0).sum())
    zero_units = int((shipments.units == 0).sum())

    report = {
        "table_shapes": {name: [int(tables[name].shape[0]), int(tables[name].shape[1])] for name in tables},
        "shipment_date_min": str(shipments.date.min().date()) if shipments.date.notna().any() else None,
        "shipment_date_max": str(shipments.date.max().date()) if shipments.date.notna().any() else None,
        "shipment_doc_type_counts": {str(k): int(v) for k, v in shipments.doc_type.value_counts(dropna=False).items()},
        "shipment_units": {
            "negative_rows": negative_units,
            "zero_rows": zero_units,
            "positive_rows": int((shipments.units > 0).sum()),
            "positive_shipment_pairs": int(positive_shipments[pair_cols].drop_duplicates().shape[0]),
        },
        "duplicates": {
            "exact_duplicate_rows": exact_duplicate_rows,
            "starter_key_duplicate_rows": starter_key_duplicates,
            "monthly_key_duplicate_rows": monthly_duplicate_keys,
        },
        "missing_values": {
            "outlets": {k: int(v) for k, v in outlets.isna().sum().items()},
            "skus": {k: int(v) for k, v in skus.isna().sum().items()},
            "shipments": {k: int(v) for k, v in shipments.isna().sum().items()},
        },
        "integrity_issues": {
            "shipment_unknown_outlets": shipment_bad_outlets,
            "shipment_unknown_skus": shipment_bad_skus,
            "outlet_unknown_reps": outlet_bad_reps,
            "val_unknown_outlets": val_bad_outlets,
            "val_unknown_skus": val_bad_skus,
            "test_unknown_outlets": test_bad_outlets,
            "test_unknown_skus": test_bad_skus,
        },
        "pairs": {
            "val_rows": int(len(val_pairs)),
            "test_rows": int(len(test_pairs)),
            "val_duplicate_pairs": int(val_pairs.duplicated(pair_cols).sum()),
            "test_duplicate_pairs": int(test_pairs.duplicated(pair_cols).sum()),
            "val_test_overlap": int(len(val_set & test_set)),
            "val_target_min": float(val_pairs.units_per_month.min()),
            "val_target_median": float(val_pairs.units_per_month.median()),
            "val_target_mean": float(val_pairs.units_per_month.mean()),
            "val_target_max": float(val_pairs.units_per_month.max()),
            "val_zero_targets": int((val_pairs.units_per_month == 0).sum()),
        },
        "business_structure": {
            "outlet_types": {str(k): int(v) for k, v in outlets.type.value_counts().items()},
            "localities": {str(k): int(v) for k, v in outlets.locality.value_counts().items()},
            "key_accounts": int(outlets.is_key_account.sum()),
            "sku_groups": {str(k): int(v) for k, v in skus.group.value_counts().items()},
            "rep_outlet_count_min": int(outlets.groupby("rep_id").size().min()),
            "rep_outlet_count_max": int(outlets.groupby("rep_id").size().max()),
        },
        "monthly_vs_raw_totals": {
            "raw_units_sum": float(shipments.units.sum()),
            "monthly_units_sum": float(monthly.units.sum()),
            "raw_amount_sum": float(shipments.amount_kzt.sum()),
            "monthly_amount_sum": float(monthly.amount_kzt.sum()),
        },
    }

    (out_dir / "data_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Human-readable summary
    lines = [
        "# Первичный аудит данных metrix",
        "",
        f"- Точки: {len(outlets):,}; SKU: {len(skus):,}; ТП: {len(reps):,}",
        f"- Строк shipments: {len(shipments):,}; период: {report['shipment_date_min']} — {report['shipment_date_max']}",
        f"- Проверочные пары: {len(val_pairs):,}; тестовые пары: {len(test_pairs):,}",
        f"- Точные дубликаты строк отгрузок: {exact_duplicate_rows:,}",
        f"- Дубликаты по ключу starter: {starter_key_duplicates:,}",
        f"- Отрицательные units: {negative_units:,}; нулевые units: {zero_units:,}",
        f"- Пересечение val/test: {len(val_set & test_set):,}",
        f"- Медиана val target: {val_pairs.units_per_month.median():.2f}; максимум: {val_pairs.units_per_month.max():.2f}",
        "",
        "## Важное замечание",
        "Дубликаты и возвраты сначала диагностируются, а не удаляются автоматически. До очистки нужно установить, какие строки действительно повторяются и как это влияет на месячные агрегаты.",
        "Отгрузки — не sell-out с полки. Отсутствие отгрузки в отдельном месяце не означает нулевые продажи.",
        "",
        "Полный машинный отчёт: `data_audit.json`.",
    ]
    (out_dir / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")

    print("Аудит завершён.")
    print(f"Отчёты: {out_dir / 'data_audit.md'} и {out_dir / 'data_audit.json'}")
    print(f"Точные дубликаты: {exact_duplicate_rows}; пересечение val/test: {len(val_set & test_set)}")


if __name__ == "__main__":
    main()
