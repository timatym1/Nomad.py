#!/usr/bin/env python3
"""DS-03: non-destructive shipment cleaning and reconciliation for XCELERATE METRIX."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import pandas as pd

SHIPMENT_COLS = ["doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"]
PAIR_KEYS = ["outlet_id", "sku_id"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def aggregate_history(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    x["month"] = x["date"].dt.to_period("M").astype(str)
    x["is_shipment"] = x["doc_type"].eq("отгрузка")
    x["is_return"] = x["doc_type"].eq("возврат")
    x["shipment_units"] = x["units"].where(x["is_shipment"] & x["units"].gt(0), 0)
    x["return_units_signed"] = x["units"].where(x["is_return"], 0)
    active = (x.loc[x["is_shipment"] & x["units"].gt(0), PAIR_KEYS + ["month"]]
                .drop_duplicates().groupby(PAIR_KEYS).size().rename("active_shipment_months"))
    out = x.groupby(PAIR_KEYS, as_index=False).agg(
        shipment_units=("shipment_units", "sum"),
        return_units_signed=("return_units_signed", "sum"),
        net_units=("units", "sum"),
        total_rows=("units", "size"),
        shipment_rows=("is_shipment", "sum"),
        return_rows=("is_return", "sum"),
        first_record_date=("date", "min"),
        last_record_date=("date", "max"),
        amount_kzt=("amount_kzt", "sum"),
    )
    out = out.merge(active.reset_index(), on=PAIR_KEYS, how="left")
    out["active_shipment_months"] = out["active_shipment_months"].fillna(0).astype(int)
    out["net_units_clipped_zero"] = out["net_units"].clip(lower=0)
    out["source_variant"] = variant
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/cleaning")
    args = ap.parse_args()
    data, outdir = Path(args.data), Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    raw = read_csv(data / "shipments.csv")
    monthly = read_csv(data / "shipments_monthly.csv")
    val = read_csv(data / "val_pairs.csv")
    test = read_csv(data / "test_pairs.csv")
    missing = sorted(set(SHIPMENT_COLS) - set(raw.columns))
    if missing:
        raise ValueError(f"shipments.csv missing columns: {missing}")

    exact_mask = raw.duplicated(keep="first")
    exact = raw.loc[~exact_mask].copy()

    raw_hist = aggregate_history(raw, "raw_all_rows")
    exact_hist = aggregate_history(exact, "exact_duplicates_removed")
    monthly_hist = monthly.groupby(PAIR_KEYS, as_index=False).agg(
        monthly_units_sum=("units", "sum"),
        monthly_amount_sum=("amount_kzt", "sum"),
        months_present=("month", "nunique"),
    )

    compare = raw_hist.merge(exact_hist, on=PAIR_KEYS, suffixes=("_raw", "_dedup"), how="outer").fillna(0)
    compare["net_units_delta_after_exact_dedup"] = compare["net_units_dedup"] - compare["net_units_raw"]
    compare["shipment_units_delta_after_exact_dedup"] = compare["shipment_units_dedup"] - compare["shipment_units_raw"]
    compare.to_csv(outdir / "pair_history_raw_vs_exact_dedup.csv", index=False)
    raw_hist.to_csv(outdir / "pair_history_raw.csv", index=False)
    exact_hist.to_csv(outdir / "pair_history_exact_dedup.csv", index=False)
    monthly_hist.to_csv(outdir / "pair_history_monthly.csv", index=False)

    key_cols = ["doc_id", "date", "outlet_id", "sku_id"]
    repeated = raw[raw.duplicated(key_cols, keep=False)].copy()
    if not repeated.empty:
        repeated = repeated.sort_values(key_cols + ["doc_type", "units", "amount_kzt"])
        repeated.to_csv(outdir / "repeated_document_keys_for_review.csv", index=False)

    test_pairs = test[PAIR_KEYS].drop_duplicates()
    test_check = test_pairs.merge(raw_hist[PAIR_KEYS + ["total_rows", "shipment_units", "return_units_signed", "net_units"]], on=PAIR_KEYS, how="left")
    test_check[["total_rows", "shipment_units", "return_units_signed", "net_units"]] = test_check[["total_rows", "shipment_units", "return_units_signed", "net_units"]].fillna(0)
    test_check["has_any_history_record"] = test_check["total_rows"].gt(0)
    test_check["has_positive_shipment_history"] = test_check["shipment_units"].gt(0)
    test_check.to_csv(outdir / "test_pair_history_review.csv", index=False)

    monthly_check = raw.groupby(["outlet_id", "sku_id"], as_index=False).agg(raw_units=("units", "sum"), raw_amount=("amount_kzt", "sum"))
    monthly_check = monthly_check.merge(monthly_hist, on=PAIR_KEYS, how="outer")
    monthly_check["units_match"] = monthly_check["raw_units"].eq(monthly_check["monthly_units_sum"])
    monthly_check["amount_match"] = monthly_check["raw_amount"].eq(monthly_check["monthly_amount_sum"])

    # Summaries: keep source variants separate; no default winner is selected.
    report = {
        "rows_raw": int(len(raw)),
        "rows_after_exact_duplicate_removal": int(len(exact)),
        "exact_duplicate_rows_removed": int(exact_mask.sum()),
        "repeated_document_key_rows_involved": int(len(repeated)),
        "extra_rows_beyond_first_for_repeated_keys": int(raw.duplicated(key_cols, keep="first").sum()),
        "repeated_document_key_groups": int(raw.loc[raw.duplicated(key_cols, keep=False), key_cols].drop_duplicates().shape[0]),
        "doc_type_counts": {str(k): int(v) for k, v in raw["doc_type"].value_counts(dropna=False).items()},
        "negative_units_rows": int(raw["units"].lt(0).sum()),
        "zero_units_rows": int(raw["units"].eq(0).sum()),
        "raw_total_units": float(raw["units"].sum()),
        "exact_dedup_total_units": float(exact["units"].sum()),
        "raw_positive_shipment_units": float(raw.loc[raw["doc_type"].eq("отгрузка") & raw["units"].gt(0), "units"].sum()),
        "raw_return_units_signed": float(raw.loc[raw["doc_type"].eq("возврат"), "units"].sum()),
        "monthly_pair_rows": int(len(monthly_hist)),
        "monthly_vs_raw_pair_units_all_match": bool(monthly_check["units_match"].all()),
        "monthly_vs_raw_pair_amount_all_match": bool(monthly_check["amount_match"].all()),
        "validation_pairs": int(len(val)),
        "test_pairs": int(len(test)),
        "test_pairs_with_positive_history": int(test_check["has_positive_shipment_history"].sum()),
        "test_pairs_with_any_history_rows": int(test_check["has_any_history_record"].sum()),
        "policy": "No rows are silently removed except in the explicitly labelled exact-dedup variant. Raw, exact-dedup and monthly variants are all preserved for model comparison.",
    }
    (outdir / "cleaning_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# DS-03 — Data cleaning and reconciliation",
        "",
        "## Decision",
        "No single cleaned source is declared the winner. Three parallel histories are exported: raw rows, exact-duplicate-removed rows, and supplied monthly aggregates.",
        "",
        "## Audit results",
        f"- Raw rows: **{report['rows_raw']:,}**",
        f"- Exact duplicate rows removed in variant 2: **{report['exact_duplicate_rows_removed']:,}**",
        f"- Rows remaining in exact-dedup variant: **{report['rows_after_exact_duplicate_removal']:,}**",
        f"- Rows with negative units: **{report['negative_units_rows']:,}**; zero units: **{report['zero_units_rows']:,}**",
        f"- Repeated-key groups: **{report['repeated_document_key_groups']:,}**; extra rows beyond the first: **{report['extra_rows_beyond_first_for_repeated_keys']:,}**",
        f"- Shipment units (positive `отгрузка` only): **{report['raw_positive_shipment_units']:,.0f}**",
        f"- Signed return units: **{report['raw_return_units_signed']:,.0f}**",
        f"- Raw and monthly pair-level units reconcile: **{report['monthly_vs_raw_pair_units_all_match']}**",
        f"- Raw and monthly pair-level amounts reconcile: **{report['monthly_vs_raw_pair_amount_all_match']}**",
        f"- Test pairs with positive historical shipments: **{report['test_pairs_with_positive_history']}**",
        "",
        "## Exported datasets",
        "- `pair_history_raw.csv`: all raw records, with shipments and returns separated in aggregation.",
        "- `pair_history_exact_dedup.csv`: exact full-row duplicates removed only.",
        "- `pair_history_monthly.csv`: aggregation of the supplied monthly file.",
        "- `pair_history_raw_vs_exact_dedup.csv`: pair-level impact of exact deduplication.",
        "- `repeated_document_keys_for_review.csv`: repeated document keys retained for manual inspection.",
        "- `test_pair_history_review.csv`: historical exceptions among test pairs.",
        "",
        "## Important methodological rules",
        "1. Do not deduplicate on `(doc_id, date, outlet_id, sku_id)` because repeated keys may contain distinct values.",
        "2. Keep returns separate from positive shipments. Compare net and shipment-only features during modeling.",
        "3. Do not interpret a month without a shipment as zero consumer demand.",
        "4. Choose the winning data variant only after comparing validation performance on the same split.",
    ]
    (outdir / "cleaning_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"DS-03 complete. Outputs: {outdir.resolve()}")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
