#!/usr/bin/env python3
"""Exploratory data analysis for the metrix forecasting case.

Run from the project root:
    python src/02_eda.py --data data --out reports/eda

This script is diagnostic only: it does NOT clean or delete shipment rows.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd


def read_data(data_dir: Path):
    names = ["outlets", "skus", "reps", "shipments", "shipments_monthly", "val_pairs", "test_pairs"]
    return {name: pd.read_csv(data_dir / f"{name}.csv") for name in names}


def save_csv(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="Directory with case CSV files")
    ap.add_argument("--out", default="reports/eda", help="Output directory")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = read_data(data_dir)
    outlets, skus, reps = d["outlets"], d["skus"], d["reps"]
    ship, monthly = d["shipments"], d["shipments_monthly"]
    val, test = d["val_pairs"], d["test_pairs"]

    ship["date"] = pd.to_datetime(ship["date"], errors="coerce")
    ship["month"] = ship["date"].dt.to_period("M").astype(str)
    ship["is_exact_duplicate"] = ship.duplicated(keep="first")
    key = ["doc_id", "date", "outlet_id", "sku_id"]
    ship["is_doc_key_duplicate"] = ship.duplicated(key, keep="first")

    # Data integrity and shipment diagnostics.
    doc_key_groups = ship.groupby(key, dropna=False).agg(
        n_rows=("units", "size"), n_units=("units", "nunique"),
        n_amount=("amount_kzt", "nunique"), n_doc_type=("doc_type", "nunique"),
        units_sum=("units", "sum"), amount_sum=("amount_kzt", "sum")
    ).reset_index()
    doc_key_groups = doc_key_groups[doc_key_groups.n_rows > 1].copy()
    save_csv(doc_key_groups, out_dir / "duplicate_doc_keys.csv")

    shipment_by_type = ship.groupby("doc_type", dropna=False).agg(
        rows=("units", "size"), unique_docs=("doc_id", "nunique"),
        units_sum=("units", "sum"), units_mean=("units", "mean"),
        units_median=("units", "median"), amount_sum=("amount_kzt", "sum"),
        negative_rows=("units", lambda x: int((x < 0).sum())),
        zero_rows=("units", lambda x: int((x == 0).sum()))
    ).reset_index()
    save_csv(shipment_by_type, out_dir / "shipments_by_doc_type.csv")

    monthly_raw = ship.groupby("month").agg(
        rows=("units", "size"), units_net=("units", "sum"), amount_net_kzt=("amount_kzt", "sum"),
        unique_outlets=("outlet_id", "nunique"), unique_skus=("sku_id", "nunique"),
        unique_pairs=("outlet_id", lambda x: x.nunique())
    ).reset_index()
    save_csv(monthly_raw, out_dir / "monthly_trend.csv")
    raw_agg = ship.groupby(["month", "outlet_id", "sku_id"], as_index=False).agg(
        units_raw=("units", "sum"), amount_raw=("amount_kzt", "sum")
    )
    rec = raw_agg.merge(monthly, on=["month", "outlet_id", "sku_id"], how="outer", indicator=True)
    reconciliation = {
        "monthly_rows_raw_aggregated": int(len(raw_agg)),
        "monthly_rows_provided": int(len(monthly)),
        "merge_status": {str(k): int(v) for k, v in rec["_merge"].value_counts().items()},
        "units_mismatch_rows": int((rec.units_raw.fillna(0) != rec.units.fillna(0)).sum()),
        "amount_mismatch_rows": int((rec.amount_raw.fillna(0) != rec.amount_kzt.fillna(0)).sum()),
    }

    # Outlet and SKU profiles.
    outlet_profile = outlets.groupby(["type", "locality"], dropna=False).agg(
        outlets=("outlet_id", "nunique"), median_area=("area_m2", "median"),
        median_checkouts=("checkouts", "median"), key_accounts=("is_key_account", "sum")
    ).reset_index()
    save_csv(outlet_profile, out_dir / "outlet_profile.csv")
    sku_profile = skus.groupby("group").agg(
        sku_count=("sku_id", "nunique"), price_min=("price_kzt", "min"),
        price_median=("price_kzt", "median"), price_max=("price_kzt", "max"),
        weight_min=("weight_kg", "min"), weight_max=("weight_kg", "max"),
        min_pack_min=("min_pack", "min"), min_pack_max=("min_pack", "max")
    ).reset_index()
    save_csv(sku_profile, out_dir / "sku_group_profile.csv")

    # Historical pair-level features: these are descriptive, not final model features.
    pair_hist = ship.groupby(["outlet_id", "sku_id"]).agg(
        shipment_rows=("units", "size"), docs=("doc_id", "nunique"),
        net_units=("units", "sum"), positive_units=("units", lambda x: x[x > 0].sum()),
        negative_units=("units", lambda x: x[x < 0].sum()),
        active_months=("month", "nunique"), first_shipment=("date", "min"), last_shipment=("date", "max")
    ).reset_index()
    save_csv(pair_hist, out_dir / "historical_pair_profile.csv")
    pair_months = ship.groupby(["outlet_id", "sku_id", "month"]).agg(units=("units", "sum")).reset_index()
    pair_month_summary = pair_months.groupby("month").agg(
        active_pairs=("outlet_id", "size"), positive_pair_months=("units", lambda x: int((x > 0).sum())),
        zero_or_negative_pair_months=("units", lambda x: int((x <= 0).sum()))
    ).reset_index()
    save_csv(pair_month_summary, out_dir / "pair_month_activity.csv")

    # Validation target slices.
    val_join = (val.merge(outlets, on="outlet_id", how="left")
                  .merge(skus, on="sku_id", how="left"))
    val_group = val_join.groupby("group").units_per_month.agg(
        count="count", mean="mean", median="median", std="std", min="min", max="max"
    ).reset_index()
    val_type = val_join.groupby("type").units_per_month.agg(
        count="count", mean="mean", median="median", std="std", min="min", max="max"
    ).reset_index()
    val_locality = val_join.groupby("locality").units_per_month.agg(
        count="count", mean="mean", median="median", std="std", min="min", max="max"
    ).reset_index()
    val_sku = val_join.groupby(["sku_id", "name", "group"]).units_per_month.agg(
        count="count", mean="mean", median="median", std="std", min="min", max="max"
    ).reset_index()
    for name, df in [("validation_by_group.csv", val_group), ("validation_by_outlet_type.csv", val_type),
                     ("validation_by_locality.csv", val_locality), ("validation_by_sku.csv", val_sku)]:
        save_csv(df, out_dir / name)

    # Validate split assumptions against shipment history.
    hist_keys = pair_hist[["outlet_id", "sku_id", "shipment_rows", "net_units", "first_shipment", "last_shipment"]]
    val_history = val.merge(hist_keys, on=["outlet_id", "sku_id"], how="left")
    test_history = test.merge(hist_keys, on=["outlet_id", "sku_id"], how="left")
    save_csv(val_history, out_dir / "validation_pair_history_check.csv")
    save_csv(test_history, out_dir / "test_pair_history_check.csv")

    # Join integrity checks.
    integrity = {
        "unknown_outlet_ids_in_shipments": int((~ship.outlet_id.isin(outlets.outlet_id)).sum()),
        "unknown_sku_ids_in_shipments": int((~ship.sku_id.isin(skus.sku_id)).sum()),
        "unknown_rep_ids_in_outlets": int((~outlets.rep_id.isin(reps.rep_id)).sum()),
        "duplicate_outlet_ids": int(outlets.outlet_id.duplicated().sum()),
        "duplicate_sku_ids": int(skus.sku_id.duplicated().sum()),
        "duplicate_rep_ids": int(reps.rep_id.duplicated().sum()),
        "val_test_overlap": int(len(val.merge(test, on=["outlet_id", "sku_id"]))),
        "duplicate_val_pairs": int(val.duplicated(["outlet_id", "sku_id"]).sum()),
        "duplicate_test_pairs": int(test.duplicated(["outlet_id", "sku_id"]).sum()),
        "val_pairs_with_historical_pair": int(val_history.shipment_rows.notna().sum()),
        "test_pairs_with_historical_pair": int(test_history.shipment_rows.notna().sum()),
    }

    # Core stats for the markdown report.
    rep_load = outlets.rep_id.value_counts()
    opened = pd.to_datetime(outlets.opened_at, errors="coerce")
    target = val.units_per_month
    q = target.quantile([.5, .75, .9, .95, .99, .999]).to_dict()
    stats = {
        "rows": {k: int(len(v)) for k, v in d.items()},
        "shipment_period": [str(ship.date.min().date()), str(ship.date.max().date())],
        "shipment_unique_docs": int(ship.doc_id.nunique()),
        "shipment_unique_pairs": int(len(pair_hist)),
        "exact_duplicate_rows": int(ship.duplicated(subset=[c for c in ship.columns if c not in ["month", "is_exact_duplicate", "is_doc_key_duplicate"]]).sum()),
        "doc_key_duplicate_extra_rows": int(ship.duplicated(key).sum()),
        "doc_key_duplicate_groups": int(len(doc_key_groups)),
        "doc_key_groups_with_conflicting_values": int(((doc_key_groups.n_units > 1) | (doc_key_groups.n_amount > 1) | (doc_key_groups.n_doc_type > 1)).sum()),
        "negative_units_rows": int((ship.units < 0).sum()),
        "zero_units_rows": int((ship.units == 0).sum()),
        "doc_type_counts": {str(k): int(v) for k, v in ship.doc_type.value_counts().items()},
        "outlet_type_counts": {str(k): int(v) for k, v in outlets.type.value_counts().items()},
        "locality_counts": {str(k): int(v) for k, v in outlets.locality.value_counts().items()},
        "key_account_count": int(outlets.is_key_account.sum()),
        "opened_at_non_null": int(opened.notna().sum()),
        "rep_outlets_min": int(rep_load.min()), "rep_outlets_max": int(rep_load.max()),
        "validation_target": {"mean": float(target.mean()), "median": float(target.median()),
                              "std": float(target.std()), "min": float(target.min()), "max": float(target.max()),
                              "zeros": int((target == 0).sum()), "quantiles": {str(k): float(v) for k, v in q.items()}},
        "monthly_reconciliation": reconciliation,
        "integrity": integrity,
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    report = [
        "# metrix — EDA report (diagnostic, no automatic cleaning)", "",
        "## 1. Dataset overview", "",
        f"- Outlets: **{len(outlets):,}**; SKUs: **{len(skus):,}**; reps: **{len(reps):,}**.",
        f"- Shipment rows: **{len(ship):,}**; unique documents: **{ship.doc_id.nunique():,}**; historical outlet-SKU pairs: **{len(pair_hist):,}**.",
        f"- Shipment period: **{ship.date.min().date()} — {ship.date.max().date()}**.",
        f"- Validation pairs: **{len(val):,}**; test pairs: **{len(test):,}**.", "",
        "## 2. Shipment quality and semantics", "",
        f"- Exact duplicate rows: **{stats['exact_duplicate_rows']:,}**.",
        f"- Extra rows repeated on (doc_id, date, outlet_id, sku_id): **{stats['doc_key_duplicate_extra_rows']:,}** across **{stats['doc_key_duplicate_groups']:,}** groups.",
        f"- Repeated document-key groups with conflicting units/amount/doc_type: **{stats['doc_key_groups_with_conflicting_values']:,}**.",
        f"- Negative units: **{(ship.units < 0).sum():,}**; zero units: **{(ship.units == 0).sum():,}**.",
        f"- Document types: {ship.doc_type.value_counts().to_dict()}.",
        "- Do not deduplicate by the document key blindly: some repeated keys have differing values. Inspect `duplicate_doc_keys.csv`.",
        "- `shipments_monthly.csv` reconciliation: " + json.dumps(reconciliation, ensure_ascii=False) + ".", "",
        "## 3. Outlet and SKU structure", "",
        "### Outlet types", outlets.type.value_counts().to_frame("outlets").to_markdown(), "",
        "### Locality", outlets.locality.value_counts().to_frame("outlets").to_markdown(), "",
        f"- Key accounts: **{outlets.is_key_account.sum():,}**; non-null opened_at: **{opened.notna().sum():,}**.",
        f"- Outlets per rep: min **{rep_load.min()}**, max **{rep_load.max()}**, mean **{rep_load.mean():.1f}**.",
        "### SKU groups", sku_profile.to_markdown(index=False), "",
        "## 4. Historical pair behaviour", "",
        f"- Pairs with positive net shipped units: **{(pair_hist.net_units > 0).sum():,}**; zero net: **{(pair_hist.net_units == 0).sum():,}**; negative net: **{(pair_hist.net_units < 0).sum():,}**.",
        f"- Active months per historical pair: median **{pair_hist.active_months.median():.1f}**, mean **{pair_hist.active_months.mean():.2f}**.",
        "- A month without shipment is not evidence of zero consumer sales; ordering cadence is irregular per case description.", "",
        "## 5. Validation target distribution", "",
        f"- Mean: **{target.mean():.2f}**; median: **{target.median():.2f}**; max: **{target.max():.1f}**; zero targets: **{(target == 0).sum()}**.",
        "### By product group", val_group.to_markdown(index=False), "",
        "### By outlet type", val_type.to_markdown(index=False), "",
        "### By locality", val_locality.to_markdown(index=False), "",
        "- Validation is balanced by product group (check the exported table); network/key-account observations have a much wider scale and should be handled separately.", "",
        "## 6. Split and join integrity", "",
        "```json", json.dumps(integrity, ensure_ascii=False, indent=2), "```", "",
        "## 7. Modeling implications / next decisions", "",
        "1. Keep raw shipment rows; compare exact-dedup, raw, and monthly aggregate variants as separate experiments rather than choosing silently.",
        "2. Treat returns separately and test at least net units vs shipment-only units; do not assume negative units are ordinary sales.",
        "3. Handle key accounts separately or with explicit scale features; their target distribution differs substantially.",
        "4. Use temporal features carefully: no data after 2026-11-29 is available for forecasting at the beginning of Dec 2026.",
        "5. Use log1p target modeling and report the case metric, WAPE, and ±30% accuracy; inspect errors by group, outlet type, locality, and new outlets.",
        "6. Investigate the test-history exceptions in `test_pair_history_check.csv` before final feature construction.",
        "",
    ]
    (out_dir / "eda_report.md").write_text("\n".join(report), encoding="utf-8")

    # Optional plots; keep matplotlib as the only plotting dependency.
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        plt.bar(monthly_raw.month, monthly_raw.units_net)
        plt.xticks(rotation=45, ha="right")
        plt.title("Net shipped units by month (raw rows aggregated)")
        plt.ylabel("Units")
        plt.tight_layout(); plt.savefig(out_dir / "monthly_units.png", dpi=150); plt.close()

        plt.figure(figsize=(8, 5))
        plt.hist(np.log1p(target.clip(lower=0)), bins=40)
        plt.title("Validation target distribution: log1p(units/month)")
        plt.xlabel("log1p(units_per_month)"); plt.ylabel("Pairs")
        plt.tight_layout(); plt.savefig(out_dir / "validation_target_log_hist.png", dpi=150); plt.close()

        plt.figure(figsize=(9, 5))
        order = val_group.sort_values("median")["group"]
        vals = [val_join.loc[val_join.group == g, "units_per_month"].clip(upper=150) for g in order]
        plt.boxplot(vals, tick_labels=order, showfliers=False)
        plt.xticks(rotation=25, ha="right")
        plt.title("Validation target by product group (values clipped at 150 for display)")
        plt.ylabel("Units per month")
        plt.tight_layout(); plt.savefig(out_dir / "validation_by_group.png", dpi=150); plt.close()

        plt.figure(figsize=(9, 5))
        type_order = val_type.sort_values("median")["type"]
        vals = [val_join.loc[val_join.type == t, "units_per_month"].clip(upper=200) for t in type_order]
        plt.boxplot(vals, tick_labels=type_order, showfliers=False)
        plt.xticks(rotation=25, ha="right")
        plt.title("Validation target by outlet type (values clipped at 200 for display)")
        plt.ylabel("Units per month")
        plt.tight_layout(); plt.savefig(out_dir / "validation_by_outlet_type.png", dpi=150); plt.close()
    except ImportError:
        print("matplotlib not installed; skipped plots. Install with: python -m pip install matplotlib")

    print(f"EDA complete. Report: {out_dir / 'eda_report.md'}")
    print(f"Summary: {out_dir / 'eda_summary.json'}")

if __name__ == "__main__":
    main()
