#!/usr/bin/env python3
"""DS-04: build leakage-aware outlet/SKU/rep features for val and test pairs.

Uses only the supplied historical shipments and static dimensions. Validation labels
are copied to a separate target column; they are never used to build features.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["outlet_id", "sku_id"]
HIST_END = pd.Timestamp("2026-11-29")
GROUPS = ["Импульс", "Корма для животных", "Напитки и энергетики", "Снеки", "Шоколад плиточный"]


def safe_log(s: pd.Series) -> pd.Series:
    return np.log1p(pd.to_numeric(s, errors="coerce").clip(lower=0))


def build_features(data_dir: Path, variant: str = "raw"):
    outlets = pd.read_csv(data_dir / "outlets.csv")
    skus = pd.read_csv(data_dir / "skus.csv")
    reps = pd.read_csv(data_dir / "reps.csv")
    raw = pd.read_csv(data_dir / "shipments.csv", parse_dates=["date"])
    monthly = pd.read_csv(data_dir / "shipments_monthly.csv")
    val = pd.read_csv(data_dir / "val_pairs.csv")
    test = pd.read_csv(data_dir / "test_pairs.csv")

    # Keep the source variant explicit; do not silently discard returns or duplicates.
    if variant == "exact_dedup":
        raw = raw.drop_duplicates().copy()
    elif variant != "raw":
        raise ValueError("variant must be 'raw' or 'exact_dedup'")

    raw["is_shipment"] = raw["doc_type"].eq("отгрузка") & raw["units"].gt(0)
    raw["is_return"] = raw["doc_type"].eq("возврат")
    raw["shipment_units"] = raw["units"].where(raw["is_shipment"], 0)
    raw["return_units_abs"] = (-raw["units"]).where(raw["is_return"], 0)

    # Build monthly pair aggregates from raw rows so shipments and returns stay separate.
    # The supplied monthly file contains net units; clipping net units would undercount
    # positive shipments whenever returns occur in the same pair/month.
    raw["month"] = raw["date"].dt.to_period("M")
    raw_month = raw.groupby(["month", "outlet_id", "sku_id"], as_index=False).agg(
        units=("units", "sum"),
        shipment_units=("shipment_units", "sum"),
        return_units_abs=("return_units_abs", "sum"),
        amount_kzt=("amount_kzt", "sum"),
    )
    m = raw_month.rename(columns={"return_units_abs": "negative_units_abs"})
    m["positive_units"] = m["shipment_units"]

    # Outlet profile: scale, breadth, order cadence, and category mix.
    outlet_hist = m.groupby("outlet_id").agg(
        outlet_net_units_12m=("units", "sum"),
        outlet_positive_units_12m=("positive_units", "sum"),
        outlet_negative_units_12m=("negative_units_abs", "sum"),
        outlet_active_sku_months=("month", "size"),
        outlet_active_skus=("sku_id", "nunique"),
        outlet_monthly_amount_kzt=("amount_kzt", "sum"),
    ).reset_index()
    # Number of distinct active months per outlet is not the sum of pair-month rows.
    outlet_months = m.loc[m["positive_units"].gt(0)].groupby("outlet_id")["month"].nunique()
    outlet_hist = outlet_hist.merge(
        outlet_months.rename("outlet_active_months"), on="outlet_id", how="left")
    outlet_hist["outlet_active_months"] = outlet_hist["outlet_active_months"].fillna(0)

    # Outlet x SKU-group mix. Shares are calculated over the outlet's positive volume.
    sku_group = skus[["sku_id", "group"]]
    mg = m.merge(sku_group, on="sku_id", how="left")
    group_units = mg.groupby(["outlet_id", "group"])["positive_units"].sum().unstack(fill_value=0)
    group_units.columns = [f"outlet_group_units_{str(c)}" for c in group_units.columns]
    group_units = group_units.reset_index()
    outlet_hist = outlet_hist.merge(group_units, on="outlet_id", how="left")
    group_cols = [c for c in outlet_hist.columns if c.startswith("outlet_group_units_")]
    denom = outlet_hist["outlet_positive_units_12m"].replace(0, np.nan)
    for c in group_cols:
        share_col = c.replace("_units_", "_share_")
        outlet_hist[share_col] = (outlet_hist[c] / denom).fillna(0)
        outlet_hist[f"log1p_{c}"] = safe_log(outlet_hist[c])

    # SKU profile across currently stocked outlets: penetration and shipment scale.
    sku_hist = m.groupby("sku_id").agg(
        sku_net_units_12m=("units", "sum"),
        sku_positive_units_12m=("positive_units", "sum"),
        sku_negative_units_12m=("negative_units_abs", "sum"),
        sku_monthly_amount_kzt=("amount_kzt", "sum"),
    ).reset_index()
    sku_active = m.loc[m["positive_units"].gt(0)].groupby("sku_id").agg(
        sku_outlets_with_history=("outlet_id", "nunique"),
        sku_active_pair_months=("outlet_id", "size"),
    ).reset_index()
    sku_hist = sku_hist.merge(sku_active, on="sku_id", how="left")
    sku_hist[["sku_outlets_with_history", "sku_active_pair_months"]] = sku_hist[["sku_outlets_with_history", "sku_active_pair_months"]].fillna(0)
    sku_hist["sku_log_positive_units_12m"] = safe_log(sku_hist["sku_positive_units_12m"])

    # SKU group benchmark and rep portfolio context.
    rep_outlets = outlets[["outlet_id", "rep_id"]]
    rep_hist = outlet_hist[["outlet_id", "outlet_positive_units_12m", "outlet_active_skus"]].merge(rep_outlets, on="outlet_id", how="left")
    rep_stats = rep_hist.groupby("rep_id").agg(
        rep_outlet_count=("outlet_id", "nunique"),
        rep_portfolio_positive_units=("outlet_positive_units_12m", "sum"),
        rep_avg_outlet_positive_units=("outlet_positive_units_12m", "mean"),
        rep_median_outlet_positive_units=("outlet_positive_units_12m", "median"),
        rep_avg_active_skus=("outlet_active_skus", "mean"),
    ).reset_index()

    # Static features and explicit missingness flags.
    outlets["area_missing"] = outlets["area_m2"].isna().astype("int8")
    outlets["checkouts_missing"] = outlets["checkouts"].isna().astype("int8")
    outlets["opened_at_missing"] = outlets["opened_at"].isna().astype("int8")
    outlets["opened_at"] = pd.to_datetime(outlets["opened_at"], errors="coerce")
    outlets["outlet_age_days"] = (HIST_END - outlets["opened_at"]).dt.days
    outlets["outlet_age_days"] = outlets["outlet_age_days"].fillna(3650).clip(lower=0)
    outlets["is_new_outlet_90d"] = (outlets["outlet_age_days"] <= 90).astype("int8")
    outlets["area_m2"] = outlets["area_m2"].fillna(outlets["area_m2"].median())
    outlets["checkouts"] = outlets["checkouts"].fillna(outlets["checkouts"].median())

    sku_cols = ["sku_id", "name", "group", "price_kzt", "weight_kg", "min_pack"]
    outlet_cols = ["outlet_id", "type", "area_m2", "checkouts", "district", "locality", "is_key_account", "rep_id",
                   "area_missing", "checkouts_missing", "opened_at_missing", "outlet_age_days", "is_new_outlet_90d"]
    dimensions = outlets[outlet_cols].merge(outlet_hist, on="outlet_id", how="left")
    dimensions = dimensions.merge(rep_stats, on="rep_id", how="left")
    sku_dimensions = skus[sku_cols].merge(sku_hist, on="sku_id", how="left")

    # Pair matrix: all columns are computed without consulting val targets.
    def make_matrix(pairs: pd.DataFrame, label: bool) -> pd.DataFrame:
        p = pairs[KEYS].copy()
        p["pair_row_id"] = np.arange(len(p), dtype=int)
        p = p.merge(dimensions, on="outlet_id", how="left", validate="many_to_one")
        p = p.merge(sku_dimensions, on="sku_id", how="left", validate="many_to_one")
        # Interaction features: relevance of the SKU's group to this outlet.
        p["outlet_group_positive_units"] = 0.0
        p["outlet_group_share"] = 0.0
        for g in GROUPS:
            units_col = f"outlet_group_units_{g}"
            share_col = f"outlet_group_share_{g}"
            mask = p["group"].eq(g)
            if units_col in p.columns:
                p.loc[mask, "outlet_group_positive_units"] = p.loc[mask, units_col].fillna(0)
            if share_col in p.columns:
                p.loc[mask, "outlet_group_share"] = p.loc[mask, share_col].fillna(0)
        p["outlet_group_positive_units_log"] = safe_log(p["outlet_group_positive_units"])
        p["sku_penetration_rate"] = p["sku_outlets_with_history"] / max(len(outlets), 1)
        p["outlet_sku_group_fit"] = p["outlet_group_share"] * p["sku_penetration_rate"]
        # New pair indicator: a validation/test pair should not have an established positive shipment.
        p["pair_has_positive_history"] = 0
        if label:
            p = p.merge(pairs[KEYS + ["units_per_month"]], on=KEYS, how="left", validate="one_to_one")
        return p.sort_values("pair_row_id").reset_index(drop=True)

    val_matrix = make_matrix(val, True)
    test_matrix = make_matrix(test, False)
    # The optimizer ranks the complete outlet × SKU universe, not only test_pairs.
    # Build it from the same leakage-safe dimensions and historical aggregates.
    all_pairs = pd.MultiIndex.from_product(
        [outlets["outlet_id"].tolist(), skus["sku_id"].tolist()],
        names=KEYS,
    ).to_frame(index=False)
    all_matrix = make_matrix(all_pairs, False)

    # QA checks and exports.
    feature_cols = [c for c in val_matrix.columns if c not in KEYS + ["pair_row_id", "units_per_month"]]
    numeric_cols = val_matrix[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in numeric_cols]
    qa = {
        "variant": variant,
        "validation_rows": int(len(val_matrix)),
        "test_rows": int(len(test_matrix)),
        "all_rows": int(len(all_matrix)),
        "feature_count": int(len(feature_cols)),
        "numeric_feature_count": int(len(numeric_cols)),
        "categorical_feature_count": int(len(cat_cols)),
        "validation_target_missing": int(val_matrix["units_per_month"].isna().sum()),
        "validation_target_negative": int(val_matrix["units_per_month"].lt(0).sum()),
        "test_pair_duplicates": int(test_matrix.duplicated(KEYS).sum()),
        "validation_pair_duplicates": int(val_matrix.duplicated(KEYS).sum()),
        "unmatched_outlets_test": int(test_matrix["type"].isna().sum()),
        "unmatched_skus_test": int(test_matrix["name"].isna().sum()),
        "new_outlets_test": int(test_matrix["is_new_outlet_90d"].fillna(0).sum()),
        "validation_target_used_in_features": False,
        "feature_columns": feature_cols,
        "categorical_columns": cat_cols,
        "numeric_columns": numeric_cols,
    }
    return val_matrix, test_matrix, all_matrix, qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/features")
    ap.add_argument("--variant", choices=["raw", "exact_dedup"], default="raw")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    val_x, test_x, all_x, qa = build_features(Path(args.data), args.variant)
    val_x.to_csv(out / "validation_features.csv", index=False)
    test_x.to_csv(out / "test_features.csv", index=False)
    all_x.to_csv(out / "all_features.csv", index=False)
    (out / "feature_manifest.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# DS-04 — Feature engineering", "",
        f"- Источник истории: **{args.variant}**", f"- Validation rows: **{qa['validation_rows']:,}**",
        f"- Test rows: **{qa['test_rows']:,}**", f"- Full outlet × SKU rows: **{qa['all_rows']:,}**", f"- Признаков: **{qa['feature_count']}** ({qa['numeric_feature_count']} числовых, {qa['categorical_feature_count']} категориальных)",
        f"- Новых точек в test по opened_at за последние 90 дней: **{qa['new_outlets_test']}**", "",
        "## Состав признаков", "- Атрибуты торговой точки: формат, площадь, кассы, район, населённый пункт, KA, возраст и флаги пропусков.",
        "- История точки: общий объём, ширина ассортимента, активные месяцы, денежный объём и структура товарных групп.",
        "- Атрибуты SKU: группа, цена, вес, минимальная партия, исторический охват и объём отгрузок.",
        "- Портфель ТП: число точек, общий/средний объём и среднее число активных SKU.",
        "- Взаимодействия: объём и доля товарной группы в конкретной точке, penetration SKU, group-fit.", "",
        "## Контроль утечки", "Целевая переменная validation присоединяется только после построения признаков. Она не участвует в агрегатах. Test pairs сохраняют исходный порядок через pair_row_id.",
        "## Ограничения", "Это агрегатные признаки на исторических отгрузках, а не sell-out. Отсутствие отгрузки не интерпретируется как отсутствие спроса. В следующем этапе признаки будут проверены на разбиении validation, включая отдельную проверку KA и новых точек."
    ]
    (out / "feature_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(qa, ensure_ascii=False, indent=2))
    print(f"DS-04 complete: {out.resolve()}")

if __name__ == "__main__":
    main()
