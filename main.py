"""Reproducible metrix hackathon solution (standard library only)."""
from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from business_contract import (  # noqa: E402
    grouped_fold_indices,
    is_key_account_flag,
    load_business_scoring_forecast,
    load_official_forecast,
    validate_business_outputs,
)
from runtime_config import get_data_dir  # noqa: E402

DATA = get_data_dir()
OUT = Path("submission")
HIST_END = "2026-11"
MAX_NEW_PER_REP = 15
SEED = 42  # kept explicit; this pipeline is deterministic and uses no RNG


def read_csv(path: Path):
    # The provided files are UTF-8; CP1251 fallback covers localized spreadsheet exports.
    for enc in ("utf-8-sig", "cp1251"):
        try:
            with path.open(encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Cannot decode {path}")


def write_csv(path: Path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def median(values, default=0.0):
    return float(statistics.median(values)) if values else float(default)


def log_error(rows, prediction_by_key):
    vals = [abs(math.log1p(max(0.0, prediction_by_key[(r["outlet_id"], r["sku_id"])])) -
                 math.log1p(max(0.0, float(r["units_per_month"])))) for r in rows]
    return sum(vals) / len(vals) if vals else 0.0


def main():
    OUT.mkdir(exist_ok=True)
    outlets = read_csv(DATA / "outlets.csv")
    skus = read_csv(DATA / "skus.csv")
    reps = read_csv(DATA / "reps.csv")
    monthly = read_csv(DATA / "shipments_monthly.csv")
    val = read_csv(DATA / "val_pairs.csv")
    test = read_csv(DATA / "test_pairs.csv")
    # DS-13 supplies both the official test forecast and a full-matrix scoring
    # artifact; the official forecast must be an exact subset of that matrix.
    diagnostics_path = OUT / "forecast_diagnostics_ds13.json"
    official_forecast = load_official_forecast(
        OUT / "forecast.csv", test, diagnostics_path
    )
    business_scoring = load_business_scoring_forecast(
        OUT / "business_scoring_forecast.csv", outlets, skus, diagnostics_path
    )
    for pair, prediction in official_forecast.items():
        full_prediction = business_scoring.get(pair)
        if full_prediction is None or not math.isclose(
            prediction, full_prediction, rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(
                f"Official test forecast differs from full DS-13 scoring matrix for {pair}"
            )
    outlet = {r["outlet_id"]: r for r in outlets}
    sku = {r["sku_id"]: r for r in skus}
    rep_info = {r["rep_id"]: r for r in reps}

    # Monthly rows may include returns. Retain positive net supply per month and
    # aggregate only after netting, so a return cannot create negative demand.
    net = defaultdict(float)
    for r in monthly:
        key = (r["month"], r["outlet_id"], r["sku_id"])
        net[key] += float(r["units"])
    monthly_pair = defaultdict(list)
    months_seen = defaultdict(list)
    for (month, oid, sid), units in net.items():
        monthly_pair[(oid, sid)].append((month, max(0.0, units)))
        if units > 0:
            months_seen[(oid, sid)].append(month)

    # Point-level category and group affinity features, based on positive net
    # monthly shipments. This adds product mix and outlet scale to segmentation.
    outlet_group = defaultdict(lambda: defaultdict(float))
    point_total = defaultdict(float)
    for (oid, sid), month_rows in monthly_pair.items():
        total = sum(v for _, v in month_rows)
        grp = sku[sid]["group"]
        outlet_group[oid][grp] += total
        point_total[oid] += total
    # Grouped OOF baseline is retained only as a benchmark. All operational
    # categories and placement decisions use the stronger DS-13 full-matrix scores.
    # Five-fold grouped validation: no outlet appears in both train and
    # validation partitions of a fold, preventing outlet-level leakage.
    val_pred = {}
    for train_indices, valid_indices in grouped_fold_indices(val, 5):
        train_rows = [val[index] for index in train_indices]
        fold_sku, fold_type, fold_loc, fold_group = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for r in train_rows:
            oid, sid = r["outlet_id"], r["sku_id"]
            y = max(0.0, float(r["units_per_month"]))
            o, s = outlet[oid], sku[sid]
            fold_sku[sid].append(y); fold_type[(sid, o["type"])].append(y)
            fold_loc[(sid, o["type"], o["locality"])].append(y); fold_group[s["group"]].append(y)
        fold_prior = {sid: median(vals, median(fold_group[sku[sid]["group"]])) for sid, vals in fold_sku.items()}
        for s in skus:
            fold_prior.setdefault(s["sku_id"], median(fold_group[s["group"]]))
        for i in valid_indices:
            r = val[i]
            oid, sid = r["outlet_id"], r["sku_id"]
            o, s = outlet[oid], sku[sid]
            prior = fold_prior[sid]
            type_vals = fold_type[(sid, o["type"])]
            type_rate = (sum(type_vals) + 5 * prior) / (len(type_vals) + 5)
            local_vals = fold_loc[(sid, o["type"], o["locality"])]
            rate = (sum(local_vals) + 4 * type_rate) / (len(local_vals) + 4)
            group_base = median(fold_group[s["group"]], 1.0)
            affinity = outlet_group[oid][s["group"]]
            factor = max(0.70, min(1.35, 0.85 + 0.15 * math.log1p(affinity) / math.log1p(max(group_base, 1.0))))
            if point_total[oid] <= 0:
                factor = 1.0
            val_pred[(oid, sid)] = max(0.0, rate * factor)
    # SKU-specific potential bands; KA is a separate label as requested.
    all_outlet_ids = [o["outlet_id"] for o in outlets]
    categories = []
    category_for = {}
    for s in skus:
        sid = s["sku_id"]
        scores = [(oid, business_scoring[(oid, sid)]) for oid in all_outlet_ids
                  if not is_key_account_flag(outlet[oid].get("is_key_account", "0"))]
        scores.sort(key=lambda x: (x[1], x[0]))
        n = len(scores)
        # Four ordered, SKU-specific potential categories; local rank gives
        # each item independently meaningful bands despite different scales.
        for rank, (oid, _) in enumerate(scores):
            band = min(3, int(rank * 4 / max(n, 1)))
            cat = f"{sid}_P{band + 1}"
            category_for[(oid, sid)] = cat
            categories.append({"outlet_id": oid, "sku_id": sid, "category": cat})
        for oid in all_outlet_ids:
            if is_key_account_flag(outlet[oid].get("is_key_account", "0")):
                category_for[(oid, sid)] = f"{sid}_KA"
                categories.append({"outlet_id": oid, "sku_id": sid, "category": f"{sid}_KA"})
    write_csv(OUT / "categories.csv", ["outlet_id", "sku_id", "category"], categories)

    # forecast.csv is deliberately not rewritten here: it is the checksum-
    # verified DS-13 artifact loaded above and remains the official submission.

    # Current and stale pairs based on ordering cadence, not a single quiet month.
    held = {}
    for key, months in months_seen.items():
        positive_months = sorted(set(months))
        if positive_months:
            held[key] = positive_months
    def month_num(m):
        y, mo = map(int, m.split("-")); return y * 12 + mo
    current_rows, stale_rows = [], []
    for (oid, sid), months in held.items():
        vals = [v for _, v in monthly_pair[(oid, sid)]]
        # Divide by full observed period, preserving the baseline's monthly rate
        # semantics and lowering the effect of launch-month spikes.
        q = sum(vals) / 12.0
        last_num = month_num(months[-1])
        gap = month_num(HIST_END) - last_num
        if len(months) >= 2 and gap < 3:
            current_rows.append((oid, sid, q, "current", "Повторные положительные отгрузки за период истории"))
        if len(months) >= 2 and gap >= 3:
            stale_rows.append((oid, sid, 0.0, "do_not_sell", f"Нет отгрузок {gap} мес.; было {len(months)} активных месяцев"))

    have = set(monthly_pair)
    val_set = {(r["outlet_id"], r["sku_id"]) for r in val}
    candidates = []
    for o in outlets:
        oid, rid = o["outlet_id"], o["rep_id"]
        for s in skus:
            sid = s["sku_id"]
            if (oid, sid) in have or (oid, sid) in val_set:
                continue
            # Apply the plan's two-decimal precision before feasibility checks
            # so the exported quantity cannot slip below min_pack after rounding.
            units = float(f"{business_scoring[(oid, sid)]:.2f}")
            if 2 * units < float(s["min_pack"]):
                continue
            revenue = units * float(s["price_kzt"])
            # min_pack is a hard feasibility gate above; rank eligible pairs
            # by expected monthly catalogue revenue.
            coverage = min(1.0, 2 * units / max(float(s["min_pack"]), 1.0))
            candidates.append((revenue, rid, oid, sid, units, coverage))
    candidates.sort(key=lambda x: (-x[0], x[2], x[3]))
    selected, rep_counts = [], defaultdict(int)
    for revenue, rid, oid, sid, units, coverage in candidates:
        if rep_counts[rid] >= MAX_NEW_PER_REP:
            continue
        rep_counts[rid] += 1
        selected.append((oid, sid, units, "new",
                         f"DS-13 прогноз {category_for[(oid, sid)]}: {units:.1f} шт/мес; min_pack за 2 мес {coverage:.0%}"))

    actions = current_rows + selected + stale_rows
    plan = []
    for oid, sid, units, action, reason in actions:
        s = sku[sid]
        reported_units = float(f"{units:.2f}")
        plan.append({"rep_id": outlet[oid]["rep_id"], "outlet_id": oid, "sku_id": sid,
                     "action": action, "units": f"{reported_units:.2f}",
                     "amount_kzt": f"{reported_units * float(s['price_kzt']):.0f}",
                     "kg": f"{reported_units * float(s['weight_kg']):.3f}", "reason": reason})
    write_csv(OUT / "plan.csv", ["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"], plan)

    # Business reports for the team and supervisors.
    summaries = defaultdict(lambda: {"current": [0, 0.0, 0.0, 0.0], "new": [0, 0.0, 0.0, 0.0], "do_not_sell": [0, 0.0, 0.0, 0.0]})
    sku_summary = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for r in plan:
        vals = summaries[r["rep_id"]][r["action"]]
        vals[0] += 1; vals[1] += float(r["units"]); vals[2] += float(r["amount_kzt"]); vals[3] += float(r["kg"])
        if r["action"] == "new":
            v = sku_summary[r["sku_id"]]; v[0] += 1; v[1] += float(r["units"]); v[2] += float(r["amount_kzt"]); v[3] += float(r["kg"])
    report_rows = []
    for rid in sorted(rep_info):
        row = {"rep_id": rid, "rep_name": rep_info[rid]["rep_name"], "supervisor_id": rep_info[rid]["supervisor_id"]}
        for action in ("current", "new", "do_not_sell"):
            c, u, a, kg = summaries[rid][action]
            row.update({f"{action}_pairs": c, f"{action}_units": f"{u:.2f}", f"{action}_amount_kzt": f"{a:.0f}", f"{action}_kg": f"{kg:.2f}"})
        report_rows.append(row)
    write_csv(OUT / "rep_report.csv", list(report_rows[0]), report_rows)
    sup = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0, 0.0]))
    for r in plan:
        sid = rep_info[r["rep_id"]]["supervisor_id"]
        v = sup[sid][r["action"]]; v[0] += 1; v[1] += float(r["units"]); v[2] += float(r["amount_kzt"]); v[3] += float(r["kg"])
    supervisors = []
    for sid in sorted({r["supervisor_id"] for r in reps}):
        row = {"supervisor_id": sid, "rep_count": sum(r["supervisor_id"] == sid for r in reps)}
        for action in ("current", "new", "do_not_sell"):
            c, u, a, kg = sup[sid][action]
            row.update({f"{action}_pairs": c, f"{action}_units": f"{u:.2f}", f"{action}_amount_kzt": f"{a:.0f}", f"{action}_kg": f"{kg:.2f}"})
        supervisors.append(row)
    write_csv(OUT / "supervisor_report.csv", list(supervisors[0]), supervisors)
    business = []
    for s in skus:
        c, u, a, kg = sku_summary[s["sku_id"]]
        business.append({"sku_id": s["sku_id"], "name": s["name"], "new_points": c,
                         "forecast_units_month": f"{u:.2f}", "forecast_revenue_kzt_month": f"{a:.0f}", "forecast_kg_month": f"{kg:.2f}"})
    write_csv(OUT / "business_report.csv", list(business[0]), business)

    # Concise metrics for calibration and an automatically refreshed methodology.
    le = log_error(val, val_pred)
    fact = sum(float(r["units_per_month"]) for r in val)
    pred_sum = sum(val_pred.values())
    wape = sum(abs(val_pred[(r["outlet_id"], r["sku_id"])] - float(r["units_per_month"])) for r in val) / max(fact, 1.0)
    method = f'''# Метод решения metrix — DS-13 + Business

## 1. Официальный прогноз и полный scoring
submission/forecast.csv содержит DS-13 прогноз для 4 000 test-пар. Тот же DS-13 blend формирует submission/business_scoring_forecast.csv для полной матрицы 120 000 «точка × SKU». Оптимизатор использует full-matrix DS-13 оценки для категорий и новых размещений; официальный forecast проверяется как точный subset scoring-файла. Модель: 75% DS-12 ensemble (60% CatBoost log-RMSE + 40% CatBoost log-MAE) и 25% hurdle-компонент. Обучение — на 2 000 validation-парах; validation target не используется в feature engineering.

## 2. Бизнес-оптимизатор
Категории P1–P4 и KA, а также ranking новых размещений рассчитываются по DS-13 full-matrix прогнозам. Новые пары исключают историю отгрузок и validation pairs; проверяются min_pack, закреплённый ТП и лимит 15 новых размещений на ТП. Это связывает модельный прогноз и фактические бизнес-решения одним источником оценок.

## 3. Контрольный baseline и валидация
Интерпретируемый shrinkage baseline оставлен только для сравнения и оценивается пятью deterministic folds, сгруппированными по outlet_id. Log-MAE = {le:.4f}; WAPE = {wape:.3f}; сумма прогнозов / факт = {pred_sum/max(fact,1):.3f}. Это OOF baseline-оценка, не DS-13 метрика и не hidden-test score. DS-13 метрики приведены в forecast_method.md.

## 4. Категории и бизнес-правила
Для каждого SKU обычные точки ранжируются в четыре группы потенциала P1–P4; key accounts получают отдельную категорию KA. Current требует повторных положительных месяцев; do_not_sell — минимум два активных месяца и gap не менее трёх месяцев. Новое размещение должно покрывать min_pack за два месяца.

## 5. Ограничения
Цель — прогноз отгрузок дистрибьютора в точку, не sell-out. В данных нет остатков, out-of-stock, промо и фактической маржи. Выручка — оценка по каталожной цене, не гарантированная прибыль.

## 6. Запуск
Полный порядок запуска описан в README. main.py проверяет SHA-256 обоих DS-13 артефактов, сверяет test forecast с full-matrix subset, формирует бизнес-файлы и не перезаписывает прогнозы.
'''
    (OUT / "business_method.md").write_text(method, encoding="utf-8")
    contract = validate_business_outputs(
        read_csv(OUT / "plan.csv"),
        read_csv(OUT / "categories.csv"),
        outlets,
        skus,
        monthly,
        val,
        max_new_per_rep=MAX_NEW_PER_REP,
    )
    print(
        f"Готово: {len(official_forecast)} DS-13 прогнозов; "
        f"{contract['category_rows']} категорий; "
        f"{contract['new_placements']} новых постановок; "
        f"validation log-error={le:.4f}, WAPE={wape:.3f}"
    )


if __name__ == "__main__":
    main()
