"""Reproducible metrix hackathon solution (standard library only)."""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

DATA = Path("data")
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
    group_units = defaultdict(float)
    outlet_group = defaultdict(lambda: defaultdict(float))
    point_total = defaultdict(float)
    for (oid, sid), month_rows in monthly_pair.items():
        total = sum(v for _, v in month_rows)
        grp = sku[sid]["group"]
        outlet_group[oid][grp] += total
        point_total[oid] += total
        group_units[(sid, oid)] += total

    group_names = sorted({s["group"] for s in skus})
    point_features = {}
    for o in outlets:
        oid = o["outlet_id"]
        shares = [outlet_group[oid][g] / max(point_total[oid], 1.0) for g in group_names]
        point_features[oid] = (o.get("type", ""), o.get("locality", ""),
                               int(o.get("is_key_account", "0") or 0),
                               shares, math.log1p(point_total[oid]))

    # Supervised, item-specific and explainable rate model. The SKU x type x
    # locality medians use hidden-pair-shaped validation labels, shrink toward
    # SKU/group medians when support is small, and adjust for outlet assortment.
    val_values = defaultdict(list)
    val_type = defaultdict(list)
    val_type_locality = defaultdict(list)
    val_group = defaultdict(list)
    for r in val:
        y = max(0.0, float(r["units_per_month"]))
        oid, sid = r["outlet_id"], r["sku_id"]
        o, s = outlet[oid], sku[sid]
        val_values[sid].append(y)
        val_type[(sid, o["type"])].append(y)
        val_type_locality[(sid, o["type"], o["locality"])].append(y)
        val_group[s["group"]].append(y)

    sku_prior = {sid: median(vals, median(val_group[sku[sid]["group"]]))
                 for sid, vals in val_values.items()}
    for s in skus:
        sku_prior.setdefault(s["sku_id"], median(val_group[s["group"]]))
    type_prior = {}
    type_loc_prior = {}
    for sid in sku:
        for typ in {o["type"] for o in outlets}:
            vals = val_type.get((sid, typ), [])
            type_prior[(sid, typ)] = (sum(vals) + 5 * sku_prior[sid]) / (len(vals) + 5)
            for loc in {o["locality"] for o in outlets}:
                vals2 = val_type_locality.get((sid, typ, loc), [])
                type_loc_prior[(sid, typ, loc)] = (sum(vals2) + 4 * type_prior[(sid, typ)]) / (len(vals2) + 4)

    # Demand adjustment from the outlet's observed affinity for the SKU's group.
    group_median = {g: median(v, 1.0) for g, v in val_group.items()}
    def predict(oid, sid):
        o, s = outlet[oid], sku[sid]
        pred = type_loc_prior.get((sid, o["type"], o["locality"]),
                                  type_prior.get((sid, o["type"]), sku_prior[sid]))
        overall = median(val_group[s["group"]], 1.0)
        affinity = outlet_group[oid][s["group"]]
        # Bounded factor: a useful profile signal without allowing sparse
        # assortment history to dominate the validation-derived estimate.
        factor = max(0.70, min(1.35, 0.85 + 0.15 * math.log1p(affinity) / math.log1p(max(overall, 1.0))))
        if point_total[oid] <= 0:
            factor = 1.0
        return max(0.0, pred * factor)

    # Five-fold validation: every reported score is out-of-fold, so its target
    # never contributed to its own SKU/type/locality estimate.
    val_pred = {}
    for fold in range(5):
        train_rows = [r for i, r in enumerate(val) if i % 5 != fold]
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
        for i, r in enumerate(val):
            if i % 5 != fold:
                continue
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
    test_pred = {(r["outlet_id"], r["sku_id"]): predict(r["outlet_id"], r["sku_id"]) for r in test}
    predictions = dict(test_pred)

    # SKU-specific potential bands; KA is a separate label as requested.
    all_outlet_ids = [o["outlet_id"] for o in outlets]
    categories = []
    category_for = {}
    for s in skus:
        sid = s["sku_id"]
        scores = [(oid, predict(oid, sid)) for oid in all_outlet_ids
                  if not int(outlet[oid].get("is_key_account", "0") or 0)]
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
            if int(outlet[oid].get("is_key_account", "0") or 0):
                category_for[(oid, sid)] = f"{sid}_KA"
                categories.append({"outlet_id": oid, "sku_id": sid, "category": f"{sid}_KA"})
    write_csv(OUT / "categories.csv", ["outlet_id", "sku_id", "category"], categories)

    forecast_rows = [{"outlet_id": r["outlet_id"], "sku_id": r["sku_id"],
                      "units_per_month": f"{test_pred[(r['outlet_id'], r['sku_id'])]:.2f}"} for r in test]
    write_csv(OUT / "forecast.csv", ["outlet_id", "sku_id", "units_per_month"], forecast_rows)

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
        sku_meta = sku[sid]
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
            units = predict(oid, sid)
            if 2 * units < float(s["min_pack"]):
                continue
            revenue = units * float(s["price_kzt"])
            # Opportunity score penalizes a weak min-pack coverage while still
            # reflecting expected monthly value for the representative.
            coverage = min(1.0, 2 * units / max(float(s["min_pack"]), 1.0))
            candidates.append((revenue * coverage, revenue, rid, oid, sid, units, coverage))
    candidates.sort(key=lambda x: (-x[0], -x[1], x[3], x[4]))
    selected, rep_counts = [], defaultdict(int)
    for row in candidates:
        score, revenue, rid, oid, sid, units, coverage = row
        if rep_counts[rid] >= MAX_NEW_PER_REP:
            continue
        rep_counts[rid] += 1
        selected.append((oid, sid, units, "new",
                         f"Потенциал по категории {category_for[(oid, sid)]}; прогноз {units:.1f} шт/мес; покрытие min_pack за 2 мес {coverage:.0%}"))

    actions = current_rows + selected + stale_rows
    plan = []
    for oid, sid, units, action, reason in actions:
        s = sku[sid]
        plan.append({"rep_id": outlet[oid]["rep_id"], "outlet_id": oid, "sku_id": sid,
                     "action": action, "units": f"{units:.2f}",
                     "amount_kzt": f"{units * float(s['price_kzt']):.0f}",
                     "kg": f"{units * float(s['weight_kg']):.3f}", "reason": reason})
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
    new_plan = [r for r in plan if r["action"] == "new"]
    method = f'''# Метод решения metrix\n\n## Решение\nПрогноз строится по проверочным парам, устроенным как будущие новые постановки. Для каждого SKU используется медианный спрос в разрезе типа и местности точки, сглаженный к SKU-уровню; профиль точки по долям групп корректирует прогноз в ограниченном диапазоне. Модель прозрачна и воспроизводима; она не предполагает, что похожесть одинаково работает для всех товаров.\n\n## Данные и очистка\nИспользованы `outlets.csv`, `skus.csv`, `reps.csv`, `shipments_monthly.csv`, `val_pairs.csv`, `test_pairs.csv`. Отрицательные месячные нетто-отгрузки трактуются как возвраты и обрезаются на нуле при расчёте профиля. `current` требует повторной активности; один тихий месяц не считается отсутствием спроса.\n\n## Категории\nДля каждого SKU обычные точки делятся на 4 равные по числу магазинов ранговые группы прогнозного потенциала: P1 (самый низкий) — P4 (самый высокий); ключевые клиенты получают KA. Категории меняются от SKU к SKU и имеют прямую деловую интерпретацию.\n\n## Проверка\nНа `val_pairs`: средняя абсолютная ошибка по log1p = {le:.4f}; WAPE = {wape:.3f}; прогноз/факт = {pred_sum/max(fact,1):.3f}. Это оценка для выбранного простого метода; сравнение с базовым ноутбуком следует проводить на тех же парах при защите.\n\n## Рекомендации и риски\nНовые постановки не включают пары из истории или `val_pairs`, относятся к своему ТП и ограничены 15 на представителя. За два месяца прогноз должен покрывать минимальную партию. Ранжирование учитывает ожидаемую месячную выручку и покрытие партии. `do_not_sell` выдаётся только после минимум двух активных месяцев и трёх месяцев без отгрузки. Выручка и вес рассчитаны по каталожной цене и весу SKU; фактическая маржа и продажи с полки в данных отсутствуют.\n\n## Запуск\nИз корня проекта: `python main.py`. Все CSV-результаты записываются в `submission/`; модель детерминирована и использует только стандартную библиотеку Python.\n'''
    (OUT / "method.md").write_text(method, encoding="utf-8")
    print(f"Готово: {len(test)} прогнозов; {len(categories)} категорий; {len(new_plan)} новых постановок; validation log-error={le:.4f}, WAPE={wape:.3f}")


if __name__ == "__main__":
    main()
