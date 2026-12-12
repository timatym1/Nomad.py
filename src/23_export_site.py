"""Собирает данные сайта METRIX из файлов репозитория: site/data/*.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_metrics import within_30pct_rate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data"
HIST_END = pd.Timestamp("2026-11-29")


def read(path):
    return pd.read_csv(ROOT / path, encoding="utf-8-sig")


def dump(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def quality(actual, pred):
    """Метрики кейса: ошибка в разах по ln(1+x), WAPE, доля в пределах ±30%."""
    actual, pred = np.asarray(actual, float), np.clip(np.asarray(pred, float), 0, None)
    if actual.size == 0:
        return {"times": None, "logMae": None, "wape": None, "within30": None}
    log_mae = float(np.mean(np.abs(np.log1p(pred) - np.log1p(actual))))
    within = within_30pct_rate(actual, pred) * 100
    actual_total = float(actual.sum())
    wape = float(np.abs(pred - actual).sum() / actual_total * 100) if actual_total > 0 else None
    return {
        "times": round(float(np.exp(log_mae)), 2),
        "logMae": round(log_mae, 4),
        "wape": round(wape, 1) if wape is not None else None,
        "within30": round(float(within), 1),
    }


def baseline_predictions(pairs, outlets):
    """Базовое решение организаторов (starter.ipynb): медиана по типу точки."""
    ship = read("data/shipments.csv").drop_duplicates(["doc_id", "sku_id", "units", "doc_type"])
    sales = ship[(ship.doc_type == "отгрузка") & (ship.units > 0)]
    stats = sales.groupby(["outlet_id", "sku_id"]).date.agg(["min", "size"])
    units = ship.groupby(["outlet_id", "sku_id"]).units.sum().reindex(stats.index).clip(lower=0)
    first = pd.to_datetime(stats["min"])
    months = (HIST_END.year - first.dt.year) * 12 + (HIST_END.month - first.dt.month) + 1
    stats["q"] = units / months.clip(lower=1)
    stocked = stats[stats["size"] >= 2].reset_index()

    category = outlets.set_index("outlet_id")
    category = category["type"].where(category.is_key_account != 1, "KA").rename("category")
    rate = stocked.join(category, on="outlet_id").groupby(["sku_id", "category"]).q.median().rename("rate")
    sku_median = stocked.groupby("sku_id").q.median().rename("sku_median")
    frame = pairs.join(category, on="outlet_id").join(rate, on=["sku_id", "category"]).join(sku_median, on="sku_id")
    return frame.rate.fillna(frame.sku_median).fillna(0).to_numpy()



def load_full_scoring(path, outlets, skus):
    """Load the complete outlet × SKU forecast; never silently fall back to 4k test rows."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Полная матрица прогнозов не найдена: {path}. "
            "Сначала запустите python src/15_ds13_final_forecast.py."
        )

    frame = pd.read_csv(path, encoding="utf-8-sig")
    expected_columns = ["outlet_id", "sku_id", "units_per_month"]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(
            f"Неверная схема full scoring: ожидалась {expected_columns}, "
            f"получена {frame.columns.tolist()}"
        )

    expected = pd.MultiIndex.from_product(
        [outlets["outlet_id"], skus["sku_id"]],
        names=["outlet_id", "sku_id"],
    )
    actual = pd.MultiIndex.from_frame(frame[["outlet_id", "sku_id"]])
    if len(frame) != len(expected) or frame.duplicated(["outlet_id", "sku_id"]).any():
        raise ValueError(
            f"Full scoring должен содержать ровно {len(expected):,} уникальных пар; "
            f"получено {len(frame):,}"
        )
    if not actual.equals(expected):
        raise ValueError("Full scoring не совпадает с полным порядком outlet × SKU")

    values = pd.to_numeric(frame["units_per_month"], errors="coerce").to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Full scoring содержит NaN, бесконечные или отрицательные прогнозы")

    return {
        (row.outlet_id, row.sku_id): float(row.units_per_month)
        for row in frame.itertuples(index=False)
    }


def do_not_sell_backtest(monthly, min_pack):
    """Правило «не продавать» на данных до сентября, проверка на октябре и ноябре."""
    net = monthly.groupby(["month", "outlet_id", "sku_id"]).units.sum().reset_index()
    net = net[net.units > 0]
    past = net[net.month <= "2026-09"].groupby(["outlet_id", "sku_id"]).month.agg(["nunique", "max"])
    last = past["max"].str.slice(0, 4).astype(int) * 12 + past["max"].str.slice(5, 7).astype(int)
    gap = 2026 * 12 + 9 - last
    future = net[net.month > "2026-09"].groupby(["outlet_id", "sku_id"]).units.sum()

    def share_below(mask):
        index = past[mask].index
        if len(index) == 0:
            return None
        sold = future.reindex(index).fillna(0).to_numpy()
        packs = min_pack.reindex(index.get_level_values("sku_id")).to_numpy()
        return round(float((sold < packs).mean()) * 100, 1)

    often = past["nunique"] >= 2
    return {"flagged": share_below(often & (gap >= 3)), "active": share_below(often & (gap < 3))}


def validate_exported_site_data(out_dir, outlets, skus, reps, full_scoring):
    """Проверяет покрытие, ownership и точное соответствие forecast каждому SKU."""
    expected_skus = skus["sku_id"].astype(str).tolist()
    expected_reps = reps["rep_id"].astype(str).tolist()
    owner_by_outlet = dict(zip(outlets["outlet_id"].astype(str), outlets["rep_id"].astype(str)))
    scoring_by_key = {(str(outlet_id), str(sku_id)): value for (outlet_id, sku_id), value in full_scoring.items()}
    seen_outlets = set()
    pair_count = 0

    if set(owner_by_outlet.values()) - set(expected_reps):
        raise ValueError("В outlets.csv найдены торговые представители, отсутствующие в reps.csv")

    for rep_id in expected_reps:
        path = out_dir / "rep" / f"{rep_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Не создан файл данных торгового представителя: {path}")
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"Файл {path} должен содержать JSON-массив точек")

        for outlet in records:
            outlet_id = str(outlet["id"])
            if outlet_id not in owner_by_outlet:
                raise ValueError(f"Неизвестная торговая точка {outlet_id} в файле {path.name}")
            if owner_by_outlet[outlet_id] != rep_id:
                raise ValueError(
                    f"Точка {outlet_id} принадлежит ТП {owner_by_outlet[outlet_id]}, "
                    f"но экспортирована в файл {rep_id}"
                )
            if outlet_id in seen_outlets:
                raise ValueError(f"Точка {outlet_id} экспортирована более одного раза")
            seen_outlets.add(outlet_id)

            pairs = outlet.get("pairs")
            if not isinstance(pairs, list) or len(pairs) != len(expected_skus):
                raise ValueError(
                    f"Точка {outlet_id}: ожидалось {len(expected_skus)} SKU, "
                    f"получено {len(pairs) if isinstance(pairs, list) else 'нет списка'}"
                )
            for index, pair in enumerate(pairs):
                sku_id = expected_skus[index]
                if not isinstance(pair, list) or len(pair) != 6:
                    raise ValueError(f"Точка {outlet_id}, SKU {sku_id}: неверная схема пары")
                prediction = pair[3]
                if prediction is None or not np.isfinite(float(prediction)) or float(prediction) < 0:
                    raise ValueError(f"Нет корректного прогноза для пары {outlet_id} × {sku_id}")
                expected_prediction = scoring_by_key.get((outlet_id, sku_id))
                if expected_prediction is None or not np.isclose(
                    float(prediction), float(expected_prediction), rtol=0, atol=0.011
                ):
                    raise ValueError(
                        f"Прогноз в сайте не совпадает с full scoring для пары {outlet_id} × {sku_id}"
                    )
            pair_count += len(pairs)

    if seen_outlets != set(owner_by_outlet):
        missing = sorted(set(owner_by_outlet) - seen_outlets)[:10]
        raise ValueError(f"Сайт не экспортировал все точки; отсутствуют: {missing}")
    expected_pairs = len(outlets) * len(skus)
    if pair_count != expected_pairs:
        raise ValueError(
            f"Сайт содержит {pair_count:,} прогнозов; ожидалось {expected_pairs:,}"
        )
    return {"outlets": len(seen_outlets), "pairs": pair_count, "coverage_pct": 100.0}


def main():
    outlets, skus, reps = read("data/outlets.csv"), read("data/skus.csv"), read("data/reps.csv")
    monthly = read("data/shipments_monthly.csv")
    plan = read("submission/plan.csv")
    forecast = read("submission/forecast.csv")
    full_scoring = load_full_scoring(
        ROOT / "submission" / "business_scoring_forecast.csv", outlets, skus
    )
    categories = read("submission/categories.csv")
    oof = read("reports/final_research/selected_oof_predictions.csv")
    bands = read("reports/final_research/target_band_error_analysis.csv")
    importance = read("reports/final_research/top30_feature_importance.csv")
    trend = read("reports/eda/monthly_trend.csv")
    min_pack = skus.set_index("sku_id").min_pack

    # Качество: наша модель (cross-validation) против базового решения
    check = oof.rename(columns={"selected_oof_prediction": "model"}).copy()
    check["base"] = baseline_predictions(check[["outlet_id", "sku_id"]], outlets)
    check = check.merge(skus[["sku_id", "group", "min_pack"]], on="sku_id")
    ok = 2 * check.actual >= check.min_pack
    success = {}
    for key in ("model", "base"):
        picked = 2 * check[key] >= check.min_pack
        success[key] = {
            "picked": int(picked.sum()),
            "rate": round(float(ok[picked].mean()) * 100, 1) if picked.any() else None,
        }
    by_group = [
        {"name": name, "model": quality(part.actual, part.model)["times"], "base": quality(part.actual, part.base)["times"]}
        for name, part in check.groupby("group")
    ]

    # План: куда приходятся новые постановки
    new = plan[plan.action == "new"].merge(skus[["sku_id", "group"]], on="sku_id")
    new = new.merge(outlets[["outlet_id", "type"]], on="outlet_id")

    def money_by(column):
        total = new.groupby(column).amount_kzt.agg(["sum", "size"]).sort_values("sum", ascending=False)
        return [{"name": str(name), "amount": int(row["sum"]), "count": int(row["size"])} for name, row in total.iterrows()]

    rep_rows = []
    for rep in reps.itertuples():
        mine = plan[plan.rep_id == rep.rep_id]
        row = {"id": rep.rep_id, "name": rep.rep_name, "supervisor": rep.supervisor_id}
        for action, key in (("new", "new"), ("current", "current"), ("do_not_sell", "stop")):
            part = mine[mine.action == action]
            row[key] = {"count": len(part), "amount": int(part.amount_kzt.sum()), "units": round(float(part.units.sum()))}
        rep_rows.append(row)

    dump("summary.json", {
        "counts": {
            "outlets": len(outlets), "skus": len(skus), "reps": len(reps), "months": len(trend),
            "testPairs": len(forecast), "valPairs": len(oof), "matrix": len(categories),
            "siteForecastPairs": len(full_scoring),
        },
        "quality": {"model": quality(check.actual, check.model), "base": quality(check.actual, check.base)},
        "success": success,
        "allPairsSuccess": round(float(ok.mean()) * 100, 1) if len(ok) else None,
        "byGroup": sorted(by_group, key=lambda x: x["model"]),
        "bands": [
            {"name": str(r.target_band), "n": int(r.n), "actual": round(float(r.target_mean), 1), "model": round(float(r.prediction_mean), 1)}
            for r in bands.itertuples()
        ],
        "scatter": [[round(float(a), 1), round(float(p), 1)] for a, p in zip(check.actual, check.model)],
        "trend": [{"month": r.month, "units": int(r.units_net), "outlets": int(r.unique_outlets)} for r in trend.itertuples()],
        "importance": [{"name": r.feature, "value": round(float(r.importance), 2)} for r in importance.head(8).itertuples()],
        "plan": {
            "new": len(new), "amount": int(new.amount_kzt.sum()),
            "current": int((plan.action == "current").sum()), "stop": int((plan.action == "do_not_sell").sum()),
            "byGroup": money_by("group"), "byType": money_by("type"),
            "repeated": int(new.duplicated(["sku_id", "units"], keep=False).sum()),
        },
        "stopCheck": do_not_sell_backtest(monthly, min_pack),
        "reps": rep_rows,
        "skus": [
            {"id": r.sku_id, "name": r.name, "group": r.group, "price": int(r.price_kzt), "weight": float(r.weight_kg), "minPack": int(r.min_pack)}
            for r in skus.itertuples(index=False)
        ],
    })

    # Демо: по файлу на торгового представителя
    months = list(trend.month)
    history = monthly.pivot_table(index=["outlet_id", "sku_id"], columns="month", values="units", aggfunc="sum", fill_value=0)
    history = {key: [int(v) for v in row] for key, row in zip(history.index, history.reindex(columns=months, fill_value=0).to_numpy())}
    codes = {"current": 1, "new": 2, "do_not_sell": 3}
    planned = {(r.outlet_id, r.sku_id): (codes[r.action], round(float(r.units), 2), int(r.amount_kzt)) for r in plan.itertuples()}
    tested = {key: round(value, 2) for key, value in full_scoring.items()}
    category = {(r.outlet_id, r.sku_id): r.category.split("_", 1)[1] for r in categories.itertuples()}

    for rep_id, group in outlets.groupby("rep_id"):
        data = []
        for o in group.itertuples():
            pairs = []
            for sku_id in skus.sku_id:
                key = (o.outlet_id, sku_id)
                status, units, amount = planned.get(key, (0, 0, None))
                pairs.append([category.get(key, ""), status, units, tested.get(key), history.get(key, 0), amount])
            data.append({
                "id": o.outlet_id, "type": o.type, "district": o.district, "locality": o.locality,
                "area": None if pd.isna(o.area_m2) else int(o.area_m2), "chain": int(o.is_key_account), "pairs": pairs,
            })
        dump(f"rep/{rep_id}.json", data)

    site_check = validate_exported_site_data(OUT, outlets, skus, reps, full_scoring)
    print(
        f"Готово: {len(rep_rows)} ТП, {site_check['outlets']:,} точек, "
        f"{site_check['pairs']:,} прогнозов, покрытие {site_check['coverage_pct']:.1f}%; "
        f"данные в {OUT}"
    )


if __name__ == "__main__":
    main()
