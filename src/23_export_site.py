import csv
import json
from collections import defaultdict
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
OUT = SOURCE / "docs" / "data"
ACTIONS = ("new", "current", "do_not_sell")


def read(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (OUT / name).open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def main():
    outlets = {r["outlet_id"]: r for r in read("data/outlets.csv")}
    skus = {r["sku_id"]: r for r in read("data/skus.csv")}

    rows_by_rep = defaultdict(list)
    for r in read("submission/plan.csv"):
        outlet, sku = outlets[r["outlet_id"]], skus[r["sku_id"]]
        units = float(r["units"])
        reason = r["reason"]
        if r["action"] == "new":
            packs = 2 * units / float(sku["min_pack"])
            reason = f"Прогноз {units:.1f} шт/мес: за 2 месяца это {packs:.1f} мин. партии"
        rows_by_rep[r["rep_id"]].append({
            "action": r["action"],
            "outlet": r["outlet_id"],
            "type": outlet["type"],
            "district": outlet["district"],
            "sku": sku["name"],
            "units": units,
            "amount": float(r["amount_kzt"]),
            "kg": float(r["kg"]),
            "reason": reason,
        })

    summary = []
    for rep in read("data/reps.csv"):
        rows = sorted(rows_by_rep[rep["rep_id"]], key=lambda x: -x["amount"])
        totals = {}
        for action in ACTIONS:
            part = [x for x in rows if x["action"] == action]
            totals[action] = {
                "count": len(part),
                "units": round(sum(x["units"] for x in part), 1),
                "amount": round(sum(x["amount"] for x in part)),
                "kg": round(sum(x["kg"] for x in part), 1),
            }
        write(f"{rep['rep_id']}.json", rows)
        summary.append({
            "id": rep["rep_id"],
            "name": rep["rep_name"],
            "supervisor": rep["supervisor_id"],
            "totals": totals,
        })
    write("reps.json", summary)

    new_total = sum(r["totals"]["new"]["count"] for r in summary)
    print(f"Готово: {len(summary)} ТП, новых постановок {new_total}, файлы в {OUT}")


if __name__ == "__main__":
    main()