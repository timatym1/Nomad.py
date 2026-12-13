#!/usr/bin/env python3
"""Весь ответ одним запуском: python run_all.py [--data ПАПКА]

Путь к данным задаётся только здесь и передаётся шагам через METRIX_DATA.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from runtime_config import get_data_dir  # noqa: E402
from submission_contract import sha256_file  # noqa: E402

LIMIT_MINUTES = 30


def main() -> None:
    parser = argparse.ArgumentParser(description="Полный расчёт METRIX одним запуском")
    parser.add_argument("--data", type=Path, default=get_data_dir(), help="папка с данными кейса")
    data = parser.parse_args().data.resolve()
    if not (data / "test_pairs.csv").is_file():
        parser.error(f"в папке {data} нет test_pairs.csv")

    env = dict(os.environ, METRIX_DATA=str(data), PYTHONHASHSEED="0")
    steps = [
        ("Признаки", ["src/04_feature_engineering.py", "--data", str(data), "--out", "reports/features"]),
        ("Временные признаки", ["src/11_model_improvement.py", "--root", "."]),
        ("Прогноз DS-13", ["src/15_ds13_final_forecast.py"]),
        ("Проверка прогноза", ["src/21_validate_submission.py", "--data", str(data)]),
        ("Категории и план", ["main.py"]),
        ("Проверка бизнес-правил", ["src/22_validate_business_outputs.py"]),
    ]
    forecast = ROOT / "submission" / "forecast.csv"
    started = time.monotonic()
    for number, (title, command) in enumerate(steps, 1):
        print(f"[{number}/{len(steps)}] {title}", flush=True)
        before = sha256_file(forecast) if command == ["main.py"] else None
        step_started = time.monotonic()
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)
        if before and sha256_file(forecast) != before:
            raise SystemExit("main.py изменил forecast.csv, так быть не должно")
        print(f"    готово за {time.monotonic() - step_started:.0f} с", flush=True)

    minutes = (time.monotonic() - started) / 60
    print(f"Весь расчёт занял {minutes:.1f} мин (ограничение кейса: {LIMIT_MINUTES} мин).")


if __name__ == "__main__":
    main()
