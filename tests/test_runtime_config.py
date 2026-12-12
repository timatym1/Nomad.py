from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecast_artifacts import save_candidate_forecast  # noqa: E402
from runtime_config import get_thread_count  # noqa: E402


def test_ds11_candidate_writer_preserves_official_forecast(tmp_path):
    official = tmp_path / "forecast.csv"
    official.write_text("official forecast\n1,2,3\n", encoding="utf-8")
    before = hashlib.sha256(official.read_bytes()).hexdigest()

    candidate = pd.DataFrame({
        "outlet_id": ["O1"],
        "sku_id": ["S1"],
        "units_per_month": [4.5],
    })
    result = save_candidate_forecast(candidate, tmp_path)

    assert result == tmp_path / "forecast_improved.csv"
    assert result.exists()
    assert hashlib.sha256(official.read_bytes()).hexdigest() == before
    assert pd.read_csv(result).units_per_month.tolist() == [4.5]


@pytest.mark.parametrize(("value", "expected"), [("1", 1), ("4", 4), ("16", 16)])
def test_get_thread_count_accepts_positive_integer(value, expected):
    assert get_thread_count(value) == expected


@pytest.mark.parametrize("value", ["0", "-1", "abc", "", None])
def test_get_thread_count_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="positive integer"):
        get_thread_count(value)


def test_get_thread_count_defaults_to_four(monkeypatch):
    monkeypatch.delenv("METRIX_THREADS", raising=False)
    assert get_thread_count() == 4


def test_get_thread_count_reads_environment(monkeypatch):
    monkeypatch.setenv("METRIX_THREADS", "2")
    assert get_thread_count() == 2
