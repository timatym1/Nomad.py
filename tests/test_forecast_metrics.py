from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecast_metrics import within_30pct_rate  # noqa: E402


def test_within_30pct_uses_actual_as_denominator_and_inclusive_boundary():
    actual = [0.0, 1.0, 2.0, 10.0]
    prediction = [0.0, 1.3, 1.31, 13.0]
    assert within_30pct_rate(actual, prediction) == pytest.approx(0.75)


def test_within_30pct_zero_actual_requires_zero_prediction():
    assert within_30pct_rate([0.0, 0.0], [0.0, 0.01]) == pytest.approx(0.5)


def test_within_30pct_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        within_30pct_rate([1.0], [1.0, 2.0])


def test_within_30pct_rejects_negative_actual():
    with pytest.raises(ValueError, match="non-negative"):
        within_30pct_rate([-1.0], [0.0])
