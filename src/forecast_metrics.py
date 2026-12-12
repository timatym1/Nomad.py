"""Canonical evaluation metrics shared by model research and site reports."""
from __future__ import annotations

import numpy as np


def within_30pct_rate(actual, prediction) -> float:
    """Return the share with absolute error no greater than 30% of actual.

    A zero actual value is within tolerance only when the prediction is zero.
    A tiny numerical epsilon keeps exact 30% boundary values inclusive.
    """
    actual = np.asarray(actual, dtype=float)
    prediction = np.clip(np.asarray(prediction, dtype=float), 0.0, None)
    if actual.shape != prediction.shape:
        raise ValueError("actual and prediction must have the same shape")
    if actual.size == 0:
        return 0.0
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("actual and prediction must contain only finite values")
    if (actual < 0).any():
        raise ValueError("actual values must be non-negative")
    within = np.abs(prediction - actual) <= (0.3 * actual + 1e-12)
    return float(within.mean())
