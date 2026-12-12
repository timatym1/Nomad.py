"""Safe writers for experimental forecast artifacts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_candidate_forecast(forecast: pd.DataFrame, submission_dir: Path) -> Path:
    """Write an experimental forecast without touching the official submission."""
    submission_dir.mkdir(parents=True, exist_ok=True)
    path = submission_dir / "forecast_improved.csv"
    forecast.to_csv(path, index=False)
    return path
