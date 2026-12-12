"""Runtime configuration helpers shared by METRIX training pipelines."""
from __future__ import annotations

import os


def get_thread_count(value: str | None = None) -> int:
    """Return a positive CatBoost thread limit (default: 4)."""
    raw = os.getenv("METRIX_THREADS", "4") if value is None else value
    try:
        threads = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("METRIX_THREADS must be a positive integer") from exc
    if threads < 1:
        raise ValueError("METRIX_THREADS must be a positive integer")
    return threads
