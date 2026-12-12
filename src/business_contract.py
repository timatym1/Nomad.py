"""Business and forecast integration contracts for the METRIX submission.

The module intentionally uses only the Python standard library so the business
optimizer can validate artifacts without importing the model-training stack.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

FORECAST_COLUMNS = ["outlet_id", "sku_id", "units_per_month"]
PAIR_COLUMNS = ("outlet_id", "sku_id")
PLAN_COLUMNS = {
    "rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg"
}
VALID_ACTIONS = {"current", "new", "do_not_sell"}
HIST_END = "2026-11"


def read_csv_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV while supporting UTF-8 BOM and legacy CP1251 exports."""
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            with path.open("r", encoding=encoding, newline="") as stream:
                reader = csv.DictReader(stream)
                return list(reader.fieldnames or []), list(reader)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error:
        raise last_error
    raise ValueError(f"Could not read CSV header: {path}")


def sha256_file(path: Path) -> str:
    """Calculate a file digest in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key(row: Mapping[str, object]) -> tuple[str, str]:
    outlet_id = str(row.get("outlet_id", "")).strip()
    sku_id = str(row.get("sku_id", "")).strip()
    if not outlet_id or not sku_id:
        raise ValueError("Outlet/SKU pair contains an empty identifier")
    return outlet_id, sku_id


def _number(value: object, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def validate_forecast_rows(
    test_pairs: Sequence[Mapping[str, object]],
    forecast_rows: Sequence[Mapping[str, object]],
    forecast_columns: Sequence[str],
) -> dict[tuple[str, str], float]:
    """Validate the official forecast schema, keys, order and values."""
    if list(forecast_columns) != FORECAST_COLUMNS:
        raise ValueError(
            f"Forecast schema mismatch: expected {FORECAST_COLUMNS}, "
            f"received {list(forecast_columns)}"
        )
    if len(forecast_rows) != len(test_pairs):
        raise ValueError(
            f"Forecast row count {len(forecast_rows)} != test-pair count {len(test_pairs)}"
        )

    expected = [_key(row) for row in test_pairs]
    actual = [_key(row) for row in forecast_rows]
    if len(set(expected)) != len(expected):
        raise ValueError("test_pairs.csv contains duplicate outlet-SKU pairs")
    if len(set(actual)) != len(actual):
        raise ValueError("forecast.csv contains duplicate outlet-SKU pairs")
    if actual != expected:
        first = next(
            index for index, (left, right) in enumerate(zip(actual, expected))
            if left != right
        )
        raise ValueError(f"Forecast pair order/content mismatch at row {first}")

    values: dict[tuple[str, str], float] = {}
    for row, key in zip(forecast_rows, actual):
        value = _number(row.get("units_per_month"), "units_per_month")
        if value < 0:
            raise ValueError(f"Negative forecast for pair {key}")
        values[key] = value
    return values


def load_official_forecast(
    forecast_path: Path,
    test_pairs: Sequence[Mapping[str, object]],
    diagnostics_path: Path,
) -> dict[tuple[str, str], float]:
    """Load the DS-13 forecast and verify its checksum before business use."""
    columns, rows = read_csv_table(forecast_path)
    values = validate_forecast_rows(test_pairs, rows, columns)
    if not diagnostics_path.is_file():
        raise FileNotFoundError(f"Missing DS-13 diagnostics: {diagnostics_path}")
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    expected_hash = diagnostics.get("forecast_sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ValueError("DS-13 diagnostics must contain a SHA-256 forecast digest")
    if any(char not in "0123456789abcdef" for char in expected_hash):
        raise ValueError("DS-13 forecast digest must be lowercase hexadecimal")
    actual_hash = sha256_file(forecast_path)
    if actual_hash != expected_hash:
        raise ValueError("Official forecast checksum does not match DS-13 diagnostics")
    return values


def load_business_scoring_forecast(
    scoring_path: Path,
    outlets: Sequence[Mapping[str, object]],
    skus: Sequence[Mapping[str, object]],
    diagnostics_path: Path,
) -> dict[tuple[str, str], float]:
    """Load the DS-13 full-matrix scores and verify complete pair coverage and digest."""
    columns, rows = read_csv_table(scoring_path)
    if columns != FORECAST_COLUMNS:
        raise ValueError(
            f"Business scoring schema mismatch: expected {FORECAST_COLUMNS}, received {columns}"
        )
    expected_pairs = [
        (str(outlet["outlet_id"]), str(sku["sku_id"]))
        for outlet in outlets for sku in skus
    ]
    actual_pairs = [_key(row) for row in rows]
    if len(rows) != len(expected_pairs):
        raise ValueError(
            f"Business scoring row count {len(rows)} != full outlet-SKU matrix {len(expected_pairs)}"
        )
    if len(set(actual_pairs)) != len(actual_pairs):
        raise ValueError("Business scoring forecast contains duplicate outlet-SKU pairs")
    if actual_pairs != expected_pairs:
        raise ValueError("Business scoring forecast does not match the full outlet-SKU matrix order")

    values: dict[tuple[str, str], float] = {}
    for row, pair in zip(rows, actual_pairs):
        value = _number(row.get("units_per_month"), "business scoring units_per_month")
        if value < 0:
            raise ValueError(f"Negative business scoring prediction for pair {pair}")
        values[pair] = value

    if not diagnostics_path.is_file():
        raise FileNotFoundError(f"Missing DS-13 diagnostics: {diagnostics_path}")
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    if diagnostics.get("business_scoring_rows") != len(rows):
        raise ValueError("DS-13 diagnostics business_scoring_rows does not match scoring artifact")
    expected_hash = diagnostics.get("business_scoring_sha256")
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(char not in "0123456789abcdef" for char in expected_hash)
    ):
        raise ValueError("DS-13 diagnostics must contain a valid business scoring SHA-256 digest")
    if sha256_file(scoring_path) != expected_hash:
        raise ValueError("Business scoring SHA-256 does not match DS-13 diagnostics")
    return values


def is_key_account_flag(value: object) -> bool:
    """Parse the shared key-account flag contract used by optimizer and validators."""
    normalized = str(value if value is not None else "").strip().casefold()
    if normalized in {"1", "1.0", "true", "yes"}:
        return True
    if normalized in {"0", "0.0", "false", "no", ""}:
        return False
    raise ValueError(f"Invalid is_key_account value: {value!r}")


def grouped_fold_indices(
    rows: Sequence[Mapping[str, object]], n_splits: int = 5
) -> list[tuple[list[int], list[int]]]:
    """Create deterministic, approximately balanced folds with no outlet overlap."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    group_rows: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        group = str(row.get("outlet_id", "")).strip()
        if not group:
            raise ValueError("Every validation row must have an outlet_id")
        group_rows[group].append(index)
    if len(group_rows) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct outlets; found {len(group_rows)}"
        )

    fold_sizes = [0] * n_splits
    group_to_fold: dict[str, int] = {}
    ordered_groups = sorted(group_rows, key=lambda group: (-len(group_rows[group]), group))
    for group in ordered_groups:
        fold = min(range(n_splits), key=lambda index: (fold_sizes[index], index))
        group_to_fold[group] = fold
        fold_sizes[fold] += len(group_rows[group])

    folds = []
    all_indices = set(range(len(rows)))
    for fold in range(n_splits):
        valid = sorted(
            index for group, indices in group_rows.items()
            if group_to_fold[group] == fold for index in indices
        )
        train = sorted(all_indices.difference(valid))
        folds.append((train, valid))
    return folds


def validate_business_outputs(
    plan_rows: Sequence[Mapping[str, object]],
    category_rows: Sequence[Mapping[str, object]],
    outlets: Sequence[Mapping[str, object]],
    skus: Sequence[Mapping[str, object]],
    monthly_rows: Sequence[Mapping[str, object]],
    validation_rows: Sequence[Mapping[str, object]],
    max_new_per_rep: int = 15,
) -> dict[str, int]:
    """Validate placement feasibility, exclusions, rep ownership/caps and categories."""
    missing = PLAN_COLUMNS.difference(plan_rows[0].keys() if plan_rows else ())
    if missing:
        raise ValueError(f"plan.csv is missing columns: {sorted(missing)}")
    if not outlets or not skus:
        raise ValueError("Outlet and SKU dimensions must not be empty")

    outlet_by_id = {str(row["outlet_id"]): row for row in outlets}
    sku_by_id = {str(row["sku_id"]): row for row in skus}
    if len(outlet_by_id) != len(outlets) or len(sku_by_id) != len(skus):
        raise ValueError("Outlet and SKU dimension identifiers must be unique")

    history_pairs = {_key(row) for row in monthly_rows}
    validation_pairs = {_key(row) for row in validation_rows}
    monthly_net: dict[tuple[str, str, str], float] = defaultdict(float)
    for monthly_row in monthly_rows:
        month = str(monthly_row.get("month", ""))
        pair = _key(monthly_row)
        monthly_net[(month, pair[0], pair[1])] += _number(
            monthly_row.get("units"), "monthly units"
        )
    active_months: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (month, outlet_id, sku_id), units in monthly_net.items():
        if units > 0:
            active_months[(outlet_id, sku_id)].append(month)
    rep_new_counts: Counter[str] = Counter()
    plan_pairs: set[tuple[str, str]] = set()
    action_counts: Counter[str] = Counter()

    for row_number, row in enumerate(plan_rows, start=2):
        pair = _key(row)
        if pair in plan_pairs:
            raise ValueError(f"Duplicate outlet-SKU pair in plan.csv at row {row_number}")
        plan_pairs.add(pair)

        outlet_id, sku_id = pair
        if outlet_id not in outlet_by_id or sku_id not in sku_by_id:
            raise ValueError(f"Unknown outlet/SKU in plan.csv at row {row_number}")
        expected_rep = str(outlet_by_id[outlet_id].get("rep_id", ""))
        if str(row.get("rep_id", "")) != expected_rep:
            raise ValueError(f"Plan row {row_number} is assigned to the wrong representative")

        action = str(row.get("action", ""))
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unsupported action {action!r} in plan.csv")
        action_counts[action] += 1

        units = _number(row.get("units"), "plan units")
        amount = _number(row.get("amount_kzt"), "plan amount_kzt")
        weight = _number(row.get("kg"), "plan kg")
        if min(units, amount, weight) < 0:
            raise ValueError(f"Negative plan quantity/value at row {row_number}")

        sku = sku_by_id[sku_id]
        expected_amount = units * _number(sku.get("price_kzt"), "SKU price_kzt")
        expected_weight = units * _number(sku.get("weight_kg"), "SKU weight_kg")
        if abs(amount - expected_amount) > 0.51:
            raise ValueError(f"Plan amount does not reconcile with SKU price at row {row_number}")
        if abs(weight - expected_weight) > 0.00051:
            raise ValueError(f"Plan weight does not reconcile with SKU weight at row {row_number}")

        if action == "new":
            if pair in history_pairs:
                raise ValueError(f"New placement already exists in shipment history: {pair}")
            if pair in validation_pairs:
                raise ValueError(f"validation pair must not be recommended as new: {pair}")
            min_pack = _number(sku.get("min_pack"), "SKU min_pack")
            if 2.0 * units + 1e-9 < min_pack:
                raise ValueError(f"New placement does not cover min_pack over two months: {pair}")
            rep_new_counts[expected_rep] += 1
        else:
            if pair not in history_pairs:
                raise ValueError(f"{action} action has no shipment history: {pair}")
            months = sorted(set(active_months.get(pair, [])))
            if len(months) < 2:
                raise ValueError(f"{action} action requires at least two active months: {pair}")
            last_year, last_month = map(int, months[-1].split("-"))
            end_year, end_month = map(int, HIST_END.split("-"))
            gap = (end_year - last_year) * 12 + end_month - last_month
            if action == "current" and gap >= 3:
                raise ValueError(f"current pair is stale by {gap} months: {pair}")
            if action == "do_not_sell" and gap < 3:
                raise ValueError(f"do_not_sell pair is not stale enough: {pair}")

    over_limit = {
        rep_id: count for rep_id, count in rep_new_counts.items()
        if count > max_new_per_rep
    }
    if over_limit:
        raise ValueError(f"New placements exceed {max_new_per_rep} per representative: {over_limit}")

    expected_category_pairs = {
        (str(outlet["outlet_id"]), str(sku["sku_id"]))
        for outlet in outlets for sku in skus
    }
    actual_category_pairs = [_key(row) for row in category_rows]
    if len(actual_category_pairs) != len(expected_category_pairs):
        raise ValueError(
            f"categories.csv row count is {len(actual_category_pairs)}; "
            f"expected {len(expected_category_pairs)}"
        )
    if len(set(actual_category_pairs)) != len(actual_category_pairs):
        raise ValueError("categories.csv contains duplicate outlet-SKU pairs")
    if set(actual_category_pairs) != expected_category_pairs:
        raise ValueError("categories.csv does not cover the full outlet-SKU matrix")

    potential_band_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in category_rows:
        outlet_id, sku_id = _key(row)
        outlet = outlet_by_id[outlet_id]
        category = str(row.get("category", ""))
        key_account = is_key_account_flag(outlet.get("is_key_account", "0"))
        if key_account:
            expected_category = f"{sku_id}_KA"
            if category != expected_category:
                raise ValueError(f"Key-account category mismatch for pair {(outlet_id, sku_id)}")
        elif category not in {f"{sku_id}_P{band}" for band in range(1, 5)}:
            raise ValueError(f"Invalid potential category for pair {(outlet_id, sku_id)}")
        else:
            potential_band_counts[sku_id][category] += 1

    for sku_id, counts in potential_band_counts.items():
        sizes = [counts[f"{sku_id}_P{band}"] for band in range(1, 5)]
        if max(sizes) - min(sizes) > 1:
            raise ValueError(f"Potential categories are not balanced for SKU {sku_id}")

    return {
        "plan_rows": len(plan_rows),
        "new_placements": action_counts["new"],
        "current_pairs": action_counts["current"],
        "do_not_sell_pairs": action_counts["do_not_sell"],
        "category_rows": len(category_rows),
        "representatives_with_new_placements": len(rep_new_counts),
    }
