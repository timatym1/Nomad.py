from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from business_contract import (  # noqa: E402
    grouped_fold_indices,
    is_key_account_flag,
    load_business_scoring_forecast,
    load_official_forecast,
    validate_business_outputs,
    validate_forecast_rows,
)


def test_grouped_folds_never_split_an_outlet():
    rows = [
        {"outlet_id": "A", "sku_id": "1"},
        {"outlet_id": "A", "sku_id": "2"},
        {"outlet_id": "B", "sku_id": "1"},
        {"outlet_id": "C", "sku_id": "1"},
        {"outlet_id": "D", "sku_id": "1"},
        {"outlet_id": "E", "sku_id": "1"},
    ]
    folds = grouped_fold_indices(rows, n_splits=3)

    seen_valid = set()
    for train_indices, valid_indices in folds:
        train_groups = {rows[index]["outlet_id"] for index in train_indices}
        valid_groups = {rows[index]["outlet_id"] for index in valid_indices}
        assert train_groups.isdisjoint(valid_groups)
        assert not seen_valid.intersection(valid_indices)
        seen_valid.update(valid_indices)
    assert seen_valid == set(range(len(rows)))


def test_grouped_folds_reject_too_few_outlets():
    with pytest.raises(ValueError, match="distinct outlets"):
        grouped_fold_indices([{"outlet_id": "A"}, {"outlet_id": "B"}], 3)


def test_official_forecast_contract_rejects_order_and_negative_values():
    test_pairs = [
        {"outlet_id": "01", "sku_id": "10"},
        {"outlet_id": "02", "sku_id": "20"},
    ]
    rows = [
        {"outlet_id": "01", "sku_id": "10", "units_per_month": "2.5"},
        {"outlet_id": "02", "sku_id": "20", "units_per_month": "3"},
    ]
    assert validate_forecast_rows(
        test_pairs, rows, ["outlet_id", "sku_id", "units_per_month"]
    ) == {("01", "10"): 2.5, ("02", "20"): 3.0}

    with pytest.raises(ValueError, match="order/content"):
        validate_forecast_rows(test_pairs, rows[::-1], ["outlet_id", "sku_id", "units_per_month"])

    negative = [dict(rows[0]), dict(rows[1])]
    negative[0]["units_per_month"] = "-0.1"
    with pytest.raises(ValueError, match="Negative forecast"):
        validate_forecast_rows(
            test_pairs, negative, ["outlet_id", "sku_id", "units_per_month"]
        )


def test_official_forecast_loader_checks_sha256(tmp_path):
    forecast_path = tmp_path / "forecast.csv"
    diagnostics_path = tmp_path / "diagnostics.json"
    forecast_path.write_text(
        "outlet_id,sku_id,units_per_month\n01,10,2.5\n",
        encoding="utf-8",
    )
    import hashlib

    diagnostics_path.write_text(
        json.dumps({"forecast_sha256": hashlib.sha256(forecast_path.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )
    pairs = [{"outlet_id": "01", "sku_id": "10"}]
    assert load_official_forecast(forecast_path, pairs, diagnostics_path) == {
        ("01", "10"): 2.5
    }
    forecast_path.write_text(
        "outlet_id,sku_id,units_per_month\n01,10,2.6\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checksum"):
        load_official_forecast(forecast_path, pairs, diagnostics_path)


@pytest.fixture
def business_data():
    outlets = [
        {"outlet_id": "1", "rep_id": "7", "is_key_account": "0"},
        {"outlet_id": "2", "rep_id": "7", "is_key_account": "0"},
        {"outlet_id": "3", "rep_id": "8", "is_key_account": "1"},
    ]
    skus = [
        {"sku_id": "10", "price_kzt": "100", "weight_kg": "0.5", "min_pack": "10"}
    ]
    monthly = [
        {"month": "2026-10", "outlet_id": "1", "sku_id": "10", "units": "3"},
        {"month": "2026-11", "outlet_id": "1", "sku_id": "10", "units": "4"},
        {"month": "2026-07", "outlet_id": "2", "sku_id": "10", "units": "2"},
        {"month": "2026-08", "outlet_id": "2", "sku_id": "10", "units": "2"},
    ]
    validation = []
    plan = [
        {"rep_id": "7", "outlet_id": "1", "sku_id": "10", "action": "current",
         "units": "2.00", "amount_kzt": "200", "kg": "1.000"},
        {"rep_id": "7", "outlet_id": "2", "sku_id": "10", "action": "do_not_sell",
         "units": "0.00", "amount_kzt": "0", "kg": "0.000"},
        {"rep_id": "8", "outlet_id": "3", "sku_id": "10", "action": "new",
         "units": "5.00", "amount_kzt": "500", "kg": "2.500"},
    ]
    categories = [
        {"outlet_id": "1", "sku_id": "10", "category": "10_P1"},
        {"outlet_id": "2", "sku_id": "10", "category": "10_P2"},
        {"outlet_id": "3", "sku_id": "10", "category": "10_KA"},
    ]
    return plan, categories, outlets, skus, monthly, validation


def test_business_contract_accepts_valid_plan_and_categories(business_data):
    summary = validate_business_outputs(*business_data)
    assert summary == {
        "plan_rows": 3,
        "new_placements": 1,
        "current_pairs": 1,
        "do_not_sell_pairs": 1,
        "category_rows": 3,
        "representatives_with_new_placements": 1,
    }


def test_business_contract_rejects_existing_pair_as_new(business_data):
    plan, categories, outlets, skus, monthly, validation = business_data
    invalid_plan = [dict(row) for row in plan]
    invalid_monthly = monthly + [
        {"month": "2026-11", "outlet_id": "3", "sku_id": "10", "units": "1"}
    ]
    with pytest.raises(ValueError, match="already exists"):
        validate_business_outputs(
            invalid_plan, categories, outlets, skus, invalid_monthly, validation
        )


def test_business_contract_rejects_min_pack_and_wrong_rep(business_data):
    plan, categories, outlets, skus, monthly, validation = business_data
    low_pack = [dict(row) for row in plan]
    low_pack[2]["units"] = "4.99"
    low_pack[2]["amount_kzt"] = "499"
    low_pack[2]["kg"] = "2.495"
    with pytest.raises(ValueError, match="min_pack"):
        validate_business_outputs(low_pack, categories, outlets, skus, monthly, validation)

    wrong_rep = [dict(row) for row in plan]
    wrong_rep[2]["rep_id"] = "7"
    with pytest.raises(ValueError, match="wrong representative"):
        validate_business_outputs(wrong_rep, categories, outlets, skus, monthly, validation)


def test_business_contract_rejects_validation_pair_and_duplicate_category(business_data):
    plan, categories, outlets, skus, monthly, _ = business_data
    validation = [{"outlet_id": "3", "sku_id": "10", "units_per_month": "4"}]
    with pytest.raises(ValueError, match="validation pair"):
        validate_business_outputs(plan, categories, outlets, skus, monthly, validation)

    duplicate_categories = categories + [dict(categories[0])]
    with pytest.raises(ValueError, match="row count"):
        validate_business_outputs(
            plan, duplicate_categories, outlets, skus, monthly, []
        )


def test_business_contract_enforces_fifteen_new_per_rep():
    outlets = [{"outlet_id": str(i), "rep_id": "R", "is_key_account": "0"} for i in range(16)]
    skus = [{"sku_id": "S", "price_kzt": "1", "weight_kg": "1", "min_pack": "1"}]
    plan = [
        {"rep_id": "R", "outlet_id": str(i), "sku_id": "S", "action": "new",
         "units": "1", "amount_kzt": "1", "kg": "1"}
        for i in range(16)
    ]
    categories = [
        {"outlet_id": str(i), "sku_id": "S", "category": f"S_P{(i % 4) + 1}"}
        for i in range(16)
    ]
    with pytest.raises(ValueError, match="exceed 15"):
        validate_business_outputs(plan, categories, outlets, skus, [], [])



def test_business_contract_checks_current_and_stale_thresholds(business_data):
    plan, categories, outlets, skus, monthly, validation = business_data
    invalid_current = [
        {"month": "2026-07", "outlet_id": "1", "sku_id": "10", "units": "3"},
        {"month": "2026-08", "outlet_id": "1", "sku_id": "10", "units": "4"},
    ]
    revised_monthly = [
        row for row in monthly if row["outlet_id"] != "1"
    ] + invalid_current
    with pytest.raises(ValueError, match="current pair is stale"):
        validate_business_outputs(
            plan, categories, outlets, skus, revised_monthly, validation
        )

    invalid_stale = [
        {"month": "2026-10", "outlet_id": "2", "sku_id": "10", "units": "3"},
        {"month": "2026-11", "outlet_id": "2", "sku_id": "10", "units": "4"},
    ]
    revised_monthly = [
        row for row in monthly if row["outlet_id"] != "2"
    ] + invalid_stale
    with pytest.raises(ValueError, match="not stale enough"):
        validate_business_outputs(
            plan, categories, outlets, skus, revised_monthly, validation
        )



def test_business_scoring_loader_checks_full_matrix_order_and_checksum(tmp_path):
    scoring_path = tmp_path / "business_scoring_forecast.csv"
    diagnostics_path = tmp_path / "diagnostics.json"
    scoring_path.write_text(
        "outlet_id,sku_id,units_per_month\n"
        "1,10,1.25\n1,20,2.5\n2,10,3.75\n2,20,4.0\n",
        encoding="utf-8",
    )
    import hashlib

    diagnostics_path.write_text(
        json.dumps({
            "business_scoring_rows": 4,
            "business_scoring_sha256": hashlib.sha256(
                scoring_path.read_bytes()
            ).hexdigest(),
        }),
        encoding="utf-8",
    )
    outlets = [{"outlet_id": "1"}, {"outlet_id": "2"}]
    skus = [{"sku_id": "10"}, {"sku_id": "20"}]
    result = load_business_scoring_forecast(
        scoring_path, outlets, skus, diagnostics_path
    )
    assert result == {
        ("1", "10"): 1.25,
        ("1", "20"): 2.5,
        ("2", "10"): 3.75,
        ("2", "20"): 4.0,
    }

    scoring_path.write_text(
        "outlet_id,sku_id,units_per_month\n"
        "1,20,2.5\n1,10,1.25\n2,10,3.75\n2,20,4.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="matrix order"):
        load_business_scoring_forecast(
            scoring_path, outlets, skus, diagnostics_path
        )

    scoring_path.write_text(
        "outlet_id,sku_id,units_per_month\n"
        "1,10,1.3\n1,20,2.5\n2,10,3.75\n2,20,4.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_business_scoring_forecast(
            scoring_path, outlets, skus, diagnostics_path
        )


def test_site_export_requires_complete_full_scoring_matrix(tmp_path):
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "metrix_site_export", ROOT / "src" / "23_export_site.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    load_full_scoring = module.load_full_scoring

    path = tmp_path / "business_scoring_forecast.csv"
    outlets = pd.DataFrame({"outlet_id": ["O1", "O2"]})
    skus = pd.DataFrame({"sku_id": ["S1", "S2"]})
    valid = pd.DataFrame({
        "outlet_id": ["O1", "O1", "O2", "O2"],
        "sku_id": ["S1", "S2", "S1", "S2"],
        "units_per_month": [1.0, 2.0, 3.0, 4.0],
    })
    valid.to_csv(path, index=False)
    assert load_full_scoring(path, outlets, skus) == {
        ("O1", "S1"): 1.0, ("O1", "S2"): 2.0,
        ("O2", "S1"): 3.0, ("O2", "S2"): 4.0,
    }

    valid.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ровно"):
        load_full_scoring(path, outlets, skus)

    valid.iloc[0, 2] = float("nan")
    valid.to_csv(path, index=False)
    with pytest.raises(ValueError, match="NaN"):
        load_full_scoring(path, outlets, skus)


def test_site_export_validator_requires_every_outlet_sku_forecast(tmp_path):
    import importlib.util
    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "metrix_site_export", ROOT / "src" / "23_export_site.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    outlets = pd.DataFrame({
        "outlet_id": ["O1", "O2"],
        "rep_id": ["R1", "R2"],
    })
    skus = pd.DataFrame({"sku_id": ["S1", "S2"]})
    reps = pd.DataFrame({"rep_id": ["R1", "R2"]})
    rep_dir = tmp_path / "rep"
    rep_dir.mkdir()

    (rep_dir / "R1.json").write_text(json.dumps([
        {"id": "O1", "pairs": [["P1", 0, 0, 1.0, [], None], ["P2", 0, 0, 2.0, [], None]]}
    ]), encoding="utf-8")
    (rep_dir / "R2.json").write_text(json.dumps([
        {"id": "O2", "pairs": [["P1", 0, 0, 3.0, [], None], ["P2", 0, 0, 4.0, [], None]]}
    ]), encoding="utf-8")

    full_scoring = {("O1", "S1"): 1.0, ("O1", "S2"): 2.0, ("O2", "S1"): 3.0, ("O2", "S2"): 4.0}
    assert module.validate_exported_site_data(tmp_path, outlets, skus, reps, full_scoring) == {
        "outlets": 2, "pairs": 4, "coverage_pct": 100.0
    }

    invalid = json.loads((rep_dir / "R2.json").read_text(encoding="utf-8"))
    invalid[0]["pairs"][1][3] = None
    (rep_dir / "R2.json").write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="Нет корректного прогноза"):
        module.validate_exported_site_data(tmp_path, outlets, skus, reps, full_scoring)




@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, False),
        (1, True),
        ("0", False),
        ("1", True),
        ("1.0", True),
        ("true", True),
        ("TRUE", True),
        ("false", False),
        (None, False),
        ("", False),
    ],
)
def test_is_key_account_parser_accepts_shared_values(value, expected):
    assert is_key_account_flag(value) is expected


def test_is_key_account_parser_rejects_unknown_values():
    with pytest.raises(ValueError, match="Invalid is_key_account"):
        is_key_account_flag("maybe")
