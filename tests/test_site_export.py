from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MODULE_PATH = ROOT / "src" / "23_export_site.py"
spec = importlib.util.spec_from_file_location("export_site", MODULE_PATH)
export_site = importlib.util.module_from_spec(spec)
assert spec and spec.loader
sys.modules[spec.name] = export_site
spec.loader.exec_module(export_site)

validate_exported_site_data = export_site.validate_exported_site_data


@pytest.fixture
def export_fixture(tmp_path):
    out_dir = tmp_path / "data"
    (out_dir / "rep").mkdir(parents=True)
    outlets = pd.DataFrame([
        {"outlet_id": "O1", "rep_id": "R1"},
        {"outlet_id": "O2", "rep_id": "R2"},
    ])
    skus = pd.DataFrame([{"sku_id": "S1"}, {"sku_id": "S2"}])
    reps = pd.DataFrame([{"rep_id": "R1"}, {"rep_id": "R2"}])
    scoring = {
        ("O1", "S1"): 1.25,
        ("O1", "S2"): 2.50,
        ("O2", "S1"): 3.75,
        ("O2", "S2"): 4.00,
    }

    def record(outlet_id):
        return {
            "id": outlet_id,
            "pairs": [
                ["P1", 1, 2.0, scoring[(outlet_id, "S1")], [], 100],
                ["P2", 2, 3.0, scoring[(outlet_id, "S2")], [], 200],
            ],
        }

    (out_dir / "rep" / "R1.json").write_text(
        json.dumps([record("O1")]), encoding="utf-8"
    )
    (out_dir / "rep" / "R2.json").write_text(
        json.dumps([record("O2")]), encoding="utf-8"
    )
    return out_dir, outlets, skus, reps, scoring


def test_export_validator_accepts_complete_identity_and_ownership(export_fixture):
    out_dir, outlets, skus, reps, scoring = export_fixture
    assert validate_exported_site_data(out_dir, outlets, skus, reps, scoring) == {
        "outlets": 2,
        "pairs": 4,
        "coverage_pct": 100.0,
    }


def test_export_validator_rejects_forecast_mapped_to_wrong_sku(export_fixture):
    out_dir, outlets, skus, reps, scoring = export_fixture
    path = out_dir / "rep" / "R1.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    records[0]["pairs"][0][3] = scoring[("O1", "S2")]
    path.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match|не совпадает"):
        validate_exported_site_data(out_dir, outlets, skus, reps, scoring)


def test_export_validator_rejects_outlet_in_wrong_rep_file(export_fixture):
    out_dir, outlets, skus, reps, scoring = export_fixture
    path = out_dir / "rep" / "R1.json"
    path.write_text(json.dumps([{"id": "O2", "pairs": [
        ["P1", 1, 2.0, scoring[("O2", "S1")], [], 100],
        ["P2", 2, 3.0, scoring[("O2", "S2")], [], 200],
    ]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="принадлежит ТП"):
        validate_exported_site_data(out_dir, outlets, skus, reps, scoring)


def test_export_validator_rejects_missing_outlet(export_fixture):
    out_dir, outlets, skus, reps, scoring = export_fixture
    (out_dir / "rep" / "R2.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="не экспортировал все точки"):
        validate_exported_site_data(out_dir, outlets, skus, reps, scoring)



def test_quality_handles_empty_and_zero_actual_without_nan():
    assert export_site.quality([], []) == {
        "times": None,
        "logMae": None,
        "wape": None,
        "within30": None,
    }
    zero_actual = export_site.quality([0.0, 0.0], [0.0, 2.0])
    assert zero_actual["wape"] is None
    assert zero_actual["times"] is not None


def test_do_not_sell_backtest_marks_empty_cohorts_as_unavailable():
    monthly = pd.DataFrame(columns=["month", "outlet_id", "sku_id", "units"])
    min_pack = pd.Series([10], index=["S1"])
    result = export_site.do_not_sell_backtest(monthly, min_pack)
    assert result == {"flagged": None, "active": None}


def test_json_dump_rejects_non_finite_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(export_site, "OUT", tmp_path)
    with pytest.raises(ValueError, match="Out of range float values"):
        export_site.dump("invalid.json", {"metric": float("nan")})
