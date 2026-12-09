"""Lightweight tests for FeatureEngineer configuration and schema validation."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_ROOT / "feature_engineering.py"


class FakeFrame:
    def __init__(self, columns):
        self.columns = columns


def load_feature_engineer(monkeypatch):
    """Load the module without requiring a Spark installation for these tests."""
    if "pyspark" not in sys.modules:
        pyspark = types.ModuleType("pyspark")
        sql = types.ModuleType("pyspark.sql")
        functions = types.ModuleType("pyspark.sql.functions")
        sql.functions = functions
        pyspark.sql = sql
        monkeypatch.setitem(sys.modules, "pyspark", pyspark)
        monkeypatch.setitem(sys.modules, "pyspark.sql", sql)
        monkeypatch.setitem(sys.modules, "pyspark.sql.functions", functions)

    spec = importlib.util.spec_from_file_location("feature_engineering_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FeatureEngineer


def make_engineer(monkeypatch):
    feature_engineer = load_feature_engineer(monkeypatch)
    return feature_engineer(spark=None, customers=None, transactions=None)


def test_training_snapshot_dates_cover_expected_months(monkeypatch):
    engineer = make_engineer(monkeypatch)

    assert len(engineer.training_snapshot_dates) == 20
    assert engineer.training_snapshot_dates[0] == "2024-04-01"
    assert engineer.training_snapshot_dates[-1] == "2025-11-01"
    assert "2024-12-01" in engineer.training_snapshot_dates
    assert "2025-01-01" in engineer.training_snapshot_dates


def test_gap_test_and_scoring_snapshot_dates(monkeypatch):
    engineer = make_engineer(monkeypatch)

    assert engineer.gap_snapshot_dates == ["2025-12-01", "2026-01-01"]
    assert len(engineer.test_snapshot_dates) == 8
    assert engineer.test_snapshot_dates[0] == "2026-02-01"
    assert engineer.test_snapshot_dates[-1] == "2026-09-01"
    assert engineer.scoring_snapshot_date == "2026-12-01"


def test_snapshot_split_maps_only_training_and_test_dates(monkeypatch):
    engineer = make_engineer(monkeypatch)

    assert all(engineer.snapshot_split[d] == "TRAIN" for d in engineer.training_snapshot_dates)
    assert all(engineer.snapshot_split[d] == "TEST" for d in engineer.test_snapshot_dates)
    assert all(engineer.snapshot_split[d] == "GAP" for d in engineer.gap_snapshot_dates)
    assert engineer.scoring_snapshot_date not in engineer.snapshot_split


def test_validate_inputs_reports_missing_customer_columns(monkeypatch):
    engineer = make_engineer(monkeypatch)
    engineer.customers = FakeFrame(["CUSTOMER_ID"])
    engineer.transactions = FakeFrame([
        "TRANSACTION_ID", "CUSTOMER_ID", "TRANSACTION_DATE", "AMOUNT",
        "TRANSACTION_TYPE", "TRANSACTION_STATUS", "MERCHANT_CATEGORY", "CHANNEL",
    ])

    with pytest.raises(ValueError, match="Missing customer columns"):
        engineer.validate_inputs()


def test_validate_inputs_reports_missing_transaction_columns(monkeypatch):
    engineer = make_engineer(monkeypatch)
    engineer.customers = FakeFrame([
        "CUSTOMER_ID", "SIGNUP_DATE", "SEGMENT", "REGION", "AGE_BAND",
        "ACQUISITION_CHANNEL",
    ])
    engineer.transactions = FakeFrame(["TRANSACTION_ID", "CUSTOMER_ID"])

    with pytest.raises(ValueError, match="Missing transaction columns"):
        engineer.validate_inputs()
