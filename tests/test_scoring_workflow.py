import importlib
import sys
import types
from datetime import date
import pandas as pd
import pytest


def load_scoring(monkeypatch):
    pyspark = types.ModuleType("pyspark")
    sql = types.ModuleType("pyspark.sql")
    functions = types.ModuleType("pyspark.sql.functions")
    class Builder:
        def appName(self, *a, **k): return self
        def config(self, *a, **k): return self
        def getOrCreate(self): return None
    class SparkSession:
        builder = Builder()
    sql.SparkSession = SparkSession
    sql.functions = functions
    pyspark.sql = sql
    monkeypatch.setitem(sys.modules, "pyspark", pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", sql)
    monkeypatch.setitem(sys.modules, "pyspark.sql.functions", functions)
    sys.modules.pop("scoring", None)
    return importlib.import_module("scoring")


def test_snapshot_dates_define_exact_90_day_forecast_window(monkeypatch, tmp_path):
    scoring = load_scoring(monkeypatch)
    monkeypatch.setattr(scoring.CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    scorer = scoring.CustomerSpendScorer("2026-12-01")
    assert scorer.feature_cutoff_date == date(2026, 11, 30)
    assert scorer.forecast_start_date == date(2026, 12, 1)
    assert scorer.forecast_end_date == date(2027, 2, 28)
    assert (scorer.forecast_end_date - scorer.forecast_start_date).days == 89


def test_invalid_snapshot_date_is_rejected(monkeypatch):
    scoring = load_scoring(monkeypatch)
    with pytest.raises(ValueError): scoring.CustomerSpendScorer("not-a-date")


def test_connection_properties_require_environment(monkeypatch, tmp_path):
    scoring = load_scoring(monkeypatch)
    monkeypatch.setattr(scoring.CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    for key in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD", "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_DATABASE", "SNOWFLAKE_SCHEMA", "SNOWFLAKE_ROLE"]:
        monkeypatch.delenv(key, raising=False)
    scorer = scoring.CustomerSpendScorer("2026-12-01")
    with pytest.raises(ValueError, match="Missing .env values"): scorer._get_connection_properties()


def test_connection_properties_normalize_account(monkeypatch, tmp_path):
    scoring = load_scoring(monkeypatch)
    monkeypatch.setattr(scoring.CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    values = {"SNOWFLAKE_ACCOUNT": "https://xy123.snowflakecomputing.com/", "SNOWFLAKE_USER": "test_user", "SNOWFLAKE_PASSWORD": "not-real", "SNOWFLAKE_WAREHOUSE": "COMPUTE_WH", "SNOWFLAKE_DATABASE": "DB", "SNOWFLAKE_SCHEMA": "SCHEMA", "SNOWFLAKE_ROLE": "ROLE"}
    for key, value in values.items(): monkeypatch.setenv(key, value)
    url, props = scoring.CustomerSpendScorer("2026-12-01")._get_connection_properties()
    assert url == "jdbc:snowflake://xy123.snowflakecomputing.com"
    assert props["role"] == "ROLE" and props["db"] == "DB"


def test_score_customers_rejects_missing_columns(monkeypatch, tmp_path):
    scoring = load_scoring(monkeypatch)
    monkeypatch.setattr(scoring.CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    scorer = scoring.CustomerSpendScorer("2026-12-01")
    fake = type("Frame", (), {"columns": ["CUSTOMER_ID"]})()
    with pytest.raises(ValueError, match="Missing scoring columns"): scorer._score_customers(fake)


def test_score_customers_enforces_row_limit(monkeypatch, tmp_path):
    scoring = load_scoring(monkeypatch)
    monkeypatch.setattr(scoring.CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    scorer = scoring.CustomerSpendScorer("2026-12-01", max_pandas_rows=2)
    fake = type("Frame", (), {"columns": scorer.FEATURE_COLUMNS, "count": lambda self: 3})()
    with pytest.raises(MemoryError, match="exceed configured Pandas cap"): scorer._score_customers(fake)


def test_save_forecast_writes_snapshot_dated_csv(monkeypatch, tmp_path):
    scoring = load_scoring(monkeypatch)
    monkeypatch.setattr(scoring.CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    scorer = scoring.CustomerSpendScorer("2026-12-01")
    scorer.artifact_dir.mkdir(parents=True)
    path = scorer._save_forecast(pd.DataFrame({"CUSTOMER_ID": ["C1"], "PREDICTED_SPEND_90D": [20.0]}))
    assert path.name == "forecast_2026-12-01.csv" and path.exists()
