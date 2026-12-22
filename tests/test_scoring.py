"""Phase 5 tests for CustomerSpendScorer. No Snowflake/AWS calls are made."""
from datetime import date

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DateType, DoubleType, StringType, StructField, StructType,
)

from scoring import CustomerSpendScorer


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.master("local[2]")
        .appName("test-customer-spend-scoring")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def scorer(tmp_path, monkeypatch):
    monkeypatch.setattr(CustomerSpendScorer, "_find_project_root", lambda self: tmp_path)
    return CustomerSpendScorer("2026-12-01")


def forecast_df(spark, rows):
    schema = StructType([
        StructField("CUSTOMER_ID", StringType(), True),
        StructField("SNAPSHOT_DATE", DateType(), True),
        StructField("FORECAST_START_DATE", DateType(), True),
        StructField("FORECAST_END_DATE", DateType(), True),
        StructField("PREDICTED_SPEND_90D", DoubleType(), True),
    ])
    return spark.createDataFrame(rows, schema)


def valid_row(customer_id="C1", prediction=125.5):
    return (customer_id, date(2026, 12, 1), date(2026, 12, 1), date(2027, 2, 28), prediction)


def test_snapshot_window_is_90_days(scorer):
    assert scorer.feature_cutoff_date == date(2026, 11, 30)
    assert scorer.forecast_start_date == date(2026, 12, 1)
    assert scorer.forecast_end_date == date(2027, 2, 28)


@pytest.mark.parametrize("snapshot", ["bad-date", "2026-02-30", ""])
def test_invalid_snapshot_date_rejected(snapshot):
    with pytest.raises(ValueError, match="snapshot_date"):
        CustomerSpendScorer(snapshot)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_batch_limit_rejected(limit):
    with pytest.raises(ValueError, match="max_pandas_rows"):
        CustomerSpendScorer("2026-12-01", max_pandas_rows=limit)


def test_feature_column_contract(scorer):
    assert scorer.FEATURE_COLUMNS[:3] == [
        "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE"
    ]
    assert len(scorer.NUMERIC_FEATURES) == 15
    assert len(scorer.CATEGORICAL_FEATURES) == 4
    assert len(scorer.FEATURE_COLUMNS) == 22


def test_validate_forecast_accepts_valid_rows(spark, scorer):
    df = forecast_df(spark, [valid_row("C1"), valid_row("C2", 0.0)])
    assert scorer._validate_forecast(df, expected_rows=2) == 2


def test_validate_forecast_rejects_empty_output(spark, scorer):
    df = forecast_df(spark, [])
    with pytest.raises(ValueError, match="no customer rows"):
        scorer._validate_forecast(df)


def test_validate_forecast_rejects_null_customer_id(spark, scorer):
    df = forecast_df(spark, [valid_row(None)])
    with pytest.raises(ValueError, match="null IDs"):
        scorer._validate_forecast(df)


def test_validate_forecast_rejects_negative_prediction(spark, scorer):
    df = forecast_df(spark, [valid_row(prediction=-0.01)])
    with pytest.raises(ValueError, match="negative predictions"):
        scorer._validate_forecast(df)


def test_validate_forecast_rejects_duplicate_customer(spark, scorer):
    df = forecast_df(spark, [valid_row(), valid_row()])
    with pytest.raises(ValueError, match="duplicate customer IDs"):
        scorer._validate_forecast(df)


def test_validate_forecast_rejects_wrong_snapshot_window(spark, scorer):
    bad = ("C1", date(2026, 12, 2), date(2026, 12, 2), date(2027, 3, 1), 100.0)
    df = forecast_df(spark, [bad])
    with pytest.raises(ValueError, match="dates outside"):
        scorer._validate_forecast(df)


def test_validate_forecast_checks_expected_count(spark, scorer):
    df = forecast_df(spark, [valid_row()])
    with pytest.raises(ValueError, match="does not match"):
        scorer._validate_forecast(df, expected_rows=2)


def test_score_customers_rejects_missing_columns(scorer):
    class Frame:
        columns = ["CUSTOMER_ID", "SNAPSHOT_DATE"]
    with pytest.raises(ValueError, match="Missing scoring columns"):
        scorer._score_customers(Frame())


def test_score_customers_rejects_missing_model(scorer, spark):
    scorer.spark = spark
    fields = []
    values = []
    from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType
    for name in scorer.FEATURE_COLUMNS:
        if name in {"SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE"}:
            fields.append(StructField(name, DateType(), True))
            values.append(date(2026, 12, 1) if name == "SNAPSHOT_DATE" else date(2026, 11, 30))
        elif name in scorer.CATEGORICAL_FEATURES or name == "CUSTOMER_ID":
            fields.append(StructField(name, StringType(), True))
            values.append("C1")
        else:
            fields.append(StructField(name, DoubleType(), True))
            values.append(1.0)
    df = spark.createDataFrame([tuple(values)], StructType(fields))
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        scorer._score_customers(df)
