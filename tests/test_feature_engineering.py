"""Unit and small local-Spark integration tests for FeatureEngineer."""

import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_ROOT / "feature_engineering.py"


def load_feature_engineer():
    spec = importlib.util.spec_from_file_location(
        "feature_engineering_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FeatureEngineer


def test_snapshot_configuration():
    FeatureEngineer = load_feature_engineer()
    engineer = FeatureEngineer(None, None, None)

    assert len(engineer.training_snapshot_dates) == 20
    assert engineer.training_snapshot_dates[0] == "2024-04-01"
    assert engineer.training_snapshot_dates[-1] == "2025-11-01"
    assert engineer.gap_snapshot_dates == ["2025-12-01", "2026-01-01"]
    assert len(engineer.test_snapshot_dates) == 8
    assert engineer.test_snapshot_dates[0] == "2026-02-01"
    assert engineer.test_snapshot_dates[-1] == "2026-09-01"
    assert engineer.scoring_snapshot_date == "2026-12-01"


def test_snapshot_split_configuration():
    FeatureEngineer = load_feature_engineer()
    engineer = FeatureEngineer(None, None, None)

    assert all(engineer.snapshot_split[d] == "TRAIN"
               for d in engineer.training_snapshot_dates)
    assert all(engineer.snapshot_split[d] == "GAP"
               for d in engineer.gap_snapshot_dates)
    assert all(engineer.snapshot_split[d] == "TEST"
               for d in engineer.test_snapshot_dates)
    assert engineer.scoring_snapshot_date not in engineer.snapshot_split


@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("feature-engineering-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture()
def sample_frames(spark):
    from datetime import date

    customers = spark.createDataFrame(
        [
            ("C1", date(2024, 1, 1), "A", "NORTH", "30-39", "ONLINE"),
            ("C2", date(2024, 1, 1), "B", "SOUTH", "40-49", "BRANCH"),
        ],
        [
            "CUSTOMER_ID", "SIGNUP_DATE", "SEGMENT", "REGION",
            "AGE_BAND", "ACQUISITION_CHANNEL",
        ],
    )

    transactions = spark.createDataFrame(
        [
            # Historical eligible purchases for C1, available to 2024-04 snapshot.
            ("T1", "C1", date(2024, 3, 15), 100.0, "PURCHASE", "COMPLETED", "RETAIL", "WEB"),
            ("T2", "C1", date(2024, 3, 15), 50.0, "PURCHASE", "COMPLETED", "RETAIL", "WEB"),
            ("T3", "C1", date(2024, 3, 20), 25.0, "REFUND", "COMPLETED", "RETAIL", "WEB"),
            ("T4", "C1", date(2024, 3, 22), 10.0, "PURCHASE", "FAILED", "RETAIL", "WEB"),
            # Target purchase for the 2024-04-01 snapshot.
            ("T5", "C1", date(2024, 4, 1), 200.0, "PURCHASE", "COMPLETED", "RETAIL", "WEB"),
            # C2 has only a failed attempt; all purchase features and target are zero.
            ("T6", "C2", date(2024, 3, 10), 80.0, "PURCHASE", "FAILED", "GROCERY", "APP"),
            # A transaction at the end of history ensures scoring date is populated.
            ("T7", "C1", date(2026, 11, 30), 75.0, "PURCHASE", "COMPLETED", "RETAIL", "WEB"),
        ],
        [
            "TRANSACTION_ID", "CUSTOMER_ID", "TRANSACTION_DATE", "AMOUNT",
            "TRANSACTION_TYPE", "TRANSACTION_STATUS", "MERCHANT_CATEGORY",
            "CHANNEL",
        ],
    )
    return customers, transactions


def test_daily_aggregation_and_feature_target_values(spark, sample_frames):
    FeatureEngineer = load_feature_engineer()
    customers, transactions = sample_frames
    engineer = FeatureEngineer(spark, customers, transactions)

    # Exercise the production transformations without running the expensive
    # full input uniqueness validation for this small deterministic fixture.
    engineer.standardize_inputs()
    engineer.create_snapshots()
    engineer.build_features()
    engineer.build_targets()

    row = (
        engineer.snapshot_features
        .filter(
            (engineer.snapshot_features.CUSTOMER_ID == "C1")
            & (engineer.snapshot_features.SNAPSHOT_DATE == "2024-04-01")
        )
        .first()
    )
    assert row is not None
    assert row.SPEND_30D == pytest.approx(150.0)
    assert row.SPEND_90D == pytest.approx(150.0)
    assert row.SPEND_365D == pytest.approx(150.0)
    assert row.TXN_COUNT_90D == 2
    assert row.AVG_TXN_AMOUNT_90D == pytest.approx(75.0)
    assert row.MAX_TXN_AMOUNT_90D == pytest.approx(100.0)
    assert row.DAYS_SINCE_LAST_PURCHASE == 16
    assert row.ACTIVE_MONTHS_LAST_6 == 1
    assert row.REFUND_RATE_90D == pytest.approx(0.5)
    assert row.FAILED_TXN_RATE_90D == pytest.approx(0.25)

    target = (
        engineer.training_data
        .filter(
            (engineer.training_data.CUSTOMER_ID == "C1")
            & (engineer.training_data.SNAPSHOT_DATE == "2024-04-01")
        )
        .select("TARGET_SPEND_90D")
        .first()
    )
    assert target.TARGET_SPEND_90D == pytest.approx(200.0)

    c2 = (
        engineer.snapshot_features
        .filter(
            (engineer.snapshot_features.CUSTOMER_ID == "C2")
            & (engineer.snapshot_features.SNAPSHOT_DATE == "2024-04-01")
        )
        .first()
    )
    assert c2.SPEND_90D == pytest.approx(0.0)
    assert c2.TXN_COUNT_90D == 0
    assert c2.REFUND_RATE_90D == pytest.approx(0.0)


def test_scoring_schema_has_no_target(spark, sample_frames):
    FeatureEngineer = load_feature_engineer()
    customers, transactions = sample_frames
    engineer = FeatureEngineer(spark, customers, transactions)

    engineer.standardize_inputs()
    engineer.create_snapshots()
    engineer.build_features()
    engineer.build_targets()

    assert "TARGET_SPEND_90D" not in engineer.scoring_features.columns
    assert engineer.scoring_features.filter(
        engineer.scoring_features.SNAPSHOT_DATE == "2026-12-01"
    ).count() == 2
