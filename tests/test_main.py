"""Targeted unit tests for main.py pipeline orchestration."""

from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

import main


class FakeDataFrame:
    def __init__(self, rows=10, spark_session=None):
        self.rows = rows
        self.sparkSession = spark_session or object()
        self.write = MagicMock()
        self.write.mode.return_value = self.write
        self.write.parquet.return_value = None

    def count(self):
        return self.rows


class FakeExtractor:
    def __init__(self, customers=None, transactions=None):
        self.customers = customers or FakeDataFrame(100)
        self.transactions = transactions or FakeDataFrame(500)
        self.closed = False

    def run(self):
        return self.customers, self.transactions

    def close(self):
        self.closed = True


class FakeGenerator:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.n_customers = 100
        self.n_transactions = 500
        self.generate_and_save_called = False

    def generate_and_save(self):
        self.generate_and_save_called = True


class FakeFeatureEngineer:
    def __init__(self, spark, customers, transactions):
        self.spark = spark
        self.customers = customers
        self.transactions = transactions

    def run(self):
        return (
            FakeDataFrame(100),
            FakeDataFrame(80),
            FakeDataFrame(100),
        )


@pytest.fixture
def pipeline_mocks(monkeypatch, tmp_path):
    generator = FakeGenerator(tmp_path / "raw")
    extractor = FakeExtractor()
    ingestion_instance = MagicMock()
    inference_path = tmp_path / "forecast_output"

    monkeypatch.setattr(main, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(main, "ARTIFACT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(
        main,
        "MODEL_PATH",
        tmp_path / "artifacts" / "customer_90d_spend_model.joblib",
    )
    main.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    main.MODEL_PATH.write_bytes(b"fake-model")

    monkeypatch.setattr(
        main, "DataGenerator", lambda output_dir: generator
    )
    monkeypatch.setattr(
        main, "DataIngestion", lambda: ingestion_instance
    )
    monkeypatch.setattr(main, "DataExtraction", lambda: extractor)
    monkeypatch.setattr(main, "FeatureEngineer", FakeFeatureEngineer)
    monkeypatch.setattr(
        main,
        "run_modelling",
        MagicMock(return_value=("metrics", "test", "forecast")),
    )
    monkeypatch.setattr(
        main,
        "run_batch_inference",
        MagicMock(return_value=inference_path),
    )
    monkeypatch.setattr(main, "get_snowflake_row_counts", MagicMock())
    return {
        "generator": generator,
        "extractor": extractor,
        "ingestion": ingestion_instance,
        "inference_path": inference_path,
    }


def test_matching_counts_skip_generation_and_ingestion(
    monkeypatch, pipeline_mocks
):
    monkeypatch.setattr(
        main,
        "get_snowflake_row_counts",
        lambda: {"customers": 100, "transactions": 500},
    )

    result = main.main()

    assert result["data_refresh_performed"] is False
    assert pipeline_mocks["generator"].generate_and_save_called is False
    pipeline_mocks["ingestion"].run.assert_not_called()
    assert pipeline_mocks["extractor"].closed is True


def test_customer_count_mismatch_triggers_generation_and_ingestion(
    monkeypatch, pipeline_mocks
):
    monkeypatch.setattr(
        main,
        "get_snowflake_row_counts",
        lambda: {"customers": 99, "transactions": 500},
    )

    result = main.main()

    assert result["data_refresh_performed"] is True
    assert pipeline_mocks["generator"].generate_and_save_called is True
    pipeline_mocks["ingestion"].run.assert_called_once_with()
    assert pipeline_mocks["extractor"].closed is True


def test_transaction_count_mismatch_triggers_generation_and_ingestion(
    monkeypatch, pipeline_mocks
):
    monkeypatch.setattr(
        main,
        "get_snowflake_row_counts",
        lambda: {"customers": 100, "transactions": 499},
    )

    result = main.main()

    assert result["data_refresh_performed"] is True
    assert pipeline_mocks["generator"].generate_and_save_called is True
    pipeline_mocks["ingestion"].run.assert_called_once_with()


def test_missing_snowflake_tables_triggers_generation_and_ingestion(
    monkeypatch, pipeline_mocks
):
    monkeypatch.setattr(main, "get_snowflake_row_counts", lambda: None)

    result = main.main()

    assert result["data_refresh_performed"] is True
    assert pipeline_mocks["generator"].generate_and_save_called is True
    pipeline_mocks["ingestion"].run.assert_called_once_with()


def test_snowflake_count_check_error_does_not_trigger_reload(
    monkeypatch, pipeline_mocks
):
    def raise_connection_error():
        raise RuntimeError("Snowflake connection failed")

    monkeypatch.setattr(
        main, "get_snowflake_row_counts", raise_connection_error
    )

    with pytest.raises(RuntimeError, match="Snowflake connection failed"):
        main.main()

    assert pipeline_mocks["generator"].generate_and_save_called is False
    pipeline_mocks["ingestion"].run.assert_not_called()
    assert pipeline_mocks["extractor"].closed is False


def test_pipeline_stops_extractor_if_downstream_step_fails(
    monkeypatch, pipeline_mocks
):
    monkeypatch.setattr(
        main,
        "get_snowflake_row_counts",
        lambda: {"customers": 100, "transactions": 500},
    )
    monkeypatch.setattr(
        main,
        "run_modelling",
        MagicMock(side_effect=RuntimeError("model training failed")),
    )

    with pytest.raises(RuntimeError, match="model training failed"):
        main.main()

    assert pipeline_mocks["extractor"].closed is True


def test_scoring_receives_expected_paths_and_reuses_spark(
    monkeypatch, pipeline_mocks
):
    monkeypatch.setattr(
        main,
        "get_snowflake_row_counts",
        lambda: {"customers": 100, "transactions": 500},
    )

    main.main()

    main.run_batch_inference.assert_called_once()
    kwargs = main.run_batch_inference.call_args.kwargs
    assert kwargs["snapshot_date"] == main.SCORING_SNAPSHOT_DATE
    assert kwargs["model_path"] == main.MODEL_PATH
    assert kwargs["output_dir"] == main.ARTIFACT_DIR / "batch_scoring"
    assert kwargs["stop_spark"] is False


def test_get_snowflake_row_counts_returns_both_counts(monkeypatch):
    class FakeCursor:
        def __init__(self):
            self.responses = [(2,), (100,), (500,)]
            self.executed = []

        def execute(self, sql, params=None):
            self.executed.append((sql, params))

        def fetchone(self):
            return self.responses.pop(0)

    class FakeIngestion:
        instance = None

        def __init__(self):
            self.cursor = FakeCursor()
            self.closed = False
            FakeIngestion.instance = self

        def connect(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(main, "DataIngestion", FakeIngestion)

    counts = main.get_snowflake_row_counts()

    assert counts == {"customers": 100, "transactions": 500}
    assert FakeIngestion.instance.closed is True
    assert len(FakeIngestion.instance.cursor.executed) == 3


def test_get_snowflake_row_counts_returns_none_when_tables_missing(
    monkeypatch,
):
    class FakeCursor:
        def execute(self, sql, params=None):
            pass

        def fetchone(self):
            return (1,)

    class FakeIngestion:
        def __init__(self):
            self.cursor = FakeCursor()
            self.closed = False

        def connect(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(main, "DataIngestion", FakeIngestion)

    assert main.get_snowflake_row_counts() is None
