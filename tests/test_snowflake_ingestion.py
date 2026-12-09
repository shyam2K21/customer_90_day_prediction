from pathlib import Path
from unittest.mock import MagicMock

import pytest

import data_ingestion
from data_ingestion import DataIngestion


def test_validate_files_passes_when_both_files_exist(tmp_path):
    customer = tmp_path / "CUSTOMER_MASTER.parquet"
    transactions = tmp_path / "CUSTOMER_TRANSACTIONS_RAW.parquet"
    customer.write_bytes(b"customer")
    transactions.write_bytes(b"transactions")

    loader = DataIngestion()
    loader.customer_file = customer
    loader.transaction_file = transactions

    loader.validate_files()


def test_validate_files_fails_when_a_file_is_missing(tmp_path):
    loader = DataIngestion()
    loader.customer_file = tmp_path / "missing_customers.parquet"
    loader.transaction_file = tmp_path / "missing_transactions.parquet"

    with pytest.raises(FileNotFoundError, match="Missing file"):
        loader.validate_files()


def test_connect_reports_missing_environment_variables(monkeypatch):
    loader = DataIngestion()
    for name in ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD",
                 "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_DATABASE", "SNOWFLAKE_SCHEMA"]:
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(data_ingestion, "load_dotenv", lambda *_: None)
    with pytest.raises(EnvironmentError, match="Missing environment variables"):
        loader.connect()


def test_connect_passes_configuration_to_connector(monkeypatch):
    loader = DataIngestion()
    values = {
        "SNOWFLAKE_ACCOUNT": "acct", "SNOWFLAKE_USER": "user",
        "SNOWFLAKE_PASSWORD": "secret", "SNOWFLAKE_WAREHOUSE": "wh",
        "SNOWFLAKE_DATABASE": "db", "SNOWFLAKE_SCHEMA": "schema",
        "SNOWFLAKE_ROLE": "role",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(data_ingestion, "load_dotenv", lambda *_: None)
    fake_cursor = MagicMock()
    fake_cursor.fetchone.return_value = ("user", "role", "wh", "db", "schema")
    fake_connection = MagicMock()
    fake_connection.cursor.return_value = fake_cursor
    connect = MagicMock(return_value=fake_connection)
    monkeypatch.setattr(data_ingestion.snowflake.connector, "connect", connect)

    loader.connect()

    assert connect.call_args.kwargs == {
        "account": "acct", "user": "user", "password": "secret",
        "warehouse": "wh", "database": "db", "schema": "schema", "role": "role",
    }
    assert loader.connection is fake_connection
    assert loader.cursor is fake_cursor


def test_create_tables_and_stage_issues_expected_sql():
    loader = DataIngestion()
    loader.cursor = MagicMock()

    loader.create_tables_and_stage()

    statements = [call.args[0] for call in loader.cursor.execute.call_args_list]
    assert len(statements) == 4
    assert "CREATE OR REPLACE TABLE CUSTOMER_MASTER" in statements[0]
    assert "CREATE OR REPLACE TABLE CUSTOMER_TRANSACTIONS_RAW" in statements[1]
    assert "CREATE STAGE IF NOT EXISTS CUSTOMER_SPEND_RAW_STAGE" in statements[2]
    assert "CREATE FILE FORMAT IF NOT EXISTS CUSTOMER_SPEND_PARQUET_FORMAT" in statements[3]


def test_upload_file_builds_put_command(tmp_path):
    loader = DataIngestion()
    loader.cursor = MagicMock()
    loader.cursor.fetchall.return_value = [("LOADED",)]
    parquet = tmp_path / "sample.parquet"
    parquet.write_bytes(b"test")

    result = loader.upload_file(parquet)

    sql = loader.cursor.execute.call_args.args[0]
    assert sql.startswith("PUT 'file://")
    assert "@CUSTOMER_SPEND_RAW_STAGE" in sql
    assert "OVERWRITE=TRUE" in sql
    assert result == [("LOADED",)]


def test_load_customers_uses_abort_on_error_and_force():
    loader = DataIngestion()
    loader.cursor = MagicMock()
    loader.cursor.fetchall.return_value = []

    loader.load_customers()

    sql = loader.cursor.execute.call_args.args[0]
    assert "COPY INTO CUSTOMER_MASTER" in sql
    assert "ON_ERROR = ABORT_STATEMENT" in sql
    assert "FORCE = TRUE" in sql


def test_load_transactions_uses_abort_on_error_and_force():
    loader = DataIngestion()
    loader.cursor = MagicMock()
    loader.cursor.fetchall.return_value = []

    loader.load_transactions()

    sql = loader.cursor.execute.call_args.args[0]
    assert "COPY INTO CUSTOMER_TRANSACTIONS_RAW" in sql
    assert "ON_ERROR = ABORT_STATEMENT" in sql
    assert "FORCE = TRUE" in sql


def test_validate_loaded_data_rejects_duplicate_customer_ids():
    loader = DataIngestion()
    loader.cursor = MagicMock()
    loader.cursor.fetchall.return_value = [("CUSTOMER_MASTER", 2), ("CUSTOMER_TRANSACTIONS_RAW", 2)]
    loader.cursor.fetchone.side_effect = [(2, 1)]

    with pytest.raises(ValueError, match="Duplicate CUSTOMER_ID"):
        loader.validate_loaded_data()


def test_close_closes_and_clears_cursor_and_connection():
    loader = DataIngestion()
    loader.cursor = MagicMock()
    loader.connection = MagicMock()
    cursor, connection = loader.cursor, loader.connection

    loader.close()

    cursor.close.assert_called_once()
    connection.close.assert_called_once()
    assert loader.cursor is None
    assert loader.connection is None
