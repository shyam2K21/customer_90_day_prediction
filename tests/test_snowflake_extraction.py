from unittest.mock import MagicMock

import pytest

import data_extraction
from data_extraction import DataExtraction


def set_snowflake_env(monkeypatch, account="https://xy123.snowflakecomputing.com/"):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", account)
    monkeypatch.setenv("SNOWFLAKE_USER", "test_user")
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "test_password")
    monkeypatch.setenv("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH")
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "CUSTOMER_SPEND_DB")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "FORECASTING")
    monkeypatch.setenv("SNOWFLAKE_ROLE", "TEST_ROLE")


def test_prepare_connection_normalizes_full_snowflake_url(monkeypatch):
    set_snowflake_env(monkeypatch)
    extraction = DataExtraction()

    extraction.prepare_connection()

    assert extraction.jdbc_url == "jdbc:snowflake://xy123.snowflakecomputing.com"
    assert extraction.connection_properties["db"] == "CUSTOMER_SPEND_DB"
    assert extraction.connection_properties["schema"] == "FORECASTING"
    assert extraction.connection_properties["role"] == "TEST_ROLE"
    assert extraction.connection_properties["driver"] == "net.snowflake.client.jdbc.SnowflakeDriver"


def test_prepare_connection_accepts_account_identifier(monkeypatch):
    set_snowflake_env(monkeypatch, "xy123")
    extraction = DataExtraction()

    extraction.prepare_connection()

    assert extraction.jdbc_url == "jdbc:snowflake://xy123.snowflakecomputing.com"


def test_prepare_connection_omits_role_when_not_configured(monkeypatch):
    set_snowflake_env(monkeypatch, "xy123")
    monkeypatch.delenv("SNOWFLAKE_ROLE", raising=False)
    extraction = DataExtraction()

    extraction.prepare_connection()

    assert "role" not in extraction.connection_properties


def test_extract_data_reads_expected_tables_and_columns():
    extraction = DataExtraction()
    extraction.jdbc_url = "jdbc:snowflake://xy123.snowflakecomputing.com"
    extraction.connection_properties = {"db": "CUSTOMER_SPEND_DB", "schema": "FORECASTING"}
    customer_df, transaction_df = MagicMock(name="customers"), MagicMock(name="transactions")

    customer_reader = MagicMock()
    customer_reader.option.return_value = customer_reader
    customer_reader.options.return_value = customer_reader
    customer_reader.load.return_value.select.return_value = customer_df
    transaction_reader = MagicMock()
    transaction_reader.option.return_value = transaction_reader
    transaction_reader.options.return_value = transaction_reader
    transaction_reader.load.return_value.select.return_value = transaction_df

    extraction.spark = MagicMock()
    extraction.spark.read.format.side_effect = [customer_reader, transaction_reader]

    customers, transactions = extraction.extract_data()

    assert customers is customer_df
    assert transactions is transaction_df
    assert customer_reader.option.call_args_list[1].args == ("dbtable", "CUSTOMER_SPEND_DB.FORECASTING.CUSTOMER_MASTER")
    assert transaction_reader.option.call_args_list[1].args == ("dbtable", "CUSTOMER_SPEND_DB.FORECASTING.CUSTOMER_TRANSACTIONS_RAW")
    customer_reader.load.return_value.select.assert_called_once_with(*extraction.customer_columns)
    transaction_reader.load.return_value.select.assert_called_once_with(*extraction.transaction_columns)


def test_close_stops_and_clears_spark_session():
    extraction = DataExtraction()
    extraction.spark = MagicMock()
    spark = extraction.spark

    extraction.close()

    spark.stop.assert_called_once()
    assert extraction.spark is None


def test_close_is_safe_without_spark_session():
    extraction = DataExtraction()
    extraction.close()
    assert extraction.spark is None



def test_configure_hadoop_raises_when_windows_binaries_are_missing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(data_extraction.platform, "system", lambda: "Windows")
    monkeypatch.setattr(data_extraction, "Path", lambda *_: tmp_path)

    extraction = DataExtraction()

    with pytest.raises(FileNotFoundError, match="Required Hadoop binaries"):
        extraction.configure_hadoop()

