from unittest.mock import MagicMock

import pytest

import airflow_data_extraction
from airflow_data_extraction import AirflowDataExtraction


def test_airflow_hadoop_configuration_is_noop(capsys):
    extraction = AirflowDataExtraction()

    extraction.configure_hadoop()

    assert "Skipping Windows Hadoop configuration" in capsys.readouterr().out


def test_airflow_start_spark_fails_if_jdbc_jar_is_missing(monkeypatch, tmp_path):
    # The JAR path is resolved relative to the module's __file__.
    monkeypatch.setattr(airflow_data_extraction, "__file__", str(tmp_path / "airflow_data_extraction.py"))
    extraction = AirflowDataExtraction()

    with pytest.raises(FileNotFoundError, match="Snowflake JDBC JAR not found"):
        extraction.start_spark()


def test_airflow_start_spark_configures_local_jdbc_jar(monkeypatch, tmp_path):
    monkeypatch.setattr(airflow_data_extraction, "__file__", str(tmp_path / "airflow_data_extraction.py"))
    jar = tmp_path / "jars" / "snowflake-jdbc-4.4.1.jar"
    jar.parent.mkdir()
    jar.write_bytes(b"mock jar")

    spark = MagicMock()
    builder = MagicMock()
    builder.appName.return_value = builder
    builder.config.return_value = builder
    builder.getOrCreate.return_value = spark
    monkeypatch.setattr(airflow_data_extraction.SparkSession, "builder", builder)

    extraction = AirflowDataExtraction()
    extraction.start_spark()

    assert extraction.spark is spark
    builder.appName.assert_called_once_with("Customer90DaySpend-AirflowExtraction")
    assert any(call.args == ("spark.jars", str(jar)) for call in builder.config.call_args_list)
    spark.sparkContext.setLogLevel.assert_called_once_with("WARN")
