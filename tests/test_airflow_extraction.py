
from unittest.mock import MagicMock

import pytest

import airflow_data_extraction
from airflow_data_extraction import AirflowDataExtraction


def test_airflow_hadoop_configuration_is_noop(capsys):
    extraction = AirflowDataExtraction()

    extraction.configure_hadoop()

    output = capsys.readouterr().out

    assert "Skipping Windows Hadoop configuration" in output


def test_airflow_start_spark_fails_if_jdbc_jar_is_missing(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        airflow_data_extraction,
        "__file__",
        str(tmp_path / "airflow_data_extraction.py"),
    )

    extraction = AirflowDataExtraction()

    with pytest.raises(
        FileNotFoundError,
        match="Snowflake JDBC JAR not found",
    ):
        extraction.start_spark()


def test_airflow_start_spark_configures_local_jdbc_jar(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(
        airflow_data_extraction,
        "__file__",
        str(tmp_path / "airflow_data_extraction.py"),
    )

    jar = tmp_path / "jars" / "snowflake-jdbc-4.4.1.jar"
    jar.parent.mkdir()
    jar.write_bytes(b"mock jar")

    extraction = AirflowDataExtraction()

    start_spark_mock = MagicMock()
    monkeypatch.setattr(
        extraction,
        "_start_spark_session",
        start_spark_mock,
    )

    extraction.start_spark()

    start_spark_mock.assert_called_once_with(
        app_name="Customer90DaySpend-AirflowExtraction",
        jdbc_options={"spark.jars": str(jar)},
    )

    assert "Snowflake JDBC driver:" in capsys.readouterr().out