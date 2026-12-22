
"""
airflow_data_extraction.py

Airflow-specific Spark configuration for Linux Docker.
Uses the Snowflake JDBC JAR packaged in the Airflow image.
"""

from pathlib import Path

from data_extraction import DataExtraction


class AirflowDataExtraction(DataExtraction):
    """Snowflake extraction configuration for Airflow on Linux Docker."""

    def configure_hadoop(self):
        """Skip Windows Hadoop configuration in the Linux Airflow environment."""
        print("Skipping Windows Hadoop configuration in Airflow.")

    def start_spark(self):
        """Start Spark using the JDBC JAR packaged in the Docker image."""

        jdbc_jar = (
            Path(__file__).resolve().parent
            / "jars"
            / "snowflake-jdbc-4.4.1.jar"
        )

        if not jdbc_jar.is_file():
            raise FileNotFoundError(
                f"Snowflake JDBC JAR not found: {jdbc_jar}"
            )

        self._start_spark_session(
            app_name="Customer90DaySpend-AirflowExtraction",
            jdbc_options={"spark.jars": str(jdbc_jar)},
        )

        print("Snowflake JDBC driver:", jdbc_jar)
