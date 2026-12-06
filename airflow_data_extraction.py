
from pathlib import Path

from pyspark.sql import SparkSession

from data_extraction import DataExtraction


class AirflowDataExtraction(DataExtraction):
    """Airflow-specific extraction configuration for Linux Docker."""

    def configure_hadoop(self):
        # Linux Docker does not require Windows winutils.exe.
        print("Running in Linux Docker. Skipping Windows Hadoop configuration.")

    def start_spark(self):
        # Resolve the JDBC JAR relative to the project directory.
        jdbc_jar = (
            Path(__file__).resolve().parent
            / "jars"
            / "snowflake-jdbc-4.4.1.jar"
        )

        if not jdbc_jar.exists():
            raise FileNotFoundError(
                f"Snowflake JDBC JAR not found: {jdbc_jar}"
            )

        self.spark = (
            SparkSession.builder
            .appName("Customer90DaySpend-AirflowExtraction")
            .config("spark.jars", str(jdbc_jar))
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate()
        )

        self.spark.sparkContext.setLogLevel("WARN")

        print("Spark version:", self.spark.version)
        print("Snowflake JDBC driver:", jdbc_jar)