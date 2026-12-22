
"""
data_extraction.py

Extract customer and transaction data from Snowflake into Spark DataFrames.
Configure Spark, validate extracted data, and prepare it for feature engineering.
"""

import os
import sys
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
import platform
from pathlib import Path
from datetime import date
from dotenv import load_dotenv
load_dotenv()

from pyspark.sql import SparkSession, functions as F


class DataExtraction:
    """Connect to Snowflake and extract raw data into Spark."""

    def __init__(self):
        self.spark = None
        self.jdbc_url = None
        self.connection_properties = None
        
        self.min_transaction_date = date.fromisoformat(
            os.getenv("EXTRACTION_MIN_TRANSACTION_DATE", "2024-01-01"))

        self.max_transaction_date = date.fromisoformat(
            os.getenv("EXTRACTION_MAX_TRANSACTION_DATE", "2026-11-30"))

        self.customers = None
        self.transactions = None

        self.customer_columns = [
            "CUSTOMER_ID",
            "SIGNUP_DATE",
            "SEGMENT",
            "REGION",
            "AGE_BAND",
            "ACQUISITION_CHANNEL",
        ]

        self.transaction_columns = [
            "TRANSACTION_ID",
            "CUSTOMER_ID",
            "TRANSACTION_DATE",
            "AMOUNT",
            "TRANSACTION_TYPE",
            "TRANSACTION_STATUS",
            "MERCHANT_CATEGORY",
            "CHANNEL",
            "INGEST_BATCH_ID",
        ]

        # # Keep the current POC validation window configurable.
        # self.min_transaction_date = os.getenv(
        #     "EXTRACTION_MIN_TRANSACTION_DATE", "2024-01-01"
        # )
        # self.max_transaction_date = os.getenv(
        #     "EXTRACTION_MAX_TRANSACTION_DATE", "2026-11-30"
        # )

    # ---------------------------------------------------------
    # Hadoop configuration
    # ---------------------------------------------------------

    def configure_hadoop(self):
        """Configure Windows Hadoop binaries only when running on Windows."""

        if platform.system().lower() != "windows":
            print("Non-Windows environment detected. Skipping Windows Hadoop setup.")
            return

        hadoop_home = Path(os.getenv("HADOOP_HOME", r"C:\hadoop"))
        bin_path = hadoop_home / "bin"

        os.environ["HADOOP_HOME"] = str(hadoop_home)
        os.environ["hadoop.home.dir"] = str(hadoop_home)

        os.environ["PATH"] = (
            str(bin_path) + os.pathsep + os.environ.get("PATH", "")
        )

        winutils = bin_path / "winutils.exe"
        hadoop_dll = bin_path / "hadoop.dll"

        if not winutils.is_file() or not hadoop_dll.is_file():
            raise FileNotFoundError(
                f"Required Hadoop binaries were not found in {bin_path}."
            )

        print("Windows Hadoop configuration verified.")

    # ---------------------------------------------------------
    # Spark configuration
    # ---------------------------------------------------------

    def _get_spark_builder(self, app_name, jdbc_options):
        """Create a Spark builder with environment-based settings."""

        builder = (
            SparkSession.builder
            .appName(app_name)
            .config("spark.pyspark.python", sys.executable)
            .config("spark.python.worker.reuse", "true")
            .config("spark.sql.execution.arrow.maxRecordsPerBatch", "2000")
            .config("spark.sql.shuffle.partitions", "16")
            .master(os.getenv("SPARK_MASTER", "local[*]"))
            .config("spark.sql.session.timeZone", "UTC")
        )

        # Apply the JDBC driver configuration supplied by the environment.
        for key, value in jdbc_options.items():
            builder = builder.config(key, value)

        # Optional resource settings. Configure these in Docker/EC2
        # after checking the actual container resource limits.
        optional_settings = {
            "spark.driver.memory": "SPARK_DRIVER_MEMORY",
            "spark.driver.cores": "SPARK_DRIVER_CORES",
            "spark.executor.memory": "SPARK_EXECUTOR_MEMORY",
            "spark.executor.cores": "SPARK_EXECUTOR_CORES",
            "spark.sql.shuffle.partitions": "SPARK_SQL_SHUFFLE_PARTITIONS",
        }

        for spark_key, env_key in optional_settings.items():
            value = os.getenv(env_key)
            if value:
                builder = builder.config(spark_key, value)

        return builder

    def _start_spark_session(self, app_name, jdbc_options):
        """Start or reuse the configured Spark session."""

        builder = self._get_spark_builder(app_name, jdbc_options)
        self.spark = builder.getOrCreate()

        self.spark.sparkContext.setLogLevel("WARN")

        print("Spark version:", self.spark.version)
        print("Spark master:", self.spark.sparkContext.master)
        print("Spark application:", self.spark.sparkContext.appName)

    def start_spark(self):
        """Start Spark using the Maven Snowflake JDBC package."""

        jdbc_version = os.getenv("SNOWFLAKE_JDBC_VERSION", "4.4.1")
        jdbc_package = f"net.snowflake:snowflake-jdbc:{jdbc_version}"

        self._start_spark_session(
            app_name="Customer90DaySpend-DataExtraction",
            jdbc_options={"spark.jars.packages": jdbc_package},
        )

        print("Snowflake JDBC package:", jdbc_package)

    # ---------------------------------------------------------
    # Snowflake connection
    # ---------------------------------------------------------

    def prepare_connection(self):
        """Read Snowflake credentials from environment variables."""

        required_vars = [
            "SNOWFLAKE_ACCOUNT",
            "SNOWFLAKE_USER",
            "SNOWFLAKE_PASSWORD",
            "SNOWFLAKE_WAREHOUSE",
            "SNOWFLAKE_DATABASE",
            "SNOWFLAKE_SCHEMA",
        ]

        missing = [
            name for name in required_vars
            if not os.getenv(name)
        ]

        if missing:
            raise EnvironmentError(
                "Missing required Snowflake environment variables: "
                + ", ".join(missing)
            )

        account = os.environ["SNOWFLAKE_ACCOUNT"].strip()
        account = (
            account.removeprefix("https://")
            .removeprefix("http://")
            .rstrip("/")
        )

        if account.endswith(".snowflakecomputing.com"):
            account = account.removesuffix(".snowflakecomputing.com")

        self.jdbc_url = (
            f"jdbc:snowflake://{account}.snowflakecomputing.com"
        )

        self.connection_properties = {
            "driver": "net.snowflake.client.jdbc.SnowflakeDriver",
            "user": os.environ["SNOWFLAKE_USER"],
            "password": os.environ["SNOWFLAKE_PASSWORD"],
            "warehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
            "db": os.environ["SNOWFLAKE_DATABASE"],
            "schema": os.environ["SNOWFLAKE_SCHEMA"],
        }

        role = os.getenv("SNOWFLAKE_ROLE")
        if role:
            self.connection_properties["role"] = role

        # Do not print credentials or the complete connection properties.
        print("Snowflake JDBC connection configuration prepared.")
        print(
            "Database/schema:",
            self.connection_properties["db"],
            "/",
            self.connection_properties["schema"],
        )

    # ---------------------------------------------------------
    # Snowflake extraction
    # ---------------------------------------------------------

    def _read_snowflake_table(self, table_name, columns):
        """Read selected columns from a Snowflake table using JDBC."""

        database = self.connection_properties["db"]
        schema = self.connection_properties["schema"]

        full_table_name = f"{database}.{schema}.{table_name}"

        dataframe = (
            self.spark.read.format("jdbc")
            .option("url", self.jdbc_url)
            .option("dbtable", full_table_name)
            .options(**self.connection_properties)
            .option("fetchsize", os.getenv("SNOWFLAKE_JDBC_FETCHSIZE", "10000"))
            .load()
            .select(*columns)
        )

        return dataframe

    def extract_data(self):
        """Extract both source tables into Spark DataFrames."""

        self.customers = self._read_snowflake_table(
            "CUSTOMER_MASTER",
            self.customer_columns,
        )

        self.transactions = self._read_snowflake_table(
            "CUSTOMER_TRANSACTIONS_RAW",
            self.transaction_columns,
        )

        print("Customer and transaction Spark DataFrames created.")

        return self.customers, self.transactions

    # ---------------------------------------------------------
    # Data inspection
    # ---------------------------------------------------------

    def inspect_data(self):
        """Display schemas and small samples without global sorting."""

        print("\nCustomer schema:")
        self.customers.printSchema()

        print("\nTransaction schema:")
        self.transactions.printSchema()

        print("\nCustomer sample:")
        self.customers.limit(10).show(truncate=False)

        print("\nTransaction sample:")
        self.transactions.limit(10).show(truncate=False)

    # ---------------------------------------------------------
    # Data validation
    # ---------------------------------------------------------

    def validate_data(self):
        """Validate null keys, duplicate keys, and transaction dates."""

        customers = self.customers
        transactions = self.transactions

        # Customer metrics are calculated in one aggregation.
        customer_metrics = customers.agg(
            F.count("*").alias("TOTAL_ROWS"),
            F.countDistinct("CUSTOMER_ID").alias("DISTINCT_CUSTOMER_IDS"),
            F.sum(
                F.when(F.col("CUSTOMER_ID").isNull(), 1).otherwise(0)
            ).alias("NULL_CUSTOMER_KEYS"),
        ).first()

        # Transaction metrics and date boundaries are calculated together.
        transaction_metrics = transactions.agg(
            F.count("*").alias("TOTAL_ROWS"),
            F.countDistinct("TRANSACTION_ID").alias("DISTINCT_TRANSACTION_IDS"),
            F.sum(
                F.when(
                    F.col("TRANSACTION_ID").isNull()
                    | F.col("CUSTOMER_ID").isNull(),
                    1,
                ).otherwise(0)
            ).alias("NULL_KEYS"),
            F.min(F.to_date("TRANSACTION_DATE")).alias("MIN_DATE"),
            F.max(F.to_date("TRANSACTION_DATE")).alias("MAX_DATE"),
        ).first()

        customer_rows = customer_metrics["TOTAL_ROWS"]
        distinct_customer_ids = customer_metrics["DISTINCT_CUSTOMER_IDS"]
        customer_null_keys = customer_metrics["NULL_CUSTOMER_KEYS"] or 0

        transaction_rows = transaction_metrics["TOTAL_ROWS"]
        distinct_transaction_ids = transaction_metrics["DISTINCT_TRANSACTION_IDS"]
        transaction_null_keys = transaction_metrics["NULL_KEYS"] or 0

        min_date = transaction_metrics["MIN_DATE"]
        max_date = transaction_metrics["MAX_DATE"]

        customer_duplicates = customer_rows - distinct_customer_ids
        transaction_duplicates = transaction_rows - distinct_transaction_ids

        print("\nExtraction checks:")
        print("Customer rows:", f"{customer_rows:,}")
        print("Transaction rows:", f"{transaction_rows:,}")
        print("Null customer keys:", customer_null_keys)
        print("Null transaction/customer keys:", transaction_null_keys)
        print("Duplicate customer records:", customer_duplicates)
        print("Duplicate transaction IDs:", transaction_duplicates)
        print("Transaction date range:", min_date, "to", max_date)

        checks = {
            "No null customer keys": customer_null_keys == 0,
            "No null transaction/customer keys": transaction_null_keys == 0,
            "No duplicate customer IDs": customer_duplicates == 0,
            "No duplicate transaction IDs": transaction_duplicates == 0,
            "Transaction dates are present": (
                min_date is not None and max_date is not None
            ),
        }

        if min_date is not None and max_date is not None:
            checks["Transaction history starts within expected range"] = (
                min_date >= self.min_transaction_date
            )
            checks["Transaction history ends within expected range"] = (
                max_date <= self.max_transaction_date
            )

        for check_name, passed in checks.items():
            print(f"{check_name}: {'PASSED' if passed else 'FAILED'}")

        failed_checks = [
            name for name, passed in checks.items() if not passed
        ]

        if failed_checks:
            raise ValueError(
                "Data validation failed: " + "; ".join(failed_checks)
            )

        print("\nAll extraction checks passed.")

    # ---------------------------------------------------------
    # Resource cleanup
    # ---------------------------------------------------------

    def close(self):
        """Stop the Spark session when the caller has finished using it."""

        if self.spark is not None:
            self.spark.stop()
            self.spark = None
            print("Spark session stopped.")

    # ---------------------------------------------------------
    # Complete extraction workflow
    # ---------------------------------------------------------

    def run(self):
        """Run extraction, inspection, and validation."""

        try:
            self.configure_hadoop()
            self.start_spark()
            self.prepare_connection()

            self.extract_data()
            self.inspect_data()
            self.validate_data()

            # Keep Spark alive because returned DataFrames are lazy
            # and are consumed by downstream feature engineering.
            return self.customers, self.transactions

        except Exception:
            self.close()
            raise