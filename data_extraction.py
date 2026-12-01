
"""
data_extraction.py

Extract customer and transaction data from Snowflake into Spark DataFrames.
Verify the Hadoop setup and run basic data quality checks before feature engineering.
"""

import os
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


class DataExtraction:
    """Connect to Snowflake and extract raw data into Spark."""

    # Initialize the extraction settings
    def __init__(self):
        self.spark = None
        self.jdbc_url = None
        self.connection_properties = None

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

    # Verify the existing Windows Hadoop binaries
    def configure_hadoop(self):
        hadoop_home = Path(r"C:\hadoop")
        bin_path = hadoop_home / "bin"

        os.environ["HADOOP_HOME"] = str(hadoop_home)
        os.environ["hadoop.home.dir"] = str(hadoop_home)

        os.environ["PATH"] = (
            str(bin_path) + os.pathsep + os.environ.get("PATH", "")
        )

        winutils = bin_path / "winutils.exe"
        hadoop_dll = bin_path / "hadoop.dll"

        print("winutils.exe exists:", winutils.exists())
        print("hadoop.dll exists:", hadoop_dll.exists())

        if not winutils.exists() or not hadoop_dll.exists():
            raise FileNotFoundError(
                "Required Hadoop binaries are missing from C:\\hadoop\\bin."
            )

    # Start Spark with the Snowflake JDBC driver
    def start_spark(self):
        jdbc_package = "net.snowflake:snowflake-jdbc:3.24.0"

        self.spark = (
            SparkSession.builder
            .appName("Customer90DaySpend-DataExtraction")
            .config("spark.jars.packages", jdbc_package)
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate()
        )

        self.spark.sparkContext.setLogLevel("WARN")

        print("Spark version:", self.spark.version)

    # Prepare the Snowflake JDBC connection
    def prepare_connection(self):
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

        print("Snowflake connection prepared for:", account)
        print(
            "Database/schema:",
            self.connection_properties["db"],
            "/",
            self.connection_properties["schema"],
        )

    # Read both raw tables into Spark DataFrames
    def extract_data(self):
        database = self.connection_properties["db"]
        schema = self.connection_properties["schema"]

        customer_table = f"{database}.{schema}.CUSTOMER_MASTER"
        transaction_table = f"{database}.{schema}.CUSTOMER_TRANSACTIONS_RAW"

        self.customers = (
            self.spark.read.format("jdbc")
            .option("url", self.jdbc_url)
            .option("dbtable", customer_table)
            .options(**self.connection_properties)
            .option("fetchsize", "10000")
            .load()
            .select(*self.customer_columns)
        )

        self.transactions = (
            self.spark.read.format("jdbc")
            .option("url", self.jdbc_url)
            .option("dbtable", transaction_table)
            .options(**self.connection_properties)
            .option("fetchsize", "10000")
            .load()
            .select(*self.transaction_columns)
        )

        print("Customer and transaction DataFrames created.")

        return self.customers, self.transactions

    # Print row counts, schemas, and a small sample
    def inspect_data(self):
        customer_count = self.customers.count()
        transaction_count = self.transactions.count()

        print(f"\nCustomer rows: {customer_count:,}")
        print(f"Transaction rows: {transaction_count:,}")

        print("\nCustomer schema:")
        self.customers.printSchema()

        print("\nTransaction schema:")
        self.transactions.printSchema()

        print("\nCustomer sample:")
        self.customers.orderBy("CUSTOMER_ID").show(10, truncate=False)

        print("\nTransaction sample:")
        self.transactions.orderBy(
            "TRANSACTION_DATE", "TRANSACTION_ID"
        ).show(10, truncate=False)

    # Check null keys, duplicate records, and transaction dates
    def validate_data(self):
        customers = self.customers
        transactions = self.transactions

        customer_null_keys = customers.filter(
            F.col("CUSTOMER_ID").isNull()
        ).count()

        transaction_null_keys = transactions.filter(
            F.col("TRANSACTION_ID").isNull()
            | F.col("CUSTOMER_ID").isNull()
        ).count()

        customer_duplicates = (
            customers.groupBy("CUSTOMER_ID")
            .count()
            .filter(F.col("count") > 1)
            .count()
        )

        transaction_duplicates = (
            transactions.groupBy("TRANSACTION_ID")
            .count()
            .filter(F.col("count") > 1)
            .count()
        )

        date_summary = transactions.agg(
            F.min("TRANSACTION_DATE").alias("MIN_DATE"),
            F.max("TRANSACTION_DATE").alias("MAX_DATE"),
        ).first()

        min_date = str(date_summary["MIN_DATE"])
        max_date = str(date_summary["MAX_DATE"])

        print("\nExtraction checks:")
        print("Null customer keys:", customer_null_keys)
        print("Null transaction/customer keys:", transaction_null_keys)
        print("Duplicate customer keys:", customer_duplicates)
        print("Duplicate transaction IDs:", transaction_duplicates)
        print("Transaction date range:", min_date, "to", max_date)

        assert customer_null_keys == 0, "Null CUSTOMER_ID found."
        assert transaction_null_keys == 0, "Null transaction/customer key found."
        assert customer_duplicates == 0, "Duplicate customer records found."
        assert transaction_duplicates == 0, "Duplicate transaction IDs found."
        assert min_date >= "2024-01-01", "Transaction history starts too early."
        assert max_date <= "2026-11-30", "Transaction history extends too far."

        print("\nAll extraction checks passed.")

    # Stop Spark after the extraction is complete
    def close(self):
        if self.spark is not None:
            self.spark.stop()
            self.spark = None
            print("Spark session stopped.")

    # Run the complete extraction process
    def run(self):
        try:
            self.configure_hadoop()
            self.start_spark()
            self.prepare_connection()

            self.extract_data()
            self.inspect_data()
            self.validate_data()

            return self.customers, self.transactions

        except Exception:
            self.close()
            raise