"""
scoring.py

Builds customer features for a selected snapshot date, loads the saved
Random Forest model, predicts 90-day spend, and saves the forecast as a distributed Parquet dataset.
"""

import argparse
import os
import sys
import types
# Keep Spark driver and Python workers on the same interpreter.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

from packaging.version import Version

# Keep the compatibility workaround from the original scoring code.
distutils = types.ModuleType("distutils")
version_module = types.ModuleType("distutils.version")


class LooseVersion:
    def __init__(self, version):
        self.version = Version(str(version))

    def __lt__(self, other):
        return self.version < other.version

    def __le__(self, other):
        return self.version <= other.version

    def __gt__(self, other):
        return self.version > other.version

    def __ge__(self, other):
        return self.version >= other.version

    def __eq__(self, other):
        return self.version == other.version

    def __ne__(self, other):
        return self.version != other.version


version_module.LooseVersion = LooseVersion
distutils.version = version_module
sys.modules["distutils"] = distutils
sys.modules["distutils.version"] = version_module

from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType


class CustomerSpendScorer:
    """Run repeatable 90-day customer spend scoring."""

    NUMERIC_FEATURES = [
        "SPEND_30D", "SPEND_90D", "SPEND_180D", "SPEND_365D",
        "TXN_COUNT_30D", "TXN_COUNT_90D", "TXN_COUNT_180D",
        "AVG_TXN_AMOUNT_90D", "MAX_TXN_AMOUNT_90D",
        "DAYS_SINCE_LAST_PURCHASE", "ACTIVE_MONTHS_LAST_6",
        "SPEND_TREND_90D", "REFUND_RATE_90D",
        "FAILED_TXN_RATE_90D", "TENURE_DAYS",
    ]
    CATEGORICAL_FEATURES = [
        "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
    ]
    IDENTIFIER_COLUMNS = ["CUSTOMER_ID", "SNAPSHOT_DATE"]
    FEATURE_COLUMNS = IDENTIFIER_COLUMNS + [
        "FEATURE_CUTOFF_DATE",
    ] + NUMERIC_FEATURES + CATEGORICAL_FEATURES

    def __init__(self, snapshot_date, max_pandas_rows=500_000):
        """Set the scoring date and project paths."""
        try:
            self.snapshot_date = date.fromisoformat(snapshot_date)
        except (TypeError, ValueError) as exc:
            raise ValueError("snapshot_date must be a valid ISO date (YYYY-MM-DD).") from exc
        if not isinstance(max_pandas_rows, int) or isinstance(max_pandas_rows, bool) or max_pandas_rows <= 0:
            raise ValueError("max_pandas_rows must be a positive integer.")
        self.feature_cutoff_date = self.snapshot_date - timedelta(days=1)
        self.forecast_start_date = self.snapshot_date
        self.forecast_end_date = self.snapshot_date + timedelta(days=89)
        self.max_pandas_rows = max_pandas_rows

        self.project_root = self._find_project_root()
        load_dotenv(self.project_root / ".env")

        self.artifact_dir = (
            self.project_root / "artifacts" / "customer_90d_spend"
        )
        self.model_path = (
            self.artifact_dir / "customer_90d_spend_model.joblib"
        )
        self.spark = None


    # Configure Hadoop dependencies (same setup used by DataExtraction)
    def configure_hadoop(self):
        """Configure existing Windows Hadoop binaries; skip on Linux/Airflow."""
        if os.name != "nt":
            print("Running on Linux. Skipping Windows Hadoop configuration.")
            return

        hadoop_home = Path(r"C:\\hadoop")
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
                "Required Hadoop binaries are missing from C:\\\\hadoop\\\\bin."
            )

        print("Windows Hadoop configuration verified.")

    # Project paths
    def _find_project_root(self):
        """Find the project root, including when run from notebooks."""
        root = Path.cwd().resolve()
        if root.name.lower() == "notebooks":
            root = root.parent
        elif not (root / "artifacts").exists() and (root.parent / "artifacts").exists():
            root = root.parent
        return root

    # Validate Snowflake settings
    def _get_connection_properties(self):
        """Read required Snowflake settings from the .env file."""
        required = [
            "SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD",
            "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_DATABASE", "SNOWFLAKE_SCHEMA",
        ]
        missing = [key for key in required if not os.getenv(key)]
        if missing:
            raise ValueError("Missing .env values: " + ", ".join(missing))

        account = os.environ["SNOWFLAKE_ACCOUNT"].strip()
        account = account.removeprefix("https://").removeprefix("http://").rstrip("/")
        if account.endswith(".snowflakecomputing.com"):
            account = account.removesuffix(".snowflakecomputing.com")

        properties = {
            "driver": "net.snowflake.client.jdbc.SnowflakeDriver",
            "user": os.environ["SNOWFLAKE_USER"],
            "password": os.environ["SNOWFLAKE_PASSWORD"],
            "warehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
            "db": os.environ["SNOWFLAKE_DATABASE"],
            "schema": os.environ["SNOWFLAKE_SCHEMA"],
        }
        if os.getenv("SNOWFLAKE_ROLE"):
            properties["role"] = os.environ["SNOWFLAKE_ROLE"]

        return f"jdbc:snowflake://{account}.snowflakecomputing.com", properties

    # Start Spark
    def _start_spark(self):
        """Create the Spark session used to read Snowflake data."""
        self.configure_hadoop()
        self.jdbc_url, self.connection_properties = self._get_connection_properties()
        self.spark = (
            SparkSession.builder
            .appName("Customer90DaySpend-BatchScoring")
            .config("spark.jars.packages", "net.snowflake:snowflake-jdbc:3.24.0")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.pyspark.python", sys.executable)
            .config("spark.sql.execution.arrow.maxRecordsPerBatch",
                    int(os.getenv("SCORING_ARROW_BATCH_SIZE", "2000")))
            .config("spark.python.worker.reuse", "true")
            .getOrCreate()
        )
        self.spark.sparkContext.setLogLevel("WARN")

    # Read source tables
    def _read_snowflake_table(self, table_name, columns):
        """Read the requested columns from a Snowflake table."""
        return (
            self.spark.read.format("jdbc")
            .option("url", self.jdbc_url)
            .option(
                "dbtable",
                f"{self.connection_properties['db']}."
                f"{self.connection_properties['schema']}.{table_name}",
            )
            .options(**self.connection_properties)
            .option("fetchsize", "10000")
            .load()
            .select(*columns)
        )

    # Build scoring features
    def _build_features(self, customers, transactions):
        """Create the same customer-level features used by the saved model."""
        customer_base = customers.select(
            "CUSTOMER_ID",
            F.to_date("SIGNUP_DATE").alias("SIGNUP_DATE"),
            "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL",
        )
        transaction_base = transactions.select(
            "TRANSACTION_ID", "CUSTOMER_ID",
            F.to_date("TRANSACTION_DATE").alias("TRANSACTION_DATE"),
            F.col("AMOUNT").cast("double").alias("AMOUNT"),
            F.upper(F.trim("TRANSACTION_TYPE")).alias("TRANSACTION_TYPE"),
            F.upper(F.trim("TRANSACTION_STATUS")).alias("TRANSACTION_STATUS"),
        )

        snapshot_df = self.spark.range(1).select(
            F.to_date(F.lit(self.snapshot_date.isoformat())).alias("SNAPSHOT_DATE")
        )
        scoring_customers = (
            customer_base.crossJoin(F.broadcast(snapshot_df))
            .filter(F.col("SIGNUP_DATE") < F.col("SNAPSHOT_DATE"))
            .withColumn(
                "FEATURE_CUTOFF_DATE",
                F.date_sub("SNAPSHOT_DATE", 1),
            )
        )

        eligible_purchase = (
            (F.col("TRANSACTION_TYPE") == "PURCHASE")
            & (F.col("TRANSACTION_STATUS") == "COMPLETED")
            & (F.col("AMOUNT") > 0)
        )
        snapshot_tx = (
            scoring_customers.alias("s")
            .join(
                transaction_base.alias("t"),
                on=(
                    (F.col("s.CUSTOMER_ID") == F.col("t.CUSTOMER_ID"))
                    & (
                        F.col("t.TRANSACTION_DATE")
                        >= F.date_sub(F.col("s.FEATURE_CUTOFF_DATE"), 364)
                    )
                    & (
                        F.col("t.TRANSACTION_DATE")
                        <= F.col("s.FEATURE_CUTOFF_DATE")
                    )
                ),
                how="left",
            )
            .select(
                F.col("s.CUSTOMER_ID").alias("CUSTOMER_ID"),
                F.col("s.SNAPSHOT_DATE").alias("SNAPSHOT_DATE"),
                F.col("s.FEATURE_CUTOFF_DATE").alias("FEATURE_CUTOFF_DATE"),
                F.col("s.SIGNUP_DATE").alias("SIGNUP_DATE"),
                F.col("s.SEGMENT").alias("SEGMENT"),
                F.col("s.REGION").alias("REGION"),
                F.col("s.AGE_BAND").alias("AGE_BAND"),
                F.col("s.ACQUISITION_CHANNEL").alias("ACQUISITION_CHANNEL"),
                F.col("t.TRANSACTION_ID").alias("TRANSACTION_ID"),
                F.col("t.TRANSACTION_DATE").alias("TRANSACTION_DATE"),
                F.col("t.AMOUNT").alias("AMOUNT"),
                F.col("t.TRANSACTION_TYPE").alias("TRANSACTION_TYPE"),
                F.col("t.TRANSACTION_STATUS").alias("TRANSACTION_STATUS"),
            )
            .withColumn("IS_ELIGIBLE_PURCHASE", eligible_purchase)
            .withColumn(
                "IS_COMPLETED_REFUND",
                F.col("TRANSACTION_TYPE").isin("REFUND", "REVERSAL")
                & (F.col("TRANSACTION_STATUS") == "COMPLETED"),
            )
            .withColumn("IS_FAILED_ATTEMPT", F.col("TRANSACTION_STATUS") == "FAILED")
            .withColumn("IS_REAL_ATTEMPT", F.col("TRANSACTION_ID").isNotNull())
        )

        def spend_sum(days):
            """Sum eligible purchase amounts in the trailing window."""
            return F.sum(
                F.when(
                    F.col("IS_ELIGIBLE_PURCHASE")
                    & (
                        F.col("TRANSACTION_DATE")
                        >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), days - 1)
                    ),
                    F.col("AMOUNT"),
                ).otherwise(F.lit(0.0))
            )

        def purchase_count(days):
            """Count eligible purchases in the trailing window."""
            return F.sum(
                F.when(
                    F.col("IS_ELIGIBLE_PURCHASE")
                    & (
                        F.col("TRANSACTION_DATE")
                        >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), days - 1)
                    ),
                    F.lit(1),
                ).otherwise(F.lit(0))
            )

        feature_aggregates = snapshot_tx.groupBy(
            "CUSTOMER_ID", "SNAPSHOT_DATE"
        ).agg(
            spend_sum(30).alias("SPEND_30D"),
            spend_sum(90).alias("SPEND_90D"),
            spend_sum(180).alias("SPEND_180D"),
            spend_sum(365).alias("SPEND_365D"),
            purchase_count(30).alias("TXN_COUNT_30D"),
            purchase_count(90).alias("TXN_COUNT_90D"),
            purchase_count(180).alias("TXN_COUNT_180D"),
            F.avg(
                F.when(
                    F.col("IS_ELIGIBLE_PURCHASE")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                    F.col("AMOUNT"),
                )
            ).alias("AVG_TXN_AMOUNT_90D"),
            F.max(
                F.when(
                    F.col("IS_ELIGIBLE_PURCHASE")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                    F.col("AMOUNT"),
                )
            ).alias("MAX_TXN_AMOUNT_90D"),
            F.max(
                F.when(F.col("IS_ELIGIBLE_PURCHASE"), F.col("TRANSACTION_DATE"))
            ).alias("LAST_PURCHASE_DATE"),
            F.countDistinct(
                F.when(
                    F.col("IS_ELIGIBLE_PURCHASE")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 179)),
                    F.date_format("TRANSACTION_DATE", "yyyy-MM"),
                )
            ).alias("ACTIVE_MONTHS_LAST_6"),
            F.sum(
                F.when(
                    F.col("IS_ELIGIBLE_PURCHASE")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 179))
                    & (F.col("TRANSACTION_DATE") <= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 90)),
                    F.col("AMOUNT"),
                ).otherwise(F.lit(0.0))
            ).alias("SPEND_PRIOR_90D"),
            F.sum(
                F.when(
                    F.col("IS_COMPLETED_REFUND")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                    F.lit(1),
                ).otherwise(F.lit(0))
            ).alias("REFUND_COUNT_90D"),
            F.sum(
                F.when(
                    F.col("IS_FAILED_ATTEMPT")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                    F.lit(1),
                ).otherwise(F.lit(0))
            ).alias("FAILED_COUNT_90D"),
            F.sum(
                F.when(
                    F.col("IS_REAL_ATTEMPT")
                    & (F.col("TRANSACTION_DATE") >= F.date_sub(F.col("FEATURE_CUTOFF_DATE"), 89)),
                    F.lit(1),
                ).otherwise(F.lit(0))
            ).alias("ATTEMPT_COUNT_90D"),
        )

        feature_base = (
            scoring_customers.select(
                "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE",
                "SIGNUP_DATE", "SEGMENT", "REGION", "AGE_BAND",
                "ACQUISITION_CHANNEL",
            )
            .join(feature_aggregates, ["CUSTOMER_ID", "SNAPSHOT_DATE"], "left")
            .fillna({
                "SPEND_30D": 0.0, "SPEND_90D": 0.0,
                "SPEND_180D": 0.0, "SPEND_365D": 0.0,
                "TXN_COUNT_30D": 0, "TXN_COUNT_90D": 0,
                "TXN_COUNT_180D": 0, "ACTIVE_MONTHS_LAST_6": 0,
                "SPEND_PRIOR_90D": 0.0, "REFUND_COUNT_90D": 0,
                "FAILED_COUNT_90D": 0, "ATTEMPT_COUNT_90D": 0,
            })
            .withColumn(
                "DAYS_SINCE_LAST_PURCHASE",
                F.when(
                    F.col("LAST_PURCHASE_DATE").isNotNull(),
                    F.datediff("FEATURE_CUTOFF_DATE", "LAST_PURCHASE_DATE"),
                ).otherwise(F.lit(None).cast("int")),
            )
            .withColumn(
                "SPEND_TREND_90D",
                (F.col("SPEND_90D") - F.col("SPEND_PRIOR_90D"))
                / (F.col("SPEND_PRIOR_90D") + F.lit(1.0)),
            )
            .withColumn(
                "REFUND_RATE_90D",
                F.when(
                    F.col("TXN_COUNT_90D") > 0,
                    F.col("REFUND_COUNT_90D") / F.col("TXN_COUNT_90D"),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "FAILED_TXN_RATE_90D",
                F.when(
                    F.col("ATTEMPT_COUNT_90D") > 0,
                    F.col("FAILED_COUNT_90D") / F.col("ATTEMPT_COUNT_90D"),
                ).otherwise(F.lit(0.0)),
            )
            .withColumn(
                "TENURE_DAYS",
                F.datediff("FEATURE_CUTOFF_DATE", "SIGNUP_DATE"),
            )
            .drop(
                "LAST_PURCHASE_DATE", "SPEND_PRIOR_90D",
                "REFUND_COUNT_90D", "FAILED_COUNT_90D", "ATTEMPT_COUNT_90D",
            )
        )
        return feature_base.select(*self.FEATURE_COLUMNS)

    # Score customers
    def _score_customers(self, scoring_features):
        """Run inference in Spark workers; never collect the full dataset."""
        missing = set(self.FEATURE_COLUMNS) - set(scoring_features.columns)
        if missing:
            raise ValueError(f"Missing scoring columns: {sorted(missing)}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")

        model_features = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        selected = scoring_features.select(
            "CUSTOMER_ID", "SNAPSHOT_DATE", "FEATURE_CUTOFF_DATE", *model_features
        )

        model_path = str(self.model_path)
        snapshot_date = self.snapshot_date
        forecast_end_date = self.forecast_end_date
        model_run_id = f"customer_90d_spend_random_forest_{snapshot_date.isoformat()}"

        schema = StructType([
            StructField("CUSTOMER_ID", StringType(), False),
            StructField("SNAPSHOT_DATE", DateType(), False),
            StructField("FEATURE_CUTOFF_DATE", DateType(), True),
            StructField("FORECAST_START_DATE", DateType(), False),
            StructField("FORECAST_END_DATE", DateType(), False),
            StructField("PREDICTED_SPEND_90D", DoubleType(), False),
            StructField("MODEL_RUN_ID", StringType(), False),
            StructField("SCORED_AT_UTC", StringType(), False),
        ])

        def predict_partition(batches):
            import joblib
            import numpy as np
            import pandas as pd

            model = joblib.load(model_path)
            for pdf in batches:
                if pdf.empty:
                    continue
                pred = np.maximum(
                    np.asarray(model.predict(pdf[model_features]), dtype="float64"),
                    0.0,
                )
                yield pd.DataFrame({
                    "CUSTOMER_ID": pdf["CUSTOMER_ID"].astype(str),
                    "SNAPSHOT_DATE": pd.to_datetime(pdf["SNAPSHOT_DATE"]).dt.date,
                    "FEATURE_CUTOFF_DATE": pd.to_datetime(
                        pdf["FEATURE_CUTOFF_DATE"]
                    ).dt.date,
                    "FORECAST_START_DATE": snapshot_date,
                    "FORECAST_END_DATE": forecast_end_date,
                    "PREDICTED_SPEND_90D": pred,
                    "MODEL_RUN_ID": model_run_id,
                    "SCORED_AT_UTC": pd.Timestamp.now(tz="UTC").isoformat(),
                })

        partitions = int(os.getenv("SCORING_NUM_PARTITIONS", "0"))
        if partitions > 0:
            selected = selected.repartition(partitions)
        return selected.mapInPandas(predict_partition, schema=schema)

    # Save forecast
    def _save_forecast(self, forecast_results, output_dir=None):
        """Write the forecast as a distributed Parquet dataset."""
        destination = Path(output_dir or self.artifact_dir).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"forecast_{self.snapshot_date.isoformat()}"
        forecast_results.write.mode("overwrite").parquet(str(path))
        return path

    def _validate_forecast(self, forecast, expected_rows=None):
        """Validate forecast output with Spark aggregations."""
        required = {
            "CUSTOMER_ID", "SNAPSHOT_DATE", "FORECAST_START_DATE",
            "FORECAST_END_DATE", "PREDICTED_SPEND_90D",
        }
        missing = required - set(forecast.columns)
        if missing:
            raise ValueError(f"Forecast output is missing columns: {sorted(missing)}")

        stats = forecast.agg(
            F.count("*").alias("rows"),
            F.sum(F.when(F.col("CUSTOMER_ID").isNull(), 1).otherwise(0)).alias("null_ids"),
            F.sum(F.when(F.col("PREDICTED_SPEND_90D").isNull(), 1).otherwise(0)).alias("null_predictions"),
            F.sum(F.when(F.col("PREDICTED_SPEND_90D") < 0, 1).otherwise(0)).alias("negative_predictions"),
            F.sum(F.when(F.col("SNAPSHOT_DATE").isNull(), 1).otherwise(0)).alias("null_snapshot"),
            F.sum(F.when(F.col("FORECAST_START_DATE").isNull(), 1).otherwise(0)).alias("null_start"),
            F.sum(F.when(F.col("FORECAST_END_DATE").isNull(), 1).otherwise(0)).alias("null_end"),
            F.sum(F.when(F.col("SNAPSHOT_DATE") != F.lit(self.snapshot_date), 1).otherwise(0)).alias("wrong_snapshot"),
            F.sum(F.when(F.col("FORECAST_START_DATE") != F.lit(self.forecast_start_date), 1).otherwise(0)).alias("wrong_start"),
            F.sum(F.when(F.col("FORECAST_END_DATE") != F.lit(self.forecast_end_date), 1).otherwise(0)).alias("wrong_end"),
        ).first()

        if not stats["rows"]:
            raise ValueError("Forecast output contains no customer rows.")
        if stats["null_ids"] or stats["null_predictions"]:
            raise ValueError("Forecast output contains null IDs or predictions.")
        if stats["negative_predictions"]:
            raise ValueError("Forecast output contains negative predictions.")
        if stats["null_snapshot"] or stats["null_start"] or stats["null_end"]:
            raise ValueError("Forecast output contains null snapshot or forecast dates.")
        if stats["wrong_snapshot"] or stats["wrong_start"] or stats["wrong_end"]:
            raise ValueError("Forecast output contains dates outside the requested snapshot window.")

        duplicates = (
            forecast.groupBy("CUSTOMER_ID").count()
            .filter(F.col("count") > 1).limit(1).count()
        )
        if duplicates:
            raise ValueError("Forecast output contains duplicate customer IDs.")
        if expected_rows is not None and stats["rows"] != expected_rows:
            raise ValueError(
                f"Forecast row count {stats['rows']:,} does not match "
                f"input row count {expected_rows:,}."
            )
        return stats["rows"]

    # Run the full scoring workflow
    def run(self):
        """Read data, build features, score customers, and save the output."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Saved model not found: {self.model_path}. Run Notebook 5 first."
            )

        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._start_spark()
            customers = self._read_snowflake_table(
                "CUSTOMER_MASTER",
                ["CUSTOMER_ID", "SIGNUP_DATE", "SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL"],
            )
            transactions = self._read_snowflake_table(
                "CUSTOMER_TRANSACTIONS_RAW",
                ["TRANSACTION_ID", "CUSTOMER_ID", "TRANSACTION_DATE", "AMOUNT",
                 "TRANSACTION_TYPE", "TRANSACTION_STATUS"],
            )
            print("Snapshot:", self.snapshot_date)
            print("Feature cutoff:", self.feature_cutoff_date)
            print("Forecast window:", self.forecast_start_date, "to", self.forecast_end_date)
            print("Customers:", f"{customers.count():,}")
            print("Transactions:", f"{transactions.count():,}")

            features = self._build_features(customers, transactions)
            input_rows = features.count()
            print("Scoring feature rows:", f"{input_rows:,}")
            forecast = self._score_customers(features)
            scored_rows = self._validate_forecast(forecast, input_rows)
            output_path = self._save_forecast(forecast)
            print(f"Scored customers: {scored_rows:,}")
            print("Saved forecast dataset:", output_path)
            return output_path
        finally:
            if self.spark is not None:
                self.spark.stop()
                self.spark = None


def run_batch_inference(
    snapshot_date,
    features_path,
    model_path,
    output_dir,
    max_pandas_rows=500_000,
    stop_spark=True,
):
    """Score prepared Parquet features without querying Snowflake."""

    features_path = Path(features_path).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()

    if not features_path.exists():
        raise FileNotFoundError(
            f"Scoring features not found: {features_path}"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    if max_pandas_rows <= 0:
        raise ValueError(
            "--max-pandas-rows must be a positive integer."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    scorer = CustomerSpendScorer(
        snapshot_date=snapshot_date,
        max_pandas_rows=max_pandas_rows,
    )
    scorer.model_path = model_path
    scorer.artifact_dir = output_dir
    scorer.configure_hadoop()

    spark = (
        SparkSession.builder
        .appName("Customer90DaySpend-CLI-BatchInference")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.sql.session.timeZone", "UTC")
        .config(
            "spark.sql.execution.arrow.maxRecordsPerBatch",
            min(
                int(os.getenv("SCORING_ARROW_BATCH_SIZE", "2000")),
                max_pandas_rows,
            ),
        )
        .config("spark.python.worker.reuse", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    scorer.spark = spark

    try:
        # Step 1: Read and validate input features.
        features = spark.read.parquet(str(features_path))

        expected_date = F.to_date(
            F.lit(scorer.snapshot_date.isoformat())
        )

        if (
            features
            .filter(
                F.to_date("SNAPSHOT_DATE").isNull()
                | (F.to_date("SNAPSHOT_DATE") != expected_date)
            )
            .limit(1)
            .count()
        ):
            raise ValueError(
                "Scoring features contain SNAPSHOT_DATE values "
                "different from the requested snapshot date."
            )

        input_rows = features.count()

        if input_rows == 0:
            raise ValueError(
                "Scoring feature input contains no customer rows."
            )

        print(f"Scoring input rows: {input_rows:,}")

        # Step 2: Generate predictions and write them once.
        forecast = scorer._score_customers(features)

        output_path = scorer._save_forecast(
            forecast,
            output_dir=output_dir,
        )

        # Step 3: Read the persisted forecast.
        saved = spark.read.parquet(str(output_path))

        # Step 4: Validate the persisted forecast.
        saved_rows = scorer._validate_forecast(
            saved,
            expected_rows=input_rows,
        )

        if not list(output_path.glob("part-*")):
            raise RuntimeError(
                f"Parquet part files were not created: {output_path}"
            )

        print(f"Scored customers: {saved_rows:,}")
        print(f"Persisted customers: {saved_rows:,}")
        print("Forecast output dataset:", output_path)
        print("Forecast output validation: PASSED")

        return output_path

    finally:
        if stop_spark:
            spark.stop()



def main():
    """Command-line entry point for batch inference."""
    parser = argparse.ArgumentParser(
        description=(
            "Run customer 90-day spend inference using prepared Parquet "
            "features and a saved model. This command does not query Snowflake."
        )
    )
    parser.add_argument("--snapshot-date", required=True)
    parser.add_argument("--features-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-pandas-rows", type=int, default=500_000)
    args = parser.parse_args()

    run_batch_inference(
        snapshot_date=args.snapshot_date,
        features_path=args.features_path,
        model_path=args.model_path,
        output_dir=args.output_dir,
        max_pandas_rows=args.max_pandas_rows,
    )


if __name__ == "__main__":
    main()
