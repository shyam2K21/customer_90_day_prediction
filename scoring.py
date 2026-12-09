"""
scoring.py

Builds customer features for a selected snapshot date, loads the saved
Random Forest model, predicts 90-day spend, and saves the forecast as CSV.
"""

import argparse
import os
import sys
import types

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
        self.snapshot_date = date.fromisoformat(snapshot_date)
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
        self.jdbc_url, self.connection_properties = self._get_connection_properties()
        self.spark = (
            SparkSession.builder
            .appName("Customer90DaySpend-BatchScoring")
            .config("spark.jars.packages", "net.snowflake:snowflake-jdbc:3.24.0")
            .config("spark.sql.session.timeZone", "UTC")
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
                (F.col("TRANSACTION_TYPE") == "REFUND")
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
        """Load the saved pipeline and predict non-negative spend."""
        missing = set(self.FEATURE_COLUMNS) - set(scoring_features.columns)
        if missing:
            raise ValueError(f"Missing scoring columns: {sorted(missing)}")

        row_count = scoring_features.count()
        if row_count > self.max_pandas_rows:
            raise MemoryError(
                f"{row_count:,} rows exceed configured Pandas cap "
                f"{self.max_pandas_rows:,}."
            )

        scoring_pd = scoring_features.select(
            *self.IDENTIFIER_COLUMNS,
            *self.NUMERIC_FEATURES,
            *self.CATEGORICAL_FEATURES,
        ).toPandas()

        model = joblib.load(self.model_path)
        predictions = np.maximum(
            model.predict(scoring_pd[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]),
            0.0,
        )

        results = scoring_pd[self.IDENTIFIER_COLUMNS].copy()
        results["FEATURE_CUTOFF_DATE"] = pd.Timestamp(self.feature_cutoff_date)
        results["FORECAST_START_DATE"] = pd.Timestamp(self.forecast_start_date)
        results["FORECAST_END_DATE"] = pd.Timestamp(self.forecast_end_date)
        results["PREDICTED_SPEND_90D"] = predictions
        results["MODEL_RUN_ID"] = (
            f"customer_90d_spend_random_forest_{self.snapshot_date.isoformat()}"
        )
        results["SCORED_AT_UTC"] = pd.Timestamp.now(tz="UTC")

        assert len(results) == row_count, "Output row count does not match scoring input."
        assert results["CUSTOMER_ID"].is_unique, "Expected one forecast per customer."
        assert (results["PREDICTED_SPEND_90D"] >= 0).all(), "Negative forecast found."
        return results

    # Save forecast
    def _save_forecast(self, forecast_results):
        """Write the scored customer forecasts to a dated CSV file."""
        output_path = (
            self.artifact_dir / f"forecast_{self.snapshot_date.isoformat()}.csv"
        )
        forecast_results.to_csv(output_path, index=False)
        return output_path

    # Run the full scoring workflow
    def run(self):
        """Read data, build features, score customers, and save the output."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Saved model not found: {self.model_path}. Run Notebook 5 first."
            )

        self.artifact_dir.mkdir(parents=True, exist_ok=True)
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

        scoring_features = self._build_features(customers, transactions)
        print("Scoring feature rows:", f"{scoring_features.count():,}")

        forecast_results = self._score_customers(scoring_features)
        output_path = self._save_forecast(forecast_results)

        print("Scored customers:", f"{len(forecast_results):,}")
        print("Saved forecast:", output_path)
        print("Predicted spend total:", round(float(forecast_results["PREDICTED_SPEND_90D"].sum()), 2))

        self.spark.stop()
        return forecast_results

def run_batch_inference(
    snapshot_date,
    features_path,
    model_path,
    output_dir,
    max_pandas_rows=500_000,
):
    """Score a prepared Parquet feature set without querying Snowflake."""
    features_path = Path(features_path).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()

    if not features_path.exists():
        raise FileNotFoundError(f"Scoring features not found: {features_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    scorer = CustomerSpendScorer(
        snapshot_date=snapshot_date,
        max_pandas_rows=max_pandas_rows,
    )
    scorer.model_path = model_path
    scorer.artifact_dir = output_dir

    spark = (
        SparkSession.builder
        .appName("Customer90DaySpend-CLI-BatchInference")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        scoring_features = spark.read.parquet(str(features_path))
        forecast = scorer._score_customers(scoring_features)
        output_path = scorer._save_forecast(forecast)

        # Validate the saved artifact as well as the in-memory result.
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Forecast output was not created: {output_path}")

        saved_forecast = pd.read_csv(output_path)
        required_output_columns = {
            "CUSTOMER_ID",
            "PREDICTED_SPEND_90D",
            "FORECAST_START_DATE",
            "FORECAST_END_DATE",
        }
        missing_output_columns = required_output_columns - set(saved_forecast.columns)
        if missing_output_columns:
            raise ValueError(
                f"Forecast output is missing columns: {sorted(missing_output_columns)}"
            )
        if saved_forecast.empty:
            raise ValueError("Forecast output contains no customer rows.")
        if saved_forecast["CUSTOMER_ID"].duplicated().any():
            raise ValueError("Forecast output contains duplicate customer IDs.")
        if saved_forecast["PREDICTED_SPEND_90D"].isna().any():
            raise ValueError("Forecast output contains null predictions.")
        if (saved_forecast["PREDICTED_SPEND_90D"] < 0).any():
            raise ValueError("Forecast output contains negative predictions.")

        print(f"Scored customers: {len(saved_forecast):,}")
        print(f"Forecast output: {output_path}")
        print("Forecast output validation: PASSED")
        return output_path
    finally:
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
