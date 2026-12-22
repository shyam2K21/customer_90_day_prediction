"""
main.py

Runs the Customer 90-Day Spend Forecasting pipeline.

Data refresh decision:
- If both Snowflake table row counts match the current DataGenerator settings,
  reuse existing Snowflake data and start from extraction.
- If either count differs, regenerate local data and reload both Snowflake
  tables before continuing.
"""

from pathlib import Path
import tempfile

from data_generation import DataGenerator
from data_ingestion import DataIngestion
from data_extraction import DataExtraction
from feature_engineering import FeatureEngineer
from modelling import run_modelling
from scoring import run_batch_inference


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "customer_90d_spend"
MODEL_PATH = ARTIFACT_DIR / "customer_90d_spend_model.joblib"

SCORING_SNAPSHOT_DATE = "2026-12-01"

CUSTOMER_TABLE = "CUSTOMER_MASTER"
TRANSACTION_TABLE = "CUSTOMER_TRANSACTIONS_RAW"


def get_snowflake_row_counts():
    """
    Return the current Snowflake row counts for both source tables.

    Return None if either table is absent. Connection/authentication/SQL errors
    otherwise propagate instead of silently triggering a destructive reload.
    """
    ingestion = DataIngestion()

    try:
        ingestion.connect()

        ingestion.cursor.execute(
            """
            SELECT COUNT(*)
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_SCHEMA = CURRENT_SCHEMA()
              AND TABLE_NAME IN (%s, %s)
            """,
            (CUSTOMER_TABLE, TRANSACTION_TABLE),
        )
        existing_table_count = ingestion.cursor.fetchone()[0]

        if existing_table_count != 2:
            print(
                "One or both source tables are missing from the current "
                "Snowflake schema."
            )
            return None

        ingestion.cursor.execute(f"SELECT COUNT(*) FROM {CUSTOMER_TABLE}")
        customer_count = ingestion.cursor.fetchone()[0]

        ingestion.cursor.execute(f"SELECT COUNT(*) FROM {TRANSACTION_TABLE}")
        transaction_count = ingestion.cursor.fetchone()[0]

        return {
            "customers": customer_count,
            "transactions": transaction_count,
        }

    finally:
        ingestion.close()


def main():
    """Run the pipeline, refreshing Snowflake data only when counts differ."""
    extractor = None

    try:
        # Step 1: Read expected counts from the current DataGenerator settings.
        generator = DataGenerator(output_dir=RAW_DIR)
        expected_counts = {
            "customers": generator.n_customers,
            "transactions": generator.n_transactions,
        }

        print("\nExpected data counts from DataGenerator:")
        print(f"Customers:    {expected_counts['customers']:,}")
        print(f"Transactions: {expected_counts['transactions']:,}")

        # Step 2: Compare expected counts with Snowflake.
        print("\nChecking existing Snowflake table counts...")
        actual_counts = get_snowflake_row_counts()

        refresh_required = (
            actual_counts is None or actual_counts != expected_counts
        )

        if refresh_required:
            print("\nSnowflake counts do not match the current generation settings.")
            print("Starting data generation and Snowflake ingestion...")

            generator.generate_and_save()
            print("Data generation completed.")

            # DataIngestion.run() replaces the existing target tables.
            DataIngestion().run()
            print("Snowflake ingestion completed.")
        else:
            print("\nSnowflake counts match the current generation settings.")
            print("Skipping data generation and ingestion.")

        # Step 3: Extract data from Snowflake into Spark.
        print("\nStarting Snowflake extraction...")
        extractor = DataExtraction()
        customers_spark, transactions_spark = extractor.run()

        print("Customers:", f"{customers_spark.count():,}")
        print("Transactions:", f"{transactions_spark.count():,}")

        # Step 4: Feature engineering.
        print("\nStarting feature engineering...")
        feature_engineer = FeatureEngineer(
            spark=customers_spark.sparkSession,
            customers=customers_spark,
            transactions=transactions_spark,
        )
        snapshot_features, training_data, scoring_features = (
            feature_engineer.run()
        )
        print("Feature engineering completed.")

        # Step 5: Model training and evaluation.
        print("\nStarting model training and evaluation...")
        model_metrics, test_results, forecast_results = run_modelling(
            training_data=training_data,
            scoring_features=scoring_features,
        )
        print("Model training and evaluation completed.")

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Trained model artifact not found: {MODEL_PATH}"
            )

        # Step 6: Independent batch scoring using prepared features.
        print("\nStarting independent batch scoring...")
        with tempfile.TemporaryDirectory(
            prefix="customer_spend_scoring_"
        ) as temp_dir:
            scoring_features_path = Path(temp_dir) / "scoring_features"
            scoring_features.write.mode("overwrite").parquet(
                str(scoring_features_path)
            )

            batch_forecast_path = run_batch_inference(
                snapshot_date=SCORING_SNAPSHOT_DATE,
                features_path=scoring_features_path,
                model_path=MODEL_PATH,
                output_dir=ARTIFACT_DIR / "batch_scoring",
                stop_spark=False,
            )

        print("Independent batch scoring completed.")
        print("Batch forecast:", batch_forecast_path)

        return {
            "data_refresh_performed": refresh_required,
            "expected_counts": expected_counts,
            "existing_snowflake_counts": actual_counts,
            "snapshot_features": snapshot_features,
            "training_data": training_data,
            "scoring_features": scoring_features,
            "model_metrics": model_metrics,
            "test_results": test_results,
            "forecast_results": forecast_results,
            "batch_forecast_path": batch_forecast_path,
        }

    finally:
        # Extraction owns the Spark session used by the pipeline.
        if extractor is not None:
            extractor.close()


if __name__ == "__main__":
    results = main()
