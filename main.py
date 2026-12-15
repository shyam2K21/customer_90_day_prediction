"""
main.py

Loads or generates customer and transaction data, moves it through Snowflake,
builds customer features, trains and evaluates the spending model, and runs
batch scoring with the saved model.
"""

from pathlib import Path

import pandas as pd

from data_generation import DataGenerator
from data_ingestion import DataIngestion
from data_extraction import DataExtraction
from feature_engineering import FeatureEngineer
from modelling import run_modelling
from scoring import CustomerSpendScorer


# Keep generated files inside the project folder.
PROJECT_ROOT = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CUSTOMER_FILE = RAW_DIR / "CUSTOMER_MASTER.parquet"
TRANSACTION_FILE = RAW_DIR / "CUSTOMER_TRANSACTIONS_RAW.parquet"

# Set the snapshot date for the batch scoring run.
SCORING_SNAPSHOT_DATE = "2026-12-01"


# -------------------- Load existing data --------------------
def load_data():
    """Read the saved customer and transaction Parquet files."""
    customers = pd.read_parquet(CUSTOMER_FILE)
    transactions = pd.read_parquet(TRANSACTION_FILE)
    print("Loaded existing data.")
    return customers, transactions


# -------------------- Run the complete pipeline --------------------
def main():
    """Run data preparation, feature engineering, modelling, and scoring."""

    # Step 1: Load saved data or generate it if either file is missing.
    if CUSTOMER_FILE.exists() and TRANSACTION_FILE.exists():
        customers, transactions = load_data()
    else:
        print("Saved data not found. Generating data now.")
        generator = DataGenerator(output_dir=RAW_DIR)
        customers, transactions = generator.generate_and_save()

    print(f"Customers: {len(customers):,}")
    print(f"Transactions: {len(transactions):,}")

    # Step 2: Load the data into Snowflake.
    print("\nStarting Snowflake ingestion...")
    DataIngestion().run()
    print("Snowflake ingestion completed.")

    # Step 3: Extract the Snowflake tables into Spark DataFrames.
    print("\nStarting Snowflake data extraction...")
    customers_spark, transactions_spark = DataExtraction().run()
    print("Data extraction completed successfully.")
    print("Customers Spark DataFrame:", customers_spark.count())
    print("Transactions Spark DataFrame:", transactions_spark.count())

    # Step 4: Build customer snapshot features, training labels, and scoring data.
    print("\nStarting feature engineering...")
    feature_engineer = FeatureEngineer(
        spark=customers_spark.sparkSession,
        customers=customers_spark,
        transactions=transactions_spark,
    )
    snapshot_features, training_data, scoring_features = feature_engineer.run()
    print("Feature engineering completed successfully.")

    # Step 5: Train on TRAIN, evaluate on TEST, and score current customers.
    print("\nStarting model training and testing...")
    model_metrics, test_results, forecast_results = run_modelling(
        training_data=training_data,
        scoring_features=scoring_features,
    )
    print("Model training and testing completed successfully.")

    # Step 6: Run repeatable batch scoring with the saved model.
    print("\nStarting batch scoring...")
    scorer = CustomerSpendScorer(SCORING_SNAPSHOT_DATE)
    batch_forecast_results = scorer.run()
    print("Batch scoring completed successfully.")
    # All Results return with this
    return (
        customers_spark,
        transactions_spark,
        snapshot_features,
        training_data,
        scoring_features,
        model_metrics,
        test_results,
        forecast_results,
        batch_forecast_results,
    )


if __name__ == "__main__":
    (
        customers_spark,
        transactions_spark,
        snapshot_features,
        training_data,
        scoring_features,
        model_metrics,
        test_results,
        forecast_results,
        batch_forecast_results,
    ) = main()