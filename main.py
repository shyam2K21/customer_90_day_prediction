from pathlib import Path
import tempfile
import time
from datetime import datetime

from openpyxl import Workbook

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
TIME_LOG_DIR = PROJECT_ROOT / "time_logs"

SCORING_SNAPSHOT_DATE = "2026-12-01"

CUSTOMER_TABLE = "CUSTOMER_MASTER"
TRANSACTION_TABLE = "CUSTOMER_TRANSACTIONS_RAW"

execution_timings = []


def timed_call(module_name, function, *args, **kwargs):
    start_datetime = datetime.now()
    start_time = time.perf_counter()

    result = function(*args, **kwargs)

    end_time = time.perf_counter()
    end_datetime = datetime.now()

    execution_timings.append({
        "module": module_name,
        "start": start_datetime,
        "end": end_datetime,
        "seconds": end_time - start_time,
    })

    return result


def save_execution_report(generator):
    TIME_LOG_DIR.mkdir(parents=True, exist_ok=True)

    completed_at = datetime.now()
    filename = f"execution_{completed_at.strftime('%Y%m%d_%H%M%S')}_mainpy.xlsx"
    file_path = TIME_LOG_DIR / filename

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Execution Times"

    sheet.append(["Module", "Start Time", "End Time", "Execution Time (seconds)"])

    for item in execution_timings:
        sheet.append([
            item["module"],
            item["start"].strftime("%Y-%m-%d %H:%M:%S"),
            item["end"].strftime("%Y-%m-%d %H:%M:%S"),
            round(item["seconds"], 2),
        ])

    total_seconds = sum(item["seconds"] for item in execution_timings)
    sheet.append(["TOTAL", "", "", round(total_seconds, 2)])

    config = workbook.create_sheet("Configuration")
    config.append(["Data Generator Parameter", "Value"])
    config.append(["n_customers", getattr(generator, "n_customers", "Not available")])
    config.append(["n_transactions", getattr(generator, "n_transactions", "Not available")])
    config.append(["n_batches", getattr(generator, "n_batches", "Not available")])
    config.append(["seed", getattr(generator, "seed", "Not available")])

    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        for column in worksheet.columns:
            width = max(len(str(cell.value or "")) for cell in column) + 3
            worksheet.column_dimensions[column[0].column_letter].width = width

    workbook.save(file_path)

    print("\nExecution time summary")
    for item in execution_timings:
        print(f"{item['module']}: {item['seconds']:.2f} seconds")
    print(f"Total: {total_seconds:.2f} seconds")
    print(f"Excel report: {file_path}")


def get_snowflake_row_counts():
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
    extractor = None
    generator = None

    try:
        generator = DataGenerator(output_dir=RAW_DIR)
        expected_counts = {
            "customers": generator.n_customers,
            "transactions": generator.n_transactions,
        }

        print("\nExpected data counts from DataGenerator:")
        print(f"Customers:    {expected_counts['customers']:,}")
        print(f"Transactions: {expected_counts['transactions']:,}")

        print("\nChecking existing Snowflake table counts...")
        actual_counts = get_snowflake_row_counts()

        refresh_required = (
            actual_counts is None or actual_counts != expected_counts
        )

        if refresh_required:
            print("\nSnowflake counts do not match the current generation settings.")
            print("Starting data generation and Snowflake ingestion...")

            timed_call("Data Generation", generator.generate_and_save)
            print("Data generation completed.")

            timed_call("Data Ingestion", DataIngestion().run)
            print("Snowflake ingestion completed.")

        else:
            print("\nSnowflake counts match the current generation settings.")
            print("Skipping data generation and ingestion.")

        print("\nStarting Snowflake extraction...")
        extractor = DataExtraction()
        customers_spark, transactions_spark = timed_call(
            "Data Extraction", extractor.run
        )

        print("Customers:", f"{customers_spark.count():,}")
        print("Transactions:", f"{transactions_spark.count():,}")

        print("\nStarting feature engineering...")
        feature_engineer = FeatureEngineer(
            spark=customers_spark.sparkSession,
            customers=customers_spark,
            transactions=transactions_spark,
        )
        snapshot_features, training_data, scoring_features = timed_call(
            "Feature Engineering", feature_engineer.run
        )
        print("Feature engineering completed.")

        print("\nStarting model training and evaluation...")
        model_metrics, test_results, forecast_results = timed_call(
            "Modelling",
            run_modelling,
            training_data=training_data,
            scoring_features=scoring_features,
        )
        print("Model training and evaluation completed.")

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Trained model artifact not found: {MODEL_PATH}"
            )

        print("\nStarting independent batch scoring...")
        with tempfile.TemporaryDirectory(
            prefix="customer_spend_scoring_"
        ) as temp_dir:
            scoring_features_path = Path(temp_dir) / "scoring_features"
            scoring_features.write.mode("overwrite").parquet(
                str(scoring_features_path)
            )

            batch_forecast_path = timed_call(
                "Batch Scoring",
                run_batch_inference,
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
        if extractor is not None:
            extractor.close()

        save_execution_report(generator)


if __name__ == "__main__":
    results = main()
