
"""
Airflow DAG: Customer 90-day spend forecasting POC.

Raw synthetic data is generated locally and ingested into Snowflake.
Extracted data, feature datasets, model artifacts, and batch forecasts
are exchanged through S3.

Temporary local directories are used only while each task is executing.
"""

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# Make project-root modules accessible during DAG parsing.
PROJECT_DIR = Path("/opt/airflow/project")

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

from s3_storage import (
    get_base_prefix,
    build_s3_uri,
    upload_directory,
    download_directory,
    download_file,
)


RAW_DIR = PROJECT_DIR / "data" / "raw"

SNAPSHOT_DATE = "2026-12-01"


def s3_run_prefix(context):
    """Return an isolated S3 prefix for this Airflow DAG run."""
    dag_run = context.get("dag_run")
    run_id = dag_run.run_id if dag_run else "manual"

    safe_run_id = "".join(
        c if c.isalnum() or c in "-_." else "_"
        for c in run_id
    )

    return (
        f"{get_base_prefix()}/"
        f"customer_90d_spend_forecast/{safe_run_id}"
    )


def prepare_project_environment():
    """Prepare project imports, working directory, and environment."""
    project = str(PROJECT_DIR)

    if project not in sys.path:
        sys.path.insert(0, project)

    os.chdir(PROJECT_DIR)

    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env", override=False)

    RAW_DIR.mkdir(parents=True, exist_ok=True)


def create_spark(app_name):
    """Create a Spark session for a task that needs Spark."""
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    return spark


# ---------------------------------------------------------
# TASK 1: Generate synthetic data locally
# ---------------------------------------------------------

def generate_data():
    prepare_project_environment()

    from data_generation import DataGenerator

    generator = DataGenerator(output_dir=RAW_DIR)
    generator.generate_and_save()

    print("Synthetic data generated locally.")
    print(f"Raw data directory: {RAW_DIR}")


# ---------------------------------------------------------
# TASK 2: Ingest local raw data into Snowflake
# ---------------------------------------------------------

def ingest_to_snowflake():
    prepare_project_environment()

    from data_ingestion import DataIngestion

    DataIngestion().run()

    print("Local raw data ingested into Snowflake.")


# ---------------------------------------------------------
# TASK 3: Extract Snowflake data and upload to S3
# ---------------------------------------------------------

def extract_from_snowflake(**context):
    prepare_project_environment()

    from airflow_data_extraction import AirflowDataExtraction

    run_prefix = s3_run_prefix(context)

    with tempfile.TemporaryDirectory(
        prefix="customer_spend_extract_"
    ) as temp_dir:

        extracted_dir = Path(temp_dir) / "extracted"

        extractor = AirflowDataExtraction()

        try:
            customers, transactions = extractor.run()

            customers.write.mode("overwrite").parquet(
                str(extracted_dir / "customers")
            )

            transactions.write.mode("overwrite").parquet(
                str(extracted_dir / "transactions")
            )

            print("Snowflake extraction completed.")

            upload_directory(
                extracted_dir,
                f"{run_prefix}/extracted",
            )

            print("Extracted datasets uploaded to S3.")

        finally:
            extractor.close()


# ---------------------------------------------------------
# TASK 4: Download extracted data, engineer features,
#         and upload feature datasets to S3
# ---------------------------------------------------------

def engineer_features(**context):
    prepare_project_environment()

    run_prefix = s3_run_prefix(context)

    with tempfile.TemporaryDirectory(
        prefix="customer_spend_features_"
    ) as temp_dir:

        temp_root = Path(temp_dir)
        extracted_dir = temp_root / "extracted"
        features_dir = temp_root / "features"

        features_dir.mkdir(parents=True, exist_ok=True)

        # Download extracted Snowflake datasets from S3.
        download_directory(
            f"{run_prefix}/extracted",
            extracted_dir,
        )

        spark = create_spark(
            "Airflow-Customer90Day-FeatureEngineering"
        )

        try:
            from feature_engineering import FeatureEngineer

            customers = spark.read.parquet(
                str(extracted_dir / "customers")
            )

            transactions = spark.read.parquet(
                str(extracted_dir / "transactions")
            )

            engineer = FeatureEngineer(
                spark,
                customers,
                transactions,
            )

            (
                snapshot_features,
                training_data,
                scoring_features,
            ) = engineer.run()

            snapshot_features.write.mode("overwrite").parquet(
                str(features_dir / "snapshot_features")
            )

            training_data.write.mode("overwrite").parquet(
                str(features_dir / "training_data")
            )

            scoring_features.write.mode("overwrite").parquet(
                str(features_dir / "scoring_features")
            )

            print("Feature engineering completed.")

            # Upload all feature datasets to S3.
            upload_directory(
                features_dir,
                f"{run_prefix}/features",
            )

            print("Feature datasets uploaded to S3.")

        finally:
            spark.stop()


# ---------------------------------------------------------
# TASK 5: Download features, train model,
#         and upload model artifacts to S3
# ---------------------------------------------------------

def train_model(**context):
    prepare_project_environment()

    run_prefix = s3_run_prefix(context)

    with tempfile.TemporaryDirectory(
        prefix="customer_spend_training_"
    ) as temp_dir:

        temp_root = Path(temp_dir)
        features_dir = temp_root / "features"
        model_dir = temp_root / "model"

        model_dir.mkdir(parents=True, exist_ok=True)

        # Download feature datasets from S3.
        download_directory(
            f"{run_prefix}/features",
            features_dir,
        )

        spark = create_spark(
            "Airflow-Customer90Day-ModelTraining"
        )

        try:
            from modelling import CustomerSpendModel

            training_data = spark.read.parquet(
                str(features_dir / "training_data")
            )

            scoring_features = spark.read.parquet(
                str(features_dir / "scoring_features")
            )

            # Existing model training logic remains unchanged.
            model = CustomerSpendModel(
                output_dir=str(model_dir)
            )

            metrics, test_results, forecast_results = model.run(
                training_data,
                scoring_features,
            )

            print("Model training and evaluation completed.")
            print(metrics)
            print(f"Test prediction rows: {len(test_results):,}")
            print(
                f"Development forecast rows: "
                f"{len(forecast_results):,}"
            )

            # Upload model and all model outputs to S3.
            upload_directory(
                model_dir,
                f"{run_prefix}/model",
            )

            print("Model artifacts uploaded to S3.")

        finally:
            spark.stop()


# ---------------------------------------------------------
# TASK 6: Independent batch scoring using S3 features
#         and S3 model; no Snowflake query
# ---------------------------------------------------------

def run_batch_scoring(**context):
    prepare_project_environment()

    run_prefix = s3_run_prefix(context)

    with tempfile.TemporaryDirectory(
        prefix="customer_spend_batch_scoring_"
    ) as temp_dir:

        temp_root = Path(temp_dir)
        features_dir = temp_root / "features"
        model_dir = temp_root / "model"
        batch_scoring_dir = temp_root / "batch_scoring"

        model_dir.mkdir(parents=True, exist_ok=True)
        batch_scoring_dir.mkdir(parents=True, exist_ok=True)

        # Download scoring features from S3.
        download_directory(
            f"{run_prefix}/features/scoring_features",
            features_dir,
        )

        # Download the trained model from S3.
        model_path = (
            model_dir / "customer_90d_spend_model.joblib"
        )

        download_file(
            build_s3_uri(
                f"{run_prefix}/model/"
                "customer_90d_spend_model.joblib"
            ),
            model_path,
        )

        spark = create_spark(
            "Airflow-Customer90Day-BatchScoring"
        )

        try:
            from scoring import CustomerSpendScorer

            scoring_features = spark.read.parquet(
                str(features_dir)
            )

            # Reuse the existing scoring implementation.
            # Do not call scorer.run(), because that reads Snowflake.
            scorer = CustomerSpendScorer(
                snapshot_date=SNAPSHOT_DATE
            )

            scorer.model_path = model_path
            scorer.artifact_dir = batch_scoring_dir

            results = scorer._score_customers(
                scoring_features
            )

            output_path = scorer._save_forecast(results)

            print(
                f"Independent batch scoring completed: "
                f"{len(results):,} rows"
            )

            print(f"Batch forecast saved: {output_path}")

            # Upload independent batch forecast to S3.
            upload_directory(
                batch_scoring_dir,
                f"{run_prefix}/batch_scoring",
            )

            print("Batch-scoring output uploaded to S3.")

        finally:
            spark.stop()


# ---------------------------------------------------------
# DAG DEFINITION
# ---------------------------------------------------------

with DAG(
    dag_id="customer_90d_spend_forecast",
    description=(
        "Generate, ingest, extract, engineer, train, "
        "and independently batch-score customer spend data."
    ),
    start_date=datetime(2026, 12, 4),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=[
        "customer-spend",
        "pyspark",
        "snowflake",
        "s3",
        "ml-poc",
    ],
) as dag:

    task_generate = PythonOperator(
        task_id="generate_synthetic_data",
        python_callable=generate_data,
    )

    task_ingest = PythonOperator(
        task_id="ingest_data_to_snowflake",
        python_callable=ingest_to_snowflake,
    )

    task_extract = PythonOperator(
        task_id="extract_data_from_snowflake",
        python_callable=extract_from_snowflake,
    )

    task_features = PythonOperator(
        task_id="build_features_and_targets",
        python_callable=engineer_features,
    )

    task_train = PythonOperator(
        task_id="train_and_evaluate_model",
        python_callable=train_model,
    )

    task_score = PythonOperator(
        task_id="independent_batch_scoring",
        python_callable=run_batch_scoring,
    )

    (
        task_generate
        >> task_ingest
        >> task_extract
        >> task_features
        >> task_train
        >> task_score
    )