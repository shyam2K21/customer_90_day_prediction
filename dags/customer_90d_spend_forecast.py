"""
Airflow DAG: Customer 90-day spend forecasting POC.

Runs the existing project modules as six separate tasks. Large datasets
are exchanged through Parquet files on the shared project volume, not XCom.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator


PROJECT_DIR = Path("/opt/airflow/project")
RAW_DIR = PROJECT_DIR / "data" / "raw"
INTERMEDIATE_DIR = PROJECT_DIR / "artifacts" / "airflow_intermediate"
EXTRACTED_DIR = INTERMEDIATE_DIR / "extracted"
FEATURES_DIR = INTERMEDIATE_DIR / "features"
MODEL_DIR = PROJECT_DIR / "artifacts" / "customer_90d_spend"
BATCH_SCORING_DIR = MODEL_DIR / "batch_scoring"

SNAPSHOT_DATE = "2026-12-01"


def prepare_project_environment():
    """Make project modules, paths, and .env available to each task."""
    project = str(PROJECT_DIR)
    if project not in sys.path:
        sys.path.insert(0, project)

    os.chdir(PROJECT_DIR)

    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env", override=False)

    for directory in (
        RAW_DIR,
        EXTRACTED_DIR,
        FEATURES_DIR,
        MODEL_DIR,
        BATCH_SCORING_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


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


def generate_data():
    prepare_project_environment()
    from data_generation import DataGenerator

    generator = DataGenerator(output_dir=RAW_DIR)
    generator.generate_and_save()


def ingest_to_snowflake():
    prepare_project_environment()
    from data_ingestion import DataIngestion

    DataIngestion().run()


def extract_from_snowflake():
    prepare_project_environment()
    from airflow_data_extraction import AirflowDataExtraction

    extractor = AirflowDataExtraction()
    try:
        customers, transactions = extractor.run()

        customers.write.mode("overwrite").parquet(str(EXTRACTED_DIR / "customers"))
        transactions.write.mode("overwrite").parquet(str(EXTRACTED_DIR / "transactions"))

        print("Extracted customer and transaction Parquet datasets.")
    finally:
        # DataExtraction.run() currently stops Spark on errors but not on success.
        extractor.close()


def engineer_features():
    prepare_project_environment()
    spark = create_spark("Airflow-Customer90Day-FeatureEngineering")

    try:
        from feature_engineering import FeatureEngineer

        customers = spark.read.parquet(str(EXTRACTED_DIR / "customers"))
        transactions = spark.read.parquet(str(EXTRACTED_DIR / "transactions"))

        engineer = FeatureEngineer(spark, customers, transactions)
        snapshot_features, training_data, scoring_features = engineer.run()

        snapshot_features.write.mode("overwrite").parquet(
            str(FEATURES_DIR / "snapshot_features")
        )
        training_data.write.mode("overwrite").parquet(
            str(FEATURES_DIR / "training_data")
        )
        scoring_features.write.mode("overwrite").parquet(
            str(FEATURES_DIR / "scoring_features")
        )
        print("Feature engineering outputs saved as Parquet.")
    finally:
        spark.stop()


def train_model():
    prepare_project_environment()
    spark = create_spark("Airflow-Customer90Day-ModelTraining")

    try:
        from modelling import CustomerSpendModel

        training_data = spark.read.parquet(str(FEATURES_DIR / "training_data"))
        scoring_features = spark.read.parquet(str(FEATURES_DIR / "scoring_features"))

        model = CustomerSpendModel(output_dir=str(MODEL_DIR))
        metrics, test_results, forecast_results = model.run(
            training_data,
            scoring_features,
        )

        print("Model training and evaluation completed.")
        print(metrics)
        print(f"Test prediction rows: {len(test_results):,}")
        print(f"Development forecast rows: {len(forecast_results):,}")
    finally:
        spark.stop()


def run_batch_scoring():
    prepare_project_environment()
    from scoring import CustomerSpendScorer

    scorer = CustomerSpendScorer(snapshot_date=SNAPSHOT_DATE)

    # Keep the trained model in the shared model directory, but save this
    # independent batch-scoring output separately from modelling.py's forecast.
    scorer.model_path = MODEL_DIR / "customer_90d_spend_model.joblib"
    scorer.artifact_dir = BATCH_SCORING_DIR

    try:
        results = scorer.run()
        print(f"Independent batch scoring completed: {len(results):,} rows")
        print(f"Batch forecast saved under: {BATCH_SCORING_DIR}")
    finally:
        if scorer.spark is not None:
            scorer.spark.stop()
            scorer.spark = None


with DAG(
    dag_id="customer_90d_spend_forecast",
    description="Generate, ingest, extract, engineer, train, and batch-score customer spend data.",
    start_date=datetime(2026, 12, 4),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["customer-spend", "pyspark", "snowflake", "ml-poc"],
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
