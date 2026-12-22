
"""
modelling.py

PySpark-based data preparation and distributed inference,
with Scikit-learn Random Forest training and Joblib serialization.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import sys
import types

# Compatibility for packages that still import distutils.version.
try:
    import distutils.version  # noqa: F401
except ModuleNotFoundError:
    from packaging.version import Version

    distutils_module = types.ModuleType("distutils")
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
    distutils_module.version = version_module
    sys.modules["distutils"] = distutils_module
    sys.modules["distutils.version"] = version_module

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DateType,
    DoubleType,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

RANDOM_STATE = 42
TARGET_COL = "TARGET_SPEND_90D"
SPLIT_COL = "SPLIT"

# Maximum number of training rows transferred to the driver.
# Tune only after measuring driver memory and training duration.
MAX_SKLEARN_TRAIN_ROWS = 250_000

# Number of rows processed by each Pandas inference batch.
INFERENCE_BATCH_SIZE = 10_000

NUMERIC_FEATURES = [
    "SPEND_30D",
    "SPEND_90D",
    "SPEND_180D",
    "SPEND_365D",
    "TXN_COUNT_30D",
    "TXN_COUNT_90D",
    "TXN_COUNT_180D",
    "AVG_TXN_AMOUNT_90D",
    "MAX_TXN_AMOUNT_90D",
    "DAYS_SINCE_LAST_PURCHASE",
    "ACTIVE_MONTHS_LAST_6",
    "SPEND_TREND_90D",
    "REFUND_RATE_90D",
    "FAILED_TXN_RATE_90D",
    "TENURE_DAYS",
]

CATEGORICAL_FEATURES = [
    "SEGMENT",
    "REGION",
    "AGE_BAND",
    "ACQUISITION_CHANNEL",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

IDENTIFIER_COLUMNS = [
    "CUSTOMER_ID",
    "SNAPSHOT_DATE",
]


class CustomerSpendModel:
    """Train and score customer spend using Spark and Scikit-learn."""

    def __init__(
        self,
        output_dir="artifacts/customer_90d_spend",
        max_train_rows=MAX_SKLEARN_TRAIN_ROWS,
        inference_batch_size=INFERENCE_BATCH_SIZE,
    ):
        self.output_dir = Path(output_dir)
        self.max_train_rows = int(max_train_rows)
        self.inference_batch_size = int(inference_batch_size)

        if self.max_train_rows <= 0:
            raise ValueError("max_train_rows must be greater than zero.")
        if self.inference_batch_size <= 0:
            raise ValueError("inference_batch_size must be greater than zero.")

        self.pipeline = None
        self.spark = None
        self.model_path = None

    # -----------------------------------------------------
    # Input validation
    # -----------------------------------------------------

    def validate_columns(self, training_data, scoring_features):
        required_training = {
            *IDENTIFIER_COLUMNS,
            SPLIT_COL,
            TARGET_COL,
            *MODEL_FEATURES,
        }

        required_scoring = {
            *IDENTIFIER_COLUMNS,
            *MODEL_FEATURES,
        }

        missing_train = required_training - set(training_data.columns)
        missing_score = required_scoring - set(scoring_features.columns)

        if missing_train:
            raise ValueError(
                f"Training data is missing: {sorted(missing_train)}"
            )

        if missing_score:
            raise ValueError(
                f"Scoring data is missing: {sorted(missing_score)}"
            )

        splits = {
            row[SPLIT_COL]
            for row in (
                training_data
                .select(SPLIT_COL)
                .distinct()
                .collect()
            )
        }

        if splits != {"TRAIN", "TEST"}:
            raise ValueError(
                f"Expected TRAIN and TEST only; found: {sorted(splits)}"
            )

        if TARGET_COL in scoring_features.columns:
            raise ValueError(
                "Scoring features must not contain the target."
            )

        invalid_targets = (
            training_data
            .filter(
                F.col(TARGET_COL).isNull()
                | F.isnan(F.col(TARGET_COL).cast("double"))
                | (F.col(TARGET_COL) < 0)
            )
            .limit(1)
            .count()
        )

        if invalid_targets:
            raise ValueError(
                "Training target contains null, NaN or negative values."
            )

        print("Model input validation passed.")

    # -----------------------------------------------------
    # Spark-side counts and deterministic training sample
    # -----------------------------------------------------

    def collect_splits(self, training_data):
        """
        Keep the complete TEST set in Spark.

        Only a deterministic, bounded TRAIN sample is collected
        for Scikit-learn fitting.
        """

        train_spark = (
            training_data
            .filter(F.col(SPLIT_COL) == "TRAIN")
            .select(
                *IDENTIFIER_COLUMNS,
                *MODEL_FEATURES,
                TARGET_COL,
            )
        )

        test_spark = (
            training_data
            .filter(F.col(SPLIT_COL) == "TEST")
            .select(
                *IDENTIFIER_COLUMNS,
                *MODEL_FEATURES,
                TARGET_COL,
                "SPEND_90D",
            )
        )

        counts = (
            training_data
            .groupBy(SPLIT_COL)
            .count()
            .collect()
        )

        split_counts = {
            row[SPLIT_COL]: int(row["count"])
            for row in counts
        }

        train_count = split_counts.get("TRAIN", 0)
        test_count = split_counts.get("TEST", 0)

        if train_count == 0 or test_count == 0:
            raise ValueError(
                f"TRAIN and TEST must be non-empty: "
                f"{train_count}, {test_count}"
            )

        sample_count = min(train_count, self.max_train_rows)

        if train_count > sample_count:
            # Stable hash ordering gives a repeatable sample with an exact cap.
            # This introduces a distributed sort when sampling is required;
            # benchmark this step during the large-scale optimization phase.
            sampled_train = (
                train_spark
                .withColumn(
                    "_SAMPLE_HASH",
                    F.xxhash64(
                        F.col("CUSTOMER_ID"),
                        F.col("SNAPSHOT_DATE"),
                    ),
                )
                .orderBy(F.col("_SAMPLE_HASH").asc())
                .limit(sample_count)
                .drop("_SAMPLE_HASH")
            )
        else:
            sampled_train = train_spark

        actual_sample_count = sample_count

        print(f"Full TRAIN rows: {train_count:,}")
        print(f"Scikit-learn training sample: {actual_sample_count:,}")
        print(f"Full TEST rows retained in Spark: {test_count:,}")

        train_pd = (
            sampled_train
            .select(*MODEL_FEATURES, TARGET_COL)
            .toPandas()
        )

        # Validate target after conversion as a final safety check.
        train_pd[TARGET_COL] = pd.to_numeric(
            train_pd[TARGET_COL],
            errors="coerce",
        )

        if (
            train_pd[TARGET_COL].isna().any()
            or (train_pd[TARGET_COL] < 0).any()
        ):
            raise ValueError("Invalid training target values.")

        return (
            train_pd,
            test_spark,
            train_count,
            test_count,
            actual_sample_count,
        )

    # -----------------------------------------------------
    # Scikit-learn preprocessing and model
    # -----------------------------------------------------

    def build_pipeline(self):
        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            )
        except TypeError:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=True,
            )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    SimpleImputer(strategy="median"),
                    NUMERIC_FEATURES,
                ),
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="most_frequent"
                                ),
                            ),
                            (
                                "onehot",
                                encoder,
                            ),
                        ]
                    ),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )

        regressor = RandomForestRegressor(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=5,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", regressor),
            ]
        )

        return self.pipeline

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    @staticmethod
    def calculate_metrics(actual, predicted):
        actual = np.asarray(actual, dtype="float64")
        predicted = np.maximum(
            np.asarray(predicted, dtype="float64"),
            0.0,
        )

        if actual.shape != predicted.shape:
            raise ValueError("Actual and predicted arrays must have equal shapes.")
        if actual.size == 0:
            raise ValueError("Cannot calculate metrics for empty arrays.")
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ValueError("Actual and predicted values must be finite.")

        denominator = np.abs(actual).sum()

        return {
            "MAE": float(
                mean_absolute_error(actual, predicted)
            ),
            "RMSE": float(
                np.sqrt(mean_squared_error(actual, predicted))
            ),
            "R2": float(
                r2_score(actual, predicted)
            ),
            "WAPE": float(
                np.abs(actual - predicted).sum() / denominator
            ) if denominator > 0 else np.nan,
        }

    def train_and_evaluate(self, train_pd):
        """Fit the original Scikit-learn pipeline."""

        X_train = train_pd[MODEL_FEATURES]
        y_train = train_pd[TARGET_COL].astype("float64")

        self.build_pipeline()

        print("Starting Scikit-learn Random Forest training...")

        self.pipeline.fit(X_train, y_train)

        print("Scikit-learn training completed.")

    # -----------------------------------------------------
    # Distributed Spark inference
    # -----------------------------------------------------

    def predict_spark(
        self,
        input_df,
        prediction_output_col,
        include_target=False,
    ):
        """
        Apply the Joblib model to Spark partitions in Pandas batches.

        The complete input DataFrame is never collected to the driver.
        Each worker loads the serialized model for its partition.
        """

        from pyspark import StorageLevel

        model_path = str(self.model_path)
        feature_columns = MODEL_FEATURES
        identifier_columns = IDENTIFIER_COLUMNS
        batch_size = self.inference_batch_size

        fields = [
            StructField("CUSTOMER_ID", StringType(), True),
            StructField("SNAPSHOT_DATE", DateType(), True),
        ]

        if include_target:
            fields.append(
                StructField("ACTUAL_SPEND_90D", DoubleType(), True)
            )

        if prediction_output_col == "PREDICTED_SPEND_90D":
            fields.extend(
                [
                    StructField(
                        "BASELINE_PREDICTED_SPEND_90D",
                        DoubleType(),
                        True,
                    ),
                    StructField(
                        "PREDICTED_SPEND_90D",
                        DoubleType(),
                        True,
                    ),
                ]
            )
        else:
            fields.extend(
                [
                    StructField(
                        "FORECAST_START_DATE",
                        DateType(),
                        True,
                    ),
                    StructField(
                        "FORECAST_END_DATE",
                        DateType(),
                        True,
                    ),
                    StructField(
                        "PREDICTED_SPEND_90D",
                        DoubleType(),
                        True,
                    ),
                ]
            )

        output_schema = StructType(fields)

        if include_target:
            selected_columns = (
                identifier_columns
                + feature_columns
                + [TARGET_COL]
            )
        else:
            selected_columns = (
                identifier_columns + feature_columns
            )

        selected = input_df.select(*selected_columns)

        def predict_batches(iterator):
            import joblib
            import numpy as np
            import pandas as pd

            model = joblib.load(model_path)

            for pdf in iterator:
                if pdf.empty:
                    continue

                X = pdf[feature_columns]
                predicted = np.maximum(
                    model.predict(X),
                    0.0,
                )

                result = pd.DataFrame(
                    {
                        "CUSTOMER_ID": pdf["CUSTOMER_ID"].astype(str),
                        "SNAPSHOT_DATE": pd.to_datetime(
                            pdf["SNAPSHOT_DATE"]
                        ).dt.date,
                    }
                )

                if include_target:
                    result["ACTUAL_SPEND_90D"] = (
                        pdf[TARGET_COL].astype("float64")
                    )

                    result["BASELINE_PREDICTED_SPEND_90D"] = (
                        pd.to_numeric(
                            pdf["SPEND_90D"],
                            errors="coerce",
                        )
                        .fillna(0.0)
                        .clip(lower=0.0)
                    )

                    result["PREDICTED_SPEND_90D"] = predicted

                else:
                    result["FORECAST_START_DATE"] = pd.to_datetime(
                        pdf["SNAPSHOT_DATE"]
                    ).dt.date

                    result["FORECAST_END_DATE"] = (
                        pd.to_datetime(pdf["SNAPSHOT_DATE"])
                        + pd.Timedelta(days=89)
                    ).dt.date

                    result["PREDICTED_SPEND_90D"] = predicted

                yield result

        # Spark's Arrow batch size controls the incoming Pandas batch.
        self.spark.conf.set(
            "spark.sql.execution.arrow.maxRecordsPerBatch",
            str(batch_size),
        )

        # Preserve upstream partitioning; a fixed coalesce(8) can
        # unnecessarily bottleneck larger scoring workloads.
        return (
            selected
            .mapInPandas(
                predict_batches,
                schema=output_schema,
            )
            .persist(StorageLevel.DISK_ONLY)
        )

    # -----------------------------------------------------
    # Distributed evaluation
    # -----------------------------------------------------

    @staticmethod
    def calculate_spark_metrics(
        predictions,
        actual_col,
        predicted_col,
    ):
        """Aggregate regression metrics without collecting predictions."""

        data = (
            predictions
            .withColumn(
                "_ERROR",
                F.col(actual_col) - F.col(predicted_col),
            )
        )

        summary = data.agg(
            F.count("*").alias("ROWS"),
            F.avg(F.abs("_ERROR")).alias("MAE"),
            F.avg(F.pow("_ERROR", 2)).alias("MSE"),
            F.sum(F.abs("_ERROR")).alias("ABS_ERROR_SUM"),
            F.sum(F.abs(F.col(actual_col))).alias("ABS_ACTUAL_SUM"),
            F.avg(F.col(actual_col)).alias("MEAN_ACTUAL"),
        ).first()

        # R2 = 1 - SSE / SST
        variance = (
            data
            .agg(
                F.sum(
                    F.pow(
                        F.col(actual_col)
                        - F.lit(summary["MEAN_ACTUAL"]),
                        2,
                    )
                ).alias("SST")
            )
            .first()["SST"]
        )

        sse = float(
            data.agg(
                F.sum(F.pow("_ERROR", 2)).alias("SSE")
            ).first()["SSE"]
        )

        sst = float(variance or 0.0)
        abs_actual = float(summary["ABS_ACTUAL_SUM"] or 0.0)

        return {
            "ROWS": int(summary["ROWS"]),
            "MAE": float(summary["MAE"] or 0.0),
            "RMSE": float((summary["MSE"] or 0.0) ** 0.5),
            "R2": 1.0 - sse / sst if sst > 0 else float("nan"),
            "WAPE": (
                float(summary["ABS_ERROR_SUM"]) / abs_actual
                if abs_actual > 0
                else float("nan")
            ),
        }

    def train_and_evaluate_spark(self, test_spark):
        """Evaluate full TEST data through distributed inference."""

        test_predictions = self.predict_spark(
            test_spark,
            prediction_output_col="PREDICTED_SPEND_90D",
            include_target=True,
        )

        model_metrics = self.calculate_spark_metrics(
            test_predictions,
            "ACTUAL_SPEND_90D",
            "PREDICTED_SPEND_90D",
        )

        baseline_metrics = self.calculate_spark_metrics(
            test_predictions,
            "ACTUAL_SPEND_90D",
            "BASELINE_PREDICTED_SPEND_90D",
        )

        metrics = pd.DataFrame(
            [
                baseline_metrics,
                model_metrics,
            ],
            index=[
                "Baseline: prior 90-day spend",
                "Random Forest",
            ],
        )

        return metrics, test_predictions

    # -----------------------------------------------------
    # Scoring
    # -----------------------------------------------------

    def score_customers(self, scoring_features):
        """Score all customers using distributed Spark inference."""

        return self.predict_spark(
            scoring_features,
            prediction_output_col="FORECAST",
            include_target=False,
        )

    # -----------------------------------------------------
    # Save model and output datasets
    # -----------------------------------------------------

    def save_outputs(
        self,
        metrics,
        test_results,
        forecast_results,
        train_count,
        test_count,
        sampled_train_count,
    ):
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model_path = (
            self.output_dir
            / "customer_90d_spend_model.joblib"
        )

        metrics_path = self.output_dir / "model_metrics.csv"
        test_path = self.output_dir / "test_predictions"
        forecast_path = self.output_dir / "forecast_2026-12-01"
        metadata_path = self.output_dir / "model_metadata.json"

        # Preserve the requested Joblib model format.
        joblib.dump(
            self.pipeline,
            self.model_path,
            compress=3,
        )

        metrics.rename_axis("MODEL").to_csv(metrics_path)

        # Distributed outputs are stored as Parquet.
        test_results.write.mode("overwrite").parquet(
            str(test_path)
        )

        forecast_results.write.mode("overwrite").parquet(
            str(forecast_path)
        )

        metadata = {
            "model_name": "customer_90d_spend_random_forest",
            "artifact_format": "joblib",
            "trained_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "target": TARGET_COL,
            "features": MODEL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "train_rows_available": int(train_count),
            "train_rows_used": int(sampled_train_count),
            "test_rows_evaluated": int(test_count),
            "training_split": "TRAIN",
            "evaluation_split": "TEST",
            "training_sampling": (
                "Deterministic xxhash64 ordering by customer/snapshot"
            ),
            "random_state": RANDOM_STATE,
            "max_train_rows": self.max_train_rows,
            "inference_batch_size": self.inference_batch_size,
            "n_estimators": 300,
            "max_depth": 16,
            "min_samples_leaf": 5,
            "max_features": 1.0,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        }

        with open(
            metadata_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(metadata, file, indent=2)

        # Verify that the serialized artifact loads successfully.
        loaded_model = joblib.load(self.model_path)

        if not hasattr(loaded_model, "predict"):
            raise RuntimeError(
                "Saved Joblib artifact does not expose predict()."
            )

        print(f"Saved Joblib model: {self.model_path.resolve()}")
        print(f"Saved metrics: {metrics_path.resolve()}")
        print(f"Saved test predictions: {test_path.resolve()}")
        print(f"Saved forecasts: {forecast_path.resolve()}")

    # -----------------------------------------------------
    # Main workflow
    # -----------------------------------------------------

    def run(self, training_data, scoring_features):
        self.spark = training_data.sparkSession

        self.validate_columns(
            training_data,
            scoring_features,
        )

        (
            train_pd,
            test_spark,
            train_count,
            test_count,
            sampled_train_count,
        ) = self.collect_splits(training_data)

        self.train_and_evaluate(train_pd)

        # Persist the Joblib model before distributing inference.
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = (
            self.output_dir
            / "customer_90d_spend_model.joblib"
        )

        joblib.dump(
            self.pipeline,
            self.model_path,
            compress=3,
        )

        metrics, test_results = self.train_and_evaluate_spark(
            test_spark
        )

        forecast_results = self.score_customers(
            scoring_features
        )

        print("\nMODEL EVALUATION")
        print(metrics)

        print(f"\nFull TRAIN rows: {train_count:,}")
        print(f"TRAIN rows used: {sampled_train_count:,}")
        print(f"TEST rows evaluated: {test_count:,}")
        print(
            "Scoring rows:",
            f"{forecast_results.count():,}",
        )

        self.save_outputs(
            metrics,
            test_results,
            forecast_results,
            train_count,
            test_count,
            sampled_train_count,
        )

        return metrics, test_results, forecast_results


def run_modelling(training_data, scoring_features):
    """Public entry point retained for main.py."""

    model = CustomerSpendModel()
    return model.run(training_data, scoring_features)