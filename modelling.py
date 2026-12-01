"""
modelling.py

Trains and evaluates a 90-day customer spending model, scores new customer
features, and saves the model and its outputs.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import sys
import types

# Compatibility shim for libraries that still import distutils.version.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Model settings
RANDOM_STATE = 42
TARGET_COL = "TARGET_SPEND_90D"
SPLIT_COL = "SPLIT"
MAX_PANDAS_ROWS = 500_000

NUMERIC_FEATURES = [
    "SPEND_30D", "SPEND_90D", "SPEND_180D", "SPEND_365D",
    "TXN_COUNT_30D", "TXN_COUNT_90D", "TXN_COUNT_180D",
    "AVG_TXN_AMOUNT_90D", "MAX_TXN_AMOUNT_90D",
    "DAYS_SINCE_LAST_PURCHASE", "ACTIVE_MONTHS_LAST_6",
    "SPEND_TREND_90D", "REFUND_RATE_90D", "FAILED_TXN_RATE_90D",
    "TENURE_DAYS",
]
CATEGORICAL_FEATURES = ["SEGMENT", "REGION", "AGE_BAND", "ACQUISITION_CHANNEL"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
IDENTIFIER_COLUMNS = ["CUSTOMER_ID", "SNAPSHOT_DATE"]


class CustomerSpendModel:
    """Train, evaluate, score, and save the customer spending model."""

    def __init__(self, output_dir="artifacts/customer_90d_spend"):
        self.output_dir = Path(output_dir)
        self.pipeline = None

    # Check that upstream feature DataFrames contain the expected columns.
    def validate_columns(self, training_data, scoring_features):
        required_training = {
            *IDENTIFIER_COLUMNS, SPLIT_COL, TARGET_COL, *MODEL_FEATURES
        }
        required_scoring = {*IDENTIFIER_COLUMNS, *MODEL_FEATURES}

        missing_train = required_training - set(training_data.columns)
        missing_score = required_scoring - set(scoring_features.columns)

        if missing_train:
            raise ValueError(f"Training data is missing: {sorted(missing_train)}")
        if missing_score:
            raise ValueError(f"Scoring data is missing: {sorted(missing_score)}")

        splits = {
            row[SPLIT_COL]
            for row in training_data.select(SPLIT_COL).distinct().collect()
        }
        if splits != {"TRAIN", "TEST"}:
            raise ValueError(f"Expected TRAIN and TEST only; found: {sorted(splits)}")

    # Collect only required columns after checking the size limit.
    def collect_splits(self, training_data):
        train_spark = training_data.filter("SPLIT = 'TRAIN'")
        test_spark = training_data.filter("SPLIT = 'TEST'")
        train_count, test_count = train_spark.count(), test_spark.count()

        if not train_count or not test_count:
            raise ValueError(f"TRAIN and TEST must be non-empty: {train_count}, {test_count}")
        if train_count + test_count > MAX_PANDAS_ROWS:
            raise MemoryError(
                f"Collecting {train_count + test_count:,} rows exceeds the "
                f"{MAX_PANDAS_ROWS:,}-row limit."
            )

        train_pd = train_spark.select(*MODEL_FEATURES, TARGET_COL).toPandas()
        test_pd = test_spark.select(
            *IDENTIFIER_COLUMNS, *MODEL_FEATURES, TARGET_COL
        ).toPandas()

        for name, frame in [("TRAIN", train_pd), ("TEST", test_pd)]:
            frame[TARGET_COL] = pd.to_numeric(frame[TARGET_COL], errors="coerce")
            if frame[TARGET_COL].isna().any() or (frame[TARGET_COL] < 0).any():
                raise ValueError(f"{name} target must contain valid non-negative values.")

        return train_pd, test_pd, train_count, test_count

    # Build imputers, category encoding, and the Random Forest model.
    def build_pipeline(self):
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
                ("categorical", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", encoder),
                ]), CATEGORICAL_FEATURES),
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
        self.pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ])
        return self.pipeline

    # Calculate regression metrics for model or baseline predictions.
    @staticmethod
    def calculate_metrics(actual, predicted):
        actual = np.asarray(actual, dtype="float64")
        predicted = np.maximum(np.asarray(predicted, dtype="float64"), 0.0)
        denominator = np.abs(actual).sum()

        return {
            "MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": float(r2_score(actual, predicted)),
            "WAPE": float(np.abs(actual - predicted).sum() / denominator)
            if denominator > 0 else np.nan,
        }

    # Fit on TRAIN and evaluate once on TEST against prior 90-day spend.
    def train_and_evaluate(self, train_pd, test_pd):
        X_train = train_pd[MODEL_FEATURES].copy()
        y_train = train_pd[TARGET_COL].astype("float64")
        X_test = test_pd[MODEL_FEATURES].copy()
        y_test = test_pd[TARGET_COL].astype("float64")

        self.build_pipeline()
        self.pipeline.fit(X_train, y_train)

        predictions = np.maximum(self.pipeline.predict(X_test), 0.0)
        baseline = np.maximum(
            pd.to_numeric(test_pd["SPEND_90D"], errors="coerce")
            .fillna(0).to_numpy(dtype="float64"),
            0.0,
        )

        metrics = pd.DataFrame(
            [
                self.calculate_metrics(y_test, baseline),
                self.calculate_metrics(y_test, predictions),
            ],
            index=["Baseline: prior 90-day spend", "Random Forest"],
        )

        test_results = test_pd[IDENTIFIER_COLUMNS].copy()
        test_results["ACTUAL_SPEND_90D"] = y_test.to_numpy()
        test_results["BASELINE_PREDICTED_SPEND_90D"] = baseline
        test_results["PREDICTED_SPEND_90D"] = predictions
        return metrics, test_results

    # Predict 90-day spend for the current scoring feature set.
    def score_customers(self, scoring_features):
        row_count = scoring_features.count()
        if row_count > MAX_PANDAS_ROWS:
            raise MemoryError(
                f"Scoring rows {row_count:,} exceed the {MAX_PANDAS_ROWS:,}-row limit."
            )

        scoring_pd = scoring_features.select(
            *IDENTIFIER_COLUMNS, *MODEL_FEATURES
        ).toPandas()
        predictions = np.maximum(
            self.pipeline.predict(scoring_pd[MODEL_FEATURES].copy()), 0.0
        )

        results = scoring_pd[IDENTIFIER_COLUMNS].copy()
        results["FORECAST_START_DATE"] = pd.Timestamp("2026-12-01")
        results["FORECAST_END_DATE"] = pd.Timestamp("2027-02-28")
        results["PREDICTED_SPEND_90D"] = predictions
        return results

    # Save the fitted pipeline, metrics, predictions, forecast, and metadata.
    def save_outputs(
        self, metrics, test_results, forecast_results, test_features,
        train_count, test_count
    ):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.output_dir / "customer_90d_spend_model.joblib"
        metrics_path = self.output_dir / "model_metrics.csv"
        test_path = self.output_dir / "test_predictions.csv"
        forecast_path = self.output_dir / "forecast_2026-12-01.csv"
        metadata_path = self.output_dir / "model_metadata.json"

        joblib.dump(self.pipeline, model_path)
        metrics.rename_axis("MODEL").to_csv(metrics_path)
        test_results.to_csv(test_path, index=False)
        forecast_results.to_csv(forecast_path, index=False)

        metadata = {
            "model_name": "customer_90d_spend_random_forest",
            "artifact_format": "joblib",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "target": TARGET_COL,
            "features": MODEL_FEATURES,
            "train_rows": int(train_count),
            "test_rows": int(test_count),
            "training_split": "TRAIN",
            "evaluation_split": "TEST",
            "validation_split_used": False,
            "random_state": RANDOM_STATE,
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        }
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, default=str)

        # Confirm that the saved model produces the same TEST predictions.
        loaded_model = joblib.load(model_path)
        saved_predictions = np.maximum(loaded_model.predict(test_features), 0.0)
        assert np.allclose(
            test_results["PREDICTED_SPEND_90D"].to_numpy(), saved_predictions
        )

        print(f"Saved model and outputs to: {self.output_dir.resolve()}")

    # Run the complete modelling workflow from the Step 4 Spark outputs.
    def run(self, training_data, scoring_features):
        self.validate_columns(training_data, scoring_features)
        train_pd, test_pd, train_count, test_count = self.collect_splits(training_data)
        metrics, test_results = self.train_and_evaluate(train_pd, test_pd)
        forecast_results = self.score_customers(scoring_features)

        print(f"TRAIN rows: {train_count:,} | TEST rows: {test_count:,}")
        print(metrics)
        print(f"Scored rows: {len(forecast_results):,}")
        self.save_outputs(
            metrics, test_results, forecast_results,
            test_pd[MODEL_FEATURES].copy(), train_count, test_count
        )
        return metrics, test_results, forecast_results


# Simple function for calling the workflow from main.py.
def run_modelling(training_data, scoring_features):
    model = CustomerSpendModel()
    return model.run(training_data, scoring_features)
