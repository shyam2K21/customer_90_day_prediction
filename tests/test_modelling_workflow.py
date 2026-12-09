import json
import numpy as np
import pandas as pd
import pytest
import modelling
from modelling import CustomerSpendModel, MODEL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COL


def make_frame(n=12):
    data = {col: np.arange(n, dtype=float) + i + 1 for i, col in enumerate(NUMERIC_FEATURES)}
    data.update({col: (["A", "B"] * (n // 2) + (["A"] if n % 2 else [])) for col in CATEGORICAL_FEATURES})
    data[TARGET_COL] = np.arange(n, dtype=float) * 10 + 5
    data["CUSTOMER_ID"] = [f"C{i:03}" for i in range(n)]
    data["SNAPSHOT_DATE"] = pd.to_datetime(["2026-01-01"] * n)
    data["SPLIT"] = ["TRAIN"] * (n - 4) + ["TEST"] * 4
    return pd.DataFrame(data)


def test_build_pipeline_returns_sklearn_pipeline():
    pipeline = CustomerSpendModel().build_pipeline()
    assert hasattr(pipeline, "fit") and hasattr(pipeline, "predict")
    assert pipeline.named_steps["regressor"].random_state == modelling.RANDOM_STATE


def test_calculate_metrics_returns_expected_keys_and_clips_negative_predictions():
    result = CustomerSpendModel.calculate_metrics([10, 20], [-5, 25])
    assert set(result) == {"MAE", "RMSE", "R2", "WAPE"}
    assert result["MAE"] == pytest.approx(7.5)
    assert result["WAPE"] == pytest.approx(0.5)


def test_calculate_metrics_zero_actual_returns_nan_wape():
    assert np.isnan(CustomerSpendModel.calculate_metrics([0, 0], [1, 2])["WAPE"])


def test_validate_columns_accepts_expected_train_test_splits():
    class Selection:
        def distinct(self): return self
        def collect(self): return [{"SPLIT": "TRAIN"}, {"SPLIT": "TEST"}]
    class Frame:
        columns = list(make_frame().columns)
        def select(self, *_): return Selection()
    scoring = type("Scoring", (), {"columns": ["CUSTOMER_ID", "SNAPSHOT_DATE", *MODEL_FEATURES]})()
    CustomerSpendModel().validate_columns(Frame(), scoring)


def test_validate_columns_rejects_missing_scoring_column():
    class Selection:
        def distinct(self): return self
        def collect(self): return [{"SPLIT": "TRAIN"}, {"SPLIT": "TEST"}]
    class Frame:
        columns = list(make_frame().columns)
        def select(self, *_): return Selection()
    scoring = type("Scoring", (), {"columns": ["CUSTOMER_ID", "SNAPSHOT_DATE"]})()
    with pytest.raises(ValueError, match="Scoring data is missing"):
        CustomerSpendModel().validate_columns(Frame(), scoring)


def test_train_and_evaluate_fits_model_and_returns_test_outputs():
    frame = make_frame()
    metrics, results = CustomerSpendModel().train_and_evaluate(frame.iloc[:-4].copy(), frame.iloc[-4:].copy())
    assert len(results) == 4
    assert "PREDICTED_SPEND_90D" in results
    assert list(metrics.index) == ["Baseline: prior 90-day spend", "Random Forest"]


def test_save_outputs_writes_artifacts_and_metadata(tmp_path):
    frame = make_frame()
    train, test = frame.iloc[:-4].copy(), frame.iloc[-4:].copy()
    model = CustomerSpendModel(output_dir=tmp_path)
    metrics, results = model.train_and_evaluate(train, test)
    forecast = pd.DataFrame({"CUSTOMER_ID": ["C999"], "PREDICTED_SPEND_90D": [12.0]})
    model.save_outputs(metrics, results, forecast, test[MODEL_FEATURES].copy(), len(train), len(test))
    names = ["customer_90d_spend_model.joblib", "model_metrics.csv", "test_predictions.csv", "forecast_2026-12-01.csv", "model_metadata.json"]
    assert all((tmp_path / name).exists() for name in names)
    metadata = json.loads((tmp_path / "model_metadata.json").read_text())
    assert metadata["train_rows"] == len(train) and metadata["test_rows"] == len(test)
    assert metadata["training_split"] == "TRAIN"
