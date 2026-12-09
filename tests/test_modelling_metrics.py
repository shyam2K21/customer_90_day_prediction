import numpy as np

from modelling import CustomerSpendModel


def test_metrics_are_calculated_for_predictions():
    metrics = CustomerSpendModel.calculate_metrics(
        actual=[100, 200, 300],
        predicted=[110, 190, 330],
    )

    assert set(metrics) == {"MAE", "RMSE", "R2", "WAPE"}
    assert np.isclose(metrics["MAE"], 50 / 3)
    assert np.isclose(metrics["RMSE"], np.sqrt(1100 / 3))
    assert np.isclose(metrics["WAPE"], 50 / 600)


def test_metrics_clip_negative_predictions_to_zero():
    metrics = CustomerSpendModel.calculate_metrics(
        actual=[100, 200],
        predicted=[-50, 200],
    )

    assert metrics["MAE"] == 50.0
    assert np.isclose(metrics["WAPE"], 1 / 3)


def test_wape_is_nan_when_actual_total_is_zero():
    metrics = CustomerSpendModel.calculate_metrics(
        actual=[0, 0],
        predicted=[0, 10],
    )

    assert np.isnan(metrics["WAPE"])
