import numpy as np
import pytest

from tcc2.metrics import qlike, regression_metrics, volatility_metrics


def test_regression_metrics_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    metrics = regression_metrics(y_true, y_pred)
    assert np.isclose(metrics['mse'], 4/3)
    assert np.isclose(metrics['rmse'], np.sqrt(4/3))
    assert np.isclose(metrics['mae'], 2/3)


def test_qlike_matches_hand_calculation_and_perfect_forecast_is_zero():
    true = np.array([2.0, 4.0])
    pred = np.array([1.0, 2.0])
    value, floor_count = qlike(true, pred)
    assert np.isclose(value, 1.0 - np.log(2.0))
    assert floor_count == 0

    perfect, perfect_floor_count = qlike(true, true)
    assert np.isclose(perfect, 0.0)
    assert perfect_floor_count == 0


def test_qlike_floors_nonpositive_predictions_and_audits_count():
    value, floor_count = qlike(
        np.array([1.0, 1.0, 2.0]),
        np.array([0.0, -1.0, 2.0]),
        floor=1e-12,
    )
    assert np.isfinite(value)
    assert floor_count == 2


def test_qlike_rejects_nonpositive_true_variance():
    with pytest.raises(ValueError, match='true variance'):
        qlike(np.array([1.0, 0.0]), np.array([1.0, 1.0]))


def test_volatility_metrics_operate_on_sqrt_variance_scale():
    metrics = volatility_metrics(
        np.array([1.0, 4.0, 9.0]),
        np.array([1.0, 4.0, 25.0]),
    )
    assert np.isclose(metrics['mse'], 4/3)
    assert np.isclose(metrics['rmse'], np.sqrt(4/3))
    assert np.isclose(metrics['mae'], 2/3)
