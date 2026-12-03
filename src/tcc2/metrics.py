from __future__ import annotations

import numpy as np


def _paired_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("y_true and y_pred must contain only finite values")
    return true, pred


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return MSE, RMSE and MAE as plain floats."""
    true, pred = _paired_arrays(y_true, y_pred)
    err = pred - true
    mse = float(np.mean(err ** 2))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
    }


def qlike(y_true_var, y_pred_var, floor: float = 1e-12) -> tuple[float, int]:
    """Mean QLIKE on variance scale plus count of predictions floored for positivity."""
    if floor <= 0:
        raise ValueError("floor must be strictly positive")
    true, pred = _paired_arrays(y_true_var, y_pred_var)
    if (true <= 0).any():
        raise ValueError("true variance must be strictly positive for QLIKE")
    floor_mask = pred < floor
    safe_pred = pred.copy()
    safe_pred[floor_mask] = floor
    ratio = true / safe_pred
    loss = ratio - np.log(ratio) - 1.0
    return float(np.mean(loss)), int(floor_mask.sum())


def qlike_losses(y_true_var, y_pred_var, floor: float = 1e-12) -> tuple[np.ndarray, int]:
    """Observation-level QLIKE losses for predictive-comparison tests."""
    if floor <= 0:
        raise ValueError("floor must be strictly positive")
    true, pred = _paired_arrays(y_true_var, y_pred_var)
    if (true <= 0).any():
        raise ValueError("true variance must be strictly positive for QLIKE")
    floor_mask = pred < floor
    safe_pred = pred.copy()
    safe_pred[floor_mask] = floor
    ratio = true / safe_pred
    return ratio - np.log(ratio) - 1.0, int(floor_mask.sum())


def volatility_metrics(y_true_var, y_pred_var) -> dict[str, float]:
    """MSE/RMSE/MAE after converting variance to realized-volatility scale."""
    true, pred = _paired_arrays(y_true_var, y_pred_var)
    if (true < 0).any() or (pred < 0).any():
        raise ValueError("variance inputs must be non-negative for volatility metrics")
    return regression_metrics(np.sqrt(true), np.sqrt(pred))
