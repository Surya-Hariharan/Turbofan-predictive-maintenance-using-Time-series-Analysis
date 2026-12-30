"""Metrics for RUL predictions. Errors are predicted minus true RUL."""

from __future__ import annotations

import numpy as np

EARLY_SCALE = 13.0
LATE_SCALE = 10.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA's asymmetric C-MAPSS score, summed over engines. Lower is better.

    A late prediction (RUL too high) costs more than an equally early one. A
    perfect prediction scores 0 and the score is never negative.
    """
    error = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.expm1(np.where(error < 0, -error / EARLY_SCALE, error / LATE_SCALE)).sum())


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R² and NASA score."""
    error = y_pred - y_true
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1 - np.sum(error**2) / np.sum((y_true - np.mean(y_true)) ** 2)),
        "nasa": nasa_score(y_true, y_pred),
    }
