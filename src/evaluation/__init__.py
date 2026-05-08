"""Evaluation utilities for CMAPSS RUL prediction.

Exports stable metric utilities plus compatibility wrappers used by existing
pipeline code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import mae, rmse
from src.evaluation.model_comparison import build_comparison_table, rank_models
from src.evaluation.nasa_score import nasa_score
from src.evaluation.residual_analysis import check_residual_assumptions, compute_residuals


def compare_models(results_dict: dict[str, dict]) -> pd.DataFrame:
    """Backward-compatible alias for model comparison table creation."""
    return build_comparison_table(results_dict)


def ranking_table(table: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for model ranking."""
    return rank_models(table)


def standardized_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute z-scored residuals from predictions."""
    residuals = compute_residuals(y_true, y_pred)
    std = float(np.std(residuals))
    if std == 0.0:
        return np.zeros_like(residuals, dtype=float)
    return (residuals - np.mean(residuals)) / std


def residual_analysis(y_true: np.ndarray, y_pred: np.ndarray, significance: float = 0.05) -> dict:
    """Run residual diagnostics and return assumptions test results."""
    residuals = compute_residuals(y_true, y_pred)
    return check_residual_assumptions(residuals, significance=significance)


__all__ = [
    "mae",
    "rmse",
    "nasa_score",
    "compare_models",
    "ranking_table",
    "residual_analysis",
    "standardized_residuals",
    "build_comparison_table",
    "rank_models",
]
