"""Evaluation metrics and analysis modules for CMAPSS RUL prediction.

Provides:
- Regression metrics (RMSE, MAE)
- NASA asymmetric scoring function
- Model comparison utilities
- Residual analysis for diagnostics
- ACF/PACF analysis for time-series validation

Note: Stationarity tests and structural break detection are in src.analysis
(stationarity.py, structural_breaks.py) but can be imported via analysis module.
"""

from src.evaluation.metrics import mae, rmse
from src.evaluation.model_comparison import (
    compare_models,
    ranking_table,
)
from src.evaluation.nasa_score import nasa_score
from src.evaluation.residual_analysis import (
    residual_analysis,
    standardized_residuals,
)

__all__ = [
    "mae",
    "rmse",
    "nasa_score",
    "compare_models",
    "ranking_table",
    "residual_analysis",
    "standardized_residuals",
]
