"""
Time Series Analysis (TSA) models for RUL forecasting.

This module provides classical and advanced time series models:
- GARCH: Conditional volatility modeling via GARCH(p,q)
- SARIMAX: Seasonal ARIMA with exogenous variables
- ARMA: Classical autoregressive moving-average models
- VAR: Vector autoregression for multivariate forecasting
- Regime Switching: TAR (Threshold AR) and STAR (Smooth TAR)
"""

from src.models.tsa.arma_models import ARMAResult
from src.models.tsa.garch_model import (
    ARCHLMResult,
    GARCHDiagnostics,
    GARCHForecast,
    GARCHForecaster,
    arch_lm_test,
    diagnose_garch_fit,
)
from src.models.tsa.regime_switching import (
    STARResult,
    TARResult,
)
from src.models.tsa.sarimax_model import (
    ARIMAResult,
    SARIMAResult,
    SARIMAXResult,
)
from src.models.tsa.var_model import (
    GrangerResult,
    VARResult,
)

__all__ = [
    # GARCH models
    "GARCHForecaster",
    "GARCHForecast",
    "GARCHDiagnostics",
    "ARCHLMResult",
    "arch_lm_test",
    "diagnose_garch_fit",
    # SARIMAX models
    "ARIMAResult",
    "SARIMAResult",
    "SARIMAXResult",
    # ARMA models
    "ARMAResult",
    # VAR models
    "VARResult",
    "GrangerResult",
    # Regime switching
    "TARResult",
    "STARResult",
]
