"""Autocorrelation of one engine's time series."""

from __future__ import annotations

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf


def autocorrelation(series: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """ACF and PACF for lags 0 to ``max_lag``, or fewer for a short series."""
    max_lag = min(max_lag, len(series) // 2 - 1)
    return acf(series, nlags=max_lag), pacf(series, nlags=max_lag)


def ljung_box_p(series: np.ndarray, lag: int = 10) -> float:
    """Ljung-Box p-value. A small value means autocorrelation is present."""
    return float(acorr_ljungbox(series, lags=[lag])["lb_pvalue"].iloc[0])
