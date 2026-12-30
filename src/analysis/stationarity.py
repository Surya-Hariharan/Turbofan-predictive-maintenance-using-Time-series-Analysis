"""Stationarity tests for one engine's time series."""

from __future__ import annotations

import warnings

import numpy as np
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.stattools import adfuller, kpss

MIN_OBSERVATIONS = 20


def check_stationarity(series: np.ndarray, significance: float = 0.05) -> dict[str, float | str] | None:
    """Combine the ADF and KPSS tests, which have opposite null hypotheses.

    Both allow for a linear trend. ADF assumes a unit root, KPSS assumes
    stationarity, so the verdict is clear only when they agree.

    Returns:
        ``adf_p``, ``kpss_p`` and ``verdict`` (``stationary``, ``non-stationary``
        or ``unclear``), or None if the series is too short or constant.
        KPSS p-values are only known to lie within 0.01-0.10.
    """
    if len(series) < MIN_OBSERVATIONS or np.ptp(series) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS warns whenever p is outside its table
        adf_p = float(adfuller(series, regression="ct", autolag="AIC")[1])
        kpss_p = float(kpss(series, regression="ct", nlags="auto")[1])
    unit_root_rejected, stationarity_rejected = adf_p < significance, kpss_p < significance
    if unit_root_rejected and not stationarity_rejected:
        verdict = "stationary"
    elif stationarity_rejected and not unit_root_rejected:
        verdict = "non-stationary"
    else:
        verdict = "unclear"
    return {"adf_p": adf_p, "kpss_p": kpss_p, "verdict": verdict}


def phillips_perron_p(series: np.ndarray) -> float:
    """Phillips-Perron unit-root p-value. Unlike ADF it tolerates changing variance."""
    from arch.unitroot import PhillipsPerron

    return float(PhillipsPerron(series, trend="ct").pvalue)


def arch_lm_p(residuals: np.ndarray, lags: int = 5) -> float:
    """Engle's test p-value. A small value means the variance changes over time."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # upcoming change of return type
        return float(het_arch(residuals, nlags=lags)[1])
