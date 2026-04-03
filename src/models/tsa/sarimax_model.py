"""
ARIMA / SARIMA / SARIMAX — Integrated Time Series Models (§3.2–§3.4).

- ARIMA(p,d,q): workhorse univariate model with automatic differencing.
- SARIMA(p,d,q)(P,D,Q,s): adds seasonal components for FD002/FD004.
- SARIMAX: SARIMA + exogenous regressors (op_setting_1/2/3).

All operate on the PCA Health Index.  Order selection via ``pmdarima.auto_arima``.

Author: Turbofan RUL Forecasting Project
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ARIMAResult:
    """Results from ARIMA model fit."""

    order: Tuple[int, int, int]         # (p, d, q)
    aic: float
    bic: float
    log_likelihood: float
    rmse: float
    ljung_box: Optional[pd.DataFrame]   # Ljung-Box Q test on residuals
    coefficients: Dict[str, float]
    residuals: np.ndarray
    fitted_values: np.ndarray
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    interpretation: str = ""


@dataclass
class SARIMAResult:
    """Results from SARIMA model fit."""

    order: Tuple[int, int, int]
    seasonal_order: Tuple[int, int, int, int]   # (P, D, Q, s)
    aic: float
    bic: float
    rmse: float
    ljung_box: Optional[pd.DataFrame]
    coefficients: Dict[str, float]
    residuals: np.ndarray
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    interpretation: str = ""


@dataclass
class SARIMAXResult:
    """Results from SARIMAX model fit (with exogenous regressors)."""

    order: Tuple[int, int, int]
    seasonal_order: Tuple[int, int, int, int]
    exog_columns: List[str]
    aic: float
    bic: float
    rmse: float
    ljung_box: Optional[pd.DataFrame]
    coefficients: Dict[str, float]
    residuals: np.ndarray
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    interpretation: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _ljung_box(residuals: np.ndarray, lags: Optional[List[int]] = None) -> pd.DataFrame:
    """Run Ljung-Box Q test on residuals."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    if lags is None:
        lags = [5, 10, 20]

    resid_clean = pd.Series(residuals).dropna()
    max_lag = len(resid_clean) - 1
    valid_lags = [lag for lag in lags if lag < max_lag]

    if not valid_lags:
        return pd.DataFrame(columns=["lag", "lb_stat", "lb_pval", "white_noise"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = acorr_ljungbox(resid_clean, lags=valid_lags, return_df=True)

    result = result.reset_index()
    result.columns = ["lag", "lb_stat", "lb_pval"]
    result["white_noise"] = result["lb_pval"] > 0.05
    return result


# ──────────────────────────────────────────────────────────────────────────────
# §3.2 ARIMA(p,d,q)
# ──────────────────────────────────────────────────────────────────────────────

def auto_select_arima(
    series: pd.Series,
    start_p: int = 1,
    max_p: int = 6,
    start_q: int = 0,
    max_q: int = 4,
    d: Optional[int] = None,
    information_criterion: str = "aic",
) -> Dict:
    """Select ARIMA order via ``pmdarima.auto_arima``.

    Parameters
    ----------
    series : pd.Series
        Health Index series for a single engine.
    start_p, max_p : int
        Range for AR order.
    start_q, max_q : int
        Range for MA order.
    d : int or None
        Differencing order.  ``None`` → auto-determined by ADF/KPSS.
    information_criterion : str
        ``'aic'`` or ``'bic'``.

    Returns
    -------
    dict
        ``order`` (p,d,q), ``aic``, ``bic``, ``summary``.
    """
    from pmdarima import auto_arima

    s = series.dropna()
    result = auto_arima(
        s,
        start_p=start_p,
        max_p=max_p,
        start_q=start_q,
        max_q=max_q,
        d=d,
        seasonal=False,
        information_criterion=information_criterion,
        stepwise=True,
        suppress_warnings=True,
    )

    return {
        "order": result.order,
        "aic": float(result.aic()),
        "bic": float(result.bic()),
        "summary": str(result.summary()),
    }


def fit_arima(
    series: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    holdout: int = 30,
) -> ARIMAResult:
    """Fit ARIMA(p,d,q) to Health Index series.

    Parameters
    ----------
    series : pd.Series
        HI series for a single engine.
    order : tuple of (p, d, q)
        ARIMA order.  Use ``auto_select_arima`` first.
    holdout : int
        Last N cycles for evaluation.

    Returns
    -------
    ARIMAResult
    """
    from statsmodels.tsa.arima.model import ARIMA

    s = series.dropna().copy()
    p, d, q = order

    if len(s) <= holdout + max(p, q) + d + 5:
        raise ValueError(f"Series too short ({len(s)}) for ARIMA{order}.")

    train, test = s.iloc[:-holdout], s.iloc[-holdout:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(train, order=order)
        result = model.fit()

    forecast_obj = result.get_forecast(steps=holdout)
    forecast_arr = forecast_obj.predicted_mean.values
    actual_arr = test.values
    rmse = float(np.sqrt(np.mean((forecast_arr - actual_arr) ** 2)))

    lb = _ljung_box(result.resid.values)
    coeffs = {str(k): float(v) for k, v in result.params.items()}

    lb_ok = lb["white_noise"].all() if not lb.empty else True

    return ARIMAResult(
        order=order,
        aic=float(result.aic),
        bic=float(result.bic),
        log_likelihood=float(result.llf),
        rmse=rmse,
        ljung_box=lb,
        coefficients=coeffs,
        residuals=result.resid.values,
        fitted_values=result.fittedvalues.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=(
            f"ARIMA{order} — AIC={result.aic:.1f}, BIC={result.bic:.1f}, "
            f"RMSE={rmse:.4f}. "
            f"Ljung-Box: {'residuals are white noise ✓' if lb_ok else 'autocorrelation remains ⚠'}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# §3.3 SARIMA(p,d,q)(P,D,Q,s)
# ──────────────────────────────────────────────────────────────────────────────

def estimate_seasonal_period(series: pd.Series) -> int:
    """Estimate seasonal period from periodogram peak frequency.

    Parameters
    ----------
    series : pd.Series
        HI or sensor series.

    Returns
    -------
    int
        Estimated seasonal period (s).
    """
    from scipy.signal import periodogram, detrend

    s = series.dropna().values
    s = detrend(s)

    freqs, power = periodogram(s, fs=1.0, scaling="density")
    nonzero = freqs > 0
    freqs_nz, power_nz = freqs[nonzero], power[nonzero]

    if len(freqs_nz) == 0:
        return 1

    dominant_freq = freqs_nz[np.argmax(power_nz)]
    if dominant_freq <= 0:
        return 1

    period = int(round(1.0 / dominant_freq))
    return max(period, 2)


def fit_sarima(
    series: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Optional[Tuple[int, int, int, int]] = None,
    holdout: int = 30,
    grid_search: bool = True,
    P_range: Tuple[int, int] = (0, 2),
    D_range: Tuple[int, int] = (0, 1),
    Q_range: Tuple[int, int] = (0, 2),
) -> SARIMAResult:
    """Fit SARIMA model, optionally with grid search over seasonal orders.

    Parameters
    ----------
    series : pd.Series
        HI series.
    order : tuple
        Non-seasonal ARIMA order (p,d,q).
    seasonal_order : tuple, optional
        (P,D,Q,s).  If None and ``grid_search=True``, runs grid search.
    holdout : int
        Hold-out window.
    grid_search : bool
        If True and ``seasonal_order is None``, searches over P,D,Q.
    P_range, D_range, Q_range : tuple
        Search ranges for seasonal parameters.

    Returns
    -------
    SARIMAResult
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    s = series.dropna().copy()

    if len(s) <= holdout + 10:
        raise ValueError(f"Series too short ({len(s)}) for SARIMA.")

    train, test = s.iloc[:-holdout], s.iloc[-holdout:]

    # Estimate seasonal period if not provided
    if seasonal_order is None:
        s_period = estimate_seasonal_period(train)

        if grid_search:
            best_aic = np.inf
            best_so: Tuple[int, int, int, int] = (1, 1, 1, s_period)

            for P in range(P_range[0], P_range[1] + 1):
                for D in range(D_range[0], D_range[1] + 1):
                    for Q in range(Q_range[0], Q_range[1] + 1):
                        so = (P, D, Q, s_period)
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                m = SARIMAX(train, order=order,
                                            seasonal_order=so,
                                            enforce_stationarity=False,
                                            enforce_invertibility=False)
                                r = m.fit(disp=False, maxiter=200)
                            if r.aic < best_aic:
                                best_aic = r.aic
                                best_so = so
                        except Exception:
                            continue

            seasonal_order = best_so
        else:
            seasonal_order = (1, 1, 1, s_period)

    # Final fit with best seasonal order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False)
        result = model.fit(disp=False, maxiter=300)

    forecast_obj = result.get_forecast(steps=holdout)
    forecast_arr = forecast_obj.predicted_mean.values
    actual_arr = test.values
    rmse = float(np.sqrt(np.mean((forecast_arr - actual_arr) ** 2)))

    lb = _ljung_box(result.resid.values)
    coeffs = {str(k): float(v) for k, v in result.params.items()}

    lb_ok = lb["white_noise"].all() if not lb.empty else True

    return SARIMAResult(
        order=order,
        seasonal_order=seasonal_order,
        aic=float(result.aic),
        bic=float(result.bic),
        rmse=rmse,
        ljung_box=lb,
        coefficients=coeffs,
        residuals=result.resid.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=(
            f"SARIMA{order}×{seasonal_order} — AIC={result.aic:.1f}, "
            f"BIC={result.bic:.1f}, RMSE={rmse:.4f}. "
            f"Ljung-Box: {'white noise ✓' if lb_ok else 'autocorrelation ⚠'}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# §3.4 SARIMAX (with exogenous regressors)
# ──────────────────────────────────────────────────────────────────────────────

def fit_sarimax(
    series: pd.Series,
    exog: pd.DataFrame,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 6),
    holdout: int = 30,
) -> SARIMAXResult:
    """Fit SARIMAX — SARIMA with exogenous regressors (op_settings).

    The most powerful classical model in this project.  Operating settings
    determine expected sensor baseline; SARIMAX learns deviations = degradation.

    Parameters
    ----------
    series : pd.Series
        HI series.
    exog : pd.DataFrame
        Exogenous variables (op_setting_1, op_setting_2, op_setting_3).
        Must have same index as ``series``.
    order : tuple
        ARIMA order.
    seasonal_order : tuple
        Seasonal order (P,D,Q,s).
    holdout : int
        Hold-out window size.

    Returns
    -------
    SARIMAXResult
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    s = series.dropna()
    exog_aligned = exog.loc[s.index]

    if len(s) <= holdout + 10:
        raise ValueError(f"Series too short ({len(s)}) for SARIMAX.")

    train_y, test_y = s.iloc[:-holdout], s.iloc[-holdout:]
    train_x, test_x = exog_aligned.iloc[:-holdout], exog_aligned.iloc[-holdout:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train_y,
            exog=train_x,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        result = model.fit(disp=False, maxiter=300)

    forecast_obj = result.get_forecast(steps=holdout, exog=test_x)
    forecast_arr = forecast_obj.predicted_mean.values
    actual_arr = test_y.values
    rmse = float(np.sqrt(np.mean((forecast_arr - actual_arr) ** 2)))

    lb = _ljung_box(result.resid.values)
    coeffs = {str(k): float(v) for k, v in result.params.items()}

    lb_ok = lb["white_noise"].all() if not lb.empty else True
    exog_cols = list(exog.columns)

    return SARIMAXResult(
        order=order,
        seasonal_order=seasonal_order,
        exog_columns=exog_cols,
        aic=float(result.aic),
        bic=float(result.bic),
        rmse=rmse,
        ljung_box=lb,
        coefficients=coeffs,
        residuals=result.resid.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=(
            f"SARIMAX{order}×{seasonal_order} + exog={exog_cols} — "
            f"AIC={result.aic:.1f}, RMSE={rmse:.4f}. "
            f"Ljung-Box: {'white noise ✓' if lb_ok else 'autocorrelation ⚠'}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# ARIMA vs SARIMA comparison
# ──────────────────────────────────────────────────────────────────────────────

def compare_arima_vs_sarima(
    arima_result: ARIMAResult,
    sarima_result: SARIMAResult,
) -> Dict:
    """Head-to-head comparison: ARIMA vs SARIMA.

    SARIMA is justified if:
      - SARIMA AIC < ARIMA AIC   AND
      - Ljung-Box p > 0.05 on SARIMA residuals

    Returns
    -------
    dict
        ``winner``, ``aic_diff``, ``rmse_diff``, ``sarima_justified``.
    """
    aic_diff = sarima_result.aic - arima_result.aic
    rmse_diff = sarima_result.rmse - arima_result.rmse

    sarima_lb_ok = True
    if sarima_result.ljung_box is not None and not sarima_result.ljung_box.empty:
        sarima_lb_ok = sarima_result.ljung_box["white_noise"].all()

    sarima_justified = (aic_diff < 0) and sarima_lb_ok
    winner = "SARIMA" if sarima_justified else "ARIMA"

    return {
        "winner": winner,
        "arima_aic": arima_result.aic,
        "sarima_aic": sarima_result.aic,
        "aic_diff": aic_diff,
        "arima_rmse": arima_result.rmse,
        "sarima_rmse": sarima_result.rmse,
        "rmse_diff": rmse_diff,
        "sarima_ljung_box_ok": sarima_lb_ok,
        "sarima_justified": sarima_justified,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_arima_forecast(
    result: Union[ARIMAResult, SARIMAResult, SARIMAXResult],
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot actual vs forecast for hold-out window.

    Works with ARIMAResult, SARIMAResult, or SARIMAXResult.
    """
    if result.forecast is None or result.actual_holdout is None:
        raise ValueError("Result has no forecast data.")

    fig, ax = plt.subplots(figsize=(11, 5))
    n = len(result.actual_holdout)
    x = np.arange(n)

    ax.plot(x, result.actual_holdout, "o-", color="#3a86ff", markersize=4,
            linewidth=1.4, label="Actual", alpha=0.85)
    ax.plot(x, result.forecast, "s--", color="#ff006e", markersize=4,
            linewidth=1.4, label="Forecast")
    ax.fill_between(x, result.actual_holdout, result.forecast,
                     alpha=0.12, color="#8338ec")

    model_name = ""
    if isinstance(result, ARIMAResult):
        model_name = f"ARIMA{result.order}"
    elif isinstance(result, SARIMAResult):
        model_name = f"SARIMA{result.order}×{result.seasonal_order}"
    elif isinstance(result, SARIMAXResult):
        model_name = f"SARIMAX{result.order}×{result.seasonal_order}"

    if title is None:
        title = f"{model_name} — Hold-out RMSE = {result.rmse:.4f}"

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Hold-out cycle", fontsize=11)
    ax.set_ylabel("Health Index", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
