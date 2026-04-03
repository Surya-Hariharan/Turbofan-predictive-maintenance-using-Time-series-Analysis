"""
AR(p), MA(q), ARMA(p,q) — Baseline Classical Models (§3.1).

Operates on the 1-D Health Index (HI) produced by PCA.
- AR(p): AutoRegressive model via ``statsmodels.tsa.ar_model.AutoReg``
- MA(q): Moving-Average model via ``SARIMAX(order=(0,0,q))``
- ARMA(p,q): Combined AR+MA via ``ARIMA(order=(p,0,q))``
- Order selection via AIC grid search *or* ``pmdarima.auto_arima``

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
class ARMAResult:
    """Results from an AR / MA / ARMA model fit."""

    model_type: str                 # 'AR', 'MA', 'ARMA'
    order: Tuple[int, ...]          # (p,) for AR, (q,) for MA, (p,q) for ARMA
    aic: float
    bic: float
    log_likelihood: float
    rmse: float                     # RMSE on hold-out window
    coefficients: Dict[str, float]
    residuals: np.ndarray
    fitted_values: np.ndarray
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    interpretation: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# AR(p) — AutoRegressive
# ──────────────────────────────────────────────────────────────────────────────

def fit_ar(
    series: pd.Series,
    p: int = 2,
    holdout: int = 30,
    diff_order: int = 1,
) -> ARMAResult:
    """Fit AR(p) model on (optionally differenced) Health Index series.

    Parameters
    ----------
    series : pd.Series
        Health Index time series for a single engine.
    p : int
        AR order (lags). Typical range 2–5 for CMAPSS HI.
    holdout : int
        Number of trailing cycles reserved for evaluation.
    diff_order : int
        Differencing order applied *before* fitting (d=1 standard).

    Returns
    -------
    ARMAResult
        Fitted model diagnostics — AIC, BIC, RMSE, coefficients.
    """
    from statsmodels.tsa.ar_model import AutoReg

    s = series.dropna().copy()

    # Difference if required
    for _ in range(diff_order):
        s = s.diff().dropna()

    if len(s) <= holdout + p + 2:
        raise ValueError(
            f"Series too short after differencing ({len(s)} points). "
            f"Need > {holdout + p + 2}."
        )

    train, test = s.iloc[:-holdout], s.iloc[-holdout:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoReg(train, lags=p, old_names=False)
        result = model.fit()

    # Forecast over test window
    forecast = result.predict(start=len(train), end=len(train) + holdout - 1)
    forecast_arr = forecast.values if hasattr(forecast, "values") else np.asarray(forecast)
    actual_arr = test.values

    rmse = float(np.sqrt(np.mean((forecast_arr - actual_arr) ** 2)))

    # Extract coefficients
    coeffs: Dict[str, float] = {}
    for name, val in zip(result.params.index, result.params.values):
        coeffs[str(name)] = float(val)

    return ARMAResult(
        model_type="AR",
        order=(p,),
        aic=float(result.aic),
        bic=float(result.bic),
        log_likelihood=float(result.llf),
        rmse=rmse,
        coefficients=coeffs,
        residuals=result.resid.values,
        fitted_values=result.fittedvalues.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=(
            f"AR({p}) on d={diff_order}-differenced HI. "
            f"AIC={result.aic:.1f}, BIC={result.bic:.1f}, RMSE={rmse:.4f}. "
            f"High AR coeff (>0.9) confirms strong persistence in degradation."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# MA(q) — Moving-Average
# ──────────────────────────────────────────────────────────────────────────────

def fit_ma(
    series: pd.Series,
    q: int = 2,
    holdout: int = 30,
) -> ARMAResult:
    """Fit MA(q) via SARIMAX(order=(0,0,q)).

    Pure MA model — used for component understanding, rarely standalone.

    Parameters
    ----------
    series : pd.Series
        Health Index series.
    q : int
        MA order (selected from ACF cut-off).
    holdout : int
        Trailing cycles for RMSE evaluation.

    Returns
    -------
    ARMAResult
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    s = series.dropna().copy()

    if len(s) <= holdout + q + 5:
        raise ValueError(f"Series too short ({len(s)} pts) for MA({q}).")

    train, test = s.iloc[:-holdout], s.iloc[-holdout:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(train, order=(0, 0, q), enforce_stationarity=False,
                        enforce_invertibility=False)
        result = model.fit(disp=False, maxiter=200)

    forecast_obj = result.get_forecast(steps=holdout)
    forecast_arr = forecast_obj.predicted_mean.values
    actual_arr = test.values
    rmse = float(np.sqrt(np.mean((forecast_arr - actual_arr) ** 2)))

    coeffs = {str(k): float(v) for k, v in result.params.items()}

    return ARMAResult(
        model_type="MA",
        order=(q,),
        aic=float(result.aic),
        bic=float(result.bic),
        log_likelihood=float(result.llf),
        rmse=rmse,
        coefficients=coeffs,
        residuals=result.resid.values,
        fitted_values=result.fittedvalues.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=f"MA({q}) — AIC={result.aic:.1f}, RMSE={rmse:.4f}",
    )


# ──────────────────────────────────────────────────────────────────────────────
# ARMA(p,q) — Combined AR + MA
# ──────────────────────────────────────────────────────────────────────────────

def fit_arma(
    series: pd.Series,
    p: int = 2,
    q: int = 1,
    holdout: int = 30,
    diff_order: int = 1,
) -> ARMAResult:
    """Fit ARMA(p,q) on differenced HI via ``ARIMA(order=(p,0,q))``.

    Parameters
    ----------
    series : pd.Series
        Health Index series.
    p, q : int
        AR and MA orders.
    holdout : int
        Trailing cycles for RMSE evaluation.
    diff_order : int
        Differencing applied *before* fitting (0 = no differencing).

    Returns
    -------
    ARMAResult
    """
    from statsmodels.tsa.arima.model import ARIMA

    s = series.dropna().copy()
    for _ in range(diff_order):
        s = s.diff().dropna()

    if len(s) <= holdout + max(p, q) + 5:
        raise ValueError(f"Series too short ({len(s)} pts) for ARMA({p},{q}).")

    train, test = s.iloc[:-holdout], s.iloc[-holdout:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(train, order=(p, 0, q))
        result = model.fit()

    forecast_obj = result.get_forecast(steps=holdout)
    forecast_arr = forecast_obj.predicted_mean.values
    actual_arr = test.values
    rmse = float(np.sqrt(np.mean((forecast_arr - actual_arr) ** 2)))

    coeffs = {str(k): float(v) for k, v in result.params.items()}

    return ARMAResult(
        model_type="ARMA",
        order=(p, q),
        aic=float(result.aic),
        bic=float(result.bic),
        log_likelihood=float(result.llf),
        rmse=rmse,
        coefficients=coeffs,
        residuals=result.resid.values,
        fitted_values=result.fittedvalues.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=(
            f"ARMA({p},{q}) on d={diff_order}-differenced HI. "
            f"AIC={result.aic:.1f}, BIC={result.bic:.1f}, RMSE={rmse:.4f}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# ARMA order selection — grid search + auto_arima
# ──────────────────────────────────────────────────────────────────────────────

def select_arma_order(
    series: pd.Series,
    p_max: int = 5,
    q_max: int = 3,
    diff_order: int = 1,
    method: str = "grid",
    holdout: int = 30,
) -> Dict:
    """Select best ARMA(p,q) order by AIC grid search or ``auto_arima``.

    Parameters
    ----------
    series : pd.Series
        Health Index series.
    p_max, q_max : int
        Upper bounds for grid search.
    diff_order : int
        Differencing order applied before fitting.
    method : str
        ``'grid'`` for exhaustive AIC search, ``'auto'`` for pmdarima.
    holdout : int
        Hold-out window size for RMSE.

    Returns
    -------
    dict
        ``best_order``, ``best_aic``, ``search_table`` (DataFrame of all combos).
    """
    from statsmodels.tsa.arima.model import ARIMA

    s = series.dropna().copy()
    for _ in range(diff_order):
        s = s.diff().dropna()

    if method == "auto":
        try:
            from pmdarima import auto_arima

            auto_result = auto_arima(
                s.iloc[:-holdout],
                start_p=1, max_p=p_max,
                start_q=0, max_q=q_max,
                d=0,   # already differenced
                seasonal=False,
                information_criterion="aic",
                stepwise=True,
                suppress_warnings=True,
            )
            return {
                "best_order": auto_result.order,
                "best_aic": float(auto_result.aic()),
                "search_table": None,
                "method": "auto_arima",
            }
        except ImportError:
            warnings.warn("pmdarima not installed — falling back to grid search.")
            method = "grid"

    # Grid search
    train = s.iloc[:-holdout]
    results = []

    for p in range(0, p_max + 1):
        for q in range(0, q_max + 1):
            if p == 0 and q == 0:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(train, order=(p, 0, q))
                    fit = model.fit()
                results.append({
                    "p": p, "q": q,
                    "aic": float(fit.aic),
                    "bic": float(fit.bic),
                })
            except Exception:
                continue

    if not results:
        raise RuntimeError("All ARMA(p,q) combinations failed to converge.")

    table = pd.DataFrame(results).sort_values("aic")
    best = table.iloc[0]

    return {
        "best_order": (int(best["p"]), int(best["q"])),
        "best_aic": float(best["aic"]),
        "search_table": table,
        "method": "grid",
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plotting helper
# ──────────────────────────────────────────────────────────────────────────────

def plot_arma_forecast(
    result: ARMAResult,
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot actual vs forecast for the hold-out window.

    Parameters
    ----------
    result : ARMAResult
        Fitted model result with ``forecast`` and ``actual_holdout``.
    title : str, optional
        Custom plot title. Defaults to auto-generated.
    save_path : str or Path, optional
        If provided, save figure.
    show : bool
        Display interactively.

    Returns
    -------
    matplotlib.Figure
    """
    if result.forecast is None or result.actual_holdout is None:
        raise ValueError("ARMAResult has no forecast / actual_holdout data.")

    fig, ax = plt.subplots(figsize=(11, 5))

    n = len(result.actual_holdout)
    x = np.arange(n)

    ax.plot(x, result.actual_holdout, "o-", color="#3a86ff", markersize=4,
            linewidth=1.4, label="Actual", alpha=0.85)
    ax.plot(x, result.forecast, "s--", color="#ff006e", markersize=4,
            linewidth=1.4, label=f"{result.model_type}{result.order} forecast")

    ax.fill_between(x, result.actual_holdout, result.forecast,
                     alpha=0.12, color="#8338ec")

    if title is None:
        title = (f"{result.model_type}{result.order} — "
                 f"Hold-out RMSE = {result.rmse:.4f}")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Hold-out cycle", fontsize=11)
    ax.set_ylabel("ΔHI (differenced Health Index)", fontsize=11)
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
