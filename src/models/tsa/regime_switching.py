"""
Non-Linear Regime-Switching Models — TAR, SETAR, STAR (§3.6).

Motivated by structural break tests (CUSUM, Bai-Perron) that detect a
parameter shift mid-trajectory when fault initiates. Linear ARIMA assumes
constant AR coefficients; regime models explicitly model the healthy →
degrading switch.

- TAR:   Threshold AR — hard partition by threshold variable
- SETAR: Self-Exciting TAR — threshold on lagged series itself
- STAR:  Smooth Transition AR — logistic transition (most physically apt)

NOVELTY: Use STAR transition midpoint ``c`` as unsupervised fault
         initiation detector.

All implemented in pure Python (NumPy + SciPy) — no R dependency.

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
from scipy.optimize import curve_fit


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TARResult:
    """Threshold AutoRegressive model result."""

    model_type: str                 # 'TAR' or 'SETAR'
    delay: int                      # d — delay parameter
    threshold: float                # c — threshold value
    regime1_coeffs: Dict[str, float]    # Healthy regime AR coefficients
    regime2_coeffs: Dict[str, float]    # Degraded regime AR coefficients
    n_regime1: int                  # Observations in regime 1
    n_regime2: int                  # Observations in regime 2
    aic: float
    bic: float
    rmse: float
    residuals: np.ndarray
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    interpretation: str = ""


@dataclass
class STARResult:
    """Smooth Transition AutoRegressive model result."""

    delay: int                      # d — delay parameter
    threshold_c: float              # c — transition midpoint
    gamma: float                    # γ — transition speed
    regime1_coeffs: Dict[str, float]    # φ1 coefficients
    regime2_coeffs: Dict[str, float]    # φ2 coefficients
    aic: float
    bic: float
    rmse: float
    residuals: np.ndarray
    fault_initiation_cycle: Optional[int]   # Estimated from c
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    interpretation: str = ""


# ──────────────────────────────────────────────────────────────────────────────
# Utility: AIC / BIC from residuals
# ──────────────────────────────────────────────────────────────────────────────

def _compute_aic_bic(residuals: np.ndarray, n_params: int) -> Tuple[float, float]:
    """Compute AIC and BIC from residual sum of squares."""
    n = len(residuals)
    rss = float(np.sum(residuals ** 2))

    if rss <= 0 or n <= n_params:
        return np.inf, np.inf

    sigma2 = rss / n
    log_likelihood = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)

    aic = -2 * log_likelihood + 2 * n_params
    bic = -2 * log_likelihood + n_params * np.log(n)

    return float(aic), float(bic)


# ──────────────────────────────────────────────────────────────────────────────
# §3.6a TAR — Threshold AutoRegressive
# ──────────────────────────────────────────────────────────────────────────────

def _fit_ar_ols(y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit AR via OLS.  Returns (coefficients, residuals)."""
    if len(y) < X.shape[1] + 2:
        return np.zeros(X.shape[1]), np.full(len(y), np.nan)

    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        return beta, resid
    except np.linalg.LinAlgError:
        return np.zeros(X.shape[1]), np.full(len(y), np.nan)


def fit_tar(
    series: pd.Series,
    p: int = 2,
    max_delay: int = 5,
    n_threshold_candidates: int = 50,
    quantile_range: Tuple[float, float] = (0.10, 0.90),
    holdout: int = 30,
    delay_variable: Optional[np.ndarray] = None,
) -> TARResult:
    """Fit TAR (Threshold AutoRegressive) model.

    Partitions state space by threshold variable (endogenous or exogenous):
      If threshold_{t-d} ≤ c:  regime 1 (healthy dynamics)
      If threshold_{t-d} > c:  regime 2 (degraded dynamics)

    Grid searches over delay d ∈ [1, max_delay] and threshold c.

    Parameters
    ----------
    series : pd.Series
        Health Index series for a single engine (endogenous variable).
    p : int
        AR order within each regime.
    max_delay : int
        Maximum delay parameter d.
    n_threshold_candidates : int
        Number of threshold values to evaluate.
    quantile_range : tuple
        (lower, upper) quantile range for threshold grid.
    holdout : int
        Hold-out window for evaluation.
    delay_variable : np.ndarray, optional
        External threshold variable. If None, uses lagged endogenous series (y_{t-d}).
        If provided, must have same length as series (and same train/test split).

    Returns
    -------
    TARResult
    """
    y = series.dropna().values.astype(float)
    n = len(y)

    if n <= holdout + max_delay + p + 10:
        raise ValueError(f"Series too short ({n}) for TAR model.")

    y_train = y[:-holdout]
    y_test = y[-holdout:]
    n_train = len(y_train)

    # If no external threshold variable provided, use lagged endogenous series
    if delay_variable is None:
        delay_variable = y

    delay_variable_train = delay_variable[:-holdout]

    best_aic = np.inf
    best_params: Dict = {}

    for d in range(1, max_delay + 1):
        # Build threshold variable: delay_variable_{t-d}
        start = max(p, d)
        if start >= n_train - 5:
            continue

        threshold_var = delay_variable_train[start - d: n_train - d]
        lo = np.quantile(threshold_var, quantile_range[0])
        hi = np.quantile(threshold_var, quantile_range[1])
        c_candidates = np.linspace(lo, hi, n_threshold_candidates)

        for c in c_candidates:
            # Build design matrix and target
            Y = y_train[start:]
            X_list = [np.ones(len(Y))]
            for lag in range(1, p + 1):
                X_list.append(y_train[start - lag: n_train - lag])
            X = np.column_stack(X_list)

            tv = threshold_var[:len(Y)]
            mask1 = tv <= c
            mask2 = ~mask1

            n1 = int(mask1.sum())
            n2 = int(mask2.sum())

            if n1 < p + 3 or n2 < p + 3:
                continue

            # Fit regime 1 & 2 separately
            _, resid1 = _fit_ar_ols(Y[mask1], X[mask1])
            _, resid2 = _fit_ar_ols(Y[mask2], X[mask2])

            all_resid = np.concatenate([resid1, resid2])
            all_resid = all_resid[np.isfinite(all_resid)]

            n_params = 2 * (p + 1) + 2   # two sets of AR coeffs + threshold + delay
            aic, bic = _compute_aic_bic(all_resid, n_params)

            if aic < best_aic:
                best_aic = aic
                best_params = {
                    "d": d, "c": float(c),
                    "n1": n1, "n2": n2,
                    "aic": aic, "bic": bic,
                    "mask1": mask1, "mask2": mask2,
                    "Y": Y, "X": X,
                }

    if not best_params:
        raise RuntimeError("TAR model failed — no valid (d, c) found.")

    # Re-fit best model for coefficients
    d_best = best_params["d"]
    c_best = best_params["c"]
    mask1 = best_params["mask1"]
    mask2 = best_params["mask2"]
    Y = best_params["Y"]
    X = best_params["X"]

    beta1, resid1 = _fit_ar_ols(Y[mask1], X[mask1])
    beta2, resid2 = _fit_ar_ols(Y[mask2], X[mask2])

    all_resid = np.full(len(Y), np.nan)
    all_resid[mask1] = resid1
    all_resid[mask2] = resid2

    r1_coeffs = {"const": float(beta1[0])}
    for i in range(1, p + 1):
        r1_coeffs[f"ar.L{i}"] = float(beta1[i])

    r2_coeffs = {"const": float(beta2[0])}
    for i in range(1, p + 1):
        r2_coeffs[f"ar.L{i}"] = float(beta2[i])

    # Forecast on holdout (one-step-ahead using actual values)
    forecast_arr = np.zeros(holdout)
    for t in range(holdout):
        idx = n - holdout + t
        tv = y[idx - d_best]
        x_vec = [1.0] + [y[idx - lag] for lag in range(1, p + 1)]
        x_arr = np.array(x_vec)

        if tv <= c_best:
            forecast_arr[t] = x_arr @ beta1
        else:
            forecast_arr[t] = x_arr @ beta2

    rmse = float(np.sqrt(np.mean((forecast_arr - y_test) ** 2)))

    return TARResult(
        model_type="TAR",
        delay=d_best,
        threshold=c_best,
        regime1_coeffs=r1_coeffs,
        regime2_coeffs=r2_coeffs,
        n_regime1=best_params["n1"],
        n_regime2=best_params["n2"],
        aic=best_params["aic"],
        bic=best_params["bic"],
        rmse=rmse,
        residuals=all_resid[np.isfinite(all_resid)],
        forecast=forecast_arr,
        actual_holdout=y_test,
        interpretation=(
            f"TAR(p={p}, d={d_best}, c={c_best:.4f}) — "
            f"Regime 1 (healthy): {best_params['n1']} pts, "
            f"Regime 2 (degraded): {best_params['n2']} pts. "
            f"AIC={best_params['aic']:.1f}, RMSE={rmse:.4f}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# §3.6b SETAR — Self-Exciting TAR
# ──────────────────────────────────────────────────────────────────────────────

def fit_setar(
    series: pd.Series,
    p: int = 2,
    max_delay: int = 5,
    n_threshold_candidates: int = 50,
    quantile_range: Tuple[float, float] = (0.10, 0.90),
    holdout: int = 30,
) -> TARResult:
    """Fit SETAR (Self-Exciting TAR) model.

    Self-Exciting TAR explicitly uses the lagged value of the series itself 
    as the threshold variable: y_{t-d}. Appropriate for sensors whose
    fault dynamics are self-driven (accumulated damage → more damage).

    Mathematically: the threshold variable is the endogenous series lagged d steps.

    Parameters
    ----------
    series : pd.Series
        Health Index series (both endogenous and threshold variable).
    p : int
        AR order per regime.
    max_delay : int
        Maximum delay d (1 to max_delay).
    n_threshold_candidates : int
        Grid resolution for threshold c.
    quantile_range : tuple
        Quantile bounds for c.
    holdout : int
        Hold-out window.

    Returns
    -------
    TARResult
        With ``model_type='SETAR'``.

    Notes
    -----
    SETAR is a special case of TAR where the threshold variable is
    explicitly the lagged endogenous series itself (self-exciting property).
    This is implemented via fit_tar() with delay_variable=series.values.
    """
    # SETAR: use the series itself (lagged) as threshold variable
    # Extract the raw values to pass as delay_variable
    delay_var = series.dropna().values.astype(float)
    
    result = fit_tar(
        series,
        p=p,
        max_delay=max_delay,
        n_threshold_candidates=n_threshold_candidates,
        quantile_range=quantile_range,
        holdout=holdout,
        delay_variable=delay_var,  # Explicitly use lagged endogenous series
    )
    result.model_type = "SETAR"
    result.interpretation = result.interpretation.replace("TAR(", "SETAR(")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# §3.6c STAR — Smooth Transition AutoRegressive
# ──────────────────────────────────────────────────────────────────────────────

def _logistic_transition(y: np.ndarray, gamma: float, c: float) -> np.ndarray:
    """Logistic transition function G(y; γ, c) = 1/(1 + exp(-γ(y - c)))."""
    z = -gamma * (y - c)
    # Clip for numerical stability
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(z))


def _star_model(
    X_flat: np.ndarray,
    *params,
    p: int = 2,
    d: int = 1,
) -> np.ndarray:
    """STAR model function for curve_fit.

    y_t = φ1·y_{t-1:t-p} + (φ2 - φ1)·y_{t-1:t-p}·G(y_{t-d}; γ, c) + const terms

    Parameters are packed as:
        [const1, ar1_1, ..., ar1_p, const2, ar2_1, ..., ar2_p, gamma, c]
    """
    n_ar = p + 1  # const + p AR lags per regime
    phi1 = np.array(params[:n_ar])
    phi2 = np.array(params[n_ar:2 * n_ar])
    gamma = params[2 * n_ar]
    c = params[2 * n_ar + 1]

    # Unpack X_flat to get X (design matrix) and threshold variable
    total_cols = n_ar + 1  # AR design + threshold variable column
    n_obs = len(X_flat) // total_cols
    X_all = X_flat.reshape(n_obs, total_cols)

    X_ar = X_all[:, :n_ar]       # [const, y_{t-1}, ..., y_{t-p}]
    tv = X_all[:, -1]            # threshold variable y_{t-d}

    G = _logistic_transition(tv, gamma, c)

    y_pred = X_ar @ phi1 + (X_ar @ (phi2 - phi1)) * G
    return y_pred


def fit_star(
    series: pd.Series,
    p: int = 2,
    max_delay: int = 5,
    gamma_init: float = 1.0,
    n_restarts: int = 5,
    holdout: int = 30,
) -> STARResult:
    """Fit STAR (Smooth Transition AR) model.

    Replaces hard threshold with logistic transition G(·):
      y_t = φ1·X_t + (φ2 - φ1)·X_t·G(y_{t-d}; γ, c) + ε_t

    Estimated via nonlinear least squares (scipy.optimize.curve_fit)
    with multi-start for robustness.

    NOVELTY: transition midpoint c gives unsupervised fault initiation.

    Parameters
    ----------
    series : pd.Series
        Health Index series.
    p : int
        AR order per regime.
    max_delay : int
        Maximum delay d.
    gamma_init : float
        Initial γ for logistic transition.
    n_restarts : int
        Number of random restarts for curve_fit.
    holdout : int
        Hold-out window.

    Returns
    -------
    STARResult
    """
    y = series.dropna().values.astype(float)
    n = len(y)

    if n <= holdout + max_delay + p + 15:
        raise ValueError(f"Series too short ({n}) for STAR model.")

    y_train = y[:-holdout]
    y_test = y[-holdout:]
    n_train = len(y_train)

    best_rss = np.inf
    best_result: Optional[Dict] = None

    for d in range(1, max_delay + 1):
        start = max(p, d)
        if start >= n_train - 10:
            continue

        # Build target and design matrix
        Y = y_train[start:]
        n_obs = len(Y)

        X_ar = np.ones((n_obs, p + 1))  # [const, y_{t-1}, ..., y_{t-p}]
        for lag in range(1, p + 1):
            X_ar[:, lag] = y_train[start - lag: n_train - lag]

        tv = y_train[start - d: n_train - d]  # threshold variable

        # Pack X for curve_fit: [AR design | threshold var]
        X_all = np.column_stack([X_ar, tv])
        X_flat = X_all.flatten()

        n_ar = p + 1
        n_params = 2 * n_ar + 2  # phi1, phi2, gamma, c

        # Initial guess: phi1 from OLS on full data, phi2 = phi1, gamma=1, c=median
        try:
            beta_init = np.linalg.lstsq(X_ar, Y, rcond=None)[0]
        except Exception:
            beta_init = np.zeros(n_ar)

        c_init = float(np.median(tv))

        for restart in range(n_restarts):
            p0 = np.concatenate([
                beta_init + np.random.randn(n_ar) * 0.1 * restart,
                beta_init + np.random.randn(n_ar) * 0.1 * restart,
                [gamma_init * (1 + 0.5 * restart)],
                [c_init + np.random.randn() * np.std(tv) * 0.2],
            ])

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    popt, _ = curve_fit(
                        lambda x, *params: _star_model(x, *params, p=p, d=d),
                        X_flat,
                        Y,
                        p0=p0,
                        maxfev=5000,
                    )

                y_pred = _star_model(X_flat, *popt, p=p, d=d)
                rss = float(np.sum((Y - y_pred) ** 2))

                if rss < best_rss:
                    best_rss = rss
                    phi1 = popt[:n_ar]
                    phi2 = popt[n_ar:2 * n_ar]
                    gamma_opt = float(popt[2 * n_ar])
                    c_opt = float(popt[2 * n_ar + 1])

                    resid = Y - y_pred
                    aic, bic = _compute_aic_bic(resid, n_params)

                    best_result = {
                        "d": d, "gamma": gamma_opt, "c": c_opt,
                        "phi1": phi1, "phi2": phi2,
                        "aic": aic, "bic": bic,
                        "residuals": resid,
                    }
            except (RuntimeError, ValueError):
                continue

    if best_result is None:
        raise RuntimeError("STAR model failed — no convergence after all restarts.")

    d_best = best_result["d"]
    gamma_best = best_result["gamma"]
    c_best = best_result["c"]
    phi1 = best_result["phi1"]
    phi2 = best_result["phi2"]

    # Regime coefficients
    r1_coeffs = {"const": float(phi1[0])}
    for i in range(1, p + 1):
        r1_coeffs[f"ar.L{i}"] = float(phi1[i])

    r2_coeffs = {"const": float(phi2[0])}
    for i in range(1, p + 1):
        r2_coeffs[f"ar.L{i}"] = float(phi2[i])

    # Forecast (one-step-ahead with actual values)
    forecast_arr = np.zeros(holdout)
    for t in range(holdout):
        idx = n - holdout + t
        x_vec = np.array([1.0] + [y[idx - lag] for lag in range(1, p + 1)])
        tv_val = y[idx - d_best]
        G_val = _logistic_transition(np.array([tv_val]), gamma_best, c_best)[0]
        forecast_arr[t] = x_vec @ phi1 + (x_vec @ (phi2 - phi1)) * G_val

    rmse = float(np.sqrt(np.mean((forecast_arr - y_test) ** 2)))

    # Fault initiation: find the cycle where health_index ≈ c
    fault_cycle = _detect_fault_initiation_from_c(y, c_best)

    return STARResult(
        delay=d_best,
        threshold_c=c_best,
        gamma=gamma_best,
        regime1_coeffs=r1_coeffs,
        regime2_coeffs=r2_coeffs,
        aic=best_result["aic"],
        bic=best_result["bic"],
        rmse=rmse,
        residuals=best_result["residuals"],
        fault_initiation_cycle=fault_cycle,
        forecast=forecast_arr,
        actual_holdout=y_test,
        interpretation=(
            f"STAR(p={p}, d={d_best}, γ={gamma_best:.2f}, c={c_best:.4f}) — "
            f"AIC={best_result['aic']:.1f}, RMSE={rmse:.4f}. "
            f"Transition speed γ={'sharp' if gamma_best > 5 else 'gradual'}. "
            f"Fault initiation estimated at cycle ≈{fault_cycle}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Fault initiation detection (NOVELTY)
# ──────────────────────────────────────────────────────────────────────────────

def _detect_fault_initiation_from_c(y: np.ndarray, c: float) -> Optional[int]:
    """Estimate fault initiation cycle from STAR midpoint c.

    Finds the first cycle where HI crosses the threshold c (from above
    or below, depending on sign convention).

    Parameters
    ----------
    y : np.ndarray
        Full Health Index array.
    c : float
        STAR transition midpoint.

    Returns
    -------
    int or None
        Estimated fault initiation cycle index.
    """
    # Find first crossing of c
    for i in range(1, len(y)):
        if (y[i - 1] >= c > y[i]) or (y[i - 1] <= c < y[i]):
            return int(i)

    # Fallback: closest value to c
    idx = int(np.argmin(np.abs(y - c)))
    return idx


def detect_fault_initiation(
    series: pd.Series,
    star_result: STARResult,
) -> Dict:
    """Use STAR transition midpoint for unsupervised fault detection.

    Parameters
    ----------
    series : pd.Series
        Full Health Index series.
    star_result : STARResult
        Fitted STAR model result.

    Returns
    -------
    dict
        ``fault_cycle``, ``threshold_c``, ``hi_at_fault``, ``interpretation``.
    """
    y = series.dropna().values
    c = star_result.threshold_c
    fault_cycle = star_result.fault_initiation_cycle

    if fault_cycle is not None and 0 <= fault_cycle < len(y):
        hi_at_fault = float(y[fault_cycle])
    else:
        hi_at_fault = float(c)
        fault_cycle = _detect_fault_initiation_from_c(y, c)

    return {
        "fault_cycle": fault_cycle,
        "threshold_c": c,
        "gamma": star_result.gamma,
        "hi_at_fault": hi_at_fault,
        "interpretation": (
            f"STAR midpoint c={c:.4f} → fault initiation at cycle ≈{fault_cycle}. "
            f"HI at fault = {hi_at_fault:.4f}. "
            f"γ={star_result.gamma:.2f} → "
            f"{'gradual (progressive wear)' if star_result.gamma < 5 else 'abrupt (sudden failure)'}."
        ),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_regime_forecast(
    result: Union[TARResult, STARResult],
    title: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot actual vs regime-model forecast.

    Parameters
    ----------
    result : TARResult or STARResult
    title, save_path, show : standard plot params.

    Returns
    -------
    matplotlib.Figure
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

    if isinstance(result, STARResult):
        model_name = f"STAR(d={result.delay}, γ={result.gamma:.2f})"
    else:
        model_name = f"{result.model_type}(d={result.delay}, c={result.threshold:.3f})"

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


def plot_star_transition(
    series: pd.Series,
    star_result: STARResult,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot STAR logistic transition function overlaid on HI trajectory.

    Visualises the smooth healthy↔degraded regime switch, with the
    estimated fault initiation point marked.

    Parameters
    ----------
    series : pd.Series
        Full Health Index series.
    star_result : STARResult
        Fitted STAR result.
    save_path, show : standard plot params.

    Returns
    -------
    matplotlib.Figure
    """
    y = series.dropna().values
    x = np.arange(len(y))

    c = star_result.threshold_c
    gamma = star_result.gamma

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8),
                                    gridspec_kw={"height_ratios": [2, 1]})

    # Top: HI trajectory with fault initiation
    ax1.plot(x, y, color="#3a86ff", linewidth=1.2, alpha=0.85, label="Health Index")
    ax1.axhline(c, color="#ff006e", linestyle="--", linewidth=1.2,
                label=f"Threshold c = {c:.4f}")

    if star_result.fault_initiation_cycle is not None:
        fc = star_result.fault_initiation_cycle
        ax1.axvline(fc, color="#fb5607", linestyle=":", linewidth=1.5,
                    label=f"Fault initiation ≈ cycle {fc}")
        ax1.scatter([fc], [y[min(fc, len(y) - 1)]], color="#fb5607",
                    s=80, zorder=5, marker="v")

    ax1.set_title(
        f"STAR Regime Detection — γ={gamma:.2f}, c={c:.4f}",
        fontsize=13, fontweight="bold",
    )
    ax1.set_ylabel("Health Index", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3, linestyle="--")

    # Bottom: transition function G(y)
    y_range = np.linspace(float(y.min()), float(y.max()), 200)
    G = _logistic_transition(y_range, gamma, c)

    ax2.plot(y_range, G, color="#8338ec", linewidth=2)
    ax2.axvline(c, color="#ff006e", linestyle="--", linewidth=1)
    ax2.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    ax2.set_xlabel("Health Index value", fontsize=11)
    ax2.set_ylabel("G(y; γ, c)  [regime weight]", fontsize=11)
    ax2.set_title("Logistic Transition Function", fontsize=12)
    ax2.grid(True, alpha=0.3, linestyle="--")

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
