"""
VAR — Vector AutoRegression (§3.5).

Unlike the ARIMA family (univariate), VAR models multiple informative
sensors jointly in a system of simultaneous equations.  Enables:
  - Granger causality testing (inter-sensor dependency mapping)
  - Impulse Response Functions (shock propagation dynamics)
  - Multivariate forecasting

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
class VARResult:
    """Results from VAR model fit."""

    order: int                              # Selected lag order p
    sensor_columns: List[str]
    aic: float
    bic: float
    rmse_per_sensor: Dict[str, float]
    granger_causality: Dict[str, Dict]      # {(causing, caused): {f_stat, p_value, ...}}
    coefficients_summary: str
    residuals: Optional[np.ndarray] = None
    forecast: Optional[np.ndarray] = None
    actual_holdout: Optional[np.ndarray] = None
    irf_data: Optional[Dict] = None
    interpretation: str = ""


@dataclass
class GrangerResult:
    """Single Granger causality test result."""

    causing: str
    caused: str
    f_statistic: float
    p_value: float
    is_significant: bool
    interpretation: str


# ──────────────────────────────────────────────────────────────────────────────
# Sensor selection
# ──────────────────────────────────────────────────────────────────────────────

def select_var_sensors(
    df: pd.DataFrame,
    sensor_cols: List[str],
    rul_col: str = "rul",
    n: int = 4,
    method: str = "correlation",
) -> List[str]:
    """Select top-n sensors by mutual information or |corr(sensor, RUL)|.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data with sensors and RUL.
    sensor_cols : list of str
        Candidate sensor columns.
    rul_col : str
        RUL column name.
    n : int
        Number of sensors to select.
    method : str
        ``'correlation'`` or ``'mutual_info'``.

    Returns
    -------
    list of str
        Top-n sensor column names.
    """
    if rul_col not in df.columns:
        return sensor_cols[:n]

    if method == "mutual_info":
        try:
            from sklearn.feature_selection import mutual_info_regression

            X = df[sensor_cols].dropna()
            y = df.loc[X.index, rul_col]
            mi_scores = mutual_info_regression(X, y, random_state=42)
            ranked = sorted(zip(sensor_cols, mi_scores),
                            key=lambda x: x[1], reverse=True)
            return [s for s, _ in ranked[:n]]
        except Exception:
            method = "correlation"

    # Correlation-based fallback
    correlations = {}
    for col in sensor_cols:
        if col in df.columns:
            valid = df[[col, rul_col]].dropna()
            if len(valid) > 10:
                corr = np.corrcoef(valid[col], valid[rul_col])[0, 1]
                correlations[col] = abs(corr)

    ranked = sorted(correlations, key=correlations.get, reverse=True)
    return ranked[:n]


# ──────────────────────────────────────────────────────────────────────────────
# §3.5 VAR model
# ──────────────────────────────────────────────────────────────────────────────

def fit_var(
    df: pd.DataFrame,
    sensor_cols: List[str],
    engine_id_col: str = "engine_id",
    max_lags: int = 10,
    ic: str = "aic",
    holdout: int = 30,
    sample_engine: Optional[int] = None,
) -> VARResult:
    """Fit VAR(p) model on top sensors from a single engine trajectory.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data.
    sensor_cols : list of str
        Sensor columns to include in the VAR system.
    engine_id_col : str
        Engine ID column name.
    max_lags : int
        Maximum lag order to consider.
    ic : str
        Information criterion for lag selection (``'aic'``, ``'bic'``, ``'hqic'``).
    holdout : int
        Hold-out window for forecasting evaluation.
    sample_engine : int or None
        Engine ID to use.  If None, uses the longest trajectory.

    Returns
    -------
    VARResult
    """
    from statsmodels.tsa.vector_ar.var_model import VAR

    # Select engine
    if sample_engine is None:
        sample_engine = int(
            df.groupby(engine_id_col)["cycle"].count().idxmax()
        )

    engine_df = (
        df[df[engine_id_col] == sample_engine]
        .sort_values("cycle")
        .reset_index(drop=True)
    )

    # Extract sensor matrix
    valid_cols = [c for c in sensor_cols if c in engine_df.columns]
    if len(valid_cols) < 2:
        raise ValueError(f"Need >= 2 sensor columns for VAR, got {len(valid_cols)}.")

    data = engine_df[valid_cols].dropna()

    if len(data) <= holdout + max_lags + 5:
        raise ValueError(
            f"Engine {sample_engine} trajectory too short ({len(data)}) for VAR."
        )

    train, test = data.iloc[:-holdout], data.iloc[-holdout:]

    # Fit VAR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VAR(train)
        result = model.fit(maxlags=max_lags, ic=ic)

    selected_order = result.k_ar

    # Forecast
    forecast_arr = result.forecast(train.values[-selected_order:], steps=holdout)
    actual_arr = test.values

    # Per-sensor RMSE
    rmse_per_sensor = {}
    for i, col in enumerate(valid_cols):
        rmse = float(np.sqrt(np.mean((forecast_arr[:, i] - actual_arr[:, i]) ** 2)))
        rmse_per_sensor[col] = rmse

    avg_rmse = float(np.mean(list(rmse_per_sensor.values())))

    # AIC / BIC
    aic_val = float(result.aic)
    bic_val = float(result.bic)

    return VARResult(
        order=selected_order,
        sensor_columns=valid_cols,
        aic=aic_val,
        bic=bic_val,
        rmse_per_sensor=rmse_per_sensor,
        granger_causality={},
        coefficients_summary=str(result.summary()),
        residuals=result.resid.values,
        forecast=forecast_arr,
        actual_holdout=actual_arr,
        interpretation=(
            f"VAR({selected_order}) on {valid_cols} — "
            f"AIC={aic_val:.1f}, avg RMSE={avg_rmse:.4f}."
        ),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Granger causality
# ──────────────────────────────────────────────────────────────────────────────

def granger_causality_test(
    df: pd.DataFrame,
    sensor_cols: List[str],
    engine_id_col: str = "engine_id",
    max_lags: int = 10,
    ic: str = "aic",
    significance: float = 0.05,
    sample_engine: Optional[int] = None,
) -> List[GrangerResult]:
    """Run pairwise Granger causality tests for all sensor pairs.

    Tests: does history of ``causing`` help predict ``caused``?

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data.
    sensor_cols : list of str
        Sensors to test.
    significance : float
        Significance level.

    Returns
    -------
    list of GrangerResult
        All pairwise test results.
    """
    from statsmodels.tsa.vector_ar.var_model import VAR

    if sample_engine is None:
        sample_engine = int(
            df.groupby(engine_id_col)["cycle"].count().idxmax()
        )

    engine_df = (
        df[df[engine_id_col] == sample_engine]
        .sort_values("cycle")
        .reset_index(drop=True)
    )

    valid_cols = [c for c in sensor_cols if c in engine_df.columns]
    data = engine_df[valid_cols].dropna()

    if len(data) < max_lags + 10:
        return []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VAR(data)
        result = model.fit(maxlags=max_lags, ic=ic)

    granger_results: List[GrangerResult] = []

    for causing in valid_cols:
        for caused in valid_cols:
            if causing == caused:
                continue

            try:
                test_result = result.test_causality(
                    caused=caused, causing=causing, kind="f"
                )
                f_stat = float(test_result.test_statistic)
                p_value = float(test_result.pvalue)
                is_sig = p_value < significance

                granger_results.append(GrangerResult(
                    causing=causing,
                    caused=caused,
                    f_statistic=f_stat,
                    p_value=p_value,
                    is_significant=is_sig,
                    interpretation=(
                        f"{causing} → {caused}: F={f_stat:.2f}, p={p_value:.4f} — "
                        f"{'Granger causes ✓' if is_sig else 'No Granger causality'}"
                    ),
                ))
            except Exception:
                continue

    return granger_results


# ──────────────────────────────────────────────────────────────────────────────
# Impulse Response Function
# ──────────────────────────────────────────────────────────────────────────────

def impulse_response(
    df: pd.DataFrame,
    sensor_cols: List[str],
    engine_id_col: str = "engine_id",
    max_lags: int = 10,
    ic: str = "aic",
    periods: int = 10,
    sample_engine: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Dict:
    """Compute and plot Impulse Response Functions (IRF).

    Shows how a shock to one sensor propagates to others over
    ``periods`` subsequent cycles.  Reveals thermal coupling dynamics.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed data.
    sensor_cols : list of str
        Sensors included in the VAR.
    periods : int
        Number of response periods (default 10).
    save_path : str or Path, optional
        Save IRF plot.

    Returns
    -------
    dict
        ``irf_array`` (periods × n × n), ``sensor_columns``.
    """
    from statsmodels.tsa.vector_ar.var_model import VAR

    if sample_engine is None:
        sample_engine = int(
            df.groupby(engine_id_col)["cycle"].count().idxmax()
        )

    engine_df = (
        df[df[engine_id_col] == sample_engine]
        .sort_values("cycle")
        .reset_index(drop=True)
    )

    valid_cols = [c for c in sensor_cols if c in engine_df.columns]
    data = engine_df[valid_cols].dropna()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VAR(data)
        result = model.fit(maxlags=max_lags, ic=ic)
        irf = result.irf(periods)

    # Plot
    fig = irf.plot(orth=False)
    fig.suptitle(
        f"Impulse Response Functions — VAR({result.k_ar}) "
        f"[Engine {sample_engine}]",
        fontsize=13, fontweight="bold", y=1.02,
    )

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "irf_array": irf.irfs,          # (periods+1, n_vars, n_vars)
        "sensor_columns": valid_cols,
        "order": result.k_ar,
        "engine_id": sample_engine,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Granger causality heatmap
# ──────────────────────────────────────────────────────────────────────────────

def plot_granger_heatmap(
    granger_results: List[GrangerResult],
    sensor_cols: List[str],
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot Granger causality p-value heatmap.

    Parameters
    ----------
    granger_results : list of GrangerResult
        Pairwise test results.
    sensor_cols : list of str
        Sensor names (axes labels).
    save_path : str or Path, optional
        Save figure.
    show : bool
        Display interactively.

    Returns
    -------
    matplotlib.Figure
    """
    n = len(sensor_cols)
    pval_matrix = np.ones((n, n))

    col_idx = {col: i for i, col in enumerate(sensor_cols)}

    for gr in granger_results:
        if gr.causing in col_idx and gr.caused in col_idx:
            i = col_idx[gr.causing]
            j = col_idx[gr.caused]
            pval_matrix[i, j] = gr.p_value

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pval_matrix, cmap="RdYlGn", vmin=0, vmax=0.1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([c.replace("sensor_", "s") for c in sensor_cols],
                       rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels([c.replace("sensor_", "s") for c in sensor_cols],
                       fontsize=10)

    ax.set_xlabel("Caused (predicted)", fontsize=11)
    ax.set_ylabel("Causing (predictor)", fontsize=11)
    ax.set_title("Granger Causality p-values\n(green < 0.05 = significant)",
                 fontsize=13, fontweight="bold")

    # Annotate cells
    for i in range(n):
        for j in range(n):
            if i != j:
                txt = f"{pval_matrix[i, j]:.3f}"
                color = "white" if pval_matrix[i, j] < 0.03 else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        fontsize=9, color=color)

    plt.colorbar(im, ax=ax, label="p-value", shrink=0.8)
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
