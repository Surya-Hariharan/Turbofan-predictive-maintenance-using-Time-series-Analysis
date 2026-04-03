"""
ACF / PACF Diagnostics & Spectral Analysis — Part 2.3

Implements:
  - Dual ACF/PACF plots with Bartlett confidence bands
  - Ljung-Box Q test on model residuals
  - Periodogram / spectral analysis to identify dominant frequencies
  - Top-N informative sensor selection by |corr(sensor, RUL)|

Author: Turbofan RUL Forecasting Project
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ──────────────────────────────────────────────────────────────────────────────
# ACF / PACF plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_acf_pacf(
    series: pd.Series,
    title: str = "ACF / PACF",
    nlags: int = 40,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot ACF and PACF side-by-side for ARIMA order identification.

    Reading guide:
      - ACF cuts off at lag q  → MA(q) component
      - PACF cuts off at lag p → AR(p) component
      - Both decay exponentially → mixed ARMA present

    Parameters
    ----------
    series : pd.Series
        Time series (after differencing if d=1).
    title : str
        Figure title / suptitle.
    nlags : int
        Number of lags (default 40 per specification).
    save_path : str or Path, optional
        If provided, save figure to this path.
    show : bool
        If True, display figure interactively.

    Returns
    -------
    matplotlib.Figure
    """
    series_clean = series.dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    # ACF
    try:
        plot_acf(
            series_clean,
            lags=min(nlags, len(series_clean) // 2 - 1),
            ax=axes[0],
            alpha=0.05,
            zero=False,
            title="Autocorrelation Function (ACF)",
        )
    except Exception:
        axes[0].text(0.5, 0.5, "ACF failed (too few points)",
                     ha="center", va="center", transform=axes[0].transAxes)

    # PACF
    try:
        plot_pacf(
            series_clean,
            lags=min(nlags, len(series_clean) // 2 - 1),
            ax=axes[1],
            alpha=0.05,
            zero=False,
            method="ywm",
            title="Partial Autocorrelation Function (PACF)",
        )
    except Exception:
        axes[1].text(0.5, 0.5, "PACF failed (too few points)",
                     ha="center", va="center", transform=axes[1].transAxes)

    for ax in axes:
        ax.set_xlabel("Lag (cycles)", fontsize=11)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.axhline(0, color="black", linewidth=0.8)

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


# ──────────────────────────────────────────────────────────────────────────────
# Ljung-Box test
# ──────────────────────────────────────────────────────────────────────────────

def run_ljungbox(
    residuals: pd.Series,
    lags: List[int] | None = None,
) -> pd.DataFrame:
    """Ljung-Box Q test for residual autocorrelation.

    Use after fitting ARIMA/SARIMA to check model adequacy.
      p > 0.05 → residuals are white noise → model is adequate
      p < 0.05 → autocorrelation remains → increase p or q

    Parameters
    ----------
    residuals : pd.Series
        Model residuals.
    lags : list of int
        Lags to test (default [5, 10, 20] per specification).

    Returns
    -------
    pd.DataFrame
        Columns: [lag, lb_stat, lb_pval, white_noise]
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    if lags is None:
        lags = [5, 10, 20]

    residuals_clean = residuals.dropna()
    max_lag = len(residuals_clean) - 1

    valid_lags = [lag for lag in lags if lag < max_lag]
    if not valid_lags:
        return pd.DataFrame(columns=["lag", "lb_stat", "lb_pval", "white_noise"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = acorr_ljungbox(residuals_clean, lags=valid_lags, return_df=True)

    result = result.reset_index()
    result.columns = ["lag", "lb_stat", "lb_pval"]
    result["white_noise"] = result["lb_pval"] > 0.05

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Periodogram / spectral analysis
# ──────────────────────────────────────────────────────────────────────────────

def compute_periodogram(
    series: pd.Series,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Dict:
    """Compute periodogram to identify dominant frequencies.

    Dominant frequency f → seasonal period s = 1/f.
    This determines `s` for the SARIMA seasonal component.

    Parameters
    ----------
    series : pd.Series
        Time series (after removing trend/differencing if needed).
    save_path : str or Path, optional
        If provided, save periodogram plot.
    show : bool
        Display figure interactively.

    Returns
    -------
    dict
        Keys: dominant_freq, dominant_period, power_spectrum, frequencies
    """
    from scipy.signal import periodogram as sp_periodogram

    series_clean = series.dropna().values

    # Detrend: remove linear trend before spectral analysis
    from scipy.signal import detrend
    series_clean = detrend(series_clean)

    freqs, power = sp_periodogram(series_clean, fs=1.0, scaling="density")

    # Exclude DC (zero frequency)
    nonzero = freqs > 0
    freqs_nz = freqs[nonzero]
    power_nz = power[nonzero]

    # Dominant frequency (peak power)
    dominant_idx  = np.argmax(power_nz)
    dominant_freq = freqs_nz[dominant_idx]
    dominant_period = int(round(1.0 / dominant_freq)) if dominant_freq > 0 else np.inf

    # Plot
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(freqs_nz, power_nz, linewidth=0.8, color="#3a86ff")
    ax.axvline(dominant_freq, color="#ff006e", linestyle="--",
               label=f"Dominant f={dominant_freq:.4f}  →  period≈{dominant_period} cycles")
    ax.set_xlabel("Frequency (cycles⁻¹)", fontsize=11)
    ax.set_ylabel("Power Spectral Density (log)", fontsize=11)
    ax.set_title(f"Periodogram — {series.name}", fontsize=13)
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

    return {
        "dominant_freq":   dominant_freq,
        "dominant_period": dominant_period,
        "frequencies":     freqs_nz,
        "power_spectrum":  power_nz,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Sensor selection helper
# ──────────────────────────────────────────────────────────────────────────────

def select_top_sensors(
    df: pd.DataFrame,
    sensor_cols: List[str],
    rul_col: str = "rul",
    n: int = 4,
) -> List[str]:
    """Return top-n sensors by absolute Pearson correlation with RUL.

    Used to choose which sensors to plot ACF/PACF for (specification
    requests 3–4 most informative sensors).

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with sensor and RUL columns.
    sensor_cols : list of str
        Candidate sensor columns.
    rul_col : str
        RUL column name.
    n : int
        Number of top sensors to return.

    Returns
    -------
    list of str
        Sensor column names ranked by |correlation with RUL|, descending.
    """
    if rul_col not in df.columns:
        raise ValueError(f"RUL column '{rul_col}' not found.")

    correlations = {}
    for col in sensor_cols:
        if col in df.columns:
            corr = df[[col, rul_col]].dropna().corr().iloc[0, 1]
            correlations[col] = abs(corr)

    ranked = sorted(correlations, key=correlations.get, reverse=True)
    return ranked[:n]


# ──────────────────────────────────────────────────────────────────────────────
# Batch plot helper
# ──────────────────────────────────────────────────────────────────────────────

def plot_acf_pacf_batch(
    df: pd.DataFrame,
    series_names: List[str],
    engine_id: int,
    engine_id_col: str = "engine_id",
    cycle_col: str = "cycle",
    diff_order: Dict[str, int] | None = None,
    nlags: int = 40,
    save_dir: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot ACF/PACF for multiple series from a single engine trajectory.

    Automatically differences each series according to `diff_order`
    (from the stationarity table) before plotting.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    series_names : list of str
        Column names to plot (Health Index + top sensors).
    engine_id : int
        Which engine trajectory to use.
    engine_id_col : str
        Engine ID column.
    cycle_col : str
        Cycle column (used for sorting).
    diff_order : dict, optional
        {column_name: d} for differencing. If None → no differencing.
    nlags : int
        ACF/PACF lag count.
    save_dir : str or Path, optional
        Directory to save plots.
    show : bool
        Display interactively.
    """
    if diff_order is None:
        diff_order = {}

    engine_df = (
        df[df[engine_id_col] == engine_id]
        .sort_values(cycle_col)
        .reset_index(drop=True)
    )

    for col in series_names:
        if col not in engine_df.columns:
            continue

        series = engine_df[col].copy()
        d = diff_order.get(col, 0)

        if d > 0:
            for _ in range(d):
                series = series.diff().dropna()
            series_title = f"{col}  [diff={d}]  engine {engine_id}"
        else:
            series_title = f"{col}  engine {engine_id}"

        series.name = col

        save_path = None
        if save_dir:
            save_path = Path(save_dir) / f"acf_pacf_{col.replace(' ', '_')}.png"

        plot_acf_pacf(series, title=series_title, nlags=nlags,
                      save_path=save_path, show=show)
