"""
Structural Break Detection — Part 2.4

Turbofan engines transition from healthy → degrading regime at fault
initiation. This appears as a structural break in sensor dynamics and
is the quantitative justification for TAR/SETAR/STAR models.

Tests:
  - CUSUM (OLS residuals) — parameter instability
  - Bai-Perron via `ruptures` — multiple breakpoint detection

Author: Turbofan RUL Forecasting Project
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# CUSUM test
# ──────────────────────────────────────────────────────────────────────────────

def run_cusum_test(
    residuals: pd.Series,
    significance: float = 0.05,
) -> Dict:
    """CUSUM test on ARIMA residuals for structural parameter instability.

    Applies `statsmodels.stats.diagnostic.breaks_cusumolsresid`.
    A significant CUSUM statistic → the regression coefficients are NOT
    stable over the sample → a regime model is needed.

    Parameters
    ----------
    residuals : pd.Series
        ARIMA (or OLS) residuals.
    significance : float
        Significance level for critical value lookup (default 0.05).

    Returns
    -------
    dict
        Keys: cusum_stat, pval, structural_break_detected,
              cusum_path (array of cumulative deviations)
    """
    try:
        from statsmodels.stats.diagnostic import breaks_cusumolsresid

        res_clean = residuals.dropna().values
        if len(res_clean) < 20:
            return {"cusum_stat": np.nan, "pval": np.nan,
                    "structural_break_detected": None, "cusum_path": []}

        stat, pval = breaks_cusumolsresid(res_clean)

        # Compute cumulative sum path for plotting
        cusum_path = np.cumsum(res_clean - res_clean.mean())
        cusum_path = cusum_path / (res_clean.std() * np.sqrt(len(res_clean)))

        return {
            "cusum_stat": stat,
            "pval": pval,
            "structural_break_detected": bool(pval < significance),
            "cusum_path": cusum_path,
        }
    except ImportError:
        warnings.warn("statsmodels not installed — CUSUM test skipped.", stacklevel=2)
        return {"cusum_stat": np.nan, "pval": np.nan,
                "structural_break_detected": None, "cusum_path": []}
    except Exception as exc:
        warnings.warn(f"CUSUM test failed: {exc}", stacklevel=2)
        return {"cusum_stat": np.nan, "pval": np.nan,
                "structural_break_detected": None, "cusum_path": []}


def plot_cusum(
    cusum_path: np.ndarray,
    title: str = "CUSUM Test",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot the CUSUM path with asymptotic 5% boundary bands."""
    n = len(cusum_path)
    t = np.arange(1, n + 1) / n

    # Asymptotic 5% boundary: ±(a + 2·a·t) where a ≈ 0.948
    a = 0.948
    upper = a + 2 * a * t
    lower = -upper

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, cusum_path, color="#3a86ff", linewidth=1.4, label="CUSUM path")
    ax.fill_between(t, lower, upper, alpha=0.15, color="#ff006e",
                    label="5% confidence band")
    ax.plot(t, upper, color="#ff006e", linewidth=0.8, linestyle="--")
    ax.plot(t, lower, color="#ff006e", linewidth=0.8, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Normalised time", fontsize=11)
    ax.set_ylabel("Standardised CUSUM", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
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


# ──────────────────────────────────────────────────────────────────────────────
# Bai-Perron multiple breakpoint detection
# ──────────────────────────────────────────────────────────────────────────────

def run_bai_perron(
    series: pd.Series,
    model: str = "rbf",
    min_size: int = 10,
    jump: int = 1,
    pen: Optional[float] = None,
) -> Dict:
    """Bai-Perron-style multiple breakpoint detection via `ruptures`.

    Uses PELT (Pruned Exact Linear Time) algorithm which finds ALL
    changepoints in O(n) rather than testing a single candidate break
    like the Chow test. Identifies fault initiation cycle automatically.

    Parameters
    ----------
    series : pd.Series
        Univariate sensor or Health Index time series.
    model : str
        Ruptures cost function. 'rbf' (radial basis) detects mean+variance
        shifts. 'l2' detects mean shifts only.
    min_size : int
        Minimum segment length between breakpoints.
    jump : int
        Sampling step for candidate breakpoint locations.
    pen : float or None
        Penalty for each additional breakpoint.
        If None, uses modified BIC heuristic: pen = log(n).

    Returns
    -------
    dict
        Keys: breakpoints (list of indices), n_breaks, cycle_breakpoints
    """
    try:
        import ruptures as rpt

        arr = series.dropna().values.reshape(-1, 1)
        n   = len(arr)

        if n < 2 * min_size:
            return {"breakpoints": [], "n_breaks": 0, "cycle_breakpoints": []}

        if pen is None:
            pen = np.log(n)

        algo = rpt.Pelt(model=model, min_size=min_size, jump=jump).fit(arr)
        bkps = algo.predict(pen=pen)

        # ruptures returns breakpoints as END indices (exclusive),
        # the last element is always `n` (total length) — strip it.
        break_indices = [b - 1 for b in bkps if b < n]

        # Map indices back to original series index values (cycle numbers)
        clean_series = series.dropna()
        try:
            cycle_bkps = [clean_series.index[i] for i in break_indices]
        except (IndexError, TypeError):
            cycle_bkps = break_indices

        return {
            "breakpoints":       break_indices,
            "n_breaks":          len(break_indices),
            "cycle_breakpoints": cycle_bkps,
        }
    except ImportError:
        warnings.warn("ruptures library not installed — Bai-Perron test skipped.", stacklevel=2)
        return {"breakpoints": [], "n_breaks": 0, "cycle_breakpoints": []}
    except Exception as exc:
        warnings.warn(f"Bai-Perron detection failed: {exc}", stacklevel=2)
        return {"breakpoints": [], "n_breaks": 0, "cycle_breakpoints": []}


def plot_breakpoints(
    series: pd.Series,
    breakpoints: List[int],
    title: str = "Structural Break Detection",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot time series with detected breakpoints marked.

    Parameters
    ----------
    series : pd.Series
        Sensor or Health Index series.
    breakpoints : list of int
        Index positions (not cycle numbers) of detected breaks.
    title : str
        Plot title.
    save_path : str or Path, optional
        Save figure to this path.
    show : bool
        Display interactively.

    Returns
    -------
    matplotlib.Figure
    """
    fig, ax = plt.subplots(figsize=(12, 4))

    x = np.arange(len(series))
    ax.plot(x, series.values, color="#3a86ff", linewidth=1.2,
            label=series.name or "series", alpha=0.85)

    colors = ["#ff006e", "#fb5607", "#ffbe0b", "#8338ec", "#06d6a0"]
    for i, bkp in enumerate(breakpoints):
        c = colors[i % len(colors)]
        ax.axvline(bkp, color=c, linestyle="--", linewidth=1.5,
                   label=f"Break at i={bkp}")
        ax.annotate(f"Break {i+1}", xy=(bkp, ax.get_ylim()[1]),
                    fontsize=8, color=c, ha="center",
                    arrowprops=dict(arrowstyle="-", color=c))

    ax.set_xlabel("Cycle index", fontsize=11)
    ax.set_ylabel(series.name or "value", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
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


# ──────────────────────────────────────────────────────────────────────────────
# Chow test (manual F-test at known break point)
# ──────────────────────────────────────────────────────────────────────────────

def run_chow_test(
    series: pd.Series,
    break_index: int,
) -> Dict:
    """Chow test for a structural break at a known cycle index.

    Splits the series into two segments at `break_index` and tests
    whether OLS regression coefficients are equal (H0: no break).

    The regressor is a simple time trend (index 0,1,...,n-1).

    Parameters
    ----------
    series : pd.Series
        Univariate time series.
    break_index : int
        Suspected breakpoint (0-based index into the series).

    Returns
    -------
    dict
        Keys: f_stat, pval, break_confirmed
    """
    try:
        from scipy import stats as sp_stats
        import numpy as np

        y = series.dropna().values
        n = len(y)

        if break_index <= 2 or break_index >= n - 2:
            return {"f_stat": np.nan, "pval": np.nan, "break_confirmed": None}

        x = np.arange(n).reshape(-1, 1)
        x_with_const = np.column_stack([np.ones(n), x])

        y1 = y[:break_index]
        x1 = x_with_const[:break_index]

        y2 = y[break_index:]
        x2 = x_with_const[break_index:]

        def ols_rss(Y, X):
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            resid = Y - X @ beta
            return resid @ resid

        rss_unrestricted = ols_rss(y1, x1) + ols_rss(y2, x2)
        rss_restricted   = ols_rss(y, x_with_const)

        k  = x_with_const.shape[1]
        df1 = k
        df2 = n - 2 * k

        if df2 <= 0 or rss_unrestricted <= 0:
            return {"f_stat": np.nan, "pval": np.nan, "break_confirmed": None}

        f_stat = ((rss_restricted - rss_unrestricted) / df1) / (rss_unrestricted / df2)
        pval   = 1 - sp_stats.f.cdf(f_stat, df1, df2)

        return {
            "f_stat":          f_stat,
            "pval":            pval,
            "break_confirmed": bool(pval < 0.05),
        }
    except Exception as exc:
        warnings.warn(f"Chow test failed: {exc}", stacklevel=2)
        return {"f_stat": np.nan, "pval": np.nan, "break_confirmed": None}
