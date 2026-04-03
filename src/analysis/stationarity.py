"""
Stationarity Test Battery — Part 2.2 & 2.5

Tests:
  - ADF  (Augmented Dickey-Fuller)
  - KPSS (Kwiatkowski-Phillips-Schmidt-Shin)
  - PP   (Phillips-Perron, via `arch` library)
  - ARCH-LM (Lagrange Multiplier test for conditional heteroskedasticity)

Outputs a summary DataFrame before any modelling so that
ARIMA differencing order `d` is data-driven, not assumed.

Author: Turbofan RUL Forecasting Project
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

# ──────────────────────────────────────────────────────────────────────────────
# Test helpers
# ──────────────────────────────────────────────────────────────────────────────

def run_adf_test(
    series: pd.Series,
    regression: str = "ct",
    autolag: str = "AIC",
) -> Dict:
    """Augmented Dickey-Fuller unit-root test.

    H0: series has a unit root (non-stationary).
    Reject H0 at p < 0.05 → series is stationary.

    Parameters
    ----------
    series : pd.Series
        Time series to test (must be non-empty, no NaN).
    regression : str
        'ct' includes constant + trend (correct for degrading sensor data).
    autolag : str
        Lag-selection criterion ('AIC', 'BIC', 't-stat').

    Returns
    -------
    dict
        Keys: stat, pval, usedlag, nobs, critical_values, icbest, reject_h0
    """
    series_clean = series.dropna()
    if len(series_clean) < 20:
        return {"pval": np.nan, "stat": np.nan, "usedlag": np.nan,
                "nobs": len(series_clean), "reject_h0": None,
                "critical_values": {}, "icbest": np.nan}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = adfuller(series_clean, maxlag=None, autolag=autolag,
                          regression=regression)

    stat, pval, usedlag, nobs, crit_vals, icbest = result
    return {
        "stat": stat,
        "pval": pval,
        "usedlag": int(usedlag),
        "nobs": int(nobs),
        "critical_values": crit_vals,
        "icbest": icbest,
        "reject_h0": bool(pval < 0.05),   # reject H0 → stationary
    }


def run_kpss_test(
    series: pd.Series,
    regression: str = "ct",
    nlags: str = "auto",
) -> Dict:
    """KPSS stationarity test.

    H0: series IS stationary (opposite null from ADF).
    Reject H0 at p < 0.05 → series is NON-stationary.

    Parameters
    ----------
    series : pd.Series
        Time series to test.
    regression : str
        'ct' includes constant + trend.
    nlags : str or int
        Lag selection ('auto' recommended).

    Returns
    -------
    dict
        Keys: stat, pval, lags, critical_values, reject_h0
    """
    series_clean = series.dropna()
    if len(series_clean) < 20:
        return {"pval": np.nan, "stat": np.nan, "lags": np.nan,
                "reject_h0": None, "critical_values": {}}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, lags, crit_vals = kpss(series_clean, regression=regression,
                                            nlags=nlags)
    return {
        "stat": stat,
        "pval": pval,  # statsmodels KPSS p-values are interpolated (≤0.01 or ≥0.1)
        "lags": int(lags),
        "critical_values": crit_vals,
        "reject_h0": bool(pval < 0.05),   # reject H0 → NON-stationary
    }


def run_pp_test(series: pd.Series) -> Dict:
    """Phillips-Perron unit-root test (via `arch` library).

    Preferred over ADF when ARCH effects are present (heteroskedastic errors).
    H0: unit root present (non-stationary).
    Reject H0 at p < 0.05 → stationary.

    Parameters
    ----------
    series : pd.Series
        Time series to test.

    Returns
    -------
    dict
        Keys: stat, pval, lags, reject_h0
    """
    series_clean = series.dropna()
    if len(series_clean) < 20:
        return {"pval": np.nan, "stat": np.nan, "lags": np.nan, "reject_h0": None}

    try:
        from arch.unitroot import PhillipsPerron
        pp = PhillipsPerron(series_clean, trend="ct")
        result = pp.summary()  # fits the test

        return {
            "stat": pp.stat,
            "pval": pp.pvalue,
            "lags": pp.lags,
            "reject_h0": bool(pp.pvalue < 0.05),
        }
    except ImportError:
        warnings.warn("arch library not installed — PP test skipped.", stacklevel=2)
        return {"pval": np.nan, "stat": np.nan, "lags": np.nan, "reject_h0": None}
    except Exception as exc:
        warnings.warn(f"PP test failed: {exc}", stacklevel=2)
        return {"pval": np.nan, "stat": np.nan, "lags": np.nan, "reject_h0": None}


def run_arch_lm_test(series: pd.Series, nlags: int = 5) -> Dict:
    """ARCH-LM Lagrange Multiplier test for conditional heteroskedasticity.

    Why: turbofan sensor noise increases as components degrade (time-varying
    variance). Significant ARCH effects → GARCH modelling is needed for
    correct prediction intervals; ADF assumptions violated → prefer PP test.

    Parameters
    ----------
    series : pd.Series
        Residual series (e.g. from ARIMA fit) or raw sensor series.
    nlags : int
        Number of lags to include (default 5 per specification).

    Returns
    -------
    dict
        Keys: lm_stat, lm_pval, f_stat, f_pval, arch_effects_present
    """
    series_clean = series.dropna()
    if len(series_clean) < nlags + 10:
        return {"lm_stat": np.nan, "lm_pval": np.nan,
                "f_stat": np.nan, "f_pval": np.nan,
                "arch_effects_present": None}

    try:
        from arch.univariate import arch_model
        # Square the series residuals → test for autocorrelation in squared values
        squared = series_clean ** 2
        # Use statsmodels het_arch for a clean LM test
        from statsmodels.stats.diagnostic import het_arch
        lm_stat, lm_pval, f_stat, f_pval = het_arch(series_clean, nlags=nlags)
        return {
            "lm_stat": lm_stat,
            "lm_pval": lm_pval,
            "f_stat": f_stat,
            "f_pval": f_pval,
            "arch_effects_present": bool(lm_pval < 0.05),
        }
    except Exception as exc:
        warnings.warn(f"ARCH-LM test failed: {exc}", stacklevel=2)
        return {"lm_stat": np.nan, "lm_pval": np.nan,
                "f_stat": np.nan, "f_pval": np.nan,
                "arch_effects_present": None}


# ──────────────────────────────────────────────────────────────────────────────
# Interpretation helpers
# ──────────────────────────────────────────────────────────────────────────────

def _interpret_pair(adf_reject: Optional[bool], kpss_reject: Optional[bool]) -> Tuple[bool, int]:
    """Map ADF/KPSS decision pair to (needs_diff, suggested_d).

    ADF H0: unit root         → reject (True)  means STATIONARY
    KPSS H0: stationarity     → reject (True)  means NON-STATIONARY

    Decision matrix:
        ADF reject=True,  KPSS reject=False → STATIONARY  (d=0)
        ADF reject=False, KPSS reject=True  → NON-STATIONARY (d=1)
        Both reject                          → FRACTIONALLY INTEGRATED / STRUCTURAL BREAK
        Neither reject                       → INSUFFICIENT DATA / AMBIGUOUS
    """
    if adf_reject is None or kpss_reject is None:
        return False, 0

    if adf_reject and not kpss_reject:
        return False, 0        # Stationary
    elif not adf_reject and kpss_reject:
        return True, 1         # Non-stationary → first difference
    elif adf_reject and kpss_reject:
        return True, 1         # Fractionally integrated, treat as d=1
    else:
        return False, 0        # Ambiguous / insufficient


# ──────────────────────────────────────────────────────────────────────────────
# Summary table
# ──────────────────────────────────────────────────────────────────────────────

def build_stationarity_table(
    df: pd.DataFrame,
    sensor_cols: List[str],
    health_index_col: Optional[str] = "health_index",
    engine_id_col: str = "engine_id",
    sample_engine: Optional[int] = None,
    print_table: bool = True,
) -> pd.DataFrame:
    """Build the stationarity summary table required by Part 2.2.

    Runs ADF + KPSS + PP tests on each sensor (and the Health Index if present)
    for a SINGLE representative engine trajectory (tests require a univariate
    non-indexed sequence, not the entire cross-sectional dataset).

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe with engine_id, cycle, sensor columns.
    sensor_cols : list of str
        Retained (informative) sensor columns to test.
    health_index_col : str or None
        If provided and present in df, also test the HI series.
    engine_id_col : str
        Engine ID column name.
    sample_engine : int or None
        Which engine to use. If None, uses the engine with the most cycles.
    print_table : bool
        If True, print the formatted table to stdout.

    Returns
    -------
    pd.DataFrame
        Columns: [sensor, adf_pval, kpss_pval, pp_pval, needs_diff, suggested_d]
    """
    # Select representative engine (longest trajectory)
    if sample_engine is None:
        sample_engine = (
            df.groupby(engine_id_col)["cycle"].count().idxmax()
        )

    engine_df = df[df[engine_id_col] == sample_engine].sort_values("cycle")

    # Columns to test
    cols_to_test = list(sensor_cols)
    if health_index_col and health_index_col in df.columns:
        cols_to_test.append(health_index_col)

    rows = []
    for col in cols_to_test:
        if col not in engine_df.columns:
            continue

        series = engine_df[col].reset_index(drop=True)

        adf_res  = run_adf_test(series)
        kpss_res = run_kpss_test(series)
        pp_res   = run_pp_test(series)

        needs_diff, suggested_d = _interpret_pair(
            adf_res.get("reject_h0"),
            kpss_res.get("reject_h0"),
        )

        rows.append({
            "sensor":     col,
            "adf_stat":   round(adf_res.get("stat", np.nan), 4),
            "adf_pval":   round(adf_res.get("pval", np.nan), 4),
            "kpss_stat":  round(kpss_res.get("stat", np.nan), 4),
            "kpss_pval":  round(kpss_res.get("pval", np.nan), 4),
            "pp_stat":    round(pp_res.get("stat", np.nan), 4),
            "pp_pval":    round(pp_res.get("pval", np.nan), 4),
            "needs_diff": needs_diff,
            "suggested_d": suggested_d,
        })

    result_df = pd.DataFrame(rows)

    if print_table and not result_df.empty:
        _print_stationarity_table(result_df, sample_engine)

    return result_df


def _print_stationarity_table(df: pd.DataFrame, engine_id: int) -> None:
    """Pretty-print the stationarity summary table."""
    sep = "─" * 90
    print(f"\n{sep}")
    print(f"  STATIONARITY DIAGNOSTIC TABLE  (engine {engine_id})")
    print(sep)
    print(
        f"  {'Sensor':<18} {'ADF p-val':>10} {'KPSS p-val':>11} {'PP p-val':>9} "
        f"{'NeedsDiff':>10} {'d':>4}"
    )
    print(sep)
    for _, row in df.iterrows():
        adf  = f"{row['adf_pval']:.4f}" if not np.isnan(row['adf_pval']) else "  N/A  "
        kpss = f"{row['kpss_pval']:.4f}" if not np.isnan(row['kpss_pval']) else "  N/A  "
        pp   = f"{row['pp_pval']:.4f}"   if not np.isnan(row['pp_pval'])   else "  N/A  "

        adf_flag  = " *" if row['adf_pval']  < 0.05 else "  "
        kpss_flag = " *" if row['kpss_pval'] < 0.05 else "  "

        needs = "YES" if row['needs_diff'] else "no"

        print(
            f"  {row['sensor']:<18} {adf}{adf_flag:>3} {kpss}{kpss_flag:>2} "
            f"   {pp:>9}   {needs:>9}   {int(row['suggested_d']):>2}"
        )
    print(sep)
    print("  * p < 0.05 | ADF: reject H0 → stationary | KPSS: reject H0 → NON-stationary")
    print(sep)


# ──────────────────────────────────────────────────────────────────────────────
# Convenience runner (sensor-level ARCH-LM on ARIMA residuals)
# ──────────────────────────────────────────────────────────────────────────────

def run_arch_lm_on_arima_residuals(
    series: pd.Series,
    arima_order: Tuple[int, int, int] = (1, 1, 1),
    nlags: int = 5,
) -> Dict:
    """Fit ARIMA(p,d,q) to a series, extract residuals, run ARCH-LM.

    Parameters
    ----------
    series : pd.Series
        The time series (e.g. Health Index for one engine).
    arima_order : tuple
        (p, d, q) ARIMA order.  Default (1,1,1) per specification.
    nlags : int
        ARCH-LM lag count.

    Returns
    -------
    dict
        Combined ARIMA fit info + ARCH-LM test results.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA

        series_clean = series.dropna()
        if len(series_clean) < 30:
            return {"error": "Insufficient observations for ARIMA fit."}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model  = ARIMA(series_clean, order=arima_order)
            fitted = model.fit()

        residuals = pd.Series(fitted.resid, name="arima_residuals")
        arch_res  = run_arch_lm_test(residuals, nlags=nlags)

        return {
            "arima_order": arima_order,
            "arima_aic":   fitted.aic,
            "arima_bic":   fitted.bic,
            **arch_res,
        }
    except Exception as exc:
        return {"error": str(exc)}
