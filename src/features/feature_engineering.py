"""
Feature engineering utilities for time series RUL prediction.

This module provides functions for creating derived features from raw sensor
data, including rolling statistics, lag features, degradation rates, and
variance-based feature selection.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: List[str],
    windows: List[int] = None,
    engine_id_col: str = "engine_id",
) -> pd.DataFrame:
    """
    Add rolling window statistics (mean, std) for sensor columns.

    Computes rolling mean and rolling standard deviation within each engine's
    sequence to avoid data leakage across engines. Missing values are handled
    with forward fill then backward fill.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with sensor readings and engine identifiers.
    sensor_cols : list[str]
        List of sensor column names to compute rolling features for.
    windows : list[int], optional
        List of window sizes for rolling computation (default: [5, 10, 20]).
    engine_id_col : str, optional
        Column name for engine identifiers (default: 'engine_id').

    Returns
    -------
    pd.DataFrame
        Input dataframe with added columns:
        '{sensor}_rolling_mean_{w}' and '{sensor}_rolling_std_{w}'
        for each sensor and window size.
    """
    if windows is None:
        windows = [5, 10, 20]

    result = df.copy()

    for sensor in sensor_cols:
        for window in windows:
            # Group by engine to avoid cross-engine leakage
            rolling_mean = result.groupby(engine_id_col)[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            rolling_std = result.groupby(engine_id_col)[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )

            # Handle NaN values: forward fill then backward fill
            rolling_mean = rolling_mean.fillna(method="ffill").fillna(
                method="bfill"
            )
            rolling_std = rolling_std.fillna(method="ffill").fillna(
                method="bfill"
            )

            result[f"{sensor}_rolling_mean_{window}"] = rolling_mean
            result[f"{sensor}_rolling_std_{window}"] = rolling_std

    return result


def add_lag_features(
    df: pd.DataFrame,
    sensor_cols: List[str],
    lags: List[int] = None,
    engine_id_col: str = "engine_id",
) -> pd.DataFrame:
    """
    Add lagged (shifted) sensor features within each engine sequence.

    Creates shifted versions of sensor readings to capture temporal dependencies.
    Shifts are computed per-engine to prevent cross-engine leakage. Values at
    the start of each engine's sequence are forward-filled from subsequent rows.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with sensor readings and engine identifiers.
    sensor_cols : list[str]
        List of sensor column names to lag.
    lags : list[int], optional
        List of lag steps (default: [1, 3, 5]).
    engine_id_col : str, optional
        Column name for engine identifiers (default: 'engine_id').

    Returns
    -------
    pd.DataFrame
        Input dataframe with added columns '{sensor}_lag_{n}'
        for each sensor and lag value.
    """
    if lags is None:
        lags = [1, 3, 5]

    result = df.copy()

    for sensor in sensor_cols:
        for lag in lags:
            # Shift within each engine group
            lag_col = result.groupby(engine_id_col)[sensor].transform(
                lambda x: x.shift(lag)
            )

            # Forward fill then backward fill to handle lag boundaries
            lag_col = lag_col.fillna(method="ffill").fillna(method="bfill")

            result[f"{sensor}_lag_{lag}"] = lag_col

    return result


def add_degradation_rate(
    df: pd.DataFrame,
    sensor_cols: List[str],
    engine_id_col: str = "engine_id",
) -> pd.DataFrame:
    """
    Add first-difference (degradation rate) features per engine.

    Computes the change in sensor values between consecutive time steps
    within each engine's sequence. This captures the rate of sensor change,
    useful for degradation modeling.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with sensor readings and engine identifiers.
    sensor_cols : list[str]
        List of sensor column names to compute differences for.
    engine_id_col : str, optional
        Column name for engine identifiers (default: 'engine_id').

    Returns
    -------
    pd.DataFrame
        Input dataframe with added columns '{sensor}_delta'
        for each sensor (first difference).
    """
    result = df.copy()

    for sensor in sensor_cols:
        # Compute difference within each engine group
        delta_col = result.groupby(engine_id_col)[sensor].transform(
            lambda x: x.diff()
        )

        # Fill initial NaN (first row of each engine) with 0
        delta_col = delta_col.fillna(0)

        result[f"{sensor}_delta"] = delta_col

    return result


def select_features_by_variance(
    df: pd.DataFrame,
    sensor_cols: List[str],
    threshold: float = 0.01,
) -> List[str]:
    """
    Filter features by variance threshold.

    Selects features with variance above a specified threshold. Low-variance
    features provide little discriminative information and are removed to
    reduce dimensionality and potential noise.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with computed features.
    sensor_cols : list[str]
        List of sensor column names to evaluate.
    threshold : float, optional
        Variance threshold for feature selection (default: 0.01).

    Returns
    -------
    list[str]
        List of sensor column names with variance >= threshold.
    """
    selected = []

    for sensor in sensor_cols:
        if sensor in df.columns:
            variance = df[sensor].var()
            if variance >= threshold:
                selected.append(sensor)

    return selected


def build_full_feature_set(
    df: pd.DataFrame,
    base_sensor_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build complete feature set by combining base sensors with engineered features.

    Orchestrates the full feature engineering pipeline:
        1. Add rolling window statistics (mean, std)
        2. Add lag features
        3. Add degradation rates (first differences)
        4. Select features by variance threshold

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with raw sensor data.
    base_sensor_cols : list[str]
        List of base sensor column names.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        - enriched_df : pd.DataFrame
            Dataframe with all engineered features added.
        - feature_names : list[str]
            List of all feature column names (base + engineered),
            selected by variance threshold.
    """
    # Step 1: Add rolling features
    df_enriched = add_rolling_features(
        df, base_sensor_cols, windows=[5, 10, 20]
    )

    # Step 2: Add lag features
    df_enriched = add_lag_features(df_enriched, base_sensor_cols, lags=[1, 3, 5])

    # Step 3: Add degradation rates
    df_enriched = add_degradation_rate(df_enriched, base_sensor_cols)

    # Collect all engineered feature names
    all_features = list(base_sensor_cols)

    # Rolling features: {sensor}_rolling_mean_{w}, {sensor}_rolling_std_{w}
    for sensor in base_sensor_cols:
        for window in [5, 10, 20]:
            all_features.append(f"{sensor}_rolling_mean_{window}")
            all_features.append(f"{sensor}_rolling_std_{window}")

    # Lag features: {sensor}_lag_{n}
    for sensor in base_sensor_cols:
        for lag in [1, 3, 5]:
            all_features.append(f"{sensor}_lag_{lag}")

    # Degradation rates: {sensor}_delta
    for sensor in base_sensor_cols:
        all_features.append(f"{sensor}_delta")

    # Step 4: Select features by variance
    selected_features = select_features_by_variance(
        df_enriched, all_features, threshold=0.01
    )

    return df_enriched, selected_features
