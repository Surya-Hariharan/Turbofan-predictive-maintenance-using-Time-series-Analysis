from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.models.kalman.kalman_filter import apply_kalman_to_dataframe


def add_rul_column(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
	"""Create clipped RUL labels from cycle count, per engine.
	
	Args:
		df: DataFrame with engine_id and cycle columns
		max_rul: Maximum RUL value (default 125 per NASA CMAPSS spec).
		         Values above this are clipped to focus on degradation phase.
	
	Returns:
		DataFrame with added 'rul' column
	"""
	data = df.copy()
	max_cycle = data.groupby("engine_id")["cycle"].transform("max")
	data["rul"] = (max_cycle - data["cycle"]).clip(lower=0, upper=max_rul)
	return data


def detect_constant_sensors(
	df: pd.DataFrame,
	sensor_cols: list[str] | None = None,
	threshold: float = 0.01,
) -> list[str]:
	"""Detect sensors with near-zero variance (constant/uninformative).
	
	Args:
		df: DataFrame containing sensor columns
		sensor_cols: List of sensor column names. If None, auto-detects sensor_N columns.
		threshold: Standard deviation threshold. Sensors with std < threshold are constant.
	
	Returns:
		List of constant sensor column names
	"""
	if sensor_cols is None:
		sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
	
	sensor_std = df[sensor_cols].std()
	constant_sensors = sensor_std[sensor_std < threshold].index.tolist()
	return constant_sensors


def remove_constant_sensors(
	df: pd.DataFrame,
	dropped_sensors: list[str],
) -> pd.DataFrame:
	"""Remove constant sensor columns from DataFrame.
	
	Args:
		df: DataFrame with sensor columns
		dropped_sensors: List of sensor column names to drop
	
	Returns:
		DataFrame with constant sensors removed
	"""
	return df.drop(columns=dropped_sensors, errors='ignore')


def select_feature_columns(df: pd.DataFrame) -> list[str]:
	"""Return operating settings + sensor features used by the baseline model."""
	return [
		*[f"op_setting_{i}" for i in range(1, 4)],
		*[f"sensor_{i}" for i in range(1, 22)],
	]


def handle_missing_values(
	df: pd.DataFrame,
	group_col: str = "engine_id",
	interpolation_gap_limit: int = 5,
) -> tuple[pd.DataFrame, dict[str, int]]:
	"""Handle missing values with forward-fill, interpolation, and imputation flags.

	Strategy:
	1. Forward-fill within each engine trajectory
	2. Linear interpolation for remaining gaps (up to interpolation_gap_limit cycles)
	3. Add binary indicator columns (sensor_N_imputed = 1 where value was imputed)
	   so models can discount imputed observations.

	Args:
		df: DataFrame with potential missing values
		group_col: Column to group by (default: engine_id)
		interpolation_gap_limit: Max gap size for linear interpolation (default: 5)

	Returns:
		Tuple of (processed_dataframe, imputation_metadata_dict)
	"""
	data = df.copy()
	imputation_metadata = {}

	numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
	exclude_cols = [group_col, 'cycle', 'rul'] if 'rul' in data.columns else [group_col, 'cycle']
	impute_cols = [col for col in numeric_cols if col not in exclude_cols]

	for col in impute_cols:
		# Capture original NaN positions BEFORE any filling
		original_na_mask = data[col].isna()
		original_na_count = int(original_na_mask.sum())

		if original_na_count == 0:
			continue

		# Step 1: forward-fill within each engine trajectory (pandas 2.x compatible)
		data[col] = data.groupby(group_col)[col].transform(lambda x: x.ffill())

		# Step 2: linear interpolation for gaps that survived forward-fill
		data[col] = (
			data.groupby(group_col, group_keys=False)[col]
			.apply(lambda x: x.interpolate(method='linear', limit=interpolation_gap_limit))
		)

		# Step 3: add binary imputation indicator based on ORIGINAL missing positions
		data[f"{col}_imputed"] = original_na_mask.astype(int)
		imputation_metadata[col] = original_na_count

	return data, imputation_metadata


def segment_operating_regimes(
	df: pd.DataFrame,
	n_regimes: int = 6,
	random_state: int = 42,
) -> tuple[pd.DataFrame, KMeans | None]:
	"""Segment data by operating regimes using K-Means clustering.
	
	Critical for FD002/FD004 which have 6 operating conditions.
	FD001/FD003 have 1 condition → no clustering needed (returns None).
	
	Args:
		df: DataFrame with op_setting_1, op_setting_2, op_setting_3 columns
		n_regimes: Number of operating regimes (default: 6 for FD002/FD004)
		random_state: Random seed for reproducibility
	
	Returns:
		Tuple of (dataframe_with_regime_column, fitted_kmeans_model_or_none)
	"""
	data = df.copy()
	op_setting_cols = ['op_setting_1', 'op_setting_2', 'op_setting_3']
	
	# Check if operating settings vary (multi-regime dataset)
	variance = df[op_setting_cols].std().sum()
	
	if variance < 0.01:
		# Single operating condition (FD001/FD003) - no clustering needed
		data['op_regime'] = 0
		return data, None
	
	# Multi-regime dataset (FD002/FD004) - apply clustering
	kmeans = KMeans(n_clusters=n_regimes, random_state=random_state, n_init=10)
	data['op_regime'] = kmeans.fit_predict(df[op_setting_cols])
	
	return data, kmeans


def scale_features(
	df: pd.DataFrame,
	feature_columns: Iterable[str],
	scaler: StandardScaler | None = None,
	save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
	"""Scale selected feature columns with a StandardScaler.
	
	Args:
		df: DataFrame with features to scale
		feature_columns: Columns to scale
		scaler: Pre-fitted scaler (if None, fits new scaler)
		save_path: Optional path to save fitted scaler with joblib
	
	Returns:
		Tuple of (scaled_dataframe, fitted_scaler)
	"""
	data = df.copy()
	cols = list(feature_columns)

	if scaler is None:
		scaler = StandardScaler()
		data[cols] = scaler.fit_transform(data[cols])
	else:
		data[cols] = scaler.transform(data[cols])
	
	# Persist scaler if path provided
	if save_path is not None:
		save_path = Path(save_path)
		save_path.parent.mkdir(parents=True, exist_ok=True)
		joblib.dump(scaler, save_path)

	return data, scaler


def load_scaler(path: str | Path) -> StandardScaler:
	"""Load a previously saved StandardScaler from disk.
	
	Args:
		path: Path to saved scaler file
	
	Returns:
		Loaded StandardScaler object
	"""
	return joblib.load(path)


def scale_features_by_regime(
	df: pd.DataFrame,
	feature_columns: Iterable[str],
	regime_col: str = 'op_regime',
	scaler_dict: dict[int, StandardScaler] | None = None,
	save_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[int, StandardScaler]]:
	"""Scale features separately per operating regime cluster.
	
	Critical for FD002/FD004 to avoid treating operating condition shifts
	as artificial sensor trends (corrupts stationarity tests and ARIMA fits).
	
	Args:
		df: DataFrame with regime labels and features
		feature_columns: Feature columns to scale
		regime_col: Column containing regime labels (default: 'op_regime')
		scaler_dict: Pre-fitted scalers per regime {regime_id: scaler}
		save_dir: Optional directory to save all scalers
	
	Returns:
		Tuple of (scaled_dataframe, scaler_dict_per_regime)
	"""
	data = df.copy()
	cols = list(feature_columns)
	
	if scaler_dict is None:
		scaler_dict = {}
	
	regimes = df[regime_col].unique()
	
	for regime in regimes:
		regime_mask = data[regime_col] == regime
		
		if regime not in scaler_dict:
			# Fit new scaler for this regime
			scaler = StandardScaler()
			data.loc[regime_mask, cols] = scaler.fit_transform(
				data.loc[regime_mask, cols]
			)
			scaler_dict[regime] = scaler
		else:
			# Use existing scaler
			scaler = scaler_dict[regime]
			data.loc[regime_mask, cols] = scaler.transform(
				data.loc[regime_mask, cols]
			)
		
		# Save scaler if directory provided
		if save_dir is not None:
			save_path = Path(save_dir) / f"scaler_regime_{regime}.pkl"
			save_path.parent.mkdir(parents=True, exist_ok=True)
			joblib.dump(scaler, save_path)
	
	return data, scaler_dict


def apply_kalman_denoising(
	df: pd.DataFrame,
	feature_columns: Iterable[str],
	process_variance: float = 1e-5,
	measurement_variance: float = 1e-2,
) -> pd.DataFrame:
	"""Apply Kalman denoising over selected features for each engine trajectory."""
	return apply_kalman_to_dataframe(
		df,
		columns=list(feature_columns),
		group_column="engine_id",
		process_variance=process_variance,
		measurement_variance=measurement_variance,
	)

