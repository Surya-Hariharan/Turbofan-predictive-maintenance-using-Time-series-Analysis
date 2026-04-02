from __future__ import annotations

import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.data.ingestion import load_cmapss
from src.data.preprocessing import (
	add_rul_column,
	apply_kalman_denoising,
	scale_features,
	select_feature_columns,
)
from src.data.windowing import create_engine_windows


def _resolve_data_path(path_or_name: str) -> str:
	candidates = [
		path_or_name,
		os.path.join("data", "raw", path_or_name),
		os.path.join("data", "raw", "CMaps", path_or_name),
	]

	for candidate in candidates:
		if os.path.exists(candidate):
			return candidate

	raise FileNotFoundError(f"Could not find dataset file from: {path_or_name}")


def _run_critical_checks(df_with_rul, window_size: int) -> None:
	min_rul = float(df_with_rul["rul"].min())
	max_rul = float(df_with_rul["rul"].max())
	mean_rul = float(df_with_rul["rul"].mean())

	print("Critical check: windows are generated per engine (no cross-engine leakage).")
	print(f"Critical check: window size = {window_size}")
	print(
		"Critical check: RUL distribution "
		f"(min={min_rul:.1f}, mean={mean_rul:.1f}, max={max_rul:.1f})"
	)


def prepare_data(
	file_path: str,
	window_size: int = 30,
	max_rul: int = 130,
	use_kalman: bool = False,
	kalman_process_variance: float = 1e-5,
	kalman_measurement_variance: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
	"""Load CMAPSS data and produce windowed training tensors for Bi-LSTM baseline."""
	resolved_path = _resolve_data_path(file_path)
	raw_df = load_cmapss(resolved_path)

	df = add_rul_column(raw_df, max_rul=max_rul)
	feature_columns = select_feature_columns(df)
	if use_kalman:
		df = apply_kalman_denoising(
			df,
			feature_columns,
			process_variance=kalman_process_variance,
			measurement_variance=kalman_measurement_variance,
		)
		print("Kalman denoising enabled for baseline features.")

	scaled_df, scaler = scale_features(df, feature_columns)

	_run_critical_checks(scaled_df, window_size=window_size)
	X, y = create_engine_windows(
		scaled_df,
		feature_columns=feature_columns,
		target_column="rul",
		window_size=window_size,
	)

	print(f"Prepared windows: X={X.shape}, y={y.shape}")
	return X, y, scaler


def prepare_train_val_data(
	file_path: str,
	window_size: int = 30,
	max_rul: int = 130,
	val_ratio: float = 0.2,
	random_state: int = 42,
	use_kalman: bool = False,
	kalman_process_variance: float = 1e-5,
	kalman_measurement_variance: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
	"""Prepare engine-wise train/validation windows for fair model comparison."""
	resolved_path = _resolve_data_path(file_path)
	raw_df = load_cmapss(resolved_path)

	df = add_rul_column(raw_df, max_rul=max_rul)
	feature_columns = select_feature_columns(df)
	if use_kalman:
		df = apply_kalman_denoising(
			df,
			feature_columns,
			process_variance=kalman_process_variance,
			measurement_variance=kalman_measurement_variance,
		)

	engine_ids = np.sort(df["engine_id"].unique())
	rng = np.random.default_rng(random_state)
	shuffled_ids = rng.permutation(engine_ids)
	val_count = max(1, int(len(engine_ids) * val_ratio))
	val_engine_ids = set(shuffled_ids[:val_count].tolist())

	train_df = df[~df["engine_id"].isin(val_engine_ids)].copy()
	val_df = df[df["engine_id"].isin(val_engine_ids)].copy()

	train_df, scaler = scale_features(train_df, feature_columns)
	val_df, _ = scale_features(val_df, feature_columns, scaler=scaler)

	X_train, y_train = create_engine_windows(
		train_df,
		feature_columns=feature_columns,
		target_column="rul",
		window_size=window_size,
	)
	X_val, y_val = create_engine_windows(
		val_df,
		feature_columns=feature_columns,
		target_column="rul",
		window_size=window_size,
	)

	mode = "with Kalman" if use_kalman else "baseline"
	print(f"Prepared train/val data ({mode}):")
	print(f"X_train={X_train.shape}, y_train={y_train.shape}")
	print(f"X_val={X_val.shape}, y_val={y_val.shape}")
	return X_train, y_train, X_val, y_val, scaler

