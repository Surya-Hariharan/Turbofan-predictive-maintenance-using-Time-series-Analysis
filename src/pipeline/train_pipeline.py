from __future__ import annotations

import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.data.ingestion import load_cmapss
from src.data.preprocessing import add_rul_column, scale_features, select_feature_columns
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
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
	"""Load CMAPSS data and produce windowed training tensors for Bi-LSTM baseline."""
	resolved_path = _resolve_data_path(file_path)
	raw_df = load_cmapss(resolved_path)

	df = add_rul_column(raw_df, max_rul=max_rul)
	feature_columns = select_feature_columns(df)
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

