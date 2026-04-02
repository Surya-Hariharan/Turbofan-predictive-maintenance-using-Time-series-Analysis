from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_smooth_1d(
	values: np.ndarray,
	process_variance: float = 1e-5,
	measurement_variance: float = 1e-2,
	initial_error: float = 1.0,
) -> np.ndarray:
	"""Apply a lightweight 1D Kalman filter to a single sensor time series."""
	if values.size == 0:
		return values

	estimate = values[0]
	error = initial_error
	filtered = np.empty_like(values, dtype=np.float32)

	for i, measurement in enumerate(values):
		# Predict step
		error = error + process_variance

		# Update step
		kalman_gain = error / (error + measurement_variance)
		estimate = estimate + kalman_gain * (measurement - estimate)
		error = (1 - kalman_gain) * error
		filtered[i] = estimate

	return filtered


def apply_kalman_to_dataframe(
	df: pd.DataFrame,
	columns: list[str],
	group_column: str = "engine_id",
	process_variance: float = 1e-5,
	measurement_variance: float = 1e-2,
) -> pd.DataFrame:
	"""Denoise selected columns per engine to avoid crossing sequence boundaries."""
	data = df.copy()
	# Ensure compatible dtype for filtered floating point values.
	for col in columns:
		data[col] = data[col].astype(np.float32)

	for _, engine_df in data.groupby(group_column):
		idx = engine_df.index
		for col in columns:
			series = engine_df[col].to_numpy(dtype=np.float32)
			data.loc[idx, col] = kalman_smooth_1d(
				series,
				process_variance=process_variance,
				measurement_variance=measurement_variance,
			)

	return data

