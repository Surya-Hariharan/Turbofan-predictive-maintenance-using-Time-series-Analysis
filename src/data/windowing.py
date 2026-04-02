from __future__ import annotations

import numpy as np
import pandas as pd


def create_engine_windows(
	df: pd.DataFrame,
	feature_columns: list[str],
	target_column: str = "rul",
	window_size: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
	"""Create fixed-length windows per engine to avoid data leakage across units."""
	windows: list[np.ndarray] = []
	targets: list[float] = []

	for _, engine_df in df.groupby("engine_id"):
		engine_df = engine_df.sort_values("cycle")
		features = engine_df[feature_columns].to_numpy(dtype=np.float32)
		target = engine_df[target_column].to_numpy(dtype=np.float32)

		if len(engine_df) < window_size:
			continue

		for i in range(len(engine_df) - window_size + 1):
			end = i + window_size
			windows.append(features[i:end])
			targets.append(target[end - 1])

	if not windows:
		return np.empty((0, window_size, len(feature_columns))), np.empty((0,))

	return np.asarray(windows, dtype=np.float32), np.asarray(targets, dtype=np.float32)

