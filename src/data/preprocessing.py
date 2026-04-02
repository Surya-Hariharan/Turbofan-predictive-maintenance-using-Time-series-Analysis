from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.models.kalman.kalman_filter import apply_kalman_to_dataframe


def add_rul_column(df: pd.DataFrame, max_rul: int = 130) -> pd.DataFrame:
	"""Create clipped RUL labels from cycle count, per engine."""
	data = df.copy()
	max_cycle = data.groupby("engine_id")["cycle"].transform("max")
	data["rul"] = (max_cycle - data["cycle"]).clip(lower=0, upper=max_rul)
	return data


def select_feature_columns(df: pd.DataFrame) -> list[str]:
	"""Return operating settings + sensor features used by the baseline model."""
	return [
		*[f"op_setting_{i}" for i in range(1, 4)],
		*[f"sensor_{i}" for i in range(1, 22)],
	]


def scale_features(
	df: pd.DataFrame,
	feature_columns: Iterable[str],
	scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
	"""Scale selected feature columns with a StandardScaler."""
	data = df.copy()
	cols = list(feature_columns)

	if scaler is None:
		scaler = StandardScaler()
		data[cols] = scaler.fit_transform(data[cols])
	else:
		data[cols] = scaler.transform(data[cols])

	return data, scaler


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

