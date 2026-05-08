from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


def fit_scaler(df: pd.DataFrame, feature_columns: Iterable[str]) -> StandardScaler:
	"""Fit a StandardScaler on selected feature columns."""
	cols = list(feature_columns)
	scaler = StandardScaler()
	scaler.fit(df[cols])
	return scaler


def transform_features(
	df: pd.DataFrame,
	feature_columns: Iterable[str],
	scaler: StandardScaler,
) -> pd.DataFrame:
	"""Transform selected features with a pre-fitted scaler."""
	cols = list(feature_columns)
	transformed = df.copy()
	transformed[cols] = scaler.transform(transformed[cols])
	return transformed


def fit_transform_features(
	df: pd.DataFrame,
	feature_columns: Iterable[str],
) -> tuple[pd.DataFrame, StandardScaler]:
	"""Fit and apply a StandardScaler to selected features."""
	cols = list(feature_columns)
	transformed = df.copy()
	scaler = StandardScaler()
	transformed[cols] = scaler.fit_transform(transformed[cols])
	return transformed, scaler


def save_scaler(scaler: StandardScaler, path: str | Path) -> Path:
	"""Persist scaler to disk and return resolved save path."""
	save_path = Path(path)
	save_path.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(scaler, save_path)
	return save_path


def load_scaler(path: str | Path) -> StandardScaler:
	"""Load a persisted StandardScaler from disk."""
	return joblib.load(path)

