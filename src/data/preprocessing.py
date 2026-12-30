"""Turn C-MAPSS engines into scaled, fixed-length model inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data.ingestion import FEATURES, SETTINGS


class RegimeScaler:
    """Standardise features separately for each flight condition.

    FD002 and FD004 mix six flight conditions, which move the sensors far more
    than wear does. With one condition this is an ordinary standard scaler.
    """

    def __init__(self, n_regimes: int = 1) -> None:
        self.n_regimes = n_regimes

    def fit(self, df: pd.DataFrame) -> RegimeScaler:
        settings = df[SETTINGS].to_numpy(dtype=np.float64)
        kmeans = KMeans(self.n_regimes, n_init=10, random_state=0).fit(settings)
        self.centers = kmeans.cluster_centers_
        features = df[FEATURES].to_numpy(dtype=np.float64)
        scalers = [StandardScaler().fit(features[kmeans.labels_ == k]) for k in range(self.n_regimes)]
        self.mean = np.stack([scaler.mean_ for scaler in scalers])
        self.scale = np.stack([scaler.scale_ for scaler in scalers])
        return self

    def transform(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Scale rows given as a table or as an array in ``FEATURES`` order."""
        if isinstance(data, pd.DataFrame):
            data = data[FEATURES].to_numpy(dtype=np.float64)
        distance = np.linalg.norm(data[:, None, : len(SETTINGS)] - self.centers[None], axis=2)
        regime = distance.argmin(axis=1)
        return ((data - self.mean[regime]) / self.scale[regime]).astype(np.float32)


class KalmanDenoiser:
    """Causal random-walk Kalman filter for one engine: it never looks ahead."""

    def __init__(self, process_variance: float, measurement_variance: float) -> None:
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.estimate: np.ndarray | None = None
        self.error = 1.0

    def update(self, row: np.ndarray) -> np.ndarray:
        """Filter the next cycle."""
        if self.estimate is None:
            self.estimate = row.astype(np.float64)
        error = self.error + self.process_variance
        gain = error / (error + self.measurement_variance)
        self.estimate = self.estimate + gain * (row - self.estimate)
        self.error = (1 - gain) * error
        return self.estimate.astype(np.float32)

    @classmethod
    def from_settings(cls, settings: dict[str, Any]) -> KalmanDenoiser | None:
        """Build a filter from the ``data.kalman`` settings, or None if disabled."""
        if not settings["enabled"]:
            return None
        return cls(settings["process_variance"], settings["measurement_variance"])


def denoise(features: np.ndarray, kalman: dict[str, Any]) -> np.ndarray:
    """Filter one engine's scaled features if the settings ask for it."""
    denoiser = KalmanDenoiser.from_settings(kalman)
    if denoiser is None:
        return features
    return np.stack([denoiser.update(row) for row in features])


def make_windows(features: np.ndarray, window_size: int, pad: bool = False) -> np.ndarray:
    """Sliding windows over one engine, shaped (windows, window_size, features).

    With ``pad`` the first cycle is repeated in front, giving one window per
    cycle, so that engines shorter than a window can still be predicted.
    """
    if pad:
        features = np.concatenate([np.repeat(features[:1], window_size - 1, axis=0), features])
    if len(features) < window_size:
        return np.empty((0, window_size, features.shape[1]), dtype=np.float32)
    return np.lib.stride_tricks.sliding_window_view(features, window_size, axis=0).transpose(0, 2, 1)


def split_engines(df: pd.DataFrame, val_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by engine, so no engine is in both training and validation."""
    engines = np.random.default_rng(seed).permutation(np.sort(df["engine_id"].unique()))
    is_val = df["engine_id"].isin(engines[: max(1, int(len(engines) * val_ratio))])
    return df[~is_val], df[is_val]


@dataclass
class TrainingData:
    """Model inputs, and the scaler fitted on the training engines only."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    scaler: RegimeScaler


def prepare_training_data(df: pd.DataFrame, n_regimes: int, data_config: dict[str, Any], seed: int) -> TrainingData:
    """Split engines, fit the scaler on the training part, and build windows."""
    train_df, val_df = split_engines(df, data_config["val_ratio"], seed)
    scaler = RegimeScaler(n_regimes).fit(train_df)
    window_size = data_config["window_size"]

    def windows(part: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        inputs, targets = [], []
        for _, engine in part.groupby("engine_id"):
            features = denoise(scaler.transform(engine), data_config["kalman"])
            inputs.append(make_windows(features, window_size))
            targets.append(engine["rul"].to_numpy(dtype=np.float32)[window_size - 1 :])
        return np.concatenate(inputs), np.concatenate(targets)

    X_train, y_train = windows(train_df)
    X_val, y_val = windows(val_df)
    if not len(X_train) or not len(X_val):
        raise ValueError(f"No engine has {window_size} cycles, so there is nothing to train on")
    return TrainingData(X_train, y_train, X_val, y_val, scaler)
