"""One number per cycle that summarises engine wear."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data.ingestion import FEATURES, SENSORS
from src.data.preprocessing import RegimeScaler

EARLY_CYCLES = 20


class HealthIndex:
    """First principal component of the scaled sensors.

    It is rescaled so that 1 is the average over each training engine's first
    20 cycles and 0 is the average at failure. It therefore falls as RUL falls.
    Single engines can go somewhat above 1 or below 0.
    """

    def fit(self, train_df: pd.DataFrame, n_regimes: int) -> HealthIndex:
        """Fit on run-to-failure engines."""
        self.scaler = RegimeScaler(n_regimes).fit(train_df)
        scaled = self._sensors(train_df)
        self.pca = PCA(n_components=1).fit(scaled)
        self.explained_variance = float(self.pca.explained_variance_ratio_[0])
        raw = self.pca.transform(scaled)[:, 0]
        self.failed = float(raw[train_df.groupby("engine_id")["cycle"].transform("max") == train_df["cycle"]].mean())
        self.healthy = float(raw[train_df["cycle"] <= EARLY_CYCLES].mean())
        return self

    def _sensors(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(df)[:, [FEATURES.index(sensor) for sensor in SENSORS]]

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Health index for each row."""
        raw = self.pca.transform(self._sensors(df))[:, 0]
        return (raw - self.failed) / (self.healthy - self.failed)
