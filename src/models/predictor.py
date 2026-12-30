"""A trained model together with everything needed to use it.

Training, offline inference and the API share this class, so an engine gets the
same prediction everywhere.
"""

from __future__ import annotations

import pickle
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.ingestion import FEATURES
from src.data.preprocessing import KalmanDenoiser, RegimeScaler, denoise, make_windows
from src.models.networks import build_model
from src.models.trainer import predict

FORMAT_VERSION = 2


class CheckpointError(ValueError):
    """Raised when a file is not a readable checkpoint in the current format."""


class Predictor:
    """Model, scaler and training details.

    ``info`` holds plain values: ``architecture`` (arguments of ``build_model``),
    ``window_size``, ``kalman``, ``dataset``, ``error_band`` and so on.
    """

    def __init__(self, model: nn.Module, scaler: RegimeScaler, info: dict[str, Any]) -> None:
        self.model = model.eval()
        self.scaler = scaler
        self.info = info

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def predict_windows(self, windows: np.ndarray) -> np.ndarray:
        """Predict RUL. An engine cannot have less than zero cycles left."""
        return np.maximum(predict(self.model, windows), 0.0)

    def predict_engine(self, engine: pd.DataFrame) -> np.ndarray:
        """Predict RUL at every cycle of one engine, using only earlier cycles."""
        features = denoise(self.scaler.transform(engine), self.info["kalman"])
        return self.predict_windows(make_windows(features, self.info["window_size"], pad=True))

    def save(self, path: str | Path) -> Path:
        """Write a file made only of tensors and plain values, so it loads safely."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": FORMAT_VERSION,
                "info": self.info,
                "scaler": {name: torch.from_numpy(getattr(self.scaler, name)) for name in ("centers", "mean", "scale")},
                "weights": {name: tensor.cpu() for name, tensor in self.model.state_dict().items()},
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> Predictor:
        """Read a checkpoint without running any code stored in it.

        ``weights_only=True`` refuses to unpickle arbitrary objects. It needs
        PyTorch 2.6 or newer: earlier versions had a bypass (CVE-2025-32434).
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Create it with scripts/train.py.")
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            if data["format_version"] != FORMAT_VERSION:
                raise ValueError(f"format {data['format_version']}, expected {FORMAT_VERSION}")
            model = build_model(**data["info"]["architecture"])
            model.load_state_dict(data["weights"])
            scaler = RegimeScaler(len(data["scaler"]["centers"]))
            for name, tensor in data["scaler"].items():
                setattr(scaler, name, tensor.numpy())
        except (pickle.UnpicklingError, RuntimeError, EOFError, KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(
                f"{path.name} is damaged or from an older version. Retrain it with scripts/train.py."
            ) from exc
        return cls(model, scaler, data["info"])


class EngineStream:
    """Predict one engine cycle by cycle, as readings arrive."""

    def __init__(self, predictor: Predictor) -> None:
        self.predictor = predictor
        self.rows: deque[np.ndarray] = deque(maxlen=predictor.info["window_size"])
        self.denoiser = KalmanDenoiser.from_settings(predictor.info["kalman"])
        self.last_cycle = 0

    def update(self, cycle: int, reading: dict[str, float]) -> float:
        """Add the next reading and return the predicted RUL.

        Raises:
            ValueError: the cycle is not later than the previous one
        """
        if cycle <= self.last_cycle:
            raise ValueError(f"Cycle {cycle} is not after the last one received ({self.last_cycle})")
        self.last_cycle = cycle
        row = self.predictor.scaler.transform(np.array([[reading[name] for name in FEATURES]]))[0]
        self.rows.append(self.denoiser.update(row) if self.denoiser else row)
        window = make_windows(np.stack(self.rows), self.rows.maxlen, pad=True)[-1:]
        return float(self.predictor.predict_windows(window)[0])
