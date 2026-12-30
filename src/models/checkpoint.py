"""Single checkpoint format shared by training, inference and the serving API.

A checkpoint contains only tensors, lists and plain Python values, so it can be
read with ``torch.load(weights_only=True)``. That mode refuses to unpickle
arbitrary objects, so a tampered file cannot run code when loaded. This needs
PyTorch 2.6 or newer: earlier versions had a bypass (CVE-2025-32434).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.models.deep_learning.cnn_lstm_model import CNNLSTMModel
from src.models.deep_learning.lstm_model import BiLSTMModel


FORMAT_VERSION = 1


class CheckpointFormatError(ValueError):
	"""Raised when a file is not a readable checkpoint in the current format."""


def build_model(
	model_type: str,
	n_features: int,
	hidden_size: int = 64,
	num_layers: int = 2,
	dropout: float = 0.2,
	use_attention: bool = True,
) -> nn.Module:
	"""Construct a supported RUL model."""
	model_type = model_type.lower().strip()
	if model_type == "bilstm":
		return BiLSTMModel(
			input_size=n_features,
			hidden_size=hidden_size,
			num_layers=num_layers,
			dropout=dropout,
			use_attention=use_attention,
		)
	if model_type == "cnn_lstm":
		return CNNLSTMModel(
			n_features=n_features,
			hidden_dim=hidden_size,
			num_lstm_layers=num_layers,
			dropout_rate=dropout,
		)
	raise ValueError("model_type must be 'bilstm' or 'cnn_lstm'")


def _describe_model(model: nn.Module) -> dict[str, Any]:
	"""Extract the constructor arguments needed to rebuild a model."""
	if isinstance(model, BiLSTMModel):
		model_type, n_features, use_attention = "bilstm", model.lstm.input_size, model.use_attention
	elif isinstance(model, CNNLSTMModel):
		model_type, n_features, use_attention = "cnn_lstm", model.conv1.in_channels, True
	else:
		raise TypeError(f"Unsupported model type for checkpoint saving: {type(model).__name__}")
	return {
		"model_type": model_type,
		"n_features": int(n_features),
		"hidden_size": int(model.lstm.hidden_size),
		"num_layers": int(model.lstm.num_layers),
		"dropout": float(model.lstm.dropout),
		"use_attention": bool(use_attention),
	}


def _scaler_to_plain(scaler: StandardScaler) -> dict[str, Any]:
	"""Convert a fitted scaler to tensors and lists, keeping float64 precision."""
	if getattr(scaler, "mean_", None) is None or getattr(scaler, "scale_", None) is None:
		raise ValueError("Checkpoint scaler must be fitted with mean and standard deviation")
	names = getattr(scaler, "feature_names_in_", None)
	return {
		"mean": torch.tensor(scaler.mean_, dtype=torch.float64),
		"scale": torch.tensor(scaler.scale_, dtype=torch.float64),
		"var": torch.tensor(scaler.var_, dtype=torch.float64),
		"n_samples_seen": torch.as_tensor(scaler.n_samples_seen_, dtype=torch.int64),
		"feature_names": None if names is None else [str(name) for name in names],
	}


def _scaler_from_plain(data: dict[str, Any]) -> StandardScaler:
	"""Rebuild a fitted scaler from its plain representation."""
	scaler = StandardScaler()
	scaler.mean_ = data["mean"].numpy().copy()
	scaler.scale_ = data["scale"].numpy().copy()
	scaler.var_ = data["var"].numpy().copy()
	scaler.n_features_in_ = int(scaler.mean_.shape[0])
	samples = data["n_samples_seen"].numpy()
	scaler.n_samples_seen_ = int(samples) if samples.ndim == 0 else samples.copy()
	if data["feature_names"] is not None:
		scaler.feature_names_in_ = np.asarray(data["feature_names"], dtype=object)
	return scaler


def save_checkpoint(
	model: nn.Module,
	scaler: StandardScaler,
	path: str | Path,
	metadata: dict[str, str | int | float | bool | None] | None = None,
) -> Path:
	"""Save a model, its scaler and training metadata to one file.

	Args:
		model: Trained BiLSTM or CNN-LSTM model
		scaler: Scaler fitted on the training engines
		path: Output file
		metadata: Training settings as plain values (dataset, window_size, ...)
	"""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	architecture = _describe_model(model)
	if int(scaler.n_features_in_) != architecture["n_features"]:
		raise ValueError(
			f"Scaler has {scaler.n_features_in_} features but the model expects {architecture['n_features']}"
		)
	torch.save(
		{
			"format_version": FORMAT_VERSION,
			"architecture": architecture,
			"n_parameters": sum(p.numel() for p in model.parameters()),
			"metadata": dict(metadata or {}),
			"scaler": _scaler_to_plain(scaler),
			"model_state_dict": {
				name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
			},
		},
		path,
	)
	return path


def _read(path: Path) -> dict[str, Any]:
	"""Read a checkpoint without unpickling arbitrary objects."""
	if not path.is_file():
		raise FileNotFoundError(f"Checkpoint not found: {path}")
	try:
		checkpoint = torch.load(path, map_location="cpu", weights_only=True)
	except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError) as exc:
		raise CheckpointFormatError(
			f"{path.name} is damaged or uses an old checkpoint format. "
			"Retrain with scripts/train.py to create a current one."
		) from exc
	if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != FORMAT_VERSION:
		raise CheckpointFormatError(
			f"{path.name} does not use checkpoint format {FORMAT_VERSION}. "
			"Retrain with scripts/train.py to create a current one."
		)
	return checkpoint


def _summary(checkpoint: dict[str, Any]) -> dict[str, Any]:
	return {
		**checkpoint["metadata"],
		**checkpoint["architecture"],
		"n_parameters": int(checkpoint["n_parameters"]),
	}


def load_checkpoint(path: str | Path) -> tuple[nn.Module, StandardScaler, dict[str, Any]]:
	"""Load a model in evaluation mode, its scaler, and its settings.

	Raises:
		FileNotFoundError: The file does not exist
		CheckpointFormatError: The file is damaged or not in the current format
	"""
	path = Path(path)
	checkpoint = _read(path)
	try:
		model = build_model(**checkpoint["architecture"])
		model.load_state_dict(checkpoint["model_state_dict"])
		scaler = _scaler_from_plain(checkpoint["scaler"])
		info = _summary(checkpoint)
	except (KeyError, TypeError, AttributeError, RuntimeError, ValueError) as exc:
		raise CheckpointFormatError(f"{path.name} has missing or inconsistent contents") from exc
	model.eval()
	return model, scaler, info


def read_checkpoint_info(path: str | Path) -> dict[str, Any]:
	"""Return a checkpoint's settings and parameter count without building the model."""
	path = Path(path)
	checkpoint = _read(path)
	try:
		return _summary(checkpoint)
	except (KeyError, TypeError, AttributeError) as exc:
		raise CheckpointFormatError(f"{path.name} has missing or inconsistent contents") from exc
