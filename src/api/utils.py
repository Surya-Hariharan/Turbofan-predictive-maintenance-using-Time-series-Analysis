"""Utility functions for online RUL serving."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.api.schema import SensorReading
from src.models.transfer_learning.pretrain import load_pretrained
from src.utils.config_loader import load_config


def load_model_for_serving(model_path: Path, model_type: str) -> nn.Module:
	"""Load a trained model checkpoint for API serving."""
	model, scaler = load_pretrained(path=model_path, model_type=model_type)
	setattr(model, "_serving_scaler", scaler)
	setattr(model, "_model_type", model_type)
	model.eval()
	return model


def preprocess_sensor_reading(reading: SensorReading, scaler) -> np.ndarray:
	"""Convert and scale a single sensor reading for model inference."""
	feature_values = np.asarray(
		[
			reading.op_setting_1,
			reading.op_setting_2,
			reading.op_setting_3,
			reading.sensor_1,
			reading.sensor_2,
			reading.sensor_3,
			reading.sensor_4,
			reading.sensor_5,
			reading.sensor_6,
			reading.sensor_7,
			reading.sensor_8,
			reading.sensor_9,
			reading.sensor_10,
			reading.sensor_11,
			reading.sensor_12,
			reading.sensor_13,
			reading.sensor_14,
			reading.sensor_15,
			reading.sensor_16,
			reading.sensor_17,
			reading.sensor_18,
			reading.sensor_19,
			reading.sensor_20,
			reading.sensor_21,
		],
		dtype=np.float32,
	)
	return scaler.transform(feature_values.reshape(1, -1)).reshape(-1)


def predict_rul(model: nn.Module, reading_array: np.ndarray, window_buffer: deque) -> float:
	"""Predict RUL from a rolling feature window."""
	window_buffer.append(np.asarray(reading_array, dtype=np.float32))
	if window_buffer.maxlen is None:
		config = load_config('configs/training_config.yaml')
		window_size = config['training']['window_size']
	else:
		window_size = int(window_buffer.maxlen)

	buffer_values = list(window_buffer)
	if len(buffer_values) < window_size:
		pad_value = buffer_values[0]
		pad_count = window_size - len(buffer_values)
		window_values = [pad_value] * pad_count + buffer_values
	else:
		window_values = buffer_values[-window_size:]

	window_array = np.asarray(window_values, dtype=np.float32).reshape(1, window_size, -1)
	device = next(model.parameters()).device
	with torch.no_grad():
		inputs = torch.tensor(window_array, dtype=torch.float32, device=device)
		prediction = model(inputs).detach().cpu().numpy().reshape(-1)[0]
	return float(prediction)


def classify_regime(rul_pred: float) -> str:
	"""Classify operational regime by predicted RUL."""
	if rul_pred > 80:
		return "healthy"
	if rul_pred >= 40:
		return "degrading"
	return "critical"


def build_confidence_interval(rul_pred: float, model_type: str) -> tuple[float, float]:
	"""Build a heuristic 95% confidence interval around a point prediction."""
	model_type = model_type.lower().strip()
	if model_type == "cnn_lstm":
		margin = 10.0
	elif model_type == "bilstm":
		margin = 12.0
	else:
		margin = 15.0

	lower = max(0.0, rul_pred - margin)
	upper = min(125.0, rul_pred + margin)
	return (float(lower), float(upper))
