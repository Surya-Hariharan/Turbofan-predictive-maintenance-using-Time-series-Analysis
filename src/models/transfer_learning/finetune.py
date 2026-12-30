"""Fine-tuning utilities for CMAPSS transfer learning."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import mae, rmse
from src.evaluation.nasa_score import nasa_score
from src.models.transfer_learning.pretrain import (
	DEFAULT_CHECKPOINT_DIR,
	DEFAULT_MAX_RUL,
	_build_model,
	_prepare_windows,
	_train_model,
	load_pretrained,
	save_pretrained,
)


def _freeze_lstm_layers(model: nn.Module, freeze_layers: int) -> None:
	"""Freeze the first N recurrent layers in a supported model."""
	if freeze_layers <= 0:
		return

	for name, parameter in model.named_parameters():
		if "lstm" not in name.lower():
			continue
		match = re.search(r"l(\d+)", name)
		if match is not None and int(match.group(1)) < freeze_layers:
			parameter.requires_grad = False


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
	"""Compute the primary regression metrics used by the transfer pipeline."""
	return {
		"rmse": rmse(y_true, y_pred),
		"mae": mae(y_true, y_pred),
		"nasa_score": nasa_score(y_true, y_pred),
	}


def _train_target_model(
	target_dataset: str,
	model_type: str,
	pretrained_path: Path | None,
	freeze_layers: int,
	config: dict[str, Any] | None,
) -> tuple[nn.Module, StandardScaler, dict[str, Any], Path]:
	"""Train either from scratch or from a pretrained checkpoint on a target domain."""
	config = config or {}
	training_cfg = config.get("training", config)
	data_dir = Path(config.get("data_dir", Path("data/raw")))
	window_size = int(training_cfg.get("window_size", 30))
	val_ratio = float(training_cfg.get("val_ratio", 0.2))
	random_state = int(training_cfg.get("random_state", 42))
	epochs = int(training_cfg.get("epochs", 10))
	batch_size = int(training_cfg.get("batch_size", 64))
	learning_rate = float(training_cfg.get("learning_rate", 1e-3))
	weight_decay = float(training_cfg.get("weight_decay", 0.0))
	early_stopping_patience = int(training_cfg.get("early_stopping_patience", 10))
	gradient_clip = float(training_cfg.get("gradient_clip", 1.0))
	hidden_size = int(config.get("model", {}).get("hidden_size", 64))
	num_layers = int(config.get("model", {}).get("num_layers", 2))
	dropout = float(config.get("model", {}).get("dropout", 0.2))
	use_kalman = bool(training_cfg.get("use_kalman", False))
	kalman_process_variance = float(training_cfg.get("kalman_process_variance", 1e-5))
	kalman_measurement_variance = float(training_cfg.get("kalman_measurement_variance", 1e-2))

	model: nn.Module | None = None
	scaler: StandardScaler | None = None
	if pretrained_path is not None:
		model, scaler = load_pretrained(pretrained_path, model_type=model_type)
		_freeze_lstm_layers(model, freeze_layers)

	X_train, y_train, X_val, y_val, scaler, feature_columns = _prepare_windows(
		dataset=target_dataset,
		data_dir=data_dir,
		window_size=window_size,
		val_ratio=val_ratio,
		random_state=random_state,
		scaler=scaler,
		use_kalman=use_kalman,
		kalman_process_variance=kalman_process_variance,
		kalman_measurement_variance=kalman_measurement_variance,
	)

	if model is None:
		model = _build_model(
			model_type=model_type,
			n_features=len(feature_columns),
			hidden_size=hidden_size,
			num_layers=num_layers,
			dropout=dropout,
		)

	metrics = _train_model(
		model,
		X_train,
		y_train,
		X_val,
		y_val,
		epochs=epochs,
		batch_size=batch_size,
		learning_rate=learning_rate,
		weight_decay=weight_decay,
		early_stopping_patience=early_stopping_patience,
		gradient_clip=gradient_clip,
	)

	checkpoint_path = DEFAULT_CHECKPOINT_DIR / f"finetuned_{model_type.lower()}_{target_dataset}.pt"
	save_pretrained(
		model,
		scaler,
		checkpoint_path,
		metadata={
			"dataset": target_dataset,
			"window_size": window_size,
			"max_rul": DEFAULT_MAX_RUL,
			"val_ratio": val_ratio,
			"random_state": random_state,
			"loss": "mse",
			"use_kalman": use_kalman,
			"kalman_process_variance": kalman_process_variance,
			"kalman_measurement_variance": kalman_measurement_variance,
			"pretrained_from": pretrained_path.name if pretrained_path is not None else None,
		},
	)
	metrics.update(
		{
			"dataset": target_dataset,
			"model_type": model_type.lower(),
			"checkpoint_path": str(checkpoint_path),
			"pretrained_path": str(pretrained_path) if pretrained_path is not None else None,
		}
	)
	return model, scaler, metrics, checkpoint_path


def finetune_on_target(
	target_dataset: str,
	pretrained_path: Path,
	model_type: str = "bilstm",
	freeze_layers: int = 1,
	config: dict[str, Any] | None = None,
) -> tuple[nn.Module, StandardScaler, dict[str, Any]]:
	"""Fine-tune a pretrained source model on a target CMAPSS dataset."""
	model, scaler, metrics, _ = _train_target_model(
		target_dataset=target_dataset,
		model_type=model_type,
		pretrained_path=pretrained_path,
		freeze_layers=freeze_layers,
		config=config,
	)
	return model, scaler, metrics


def compare_transfer_vs_scratch(
	target_dataset: str,
	pretrained_path: Path,
	model_type: str = "bilstm",
) -> pd.DataFrame:
	"""Compare a scratch-trained model with a fine-tuned one on the target domain."""
	rows: list[dict[str, Any]] = []
	from src.pipeline.inference_pipeline import _predict_on_dataset

	for label, path, freeze_layers in [
		("scratch", None, 0),
		("finetuned", pretrained_path, 1),
	]:
		model, scaler, train_metrics, _ = _train_target_model(
			target_dataset=target_dataset,
			model_type=model_type,
			pretrained_path=path,
			freeze_layers=freeze_layers,
			config=None,
		)
		predictions = _predict_on_dataset(
			model=model,
			scaler=scaler,
			dataset=target_dataset,
			model_type=model_type,
			data_dir=Path("data/raw"),
		)
		metrics = _evaluate_predictions(
			predictions["rul_true"].to_numpy(dtype=float),
			predictions["rul_pred"].to_numpy(dtype=float),
		)
		rows.append(
			{
				"model": label,
				"dataset": target_dataset,
				"rmse": metrics["rmse"],
				"mae": metrics["mae"],
				"nasa_score": metrics["nasa_score"],
				"train_time_s": train_metrics["train_time_s"],
			}
		)

	return pd.DataFrame(rows)
