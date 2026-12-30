"""Pretraining utilities for CMAPSS transfer learning."""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.ingestion import load_cmapss
from src.data.preprocessing import (
	add_rul_column,
	apply_kalman_denoising,
	scale_features,
	select_feature_columns,
)
from src.data.windowing import create_engine_windows
from src.models.checkpoint import build_model as _build_model
from src.models.checkpoint import load_checkpoint, save_checkpoint
from src.utils.config_loader import get_checkpoint_dir


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT_DIR = get_checkpoint_dir()
DEFAULT_MAX_RUL = 125


def _resolve_dataset_file(dataset: str, data_dir: Path, prefix: str = "train") -> Path:
	"""Resolve a CMAPSS file from the configured raw-data directories."""
	file_name = f"{prefix}_{dataset}.txt"
	candidates = [
		data_dir / file_name,
		data_dir / "CMaps" / file_name,
		REPO_ROOT / "data" / "raw" / file_name,
		REPO_ROOT / "data" / "raw" / "CMaps" / file_name,
	]
	for candidate in candidates:
		if candidate.exists():
			return candidate
	raise FileNotFoundError(f"Unable to locate {file_name}. Checked: {candidates}")


def _training_config(config: dict[str, Any] | None) -> dict[str, Any]:
	"""Flatten optional nested config dictionaries into training parameters."""
	config = config or {}
	training = config.get("training", config)
	model_cfg = config.get("model", {})
	return {
		"epochs": int(training.get("epochs", 10)),
		"batch_size": int(training.get("batch_size", 64)),
		"learning_rate": float(training.get("learning_rate", 1e-3)),
		"weight_decay": float(training.get("weight_decay", 0.0)),
		"early_stopping_patience": int(training.get("early_stopping_patience", 10)),
		"gradient_clip": float(training.get("gradient_clip", 1.0)),
		"window_size": int(training.get("window_size", 30)),
		"val_ratio": float(training.get("val_ratio", 0.2)),
		"random_state": int(training.get("random_state", 42)),
		"use_kalman": bool(training.get("use_kalman", False)),
		"kalman_process_variance": float(training.get("kalman_process_variance", 1e-5)),
		"kalman_measurement_variance": float(training.get("kalman_measurement_variance", 1e-2)),
		"hidden_size": int(model_cfg.get("hidden_size", 64)),
		"num_layers": int(model_cfg.get("num_layers", 2)),
		"dropout": float(model_cfg.get("dropout", 0.2)),
	}


def _prepare_windows(
	dataset: str,
	data_dir: Path,
	window_size: int,
	val_ratio: float,
	random_state: int,
	scaler: StandardScaler | None = None,
	use_kalman: bool = False,
	kalman_process_variance: float = 1e-5,
	kalman_measurement_variance: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, list[str]]:
	"""Load raw source data, split by engine, scale features, and window it."""
	raw_path = _resolve_dataset_file(dataset, data_dir, prefix="train")
	df = load_cmapss(str(raw_path))
	df = add_rul_column(df, max_rul=DEFAULT_MAX_RUL)
	feature_columns = select_feature_columns(df)

	if use_kalman:
		df = apply_kalman_denoising(
			df,
			feature_columns,
			process_variance=kalman_process_variance,
			measurement_variance=kalman_measurement_variance,
		)

	engine_ids = np.sort(df["engine_id"].unique())
	rng = np.random.default_rng(random_state)
	shuffled_ids = rng.permutation(engine_ids)
	val_count = max(1, int(len(engine_ids) * val_ratio))
	val_engine_ids = set(shuffled_ids[:val_count].tolist())

	train_df = df[~df["engine_id"].isin(val_engine_ids)].copy()
	val_df = df[df["engine_id"].isin(val_engine_ids)].copy()

	if scaler is None:
		train_df, scaler = scale_features(train_df, feature_columns)
		val_df, _ = scale_features(val_df, feature_columns, scaler=scaler)
	else:
		train_df, _ = scale_features(train_df, feature_columns, scaler=scaler)
		val_df, _ = scale_features(val_df, feature_columns, scaler=scaler)

	X_train, y_train = create_engine_windows(
		train_df,
		feature_columns=feature_columns,
		target_column="rul",
		window_size=window_size,
	)
	X_val, y_val = create_engine_windows(
		val_df,
		feature_columns=feature_columns,
		target_column="rul",
		window_size=window_size,
	)
	return X_train, y_train, X_val, y_val, scaler, feature_columns


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
	"""Compute basic regression metrics for validation tracking."""
	if y_true.size == 0:
		return {"rmse": float("nan"), "mae": float("nan")}
	residuals = y_true - y_pred
	return {
		"rmse": float(np.sqrt(np.mean(residuals ** 2))),
		"mae": float(np.mean(np.abs(residuals))),
	}


def _train_model(
	model: nn.Module,
	X_train: np.ndarray,
	y_train: np.ndarray,
	X_val: np.ndarray,
	y_val: np.ndarray,
	epochs: int,
	batch_size: int,
	learning_rate: float,
	weight_decay: float,
	early_stopping_patience: int,
	gradient_clip: float,
) -> dict[str, Any]:
	"""Train a model with early stopping on validation RMSE."""
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = model.to(device)
	criterion = nn.MSELoss()
	optimizer = torch.optim.Adam(
		(p for p in model.parameters() if p.requires_grad),
		lr=learning_rate,
		weight_decay=weight_decay,
	)

	train_loader = DataLoader(
		TensorDataset(
			torch.tensor(X_train, dtype=torch.float32),
			torch.tensor(y_train, dtype=torch.float32).view(-1, 1),
		),
		batch_size=batch_size,
		shuffle=True,
	)

	X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
	y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)

	best_state = deepcopy(model.state_dict())
	best_val_rmse = float("inf")
	best_val_mae = float("inf")
	patience_counter = 0
	history: dict[str, list[float]] = {"train_loss": [], "val_rmse": [], "val_mae": []}
	start = time.perf_counter()

	for _ in range(epochs):
		model.train()
		train_loss = 0.0
		for batch_X, batch_y in train_loader:
			batch_X = batch_X.to(device)
			batch_y = batch_y.to(device)
			optimizer.zero_grad(set_to_none=True)
			loss = criterion(model(batch_X), batch_y)
			loss.backward()
			if gradient_clip > 0:
				torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
			optimizer.step()
			train_loss += float(loss.item())

		model.eval()
		with torch.no_grad():
			val_pred = model(X_val_tensor).detach().cpu().numpy().reshape(-1)
			val_true = y_val_tensor.detach().cpu().numpy().reshape(-1)
			metrics = _compute_metrics(val_true, val_pred)

		history["train_loss"].append(train_loss / max(1, len(train_loader)))
		history["val_rmse"].append(metrics["rmse"])
		history["val_mae"].append(metrics["mae"])

		if metrics["rmse"] < best_val_rmse:
			best_val_rmse = metrics["rmse"]
			best_val_mae = metrics["mae"]
			best_state = deepcopy(model.state_dict())
			patience_counter = 0
		else:
			patience_counter += 1
			if patience_counter >= early_stopping_patience:
				break

	model.load_state_dict(best_state)
	return {
		"history": history,
		"best_val_rmse": best_val_rmse,
		"best_val_mae": best_val_mae,
		"epochs_ran": len(history["train_loss"]),
		"train_time_s": float(time.perf_counter() - start),
	}


def save_pretrained(
	model: nn.Module,
	scaler: StandardScaler,
	path: Path,
	metadata: dict[str, Any] | None = None,
) -> None:
	"""Save a model checkpoint together with its fitted scaler."""
	save_checkpoint(model, scaler, path, metadata=metadata)


def load_pretrained(path: Path, model_type: str) -> tuple[nn.Module, StandardScaler]:
	"""Load a model checkpoint and its scaler, checking the expected model type."""
	model, scaler, info = load_checkpoint(path)
	requested_type = model_type.lower().strip()
	if info["model_type"] != requested_type:
		raise ValueError(
			f"Checkpoint model_type={info['model_type']!r} does not match requested {requested_type!r}"
		)
	return model, scaler


def pretrain_on_source(
	source_dataset: str,
	model_type: str = "bilstm",
	config: dict[str, Any] | None = None,
) -> tuple[nn.Module, StandardScaler, dict[str, Any]]:
	"""Pretrain a source-domain model and save its checkpoint."""
	params = _training_config(config)
	data_dir = Path((config or {}).get("data_dir", Path("data/raw")))

	X_train, y_train, X_val, y_val, scaler, feature_columns = _prepare_windows(
		dataset=source_dataset,
		data_dir=data_dir,
		window_size=params["window_size"],
		val_ratio=params["val_ratio"],
		random_state=params["random_state"],
		scaler=None,
		use_kalman=params["use_kalman"],
		kalman_process_variance=params["kalman_process_variance"],
		kalman_measurement_variance=params["kalman_measurement_variance"],
	)

	model = _build_model(
		model_type=model_type,
		n_features=len(feature_columns),
		hidden_size=params["hidden_size"],
		num_layers=params["num_layers"],
		dropout=params["dropout"],
	)
	metrics = _train_model(
		model,
		X_train,
		y_train,
		X_val,
		y_val,
		epochs=params["epochs"],
		batch_size=params["batch_size"],
		learning_rate=params["learning_rate"],
		weight_decay=params["weight_decay"],
		early_stopping_patience=params["early_stopping_patience"],
		gradient_clip=params["gradient_clip"],
	)

	checkpoint_path = DEFAULT_CHECKPOINT_DIR / f"pretrained_{model_type.lower()}_{source_dataset}.pt"
	save_pretrained(
		model,
		scaler,
		checkpoint_path,
		metadata={
			"dataset": source_dataset,
			"window_size": params["window_size"],
			"max_rul": DEFAULT_MAX_RUL,
			"val_ratio": params["val_ratio"],
			"random_state": params["random_state"],
			"loss": "mse",
			"use_kalman": params["use_kalman"],
			"kalman_process_variance": params["kalman_process_variance"],
			"kalman_measurement_variance": params["kalman_measurement_variance"],
		},
	)
	metrics.update(
		{
			"dataset": source_dataset,
			"model_type": model_type.lower(),
			"checkpoint_path": str(checkpoint_path),
		}
	)
	return model, scaler, metrics
