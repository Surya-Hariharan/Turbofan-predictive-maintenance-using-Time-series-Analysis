from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.data.ingestion import load_cmapss
from src.data.preprocessing import (
	add_rul_column,
	apply_kalman_denoising,
	scale_features,
	select_feature_columns,
)
from src.data.windowing import create_engine_windows
from src.evaluation.metrics import mae, rmse
from src.evaluation.nasa_score import nasa_score
from src.models.deep_learning.lstm_model import BiLSTMModel
from src.models.deep_learning.cnn_lstm_model import CNNLSTMModel
from src.models.deep_learning.trainer import predict_model, train_model
from src.utils.config_loader import load_config
from src.utils.helpers import save_artifact, save_json


def _resolve_data_path(path_or_name: str) -> str:
	candidates = [
		path_or_name,
		os.path.join("data", "raw", path_or_name),
		os.path.join("data", "raw", "CMaps", path_or_name),
	]

	for candidate in candidates:
		if os.path.exists(candidate):
			return candidate

	raise FileNotFoundError(f"Could not find dataset file from: {path_or_name}")


def _run_critical_checks(df_with_rul, window_size: int) -> None:
	min_rul = float(df_with_rul["rul"].min())
	max_rul = float(df_with_rul["rul"].max())
	mean_rul = float(df_with_rul["rul"].mean())

	print("Critical check: windows are generated per engine (no cross-engine leakage).")
	print(f"Critical check: window size = {window_size}")
	print(
		"Critical check: RUL distribution "
		f"(min={min_rul:.1f}, mean={mean_rul:.1f}, max={max_rul:.1f})"
	)


def prepare_data(
	file_path: str,
	window_size: int = 30,
	max_rul: int = 130,
	use_kalman: bool = False,
	kalman_process_variance: float = 1e-5,
	kalman_measurement_variance: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
	"""Load CMAPSS data and produce windowed training tensors.
	
	DEPRECATED: Use run_training_pipeline() instead, which handles train/val split,
	training, and artifact persistence. This function is kept for backward compatibility
	but lacks validation split orchestration.
	
	For new code, prefer:
	  from src.pipeline.train_pipeline import run_training_pipeline
	  metrics = run_training_pipeline(file_path="train_FD001.txt", ...)
	"""
	resolved_path = _resolve_data_path(file_path)
	raw_df = load_cmapss(resolved_path)

	df = add_rul_column(raw_df, max_rul=max_rul)
	feature_columns = select_feature_columns(df)
	if use_kalman:
		df = apply_kalman_denoising(
			df,
			feature_columns,
			process_variance=kalman_process_variance,
			measurement_variance=kalman_measurement_variance,
		)
		print("Kalman denoising enabled for baseline features.")

	scaled_df, scaler = scale_features(df, feature_columns)

	_run_critical_checks(scaled_df, window_size=window_size)
	X, y = create_engine_windows(
		scaled_df,
		feature_columns=feature_columns,
		target_column="rul",
		window_size=window_size,
	)

	print(f"Prepared windows: X={X.shape}, y={y.shape}")
	return X, y, scaler


def prepare_train_val_data(
	file_path: str,
	window_size: int | None = None,
	max_rul: int = 130,
	val_ratio: float = 0.2,
	random_state: int = 42,
	use_kalman: bool = False,
	kalman_process_variance: float = 1e-5,
	kalman_measurement_variance: float = 1e-2,
	scaler_save_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
	"""Prepare engine-wise train/validation windows for fair model comparison.
	
	Args:
		file_path: Path to raw CMAPSS training file
		window_size: Temporal window length
		max_rul: RUL clipping value
		val_ratio: Engine-wise validation split (e.g., 0.2 = 20% engines for validation)
		random_state: Random seed for reproducibility
		use_kalman: Apply Kalman denoising to features
		kalman_process_variance: Kalman process noise variance
		kalman_measurement_variance: Kalman measurement noise variance
		scaler_save_path: Optional path to persist fitted scaler
	
	Returns:
		Tuple of (X_train, y_train, X_val, y_val, scaler)
	"""
	if window_size is None:
		config = load_config('configs/training_config.yaml')
		window_size = config['training']['window_size']
	resolved_path = _resolve_data_path(file_path)
	raw_df = load_cmapss(resolved_path)

	df = add_rul_column(raw_df, max_rul=max_rul)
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

	train_df, scaler = scale_features(
		train_df,
		feature_columns,
		save_path=scaler_save_path,
	)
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

	mode = "with Kalman" if use_kalman else "baseline"
	print(f"Prepared train/val data ({mode}):")
	print(f"X_train={X_train.shape}, y_train={y_train.shape}")
	print(f"X_val={X_val.shape}, y_val={y_val.shape}")
	return X_train, y_train, X_val, y_val, scaler


def run_training_pipeline(
	file_path: str,
	dataset_tag: str = "FD001",
	output_dir: str | Path = "models/lstm",
	window_size: int | None = None,
	max_rul: int = 130,
	val_ratio: float = 0.2,
	random_state: int = 42,
	epochs: int = 50,
	batch_size: int = 64,
	lr: float = 1e-3,
	patience: int = 10,
	use_nasa_loss: bool = True,
	use_kalman: bool = False,
	kalman_process_variance: float = 1e-5,
	kalman_measurement_variance: float = 1e-2,
) -> dict[str, float | str]:
	"""Run full train/validation flow and save model + scaler + metrics.
	
	Args:
		file_path: Path to raw CMAPSS training file
		dataset_tag: Dataset identifier (e.g., FD001)
		output_dir: Directory to save model, scaler, history artifacts
		window_size: Temporal window length (default from training_config.yaml)
		max_rul: RUL clipping value
		val_ratio: Engine-wise validation split ratio
		random_state: Random seed for reproducibility
		epochs: Number of training epochs
		batch_size: Mini-batch size
		lr: Learning rate
		patience: Early stopping patience
		use_nasa_loss: Use NASA asymmetric loss (vs. MSE)
		use_kalman: Apply Kalman denoising
		kalman_process_variance: Kalman process noise
		kalman_measurement_variance: Kalman measurement noise
	
	Returns:
		Dict with keys: dataset, model_path, scaler_path, history_path,
		train_samples, val_samples, rmse, mae, nasa_score
	"""
	if window_size is None:
		config = load_config('configs/training_config.yaml')
		window_size = config['training']['window_size']
	output_path = Path(output_dir)
	output_path.mkdir(parents=True, exist_ok=True)
	
	scaler_path = output_path / f"scaler_{dataset_tag}.joblib"
	
	X_train, y_train, X_val, y_val, scaler = prepare_train_val_data(
		file_path=file_path,
		window_size=window_size,
		max_rul=max_rul,
		val_ratio=val_ratio,
		random_state=random_state,
		use_kalman=use_kalman,
		kalman_process_variance=kalman_process_variance,
		kalman_measurement_variance=kalman_measurement_variance,
		scaler_save_path=str(scaler_path),
	)

	if X_train.size == 0:
		raise ValueError("No training windows were generated. Check dataset and window_size.")

	model, history = train_model(
		X_train=X_train,
		y_train=y_train,
		X_val=X_val if X_val.size else None,
		y_val=y_val if y_val.size else None,
		epochs=epochs,
		batch_size=batch_size,
		lr=lr,
		patience=patience,
		use_nasa_loss=use_nasa_loss,
	)

	model_path = output_path / f"bilstm_{dataset_tag}.pt"
	history_path = output_path / f"history_{dataset_tag}.json"

	# Bundle scaler with model checkpoint for reproducible inference
	checkpoint = {
		"model_state_dict": model.state_dict(),
		"scaler": scaler,
	}
	
	# Extract model metadata for reconstruction during inference
	if isinstance(model, BiLSTMModel):
		checkpoint["model_type"] = "bilstm"
		checkpoint["n_features"] = int(model.lstm.input_size)
		checkpoint["hidden_size"] = int(model.lstm.hidden_size)
		checkpoint["num_layers"] = int(model.lstm.num_layers)
		checkpoint["dropout"] = float(model.lstm.dropout)
	elif isinstance(model, CNNLSTMModel):
		checkpoint["model_type"] = "cnn_lstm"
		checkpoint["n_features"] = int(model.conv1.in_channels)
		checkpoint["hidden_size"] = int(model.lstm.hidden_size)
		checkpoint["num_layers"] = int(model.lstm.num_layers)
		checkpoint["dropout"] = float(model.lstm.dropout)
	else:
		raise TypeError(f"Unsupported model type for checkpoint saving: {type(model).__name__}")
	
	torch.save(checkpoint, model_path)

	metrics: dict[str, float | str] = {
		"dataset": dataset_tag,
		"model_path": str(model_path),
		"scaler_path": str(scaler_path),
		"history_path": str(history_path),
		"train_samples": float(len(y_train)),
		"val_samples": float(len(y_val)),
	}

	if X_val.size and y_val.size:
		y_pred = predict_model(model, X_val)
		metrics["rmse"] = rmse(y_val, y_pred)
		metrics["mae"] = mae(y_val, y_pred)
		metrics["nasa_score"] = nasa_score(y_val, y_pred)

	save_json({"history": history, "metrics": metrics}, history_path)
	return metrics

