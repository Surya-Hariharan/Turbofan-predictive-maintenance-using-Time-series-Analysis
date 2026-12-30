"""Inference pipeline for CMAPSS RUL prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.data.ingestion import load_cmapss
from src.data.preprocessing import select_feature_columns
from src.models.transfer_learning.pretrain import load_pretrained
from src.utils.config_loader import load_config


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_dataset_file(dataset: str, data_dir: Path, prefix: str = "test") -> Path:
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


def _resolve_rul_file(dataset: str, data_dir: Path) -> Path:
	"""Resolve the held-out RUL file for a CMAPSS test split."""
	file_name = f"RUL_{dataset}.txt"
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


def _feature_columns_from_scaler(scaler: StandardScaler, engine_df: pd.DataFrame) -> list[str]:
	"""Return the scaler feature order, falling back to canonical CMAPSS columns."""
	feature_names = list(getattr(scaler, "feature_names_in_", []))
	if feature_names:
		return [column for column in feature_names if column in engine_df.columns]
	return [column for column in select_feature_columns(engine_df) if column in engine_df.columns]


def predict_single_engine(
	model: torch.nn.Module,
	scaler: StandardScaler,
	engine_df: pd.DataFrame,
	window_size: int | None = None,
) -> np.ndarray:
	"""Produce rolling RUL predictions for a single engine trajectory."""
	if window_size is None:
		config = load_config('configs/training_config.yaml')
		window_size = config['training']['window_size']
	if engine_df.empty:
		return np.empty((0,), dtype=np.float32)

	feature_columns = _feature_columns_from_scaler(scaler, engine_df)
	if not feature_columns:
		raise ValueError("No feature columns available for inference")

	sorted_engine = engine_df.sort_values("cycle").reset_index(drop=True)
	features = sorted_engine[feature_columns].to_numpy(dtype=np.float32)
	if len(features) < window_size:
		return np.empty((0,), dtype=np.float32)

	scaled = scaler.transform(features)
	windows = np.stack(
		[scaled[start : start + window_size] for start in range(len(scaled) - window_size + 1)]
	).astype(np.float32)

	device = next(model.parameters()).device
	model = model.to(device)
	model.eval()
	with torch.no_grad():
		inputs = torch.tensor(windows, dtype=torch.float32, device=device)
		predictions = model(inputs).detach().cpu().numpy().reshape(-1)
	return predictions.astype(np.float32)


def _load_rul_values(path: Path) -> np.ndarray:
	"""Load the final-cycle RUL values for each engine from a CMAPSS file."""
	values = np.loadtxt(path, dtype=np.float32)
	return np.atleast_1d(values).astype(np.float32)


def _predict_on_dataset(
	model: torch.nn.Module,
	scaler: StandardScaler,
	dataset: str,
	model_type: str,
	data_dir: Path,
	window_size: int | None = None,
) -> pd.DataFrame:
	"""Predict RUL for every eligible cycle in a CMAPSS test set."""
	if window_size is None:
		config = load_config('configs/training_config.yaml')
		window_size = config['training']['window_size']
	test_path = _resolve_dataset_file(dataset, data_dir, prefix="test")
	rul_path = _resolve_rul_file(dataset, data_dir)
	test_df = load_cmapss(str(test_path))
	rul_values = _load_rul_values(rul_path)
	engine_ids = sorted(int(value) for value in test_df["engine_id"].unique())

	rows: list[dict[str, Any]] = []
	for idx, engine_id in enumerate(engine_ids):
		engine_df = test_df[test_df["engine_id"] == engine_id].sort_values("cycle").copy()
		predictions = predict_single_engine(model, scaler, engine_df, window_size=window_size)
		if predictions.size == 0:
			continue
		last_cycle = int(engine_df["cycle"].max())
		engine_rul_end = float(rul_values[min(idx, len(rul_values) - 1)])
		cycles = engine_df["cycle"].to_numpy(dtype=int)[window_size - 1 :]
		true_rul = np.asarray([engine_rul_end + (last_cycle - cycle) for cycle in cycles], dtype=np.float32)
		for cycle, y_true, y_pred in zip(cycles, true_rul, predictions):
			rows.append(
				{
					"engine_id": engine_id,
					"cycle": int(cycle),
					"rul_true": float(y_true),
					"rul_pred": float(y_pred),
					"error": float(y_pred - y_true),
					"abs_error": float(abs(y_pred - y_true)),
				}
			)

	return pd.DataFrame(rows, columns=["engine_id", "cycle", "rul_true", "rul_pred", "error", "abs_error"])


def run_inference(
	model_path: Path,
	dataset: str,
	model_type: str = "bilstm",
	data_dir: Path = Path("data/raw"),
	output_dir: Path = Path("experiments/predictions"),
) -> pd.DataFrame:
	"""Run inference on a CMAPSS test split and persist the prediction table."""
	model, scaler = load_pretrained(model_path, model_type=model_type)
	predictions = _predict_on_dataset(
		model=model,
		scaler=scaler,
		dataset=dataset,
		model_type=model_type,
		data_dir=data_dir,
	)
	# Record the source model so the dashboards never show one model's
	# predictions under another model's name.
	predictions["checkpoint"] = Path(model_path).name
	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"predictions_{model_type.lower()}_{dataset}.csv"
	predictions.to_csv(output_path, index=False)
	return predictions
