"""Data access and summary statistics for the dashboards and the API.

Nothing here invents data. When a file is missing, loaders return an empty
table with the expected columns, and callers must show that as "no data".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.ingestion import load_cmapss


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
PREDICTIONS_DIR = EXPERIMENTS_DIR / "predictions"
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


DATASETS = ("FD001", "FD002", "FD003", "FD004")
MODEL_TYPES = ("bilstm", "cnn_lstm", "star", "sarimax")

PREDICTION_COLUMNS = ["engine_id", "cycle", "rul_true", "rul_pred", "error", "abs_error", "dataset", "model"]
SENSOR_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"op_setting_{idx}" for idx in range(1, 4)]
    + [f"sensor_{idx}" for idx in range(1, 22)]
)
HEALTH_COLUMNS = ["engine_id", "cycle", "health_index"]
COMPARISON_COLUMNS = ["Model", "Dataset", "RMSE", "MAE", "NASA Score", "Ljung-Box OK", "Training Time", "Params"]


def _prediction_candidates(dataset: str, model_type: str) -> list[Path]:
    return [
        PREDICTIONS_DIR / f"predictions_{model_type}_{dataset}.csv",
        EXPERIMENTS_DIR / f"predictions_{model_type}_{dataset}.csv",
        EXPERIMENTS_DIR / f"{model_type}_{dataset}_predictions.csv",
        EXPERIMENTS_DIR / f"predictions_{dataset}_{model_type}.csv",
    ]


def _checkpoint_that_made(path: Path) -> str | None:
    """Return the checkpoint name recorded in a prediction file, if any."""
    source = pd.read_csv(path, usecols=lambda column: column == "checkpoint", nrows=1)
    return None if source.empty else str(source["checkpoint"].iloc[0])


def find_prediction_file(dataset: str, model: str) -> Path | None:
    """Locate the prediction file for a model type or a checkpoint file name.

    A checkpoint name only matches a file that records the same checkpoint, so
    one model's predictions are never shown under another model's name.
    """
    if dataset not in DATASETS:
        return None
    model = model.strip()
    if model.lower() in MODEL_TYPES:
        paths = _prediction_candidates(dataset, model.lower())
        return next((path for path in paths if path.exists()), None)
    for model_type in MODEL_TYPES:
        for path in _prediction_candidates(dataset, model_type):
            if path.exists() and _checkpoint_that_made(path) == model:
                return path
    return None


def _raw_file_candidates(dataset: str) -> list[Path]:
    return [
        RAW_DIR / f"train_{dataset}.txt",
        RAW_DIR / f"test_{dataset}.txt",
        RAW_DIR / "CMaps" / f"train_{dataset}.txt",
        RAW_DIR / "CMaps" / f"test_{dataset}.txt",
    ]


def _load_existing_csv(paths: list[Path]) -> pd.DataFrame | None:
    for path in paths:
        if path.exists():
            return pd.read_csv(path)
    return None


def _load_any_raw(dataset: str) -> pd.DataFrame:
    if dataset not in DATASETS:
        return pd.DataFrame()
    for path in _raw_file_candidates(dataset):
        if path.exists():
            return load_cmapss(str(path))
    return pd.DataFrame()


def load_predictions(dataset: str, model: str) -> pd.DataFrame:
    """Load saved model predictions. Empty when no matching file exists."""
    path = find_prediction_file(dataset, model)
    if path is None:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    df = pd.read_csv(path)
    df.columns = [column.strip() for column in df.columns]
    if "rul_predicted" in df.columns and "rul_pred" not in df.columns:
        df["rul_pred"] = df["rul_predicted"]
    if "rul" in df.columns and "rul_true" not in df.columns:
        df["rul_true"] = df["rul"]
    for column in ["engine_id", "cycle", "rul_true", "rul_pred"]:
        if column not in df.columns:
            df[column] = np.nan
    if "error" not in df.columns:
        df["error"] = df["rul_pred"] - df["rul_true"]
    if "abs_error" not in df.columns:
        df["abs_error"] = df["error"].abs()
    if "dataset" not in df.columns:
        df["dataset"] = dataset
    if "model" not in df.columns:
        df["model"] = model
    return df


def load_sensor_data(dataset: str, engine_id: int | None) -> pd.DataFrame:
    """Load sensor readings for one engine. Empty when there are none."""
    raw_df = _load_any_raw(dataset)
    if raw_df.empty:
        return pd.DataFrame(columns=SENSOR_COLUMNS)
    engine_df = raw_df[raw_df["engine_id"] == engine_id]
    return engine_df.sort_values("cycle").reset_index(drop=True)


def load_health_index(dataset: str) -> pd.DataFrame:
    """Load or derive health-index trajectory data for a dataset."""
    candidates = [
        EXPERIMENTS_DIR / f"health_index_{dataset}.csv",
        EXPERIMENTS_DIR / "health_index" / f"health_index_{dataset}.csv",
        PROCESSED_DIR / f"health_index_{dataset}.csv",
    ]
    df = _load_existing_csv(candidates)
    if df is not None and "health_index" in df.columns:
        return df

    sensor_df = load_sensor_data(dataset, engine_id=1)
    sensor_cols = [column for column in sensor_df.columns if column.startswith("sensor_")]
    if sensor_df.empty or not sensor_cols:
        return pd.DataFrame(columns=HEALTH_COLUMNS)

    normalized = sensor_df[sensor_cols].apply(lambda series: (series - series.mean()) / (series.std() + 1e-6))
    health = 1.0 - normalized.abs().mean(axis=1)
    health = (health - health.min()) / (health.max() - health.min() + 1e-6)
    return pd.DataFrame(
        {
            "engine_id": sensor_df["engine_id"].to_numpy(),
            "cycle": sensor_df["cycle"].to_numpy(),
            "health_index": health.to_numpy(),
        }
    )


def compute_fleet_summary(predictions_df: pd.DataFrame) -> dict[str, float | None]:
    """Compute top-level fleet KPIs. Values that cannot be computed are None."""
    if predictions_df.empty:
        return {
            "total_engines": None,
            "critical_engines": None,
            "average_rul": None,
            "best_model_nasa_score": None,
        }

    latest = (
        predictions_df.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1)
    )
    total_engines = int(latest["engine_id"].nunique())
    critical_engines = int((latest["rul_pred"] < 40).sum())
    average_rul = float(latest["rul_pred"].mean())

    nasa_score_value = None
    errors = (latest["rul_pred"] - latest["rul_true"]).dropna()
    if not errors.empty:
        late = np.exp(np.clip(errors, a_min=0, a_max=None) / 10.0) - 1.0
        early = np.exp(np.clip(-errors, a_min=0, a_max=None) / 13.0) - 1.0
        nasa_score_value = float((late + early).sum())

    return {
        "total_engines": total_engines,
        "critical_engines": critical_engines,
        "average_rul": average_rul,
        "best_model_nasa_score": nasa_score_value,
    }


def get_engine_list(dataset: str) -> list[int]:
    """Return available engine IDs for a dataset."""
    raw_df = _load_any_raw(dataset)
    if raw_df.empty:
        return []
    return sorted(int(value) for value in raw_df["engine_id"].unique())


def load_model_comparison_table() -> pd.DataFrame:
    """Load the model leaderboard. Empty when absent; missing metrics stay blank."""
    candidates = [
        EXPERIMENTS_DIR / "final_comparison_table.csv",
        EXPERIMENTS_DIR / "comparison" / "final_comparison_table.csv",
        EXPERIMENTS_DIR / "evaluation" / "final_comparison_table.csv",
    ]
    df = _load_existing_csv(candidates)
    if df is None:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)

    column_map = {
        "model": "Model",
        "dataset": "Dataset",
        "rmse": "RMSE",
        "mae": "MAE",
        "nasa_score": "NASA Score",
        "ljung_box_ok": "Ljung-Box OK",
        "train_time_s": "Training Time",
        "params": "Params",
    }
    df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})
    return df.reindex(columns=COMPARISON_COLUMNS)
