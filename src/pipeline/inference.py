"""Predict and score the official test engines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import project_path
from src.data.ingestion import load_test
from src.metrics import regression_metrics
from src.models.predictor import Predictor


def predictions_path(dataset: str, model_type: str, results_dir: str | Path | None = None) -> Path:
    """Where the test predictions for a model and dataset are stored."""
    folder = Path(results_dir or project_path("results_dir")) / "predictions"
    return folder / f"{model_type}_{dataset}.csv"


def predict_test_set(predictor: Predictor, dataset: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Predict every cycle of every test engine."""
    df = load_test(dataset, data_dir)
    result = df[["engine_id", "cycle"]].copy()
    result["rul_true"] = df["rul"]
    result["rul_pred"] = np.concatenate([predictor.predict_engine(engine) for _, engine in df.groupby("engine_id")])
    return result


def save_predictions(
    predictions: pd.DataFrame, dataset: str, model_type: str, results_dir: str | Path | None = None
) -> Path:
    """Store predictions where the API and the figures look for them."""
    path = predictions_path(dataset, model_type, results_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    return path


def last_cycles(predictions: pd.DataFrame) -> pd.DataFrame:
    """The final row of each engine, which is what the benchmark scores."""
    return predictions.groupby("engine_id").tail(1)


def score(predictions: pd.DataFrame, max_rul: int) -> dict[str, dict[str, float]]:
    """Benchmark metrics: one prediction per test engine, at its last cycle.

    ``capped`` limits the true RUL to ``max_rul`` as in training. ``uncapped``
    uses NASA's values as published.
    """
    final = last_cycles(predictions)
    y_true, y_pred = final["rul_true"].to_numpy(), final["rul_pred"].to_numpy()
    return {
        "capped": regression_metrics(np.minimum(y_true, max_rul), y_pred),
        "uncapped": regression_metrics(y_true, y_pred),
    }


def interval_coverage(predictions: pd.DataFrame, max_rul: int, error_band: float) -> float:
    """Share of test engines whose capped RUL is within the error band."""
    final = last_cycles(predictions)
    return float(((final["rul_pred"] - final["rul_true"].clip(upper=max_rul)).abs() <= error_band).mean())
