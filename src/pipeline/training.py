"""Train one model on one dataset and save it."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.config import project_path, save_json, set_global_seed
from src.data.ingestion import FEATURES, load_train
from src.data.preprocessing import prepare_training_data
from src.metrics import regression_metrics
from src.models.networks import build_model
from src.models.predictor import Predictor
from src.models.trainer import train_model


def checkpoint_path(dataset: str, model_type: str, folder: str | Path | None = None) -> Path:
    """Where the checkpoint for a model and dataset is stored."""
    return Path(folder or project_path("checkpoint_dir")) / f"{model_type}_{dataset}.pt"


def train(
    dataset: str,
    model_type: str,
    config: dict[str, Any],
    seed: int | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> tuple[Predictor, dict[str, list[float]]]:
    """Train on 80% of the training engines and validate on the rest.

    The seed sets the engine split, the starting weights and the batch order.
    The official test engines are never read here.

    Returns:
        The saved predictor and its training history
    """
    seed = config["training"]["seed"] if seed is None else seed
    data_config, model_config = config["data"], config["model"]
    set_global_seed(seed)

    df = load_train(dataset, data_config["max_rul"], data_dir)
    data = prepare_training_data(df, data_config["n_regimes"][dataset], data_config, seed)
    architecture = {
        "model_type": model_type,
        "n_features": len(FEATURES),
        "hidden_size": model_config["hidden_size"],
        "num_layers": model_config["num_layers"],
        "dropout": model_config["dropout"].get(model_type, 0.0),
    }
    model = build_model(**architecture)
    history = train_model(model, data, config["training"], verbose)

    predictor = Predictor(model, data.scaler, {})
    predicted = predictor.predict_windows(data.X_val)
    predictor.info = {
        "architecture": architecture,
        "dataset": dataset,
        "seed": seed,
        "loss": config["training"]["loss"],
        "window_size": data_config["window_size"],
        "max_rul": data_config["max_rul"],
        "val_ratio": data_config["val_ratio"],
        "kalman": dict(data_config["kalman"]),
        "interval": config["evaluation"]["interval"],
        "error_band": float(np.quantile(np.abs(predicted - data.y_val), config["evaluation"]["interval"])),
        "validation": regression_metrics(data.y_val, predicted),
        "best_epoch": int(np.argmin(history["val_rmse"])) + 1,
        "epochs": len(history["val_rmse"]),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path = predictor.save(checkpoint_path(dataset, model_type, output_dir))
    save_json({"info": predictor.info, "history": history}, path.with_suffix(".json"))
    return predictor, history
