"""Everything the API reads: checkpoints, saved predictions and raw test data.

Nothing here invents data. Missing files raise FileNotFoundError, which the API
turns into a 404 with the command that creates them.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.health_index import EARLY_CYCLES, HealthIndex
from src.analysis.stationarity import check_stationarity
from src.api.schema import SensorReading
from src.config import load_config, project_path
from src.data.ingestion import DATASETS, FEATURES, load_test, load_train
from src.models.networks import MODELS
from src.models.predictor import CheckpointError, EngineStream, Predictor
from src.pipeline.benchmark import metrics_path
from src.pipeline.inference import last_cycles, predictions_path, score
from src.pipeline.training import checkpoint_path

logger = logging.getLogger("uvicorn.error")

CRITICAL_BELOW = 40
HEALTHY_ABOVE = 80
RECENT_CYCLES = 5
MAX_STREAMS = 1000

# Sensors that change with wear, named as in Saxena et al. (2008).
WEAR_SENSORS = {
    "sensor_2": ("LPC outlet temperature", "°R"),
    "sensor_3": ("HPC outlet temperature", "°R"),
    "sensor_4": ("LPT outlet temperature", "°R"),
    "sensor_7": ("HPC outlet pressure", "psia"),
    "sensor_8": ("Fan speed", "rpm"),
    "sensor_9": ("Core speed", "rpm"),
    "sensor_11": ("HPC outlet static pressure", "psia"),
    "sensor_15": ("Bypass ratio", ""),
}


def status_of(rul: float) -> str:
    """Traffic-light status. The limits are display choices, not safety limits."""
    if rul < CRITICAL_BELOW:
        return "critical"
    return "healthy" if rul > HEALTHY_ABOVE else "warning"


def _modified(path: Path, command: str) -> float:
    """Modification time, used as a cache key so that new files are picked up."""
    if not path.is_file():
        raise FileNotFoundError(f"No {path.name} yet. Run: python scripts/{command}")
    return path.stat().st_mtime


class _LoadedModel:
    """A predictor and the live engines it is following."""

    def __init__(self, path: Path) -> None:
        self.predictor = Predictor.load(path)
        self.streams: OrderedDict[int, EngineStream] = OrderedDict()
        self.lock = threading.Lock()


@lru_cache(maxsize=8)
def _load_model(path: Path, modified: float) -> _LoadedModel:
    return _LoadedModel(path)


def _get_model(dataset: str, model_type: str) -> _LoadedModel:
    path = checkpoint_path(dataset, model_type)
    return _load_model(path, _modified(path, f"train.py --dataset {dataset} --model {model_type}"))


@lru_cache(maxsize=8)
def _load_predictions(path: Path, modified: float) -> pd.DataFrame:
    return pd.read_csv(path)


def _get_predictions(dataset: str, model_type: str) -> tuple[pd.DataFrame, float]:
    path = predictions_path(dataset, model_type)
    modified = _modified(path, f"predict.py --dataset {dataset} --model {model_type}")
    return _load_predictions(path, modified), modified


@lru_cache(maxsize=4)
def _test_data(dataset: str, data_dir: Path) -> pd.DataFrame:
    return load_test(dataset, data_dir)


@lru_cache(maxsize=4)
def _health_index(dataset: str, data_dir: Path) -> HealthIndex:
    data_config = load_config()["data"]
    train_df = load_train(dataset, data_config["max_rul"], data_dir)
    return HealthIndex().fit(train_df, data_config["n_regimes"][dataset])


def _with_band(rul: float, error_band: float) -> dict[str, float]:
    return {"rul": rul, "low": max(0.0, rul - error_band), "high": rul + error_band}


def model_info(dataset: str, model_type: str) -> dict[str, Any]:
    predictor = _get_model(dataset, model_type).predictor
    keys = ("window_size", "max_rul", "seed", "trained_at", "interval", "error_band")
    return {
        "dataset": dataset,
        "model": model_type,
        "parameters": predictor.n_parameters,
        **{key: predictor.info[key] for key in keys},
    }


def available_models() -> list[dict[str, Any]]:
    """Details of every usable checkpoint. Unreadable files are logged and left out."""
    models = []
    for dataset in DATASETS:
        for model_type in MODELS:
            if checkpoint_path(dataset, model_type).is_file():
                try:
                    models.append(model_info(dataset, model_type))
                except CheckpointError as exc:
                    logger.warning("%s", exc)
    return models


def predict_live(dataset: str, model_type: str, readings: list[SensorReading]) -> list[dict[str, Any]]:
    """Add readings to their engines' streams and predict after each one.

    Raises:
        ValueError: an engine's cycles are not increasing. Nothing is stored
            for any engine in that request.
    """
    loaded = _get_model(dataset, model_type)
    error_band = loaded.predictor.info["error_band"]
    with loaded.lock:
        latest = {engine_id: stream.last_cycle for engine_id, stream in loaded.streams.items()}
        for reading in readings:
            if reading.cycle != 1 and reading.cycle <= latest.get(reading.engine_id, 0):
                raise ValueError(
                    f"Engine {reading.engine_id}: cycle {reading.cycle} is not after "
                    f"cycle {latest[reading.engine_id]}. Send cycle 1 to start again."
                )
            latest[reading.engine_id] = reading.cycle

        results = []
        for reading in readings:
            if reading.cycle == 1 or reading.engine_id not in loaded.streams:
                loaded.streams[reading.engine_id] = EngineStream(loaded.predictor)
            loaded.streams.move_to_end(reading.engine_id)
            if len(loaded.streams) > MAX_STREAMS:
                loaded.streams.popitem(last=False)
            rul = loaded.streams[reading.engine_id].update(reading.cycle, reading.model_dump())
            results.append(
                {
                    "engine_id": reading.engine_id,
                    "cycle": reading.cycle,
                    **_with_band(rul, error_band),
                    "status": status_of(rul),
                }
            )
    return results


def leaderboard(dataset: str) -> list[dict[str, Any]]:
    """Benchmark results, best first. Empty if the benchmark has not been run."""
    path = metrics_path(dataset)
    if not path.is_file():
        return []
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    rows = [
        {"name": name, "rmse_mean": result["capped"]["rmse"]["mean"], "rmse_std": result["capped"]["rmse"]["std"]}
        for name, result in models.items()
    ]
    return sorted(rows, key=lambda row: row["rmse_mean"])


def overview(dataset: str, model_type: str) -> dict[str, Any]:
    """Every test engine at its last cycle, and the model's test metrics."""
    info = model_info(dataset, model_type)
    predictions, modified = _get_predictions(dataset, model_type)
    final = last_cycles(predictions)
    statuses = [status_of(rul) for rul in final["rul_pred"]]
    engines = [
        {
            "engine_id": row.engine_id,
            "cycle": row.cycle,
            "rul": row.rul_pred,
            "rul_true": row.rul_true,
            "status": status,
        }
        for row, status in zip(final.itertuples(), statuses, strict=True)
    ]
    return {
        "model_info": info,
        "predictions_age_seconds": max(0.0, time.time() - modified),
        "outdated": modified < checkpoint_path(dataset, model_type).stat().st_mtime,
        "average_rul": float(final["rul_pred"].mean()),
        "counts": {status: statuses.count(status) for status in ("healthy", "warning", "critical")},
        "metrics": score(predictions, info["max_rul"])["capped"],
        "leaderboard": leaderboard(dataset),
        "engines": sorted(engines, key=lambda engine: engine["rul"]),
    }


def engine_table(dataset: str, model_type: str, engine_id: int) -> pd.DataFrame:
    """Predictions, true RUL and health index for each cycle of a test engine."""
    predictions, _ = _get_predictions(dataset, model_type)
    table = predictions[predictions["engine_id"] == engine_id]
    if table.empty:
        raise FileNotFoundError(f"{dataset} has no test engine {engine_id}")
    band = _get_model(dataset, model_type).predictor.info["error_band"]
    readings = _engine_readings(dataset, engine_id)
    return table.assign(
        low=(table["rul_pred"] - band).clip(lower=0),
        high=table["rul_pred"] + band,
        health_index=_health_index(dataset, project_path("data_dir")).transform(readings),
    ).rename(columns={"rul_pred": "rul"})


def _engine_readings(dataset: str, engine_id: int) -> pd.DataFrame:
    """Raw data of a test engine: the same engine the predictions are for."""
    test_df = _test_data(dataset, project_path("data_dir"))
    return test_df[test_df["engine_id"] == engine_id]


def engine_detail(dataset: str, model_type: str, engine_id: int) -> dict[str, Any]:
    """Chart data and diagnostics for one test engine."""
    table = engine_table(dataset, model_type, engine_id)
    readings = _engine_readings(dataset, engine_id)
    scaled = _get_model(dataset, model_type).predictor.scaler.transform(readings)
    early = scaled[: min(EARLY_CYCLES, len(scaled) // 2)].mean(axis=0)
    drift = scaled[-RECENT_CYCLES:].mean(axis=0) - early
    return {
        "engine_id": engine_id,
        "points": table.to_dict("records"),
        "sensors": [
            {
                "name": name.replace("sensor_", "S"),
                "label": label,
                "unit": unit,
                "value": float(readings[name].iloc[-1]),
                "drift": float(drift[FEATURES.index(name)]),
            }
            for name, (label, unit) in WEAR_SENSORS.items()
        ],
        "stationarity": check_stationarity(np.asarray(table["health_index"], dtype=np.float64)),
    }
