"""Compare the models with simple baselines over several seeds."""

from __future__ import annotations

import platform
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from src.config import project_path, save_json
from src.data.ingestion import load_test, load_train
from src.data.preprocessing import RegimeScaler, split_engines
from src.models.networks import MODELS
from src.pipeline.inference import interval_coverage, predict_test_set, save_predictions, score
from src.pipeline.training import train

BASELINES = ("mean", "ridge")


def metrics_path(dataset: str, results_dir: str | Path | None = None) -> Path:
    return Path(results_dir or project_path("results_dir")) / f"metrics_{dataset}.json"


def _baseline_predictions(
    kind: str, dataset: str, config: dict[str, Any], seed: int, data_dir: str | Path | None
) -> pd.DataFrame:
    """Fit a baseline on the same training engines the networks see."""
    data_config = config["data"]
    train_df, _ = split_engines(load_train(dataset, data_config["max_rul"], data_dir), data_config["val_ratio"], seed)
    test_df = load_test(dataset, data_dir)
    if kind == "mean":
        predicted = np.full(len(test_df), train_df["rul"].mean())
    else:
        scaler = RegimeScaler(data_config["n_regimes"][dataset]).fit(train_df)
        ridge = Ridge().fit(scaler.transform(train_df), train_df["rul"])
        predicted = np.maximum(ridge.predict(scaler.transform(test_df)), 0.0)
    return test_df[["engine_id", "cycle"]].assign(rul_true=test_df["rul"], rul_pred=predicted)


def _summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation over the seeds."""
    return {
        target: {
            metric: {
                "mean": float(np.mean([run[target][metric] for run in runs])),
                "std": float(np.std([run[target][metric] for run in runs], ddof=1)) if len(runs) > 1 else None,
            }
            for metric in runs[0][target]
        }
        for target in ("capped", "uncapped")
    }


def run_benchmark(
    dataset: str,
    config: dict[str, Any],
    data_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train every model with every configured seed and score the test engines.

    Checkpoints and predictions are kept for ``training.seed`` only. That seed
    is chosen in the configuration, not by its test score.
    """
    max_rul, main_seed = config["data"]["max_rul"], config["training"]["seed"]
    seeds = config["evaluation"]["seeds"]
    models: dict[str, Any] = {}

    for kind in BASELINES:
        runs = [
            {"seed": seed, **score(_baseline_predictions(kind, dataset, config, seed, data_dir), max_rul)}
            for seed in seeds
        ]
        models[kind] = {**_summary(runs), "runs": runs}

    for model_type in MODELS:
        runs = []
        for seed in seeds:
            with tempfile.TemporaryDirectory() as scratch:
                folder = checkpoint_dir if seed == main_seed else scratch
                predictor, _ = train(dataset, model_type, config, seed, data_dir, folder, verbose=False)
            predictions = predict_test_set(predictor, dataset, data_dir)
            if seed == main_seed:
                save_predictions(predictions, dataset, model_type, results_dir)
            run = {
                "seed": seed,
                **score(predictions, max_rul),
                "validation_rmse": predictor.info["validation"]["rmse"],
                "error_band": predictor.info["error_band"],
                "coverage": interval_coverage(predictions, max_rul, predictor.info["error_band"]),
                "best_epoch": predictor.info["best_epoch"],
                "epochs": predictor.info["epochs"],
            }
            runs.append(run)
            print(f"{dataset} {model_type} seed {seed}: test RMSE {run['capped']['rmse']:.2f} (capped)", flush=True)
        models[model_type] = {**_summary(runs), "n_parameters": predictor.n_parameters, "runs": runs}

    report = {
        "dataset": dataset,
        "test_engines": int(load_test(dataset, data_dir)["engine_id"].nunique()),
        "max_rul": max_rul,
        "seeds": seeds,
        "interval": config["evaluation"]["interval"],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        },
        "models": models,
    }
    save_json(report, metrics_path(dataset, results_dir))
    return report
