"""Shared fixtures. All data here is generated and only suitable for tests."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["RUL_CORS_ORIGINS"] = "http://localhost:5173"

from src.config import load_config
from src.models.networks import MODELS
from src.pipeline.benchmark import run_benchmark

TRAIN_LENGTHS = [45, 50, 40, 55, 48, 60]
TEST_LENGTHS = [35, 12, 40]  # the second engine is shorter than one window
TEST_RUL = [20, 60, 140]  # the last value is above the 125 cap


def write_cmapss(path: Path, lengths: list[int], seed: int) -> None:
    """Write a small file with the 26-column C-MAPSS layout and visible wear."""
    rng = np.random.default_rng(seed)
    rows = [
        [engine, cycle, *(100.0 + np.arange(24) + cycle / length * np.linspace(-5, 5, 24) + rng.normal(0, 0.2, 24))]
        for engine, length in enumerate(lengths, start=1)
        for cycle in range(1, length + 1)
    ]
    np.savetxt(path, rows, fmt=["%d", "%d"] + ["%.4f"] * 24)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    """Small FD001 train, test and RUL files."""
    folder = tmp_path_factory.mktemp("cmapss")
    write_cmapss(folder / "train_FD001.txt", TRAIN_LENGTHS, seed=0)
    write_cmapss(folder / "test_FD001.txt", TEST_LENGTHS, seed=1)
    np.savetxt(folder / "RUL_FD001.txt", TEST_RUL, fmt="%d")
    return folder


@pytest.fixture
def config() -> dict:
    """The real configuration with a small model and very short training."""
    config = load_config()
    config["training"].update(epochs=2, batch_size=32)
    config["model"].update(hidden_size=8)
    config["evaluation"]["seeds"] = [42, 43]
    return copy.deepcopy(config)


@pytest.fixture(scope="session")
def workspace(tmp_path_factory, data_dir) -> dict[str, Path]:
    """Folders filled by one real benchmark run on the small dataset."""
    root = tmp_path_factory.mktemp("workspace")
    folders = {"data_dir": data_dir, "checkpoint_dir": root / "checkpoints", "results_dir": root / "results"}
    settings = load_config()
    settings["training"].update(epochs=2)
    settings["model"].update(hidden_size=8)
    settings["evaluation"]["seeds"] = [42, 43]
    run_benchmark("FD001", settings, **folders)
    assert len(list(folders["checkpoint_dir"].glob("*.pt"))) == len(MODELS)
    return folders
