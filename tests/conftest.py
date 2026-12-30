"""Shared fixtures. All data here is generated and only suitable for tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def _write_cmapss(path: Path, engine_lengths: list[int], seed: int) -> None:
    """Write a small file with the 26-column C-MAPSS layout."""
    rng = np.random.default_rng(seed)
    rows = []
    for engine_id, length in enumerate(engine_lengths, start=1):
        for cycle in range(1, length + 1):
            wear = cycle / length
            features = 100.0 + np.arange(24) + wear * np.linspace(-5, 5, 24) + rng.normal(0, 0.2, 24)
            rows.append([engine_id, cycle, *features])
    np.savetxt(path, np.asarray(rows), fmt=["%d", "%d"] + ["%.4f"] * 24)


@pytest.fixture(scope="session")
def cmapss_dir(tmp_path_factory) -> Path:
    """Directory with small FD001 train, test and RUL files."""
    directory = tmp_path_factory.mktemp("cmapss")
    _write_cmapss(directory / "train_FD001.txt", [45, 50, 40, 55, 48], seed=0)
    _write_cmapss(directory / "test_FD001.txt", [35, 40, 33], seed=1)
    np.savetxt(directory / "RUL_FD001.txt", [20, 60, 90], fmt="%d")
    return directory


@pytest.fixture
def workspace(tmp_path, cmapss_dir, monkeypatch) -> Path:
    """Point the API and dashboards at empty folders instead of the repository's."""
    pytest.importorskip("torch")
    import src.dashboard.utils as utils

    monkeypatch.setattr(utils, "EXPERIMENTS_DIR", tmp_path / "experiments")
    monkeypatch.setattr(utils, "PREDICTIONS_DIR", tmp_path / "experiments" / "predictions")
    monkeypatch.setattr(utils, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(utils, "RAW_DIR", tmp_path / "raw")
    (tmp_path / "checkpoints").mkdir()
    return tmp_path


@pytest.fixture
def trained_workspace(workspace, cmapss_dir, monkeypatch) -> Path:
    """A workspace with raw data, a freshly trained model and its predictions."""
    import src.dashboard.utils as utils
    from src.pipeline.inference_pipeline import run_inference
    from src.pipeline.train_pipeline import run_training_pipeline

    monkeypatch.setattr(utils, "RAW_DIR", cmapss_dir)
    run_training_pipeline(
        file_path=str(cmapss_dir / "train_FD001.txt"),
        output_dir=workspace / "checkpoints",
        epochs=1,
        max_rul=125,
    )
    run_inference(
        workspace / "checkpoints" / "bilstm_FD001.pt",
        "FD001",
        data_dir=cmapss_dir,
        output_dir=workspace / "experiments" / "predictions",
    )
    return workspace
