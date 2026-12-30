"""Tests for the checkpoint format shared by training, inference and serving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sklearn.preprocessing import StandardScaler

from src.models.checkpoint import (
    CheckpointFormatError,
    build_model,
    load_checkpoint,
    read_checkpoint_info,
    save_checkpoint,
)
from src.models.transfer_learning.pretrain import load_pretrained
from src.pipeline.inference_pipeline import run_inference
from src.pipeline.train_pipeline import run_training_pipeline
from src.utils.config_loader import get_checkpoint_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES = [f"op_setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]


@pytest.fixture
def scaler() -> StandardScaler:
    data = np.random.default_rng(0).normal(500.0, 3.0, size=(200, len(FEATURES)))
    data[:, 0] = 1.0  # constant column, as in FD001
    return StandardScaler().fit(pd.DataFrame(data, columns=FEATURES))


@pytest.mark.parametrize(
    "model_type, options",
    [("bilstm", {}), ("bilstm", {"use_attention": False}), ("bilstm", {"num_layers": 1}), ("cnn_lstm", {})],
)
def test_round_trip_gives_identical_predictions(tmp_path, scaler, model_type, options):
    model = build_model(model_type, n_features=len(FEATURES), hidden_size=16, **options).eval()
    path = save_checkpoint(model, scaler, tmp_path / "m.pt", metadata={"dataset": "FD001"})
    loaded, loaded_scaler, info = load_checkpoint(path)

    raw = pd.DataFrame(np.random.default_rng(1).normal(500.0, 3.0, (30, len(FEATURES))), columns=FEATURES)
    scaled = scaler.transform(raw)
    np.testing.assert_array_equal(loaded_scaler.transform(raw), scaled)
    assert list(loaded_scaler.feature_names_in_) == FEATURES

    window = torch.tensor(scaled[None], dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(model(window), loaded(window))
    assert info["model_type"] == model_type
    assert info["dataset"] == "FD001"
    assert info["n_parameters"] == sum(p.numel() for p in model.parameters())
    assert read_checkpoint_info(path) == info


def test_loading_never_runs_pickled_code(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return (Path.touch, (marker,))

    path = tmp_path / "tampered.pt"
    torch.save({"format_version": 1, "scaler": Payload()}, path)
    with pytest.raises(CheckpointFormatError):
        load_checkpoint(path)
    assert not marker.exists()


def test_old_and_damaged_files_are_rejected(tmp_path, scaler):
    model = build_model("bilstm", n_features=len(FEATURES))
    bare, pickled, damaged = tmp_path / "bare.pt", tmp_path / "pickled.pt", tmp_path / "damaged.pt"
    torch.save(model.state_dict(), bare)
    torch.save({"model_state_dict": model.state_dict(), "scaler": scaler}, pickled)
    damaged.write_bytes(b"not a checkpoint")
    for path in (bare, pickled, damaged):
        with pytest.raises(CheckpointFormatError, match=path.name):
            load_checkpoint(path)


def test_load_pretrained_checks_model_type(tmp_path, scaler):
    path = save_checkpoint(build_model("bilstm", len(FEATURES)), scaler, tmp_path / "m.pt")
    with pytest.raises(ValueError, match="does not match"):
        load_pretrained(path, model_type="cnn_lstm")


def test_checkpoint_dir_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert get_checkpoint_dir() == REPO_ROOT / "models" / "checkpoints"


def test_trained_model_reloads_and_runs_inference(tmp_path, cmapss_dir):
    metrics = run_training_pipeline(
        file_path=str(cmapss_dir / "train_FD001.txt"), output_dir=tmp_path, epochs=1, max_rul=125
    )
    info = read_checkpoint_info(metrics["model_path"])
    assert (info["dataset"], info["window_size"], info["max_rul"], info["loss"]) == ("FD001", 30, 125, "mse")

    predictions = run_inference(
        Path(metrics["model_path"]), "FD001", data_dir=cmapss_dir, output_dir=tmp_path / "predictions"
    )
    saved = pd.read_csv(tmp_path / "predictions" / "predictions_bilstm_FD001.csv")
    assert len(saved) == len(predictions) == (35 - 29) + (40 - 29) + (33 - 29)
    assert set(saved["checkpoint"]) == {"bilstm_FD001.pt"}
    last_cycle = saved.groupby("engine_id")["rul_true"].last()
    assert last_cycle.tolist() == [20, 60, 90]
