"""Metrics, loss, networks, training loop and checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.ingestion import FEATURES, load_test, load_train
from src.data.preprocessing import RegimeScaler, TrainingData, prepare_training_data
from src.metrics import nasa_score, regression_metrics, rmse
from src.models.networks import MODELS, StackedBiLSTM, build_model
from src.models.predictor import CheckpointError, EngineStream, Predictor
from src.models.trainer import NASALoss, predict, train_model
from src.pipeline.training import train

SMALL = {"n_features": len(FEATURES), "hidden_size": 8, "num_layers": 2, "dropout": 0.2}


# --- Metrics and loss ---------------------------------------------------------


def test_regression_metrics_by_hand():
    metrics = regression_metrics(np.array([10.0, 20.0, 30.0]), np.array([10.0, 23.0, 26.0]))
    assert metrics["rmse"] == pytest.approx((25 / 3) ** 0.5)
    assert metrics["mae"] == pytest.approx(7 / 3)
    assert metrics["r2"] == pytest.approx(1 - 25 / 200)
    assert metrics["nasa"] == pytest.approx(np.exp(3 / 10) - 1 + np.exp(4 / 13) - 1)


def test_late_predictions_cost_more_and_scores_are_never_negative():
    truth = np.array([100.0])
    early, late = nasa_score(truth, truth - 10), nasa_score(truth, truth + 10)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late == pytest.approx(np.e - 1)
    assert nasa_score(truth, truth) == 0


@pytest.mark.parametrize("error", [-125.0, -50.0, -10.0, 0.0, 10.0, 50.0, 125.0])
def test_nasa_loss_matches_the_score_and_pushes_towards_the_truth(error):
    y_pred = torch.tensor([100.0 + error], dtype=torch.float64, requires_grad=True)
    loss = NASALoss()(y_pred, torch.tensor([100.0], dtype=torch.float64))
    loss.backward()
    assert loss.item() == pytest.approx(nasa_score(np.array([100.0]), np.array([100.0 + error])))
    if error:
        assert np.sign(y_pred.grad.item()) == np.sign(error)


@pytest.mark.parametrize("error", [-1e6, 1e6])
def test_nasa_loss_stays_finite(error):
    y_pred = torch.tensor([error], requires_grad=True)
    loss = NASALoss()(y_pred, torch.zeros(1))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(y_pred.grad).all()


# --- Networks and training ----------------------------------------------------


@pytest.mark.parametrize("model_type", MODELS)
def test_networks_give_one_value_per_window(model_type):
    model = build_model(model_type, **SMALL)
    assert model(torch.zeros(4, 30, len(FEATURES))).shape == (4,)


def test_unknown_network():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("sarimax", **SMALL)


def test_stacked_lstm_equals_pytorchs_own():
    """The workaround for the CUDA crash must not change the architecture."""
    ours = StackedBiLSTM(5, 7, 2, dropout=0.5).eval()
    reference = torch.nn.LSTM(5, 7, 2, batch_first=True, bidirectional=True)
    state = {}
    for layer in (0, 1):
        for name, value in ours.layers[layer].state_dict().items():
            state[name.replace("_l0", f"_l{layer}")] = value
    reference.load_state_dict(state)
    x = torch.randn(3, 11, 5)
    torch.testing.assert_close(ours(x), reference(x)[0])


def test_dropout_acts_only_while_training():
    model = StackedBiLSTM(5, 7, 2, dropout=0.5)
    x = torch.randn(3, 11, 5)
    assert not torch.equal(model(x), model(x))
    model.eval()
    assert torch.equal(model(x), model(x))


@pytest.mark.parametrize("model_type", MODELS)
def test_best_epoch_is_kept(config, model_type):
    """Training pulls predictions up to 100 while validation wants 0, so every epoch is worse than the one before."""
    config["training"].update(epochs=5, learning_rate=0.05, patience=20)
    windows = np.random.default_rng(0).normal(size=(64, 30, len(FEATURES))).astype(np.float32)
    data = TrainingData(windows, np.full(64, 100, np.float32), windows, np.zeros(64, np.float32), RegimeScaler())
    model = build_model(model_type, **SMALL)
    history = train_model(model, data, config["training"], verbose=False)
    assert len(history["val_rmse"]) == 5
    assert min(history["val_rmse"]) < 0.9 * history["val_rmse"][-1]
    assert rmse(data.y_val, predict(model, data.X_val)) == pytest.approx(min(history["val_rmse"]), rel=1e-5)


def test_training_stops_after_patience_runs_out(config):
    config["training"].update(epochs=30, learning_rate=0.0, patience=3)
    zeros = np.zeros((16, 30, len(FEATURES)), dtype=np.float32)
    data = TrainingData(zeros, np.ones(16, np.float32), zeros, np.ones(16, np.float32), RegimeScaler())
    history = train_model(build_model("bilstm", **SMALL), data, config["training"], verbose=False)
    assert len(history["val_rmse"]) == 4


def test_a_model_can_learn(data_dir, config):
    """Wear is visible in the test data, so training must clearly beat a constant guess.

    A constant guess scores about 1.0 times the standard deviation. Over 8 seeds
    on a CPU and a GPU, this model scored between 0.21 and 0.62.
    """
    config["training"].update(epochs=40, learning_rate=0.02, batch_size=16)
    data = prepare_training_data(load_train("FD001", 125, data_dir), 1, config["data"], seed=0)
    torch.manual_seed(0)
    model = build_model("bilstm", **SMALL)
    history = train_model(model, data, config["training"], verbose=False)
    assert min(history["val_rmse"]) < 0.75 * data.y_val.std()


def test_same_seed_gives_the_same_model(data_dir, config, tmp_path):
    runs = [train("FD001", "bilstm", config, 7, data_dir, tmp_path, verbose=False)[1] for _ in range(2)]
    assert runs[0]["val_rmse"] == pytest.approx(runs[1]["val_rmse"], rel=1e-4)


# --- Checkpoints --------------------------------------------------------------


@pytest.fixture(params=[False, True], ids=["plain", "kalman"])
def predictor(request, data_dir, config, tmp_path) -> Predictor:
    config["data"]["kalman"]["enabled"] = request.param
    return train("FD001", "bilstm", config, 42, data_dir, tmp_path, verbose=False)[0]


def test_saved_model_predicts_the_same(predictor, data_dir, tmp_path):
    engine = load_test("FD001", data_dir).query("engine_id == 1")
    loaded = Predictor.load(tmp_path / "bilstm_FD001.pt")
    assert loaded.info == predictor.info
    np.testing.assert_allclose(loaded.predict_engine(engine), predictor.predict_engine(engine), atol=1e-3)


def test_live_and_offline_predictions_agree(predictor, data_dir):
    engine = load_test("FD001", data_dir).query("engine_id == 1")
    stream = EngineStream(predictor)
    live = [stream.update(row["cycle"], row) for row in engine.to_dict("records")]
    np.testing.assert_allclose(live, predictor.predict_engine(engine), atol=1e-3)
    with pytest.raises(ValueError, match="not after"):
        stream.update(5, engine.iloc[0].to_dict())


def test_predictions_are_never_negative(predictor):
    with torch.no_grad():
        predictor.model.head[-1].bias.fill_(-1000.0)
    assert (predictor.predict_windows(np.zeros((2, 30, len(FEATURES)), np.float32)) == 0).all()


def test_loading_never_runs_stored_code(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return (Path.touch, (marker,))

    torch.save({"format_version": 2, "scaler": Payload()}, tmp_path / "tampered.pt")
    with pytest.raises(CheckpointError):
        Predictor.load(tmp_path / "tampered.pt")
    assert not marker.exists()


def test_old_damaged_and_missing_files(tmp_path):
    torch.save(build_model("bilstm", **SMALL).state_dict(), tmp_path / "bare.pt")
    torch.save({"format_version": 1}, tmp_path / "old.pt")
    (tmp_path / "damaged.pt").write_bytes(b"not a checkpoint")
    for name in ("bare.pt", "old.pt", "damaged.pt"):
        with pytest.raises(CheckpointError, match=name):
            Predictor.load(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        Predictor.load(tmp_path / "missing.pt")
