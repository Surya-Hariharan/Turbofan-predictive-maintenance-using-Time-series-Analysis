"""Regression tests for the NASA training loss."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.evaluation.nasa_score import nasa_score
from src.models.deep_learning.trainer import NASALoss, train_model
from src.pipeline.train_pipeline import run_training_pipeline

TRUE_RUL = 100.0


def _loss_and_grad(error: float) -> tuple[float, float]:
    y_pred = torch.tensor([[TRUE_RUL + error]], dtype=torch.float64, requires_grad=True)
    loss = NASALoss()(y_pred, torch.tensor([[TRUE_RUL]], dtype=torch.float64))
    loss.backward()
    return loss.item(), y_pred.grad.item()


@pytest.mark.parametrize("error", [-125.0, -50.0, -10.0, 0.0, 10.0, 50.0, 125.0])
def test_matches_nasa_score(error: float):
    expected = nasa_score(np.array([TRUE_RUL]), np.array([TRUE_RUL + error]))
    assert _loss_and_grad(error)[0] == pytest.approx(expected)


def test_batch_loss_is_mean_nasa_score():
    y_true = np.array([100.0, 60.0, 20.0, 5.0])
    y_pred = np.array([80.0, 75.0, 20.0, 0.0])
    loss = NASALoss()(torch.tensor(y_pred), torch.tensor(y_true)).item()
    assert loss == pytest.approx(nasa_score(y_true, y_pred) / len(y_true))


@pytest.mark.parametrize("error", [-50.0, -10.0, -1.0])
def test_early_predictions_are_pushed_up(error: float):
    """A gradient step must raise a prediction that is too low."""
    loss, grad = _loss_and_grad(error)
    assert loss > 0
    assert grad < 0


@pytest.mark.parametrize("error", [1.0, 10.0, 50.0])
def test_late_predictions_are_pushed_down(error: float):
    loss, grad = _loss_and_grad(error)
    assert loss > 0
    assert grad > 0


@pytest.mark.parametrize("error", [-1e6, 1e6])
def test_extreme_errors_stay_finite(error: float):
    y_pred = torch.tensor([[error]], dtype=torch.float32, requires_grad=True)
    loss = NASALoss()(y_pred, torch.zeros(1, 1))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(y_pred.grad).all()


@pytest.mark.parametrize("function", [train_model, run_training_pipeline])
def test_mse_is_the_default(function):
    assert inspect.signature(function).parameters["use_nasa_loss"].default is False
