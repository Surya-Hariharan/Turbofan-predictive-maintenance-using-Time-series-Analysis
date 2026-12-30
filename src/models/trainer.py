"""Training loop used by every model."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.data.preprocessing import TrainingData
from src.metrics import EARLY_SCALE, LATE_SCALE, rmse


class NASALoss(nn.Module):
    """Mean NASA score, so that late predictions cost more than early ones."""

    # Keeps exp() finite in float32. Reached only at errors beyond 300 cycles.
    MAX_EXPONENT = 30.0

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        error = y_pred - y_true
        exponent = torch.where(error < 0, -error / EARLY_SCALE, error / LATE_SCALE)
        return torch.expm1(exponent.clamp(max=self.MAX_EXPONENT)).mean()


LOSSES = {"mse": nn.MSELoss, "nasa": NASALoss}


def predict(model: nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Run a model on windows, in batches, on the device it is on."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        parts = [
            model(torch.from_numpy(np.array(X[start : start + batch_size])).to(device)).cpu().numpy()
            for start in range(0, len(X), batch_size)
        ]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


def train_model(
    model: nn.Module, data: TrainingData, settings: dict[str, Any], verbose: bool = True
) -> dict[str, list[float]]:
    """Train in place and keep the weights from the best validation epoch.

    Args:
        settings: the ``training`` section of the configuration

    Returns:
        Training loss and validation RMSE for every epoch
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = LOSSES[settings["loss"]]()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    X_train = torch.from_numpy(data.X_train.copy()).to(device)
    y_train = torch.from_numpy(data.y_train).to(device)

    history: dict[str, list[float]] = {"train_loss": [], "val_rmse": []}
    best_rmse, best_state, stale_epochs = float("inf"), deepcopy(model.state_dict()), 0
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(y_train)).split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_train[batch.to(device)]), y_train[batch.to(device)])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            total += loss.detach() * len(batch)

        val_rmse = rmse(data.y_val, predict(model, data.X_val))
        history["train_loss"].append(float(total) / len(y_train))
        history["val_rmse"].append(val_rmse)
        if verbose:
            print(f"Epoch {epoch:3d} | train loss {history['train_loss'][-1]:9.3f} | val RMSE {val_rmse:7.3f}")

        if val_rmse < best_rmse:
            best_rmse, best_state, stale_epochs = val_rmse, deepcopy(model.state_dict()), 0
        else:
            stale_epochs += 1
            if stale_epochs >= settings["patience"]:
                break

    model.load_state_dict(best_state)
    return history
