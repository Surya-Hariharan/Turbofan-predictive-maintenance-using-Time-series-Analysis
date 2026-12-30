from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.deep_learning.lstm_model import BiLSTMModel


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience: int = 7, verbose: bool = False, delta: float = 0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


class NASALoss(nn.Module):
    """Asymmetric loss function aligned with the NASA scoring metric.
    
    Penalizes late predictions more heavily than early ones, reflecting practical
    RUL prediction requirements: early predictions allow preventive action, but
    late predictions are dangerous.
    
        For d = y_pred - y_true:
        - Early (d < 0): penalty = exp(-d/13) - 1
            e.g., d=-10 → exp(0.77)-1 ≈ 1.16; d=-1 → exp(0.077)-1 ≈ 0.08
        - Late (d >= 0): penalty = exp(d/10) - 1
            e.g., d=10 → exp(1.0)-1 ≈ 1.72; d=1 → exp(0.1)-1 ≈ 0.11
    
    The penalty is never negative and is zero only for a perfect prediction.
    The result equals nasa_score() divided by the number of samples, as long as
    no exponent exceeds MAX_EXPONENT (errors beyond roughly 300 cycles).
    """

    # Keeps exp() finite in float32 while leaving realistic RUL errors unclamped.
    MAX_EXPONENT = 30.0

    def __init__(self, early_penalty: float = 13.0, late_penalty: float = 10.0):
        super().__init__()
        self.early_penalty = early_penalty
        self.late_penalty = late_penalty

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        d = y_pred - y_true
        # Select the exponent first: calling exp() in both branches of
        # torch.where can overflow in the unused branch and give NaN gradients.
        exponent = torch.where(d < 0, -d / self.early_penalty, d / self.late_penalty)
        return torch.mean(torch.expm1(exponent.clamp(max=self.MAX_EXPONENT)))


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.001,
    patience: int = 10,
    use_nasa_loss: bool = False,
    verbose: bool = True,
) -> tuple[BiLSTMModel, dict[str, list[float]]]:
    """Train BiLSTM model with early stopping. Uses MSE unless use_nasa_loss is set."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data preparation
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    if X_val is not None and y_val is not None:
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
        val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)
    else:
        val_loader = None

    # Model initialization
    model = BiLSTMModel(input_size=X_train.shape[2]).to(device)
    criterion = NASALoss() if use_nasa_loss else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    early_stopping = EarlyStopping(patience=patience, verbose=verbose)
    history = {"train_loss": [], "val_loss": []}

    print(f"Training on {device} using {'NASA' if use_nasa_loss else 'MSE'} loss...")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_losses = []
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        avg_train_loss = np.mean(train_losses)
        history["train_loss"].append(avg_train_loss)

        # Validation phase
        if val_loader:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_losses.append(loss.item())
            
            avg_val_loss = np.mean(val_losses)
            history["val_loss"].append(avg_val_loss)
            
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
            
            early_stopping(avg_val_loss, model)
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break
        else:
            if verbose:
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f}")

    return model, history


def predict_model(
    model: BiLSTMModel,
    X: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference and return 1D predictions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    X_tensor = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(X_tensor, batch_size=batch_size, shuffle=False)

    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch_X in loader:
            batch_X = batch_X.to(device)
            batch_pred = model(batch_X).detach().cpu().numpy().reshape(-1)
            preds.append(batch_pred)

    if not preds:
        return np.empty((0,), dtype=np.float32)

    return np.concatenate(preds, axis=0).astype(np.float32)
