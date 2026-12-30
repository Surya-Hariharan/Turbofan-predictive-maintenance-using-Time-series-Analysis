"""The two RUL networks and the parts they share."""

from __future__ import annotations

import torch
import torch.nn as nn


class StackedBiLSTM(nn.Module):
    """Bidirectional LSTM layers with dropout between them.

    This matches ``nn.LSTM(num_layers=..., dropout=...)``. Dropout is a separate
    layer because, with PyTorch 2.14 and CUDA on Windows, the built-in option
    crashes the process on exit (code 0xC0000409) after the work is done.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        sizes = [input_size] + [2 * hidden_size] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.LSTM(size, hidden_size, batch_first=True, bidirectional=True) for size in sizes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            x, _ = layer(self.dropout(x) if index else x)
        return x


class TemporalAttention(nn.Module):
    """Weighted average over time, with learned weights."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.score = nn.Linear(size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * torch.softmax(self.score(x), dim=1)).sum(dim=1)


class BiLSTMModel(nn.Module):
    """BiLSTM, attention over time, then a linear output."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = StackedBiLSTM(n_features, hidden_size, num_layers, dropout)
        self.attention = TemporalAttention(2 * hidden_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.attention(self.lstm(x))).squeeze(-1)


class CNNLSTMModel(nn.Module):
    """Two 1-D convolutions that halve the sequence, then the same BiLSTM and attention."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, padding=1),
            nn.Dropout(dropout),
        )
        self.lstm = StackedBiLSTM(128, hidden_size, num_layers, dropout)
        self.attention = TemporalAttention(2 * hidden_size)
        self.head = nn.Linear(2 * hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        return self.head(self.attention(self.lstm(x))).squeeze(-1)


MODELS = {"bilstm": BiLSTMModel, "cnn_lstm": CNNLSTMModel}


def build_model(model_type: str, n_features: int, hidden_size: int, num_layers: int, dropout: float) -> nn.Module:
    """Create a network by name."""
    if model_type not in MODELS:
        raise ValueError(f"Unknown model {model_type!r}. Use one of: {', '.join(MODELS)}")
    return MODELS[model_type](n_features, hidden_size, num_layers, dropout)
