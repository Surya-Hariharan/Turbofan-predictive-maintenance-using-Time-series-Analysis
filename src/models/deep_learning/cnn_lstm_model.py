"""
CNN-LSTM model with attention mechanism for RUL prediction.

This module implements a hybrid CNN-LSTM architecture that combines convolutional
feature extraction with recurrent learning and attention-based temporal weighting.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    Learned attention mechanism for temporal feature weighting.

    Computes a learned weighted sum over timestep features, allowing the model
    to focus on important temporal patterns in the sequence.

    Parameters
    ----------
    hidden_dim : int
        Dimensionality of the hidden state (attention input).
    """

    def __init__(self, hidden_dim: int) -> None:
        """
        Initialize the attention layer.

        Parameters
        ----------
        hidden_dim : int
            Dimensionality of input features from LSTM output.
        """
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output: torch.Tensor) -> torch.Tensor:
        """
        Compute attention-weighted sum over timesteps.

        Parameters
        ----------
        lstm_output : torch.Tensor
            Shape (batch_size, seq_len, hidden_dim).

        Returns
        -------
        torch.Tensor
            Shape (batch_size, hidden_dim) — weighted sum across timesteps.
        """
        # Compute attention weights: (batch_size, seq_len, 1)
        attention_weights = torch.softmax(
            self.attention(lstm_output), dim=1
        )

        # Apply weights to LSTM output and sum across timesteps
        # (batch_size, seq_len, hidden_dim) * (batch_size, seq_len, 1)
        # → (batch_size, hidden_dim)
        weighted_output = torch.sum(
            lstm_output * attention_weights, dim=1
        )

        return weighted_output


class CNNLSTMModel(nn.Module):
    """
    Hybrid CNN-LSTM model for time series RUL prediction.

    Architecture:
        1. CNN feature extraction: Conv1d → BatchNorm → ReLU → Dropout
        2. Second Conv1d layer with MaxPooling for further feature refinement
        3. BiLSTM for temporal pattern learning
        4. Attention mechanism for timestep weighting
        5. Linear output layer for RUL regression

    The model processes multivariate sensor sequences and outputs a single
    RUL (Remaining Useful Life) scalar prediction per sample.

    **MaxPooling Behavior:**
        MaxPool1d(kernel_size=2, stride=2, padding=1) is used to downsample sequences.
        
        Output length formula: floor((seq_len + 2*padding - kernel_size) / stride) + 1
        
        Examples with padding=1:
        - seq_len=30: floor((30 + 2 - 2) / 2) + 1 = 16 timesteps
        - seq_len=29: floor((29 + 2 - 2) / 2) + 1 = 15 timesteps
        - seq_len=28: floor((28 + 2 - 2) / 2) + 1 = 15 timesteps
        
        The padding=1 ensures that odd-length sequences don't lose timesteps to 
        pooling rounding. All window_size values >= 2 are supported.

    Parameters
    ----------
    n_features : int
        Number of sensor features in each timestep.
    hidden_dim : int, optional
        Hidden dimension for LSTM layers (default: 64).
    num_lstm_layers : int, optional
        Number of stacked LSTM layers (default: 2).
    dropout_rate : float, optional
        Dropout rate for regularization (default: 0.2).
    """

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 64,
        num_lstm_layers: int = 2,
        dropout_rate: float = 0.2,
    ) -> None:
        """
        Initialize the CNN-LSTM model.

        Parameters
        ----------
        n_features : int
            Number of input sensor features.
        hidden_dim : int, optional
            LSTM hidden dimension (default: 64).
        num_lstm_layers : int, optional
            Number of LSTM layers (default: 2).
        dropout_rate : float, optional
            Dropout probability (default: 0.2).
        """
        super().__init__()

        # First Conv block: in_channels → 64 channels
        self.conv1 = nn.Conv1d(
            in_channels=n_features,
            out_channels=64,
            kernel_size=3,
            padding=1,
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.dropout1 = nn.Dropout(dropout_rate)

        # Second Conv block: 64 → 128 channels with MaxPooling
        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1,
        )
        self.bn2 = nn.BatchNorm1d(128)
        # MaxPool1d(kernel_size=2, stride=2, padding=1) reduces sequence length by ~half.
        # Formula: output_length = floor((seq_len + 2*padding - kernel_size) / stride) + 1
        # With padding=1, odd-length sequences are preserved (no data loss):
        #   - seq_len=29 → floor((29+2-2)/2)+1 = 15 timesteps (not 14)
        #   - seq_len=30 → floor((30+2-2)/2)+1 = 16 timesteps
        self.maxpool = nn.MaxPool1d(kernel_size=2, padding=1)
        self.dropout2 = nn.Dropout(dropout_rate)

        # BiLSTM: input_size=128, hidden_size=hidden_dim, bidirectional
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_lstm_layers,
            bidirectional=True,
            dropout=dropout_rate if num_lstm_layers > 1 else 0,
            batch_first=True,
        )

        # Attention mechanism: operates on BiLSTM output (2*hidden_dim)
        self.attention = AttentionLayer(2 * hidden_dim)

        # Output layer: map attention-weighted features to RUL scalar
        self.fc = nn.Linear(2 * hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the CNN-LSTM model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, n_features).
            Represents a batch of multivariate time series sequences.
            seq_len (window_size) must be >= 2 to support MaxPooling.

        Returns
        -------
        torch.Tensor
            Shape (batch_size, 1) — predicted RUL scalar per sample.
        
        Raises
        ------
        ValueError
            If sequence length is less than 2.
        """
        batch_size, seq_len, n_features = x.shape
        if seq_len < 2:
            raise ValueError(
                f"Sequence length must be >= 2 for MaxPooling. "
                f"Got seq_len={seq_len}. Configure training_config.yaml "
                f"with window_size >= 2."
            )
        
        # Transpose for CNN: (batch, seq_len, features) → (batch, features, seq_len)
        x = x.transpose(1, 2)

        # First Conv block: (batch, n_features, seq_len) → (batch, 64, seq_len)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        # Second Conv block: (batch, 64, seq_len) → (batch, 128, seq_len/2)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.maxpool(x)
        x = self.dropout2(x)

        # Transpose back for LSTM: (batch, 128, seq_len/2) → (batch, seq_len/2, 128)
        x = x.transpose(1, 2)

        # BiLSTM: (batch, seq_len/2, 128) → (batch, seq_len/2, 2*hidden_dim)
        lstm_out, (_, _) = self.lstm(x)

        # Attention: (batch, seq_len/2, 2*hidden_dim) → (batch, 2*hidden_dim)
        attended = self.attention(lstm_out)

        # Output layer: (batch, 2*hidden_dim) → (batch, 1)
        rul_pred = self.fc(attended)

        return rul_pred
