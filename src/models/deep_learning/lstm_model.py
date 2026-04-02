from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMModel(nn.Module):
	def __init__(
		self,
		input_size: int,
		hidden_size: int = 64,
		num_layers: int = 2,
		dropout: float = 0.2,
	) -> None:
		super().__init__()

		self.lstm = nn.LSTM(
			input_size=input_size,
			hidden_size=hidden_size,
			num_layers=num_layers,
			batch_first=True,
			bidirectional=True,
			dropout=dropout,
		)
		self.fc = nn.Linear(hidden_size * 2, 1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		out, _ = self.lstm(x)
		out = out[:, -1, :]
		return self.fc(out)

