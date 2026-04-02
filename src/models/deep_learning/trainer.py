from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.deep_learning.lstm_model import BiLSTMModel


def train_model(
	X: np.ndarray,
	y: np.ndarray,
	epochs: int = 10,
	batch_size: int = 64,
	lr: float = 0.001,
) -> BiLSTMModel:
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	X_tensor = torch.tensor(X, dtype=torch.float32)
	y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

	dataset = TensorDataset(X_tensor, y_tensor)
	loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

	model = BiLSTMModel(input_size=X.shape[2]).to(device)
	criterion = nn.MSELoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=lr)

	model.train()
	for epoch in range(epochs):
		total_loss = 0.0

		for batch_X, batch_y in loader:
			batch_X = batch_X.to(device)
			batch_y = batch_y.to(device)

			optimizer.zero_grad()
			outputs = model(batch_X)
			loss = criterion(outputs, batch_y)

			loss.backward()
			optimizer.step()

			total_loss += loss.item()

		print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

	return model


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

