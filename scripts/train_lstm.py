from __future__ import annotations

import os

import torch

from src.models.deep_learning.trainer import train_model
from src.pipeline.train_pipeline import prepare_data


def main() -> None:
    X, y, _ = prepare_data("train_FD001.txt", window_size=30)
    model = train_model(X, y, epochs=10)

    os.makedirs("models/lstm", exist_ok=True)
    checkpoint_path = "models/lstm/lstm_model.pth"
    torch.save(model.state_dict(), checkpoint_path)

    print(f"Model saved: {checkpoint_path}")


if __name__ == "__main__":
    main()
