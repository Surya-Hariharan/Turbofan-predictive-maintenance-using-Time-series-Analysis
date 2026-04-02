from __future__ import annotations

import numpy as np
import torch

from src.models.deep_learning.lstm_model import BiLSTMModel


def main() -> None:
    model = BiLSTMModel(input_size=24)
    model.load_state_dict(torch.load("models/lstm/lstm_model.pth", map_location="cpu"))
    model.eval()

    sample = np.random.rand(1, 30, 24)
    sample_tensor = torch.tensor(sample, dtype=torch.float32)

    with torch.no_grad():
        prediction = model(sample_tensor)

    print("Predicted RUL:", float(prediction.item()))


if __name__ == "__main__":
    main()
