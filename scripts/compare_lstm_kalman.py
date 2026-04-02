from __future__ import annotations

import os

import torch

from src.evaluation.metrics import mae, rmse
from src.models.deep_learning.trainer import predict_model, train_model
from src.pipeline.train_pipeline import prepare_train_val_data


def _run_experiment(use_kalman: bool) -> tuple[dict[str, float], torch.nn.Module]:
	X_train, y_train, X_val, y_val, _ = prepare_train_val_data(
		"train_FD001.txt",
		window_size=30,
		max_rul=130,
		val_ratio=0.2,
		random_state=42,
		use_kalman=use_kalman,
	)

	model = train_model(X_train, y_train, epochs=5, batch_size=128, lr=0.001)
	preds = predict_model(model, X_val)

	metrics = {
		"rmse": rmse(y_val, preds),
		"mae": mae(y_val, preds),
	}
	return metrics, model


def main() -> None:
	print("Running baseline Bi-LSTM experiment...")
	baseline_metrics, baseline_model = _run_experiment(use_kalman=False)

	print("\nRunning Kalman + Bi-LSTM experiment...")
	kalman_metrics, kalman_model = _run_experiment(use_kalman=True)

	os.makedirs("models/lstm", exist_ok=True)
	torch.save(baseline_model.state_dict(), "models/lstm/lstm_baseline.pth")
	torch.save(kalman_model.state_dict(), "models/lstm/lstm_kalman.pth")

	print("\nValidation results (lower is better):")
	print(f"Baseline RMSE: {baseline_metrics['rmse']:.4f}")
	print(f"Baseline MAE : {baseline_metrics['mae']:.4f}")
	print(f"Kalman RMSE  : {kalman_metrics['rmse']:.4f}")
	print(f"Kalman MAE   : {kalman_metrics['mae']:.4f}")

	rmse_delta = baseline_metrics["rmse"] - kalman_metrics["rmse"]
	mae_delta = baseline_metrics["mae"] - kalman_metrics["mae"]
	print(f"RMSE improvement: {rmse_delta:.4f}")
	print(f"MAE improvement : {mae_delta:.4f}")


if __name__ == "__main__":
	main()
