"""Part 4 end-to-end pipeline for deep learning and transfer learning."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from src.models.transfer_learning.finetune import finetune_on_target
from src.models.transfer_learning.pretrain import pretrain_on_source
from src.pipeline.evaluate_pipeline import compare_all_models, run_full_evaluation
from src.pipeline.inference_pipeline import run_inference


def run_part4_pipeline() -> None:
	"""Train source models, fine-tune on targets, and print a final leaderboard."""
	output_dir = REPO_ROOT / "experiments"
	prediction_dir = output_dir / "predictions"
	evaluation_dir = output_dir / "evaluation"
	output_dir.mkdir(parents=True, exist_ok=True)

	results: dict[str, dict] = {}
	source_checkpoints: dict[str, Path] = {}

	for model_type in ["bilstm", "cnn_lstm"]:
		_, _, train_metrics = pretrain_on_source("FD001", model_type=model_type)
		checkpoint_path = Path(train_metrics["checkpoint_path"])
		source_checkpoints[model_type] = checkpoint_path
		predictions = run_inference(checkpoint_path, dataset="FD001", model_type=model_type, output_dir=prediction_dir)
		eval_metrics = run_full_evaluation(predictions, model_name=f"{model_type}_FD001", output_dir=evaluation_dir)
		results[f"{model_type}_FD001"] = {
			**eval_metrics,
			"dataset": "FD001",
			"train_time_s": train_metrics["train_time_s"],
		}

	for target_dataset in ["FD002", "FD003", "FD004"]:
		for model_type in ["bilstm", "cnn_lstm"]:
			_, _, finetune_metrics = finetune_on_target(
				target_dataset=target_dataset,
				pretrained_path=source_checkpoints[model_type],
				model_type=model_type,
				freeze_layers=1,
			)
			checkpoint_path = Path(finetune_metrics["checkpoint_path"])
			predictions = run_inference(checkpoint_path, dataset=target_dataset, model_type=model_type, output_dir=prediction_dir)
			eval_metrics = run_full_evaluation(predictions, model_name=f"{model_type}_{target_dataset}", output_dir=evaluation_dir)
			results[f"{model_type}_{target_dataset}"] = {
				**eval_metrics,
				"dataset": target_dataset,
				"train_time_s": finetune_metrics["train_time_s"],
			}

	leaderboard = compare_all_models(results, output_dir=output_dir)
	print("Final leaderboard:")
	print(leaderboard[["leader", "model", "dataset", "rmse", "mae", "nasa_score", "train_time_s"]].to_string(index=False))


if __name__ == "__main__":
	run_part4_pipeline()