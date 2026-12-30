from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.train_pipeline import run_training_pipeline
from src.utils.config_loader import get_checkpoint_dir, get_training_config
from src.utils.helpers import set_global_seed


def _dataset_to_filename(dataset: str) -> str:
    normalized = dataset.upper()
    if normalized.startswith("TRAIN_") and normalized.endswith(".TXT"):
        return dataset
    if normalized.startswith("FD"):
        return f"train_{normalized}.txt"
    return dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train BiLSTM RUL model and save checkpoint artifacts."
    )
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004")
    parser.add_argument(
        "--train-file",
        default=None,
        help="Optional explicit train file path. If omitted, derived from --dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for model/scaler/history artifacts. Default: paths.checkpoint_dir in the config.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--max-rul", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    loss_group = parser.add_mutually_exclusive_group()
    loss_group.add_argument(
        "--use-nasa-loss",
        action="store_true",
        help="Train with the NASA asymmetric loss instead of MSE.",
    )
    loss_group.add_argument(
        "--use-mse-loss",
        action="store_true",
        help="Train with MSE. This is the default; the flag is kept for existing commands.",
    )
    parser.add_argument("--use-kalman", action="store_true", help="Enable Kalman denoising.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    cfg = get_training_config(required=False)
    training_cfg = cfg.get("training", {})

    seed = int(args.seed if args.seed is not None else training_cfg.get("random_state", 42))
    set_global_seed(seed)

    train_file = args.train_file or _dataset_to_filename(args.dataset)
    output_dir = Path(args.output_dir) if args.output_dir else get_checkpoint_dir()

    metrics = run_training_pipeline(
        file_path=train_file,
        dataset_tag=args.dataset.upper(),
        output_dir=output_dir,
        window_size=int(args.window_size if args.window_size is not None else training_cfg.get("window_size", 30)),
        max_rul=int(args.max_rul if args.max_rul is not None else training_cfg.get("max_rul", 125)),
        val_ratio=float(args.val_ratio if args.val_ratio is not None else training_cfg.get("val_ratio", 0.2)),
        random_state=seed,
        epochs=int(args.epochs if args.epochs is not None else training_cfg.get("epochs", 50)),
        batch_size=int(args.batch_size if args.batch_size is not None else training_cfg.get("batch_size", 64)),
        lr=float(args.lr if args.lr is not None else training_cfg.get("learning_rate", 1e-3)),
        patience=int(args.patience if args.patience is not None else training_cfg.get("early_stopping_patience", 10)),
        use_nasa_loss=args.use_nasa_loss,
        use_kalman=bool(args.use_kalman or training_cfg.get("use_kalman", False)),
        kalman_process_variance=float(training_cfg.get("kalman_process_variance", 1e-5)),
        kalman_measurement_variance=float(training_cfg.get("kalman_measurement_variance", 1e-2)),
    )

    print("Training complete.")
    print(f"Saved model: {metrics['model_path']}")
    print(f"Saved scaler: {metrics['scaler_path']}")
    print(f"Saved history: {metrics['history_path']}")
    if "rmse" in metrics:
        print(
            "Validation metrics | "
            f"RMSE={metrics['rmse']:.4f}, "
            f"MAE={metrics['mae']:.4f}, "
            f"NASA={metrics['nasa_score']:.4f}"
        )


if __name__ == "__main__":
    main()
