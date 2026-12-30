"""CLI for running inference on test splits and generating prediction CSV artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.inference_pipeline import run_inference
from src.utils.config_loader import get_training_config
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
        description="Run inference on CMAPSS test split and save predictions CSV."
    )
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to saved model checkpoint (e.g., models/checkpoints/bilstm_FD001.pt)",
    )
    parser.add_argument(
        "--model-type",
        default="bilstm",
        help="Model type: bilstm, cnn_lstm, sarimax, star",
    )
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Directory with raw CMAPSS test files.",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/predictions",
        help="Directory to save predictions CSV.",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    cfg = get_training_config(required=False)
    seed = int(args.seed if args.seed is not None else cfg.get("training", {}).get("random_state", 42))
    set_global_seed(seed)

    print(f"Running inference: {args.model_type.upper()} on {args.dataset}")
    print(f"Model checkpoint: {args.model_path}")

    predictions = run_inference(
        model_path=Path(args.model_path),
        dataset=args.dataset.upper(),
        model_type=args.model_type.lower(),
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
    )

    output_path = Path(args.output_dir) / f"predictions_{args.model_type.lower()}_{args.dataset.upper()}.csv"
    print(f"Inference complete. Predictions saved to: {output_path}")
    print(f"  Total predictions: {len(predictions)}")
    print(f"  Engines: {predictions['engine_id'].nunique()}")
    print(f"  Mean predicted RUL: {predictions['rul_pred'].mean():.1f}")
    print(f"  Mean error: {predictions['error'].mean():.2f}")


if __name__ == "__main__":
    main()
