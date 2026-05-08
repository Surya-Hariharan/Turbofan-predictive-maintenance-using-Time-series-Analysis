"""Train/val/test split utility for CMAPSS data.

Demonstrates how to organize engines into train/val/test partitions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ingestion import load_cmapss
from src.utils.config_loader import get_data_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split CMAPSS engines into train/val/test sets.")
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004")
    parser.add_argument("--data-dir", default="data/raw", help="Raw CMAPSS files location")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Fraction for training")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Fraction for validation")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    
    # Validate ratios
    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")

    # Load data
    raw_path = Path(args.data_dir) / f"train_{args.dataset}.txt"
    if not raw_path.exists():
        raw_path = Path(args.data_dir) / "CMaps" / f"train_{args.dataset}.txt"
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Cannot locate training file for {args.dataset}")

    df = load_cmapss(str(raw_path))
    engine_ids = sorted(df["engine_id"].unique())
    n_engines = len(engine_ids)

    # Compute split boundaries
    n_train = max(1, int(n_engines * args.train_ratio))
    n_val = max(1, int(n_engines * args.val_ratio))
    n_test = n_engines - n_train - n_val

    train_ids = engine_ids[:n_train]
    val_ids = engine_ids[n_train : n_train + n_val]
    test_ids = engine_ids[n_train + n_val :]

    # Display summary
    print(f"\nDataset: {args.dataset}")
    print(f"Total engines: {n_engines}")
    print(f"\nSplit ratios:")
    print(f"  Train: {n_train} engines ({100*n_train/n_engines:.0f}%)")
    print(f"  Val:   {n_val} engines ({100*n_val/n_engines:.0f}%)")
    print(f"  Test:  {n_test} engines ({100*n_test/n_engines:.0f}%)")

    print(f"\nTrain engine IDs:  {list(train_ids[:5])}... (showing first 5)")
    print(f"Val engine IDs:    {list(val_ids[:5])}... (showing first 5)")
    print(f"Test engine IDs:   {list(test_ids[:5])}... (showing first 5)")

    print("\nNote: Actual train_pipeline.py handles split via engine IDs internally.")
    print("No CSV output generated (split is logic-only).")


if __name__ == "__main__":
    main()
