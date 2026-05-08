"""Standalone preprocessing helper for CMAPSS data.

Wraps src.pipeline.train_pipeline.prepare_data() for use as a CLI utility.
Handles data loading, feature scaling, windowing, and scaler persistence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocessing import (
    add_rul_column,
    apply_kalman_denoising,
    select_feature_columns,
)
from src.data.ingestion import load_cmapss
from src.features.scaling import fit_scaler, fit_transform_features, save_scaler
from src.utils.config_loader import get_data_config
from src.utils.helpers import set_global_seed, ensure_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone preprocessing: load, scale, and prepare CMAPSS data.",
    )
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004")
    parser.add_argument("--data-dir", default="data/raw", help="Raw CMAPSS files location")
    parser.add_argument("--output-dir", default="data/processed", help="Save preprocessed data here")
    parser.add_argument("--max-rul", type=int, default=125, help="RUL cap for clipping")
    parser.add_argument("--use-kalman", action="store_true", help="Apply Kalman denoising")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_global_seed(args.seed)

    ensure_dir(args.output_dir)
    cfg = get_data_config(required=False)

    print(f"Loading {args.dataset} from {args.data_dir}...")
    raw_path = Path(args.data_dir) / f"train_{args.dataset}.txt"
    if not raw_path.exists():
        raw_path = Path(args.data_dir) / "CMaps" / f"train_{args.dataset}.txt"
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Cannot locate {raw_path}")

    raw_df = load_cmapss(str(raw_path))
    print(f"  Loaded {len(raw_df)} rows, {len(raw_df['engine_id'].unique())} engines")

    # Add RUL
    df = add_rul_column(raw_df, max_rul=args.max_rul)
    feature_columns = select_feature_columns(df)
    print(f"  Selected {len(feature_columns)} features")

    # Apply Kalman if requested
    if args.use_kalman:
        df = apply_kalman_denoising(df, feature_columns)
        print("  Kalman denoising applied")

    # Scale features
    scaled_df, scaler = fit_transform_features(df, feature_columns)
    print(f"  Features scaled with StandardScaler")

    # Save artifacts
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preprocessed_path = output_dir / f"train_{args.dataset}_preprocessed.csv"
    scaled_df.to_csv(preprocessed_path, index=False)
    print(f"  Saved preprocessed data: {preprocessed_path}")

    scaler_path = output_dir / f"scaler_{args.dataset}.joblib"
    save_scaler(scaler, str(scaler_path))
    print(f"  Saved scaler: {scaler_path}")

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
