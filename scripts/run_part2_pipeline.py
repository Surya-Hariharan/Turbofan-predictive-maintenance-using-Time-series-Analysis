"""Main Part 2 pipeline orchestrator.

Runs stationarity diagnostics, ACF/PACF analysis, and structural break detection
on CMAPSS sensor data. Generates plots and diagnostic summaries.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ingestion import load_cmapss
from src.data.preprocessing import (
    add_rul_column,
    select_feature_columns,
    apply_kalman_denoising,
)
from src.features.scaling import fit_transform_features
from src.features.health_index import compute_health_index_pca
from src.evaluation.acf_pacf_analysis import analyze_time_series
from src.analysis.stationarity import run_stationarity_battery
from src.analysis.structural_breaks import detect_breaks_bai_perron
from src.utils.config_loader import get_data_config
from src.utils.helpers import set_global_seed, ensure_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Part 2 pipeline: preprocessing + stationarity/ACF/PACF/structural breaks.",
    )
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004")
    parser.add_argument("--data-dir", default="data/raw", help="Raw CMAPSS location")
    parser.add_argument("--output-dir", default="experiments/plots", help="Save plots here")
    parser.add_argument("--max-rul", type=int, default=125, help="RUL cap")
    parser.add_argument("--skip-plots", action="store_true", help="Skip ACF/PACF and break plots")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    set_global_seed(args.seed)
    ensure_dir(args.output_dir)

    cfg = get_data_config(required=False)

    print(f"\n{'='*60}")
    print(f"Part 2 Pipeline: Stationarity & Diagnostic Analysis")
    print(f"{'='*60}")
    print(f"Dataset: {args.dataset}")

    # Load and preprocess
    print(f"\n[1/5] Loading and preprocessing...")
    raw_path = Path(args.data_dir) / f"train_{args.dataset}.txt"
    if not raw_path.exists():
        raw_path = Path(args.data_dir) / "CMaps" / f"train_{args.dataset}.txt"
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Cannot locate {args.dataset}")

    raw_df = load_cmapss(str(raw_path))
    df = add_rul_column(raw_df, max_rul=args.max_rul)
    feature_columns = select_feature_columns(df)
    
    # Kalman denoising if configured
    if cfg.get("data", {}).get("use_kalman_denoising", False):
        df = apply_kalman_denoising(df, feature_columns)
        print("  ✓ Kalman denoising applied")
    
    scaled_df, scaler = fit_transform_features(df, feature_columns)
    print(f"  ✓ Loaded {len(df)} rows, {len(feature_columns)} features, {df['engine_id'].nunique()} engines")

    # Health Index
    print(f"\n[2/5] Computing Health Index...")
    hi_df = compute_health_index_pca(scaled_df.copy(), feature_columns=feature_columns)
    print(f"  ✓ Health Index computed")

    # Stationarity battery
    print(f"\n[3/5] Running stationarity battery (ADF, KPSS, Phillips-Perron)...")
    hi_stationarity = run_stationarity_battery(hi_df["health_index"].values)
    print(f"  ✓ Results: ADF p={hi_stationarity.get('adf_p', -1):.4f}, "
          f"KPSS p={hi_stationarity.get('kpss_p', -1):.4f}")

    # ACF/PACF analysis (with optional plots)
    print(f"\n[4/5] ACF/PACF analysis and time-series diagnostics...")
    if not args.skip_plots:
        plot_dir = Path(args.output_dir) / f"{args.dataset}_acf_pacf"
        ensure_dir(plot_dir)
        analyze_time_series(
            hi_df["health_index"].values,
            name=f"{args.dataset}_health_index",
            output_dir=str(plot_dir),
        )
        print(f"  ✓ ACF/PACF plots saved to {plot_dir}")
    else:
        print(f"  ✓ ACF/PACF plots skipped")

    # Structural breaks (with optional plots)
    print(f"\n[5/5] Structural break detection (Bai-Perron PELT)...")
    if not args.skip_plots:
        breaks = detect_breaks_bai_perron(
            hi_df["health_index"].values,
            name=f"{args.dataset}_health_index",
            output_dir=str(args.output_dir),
        )
        print(f"  ✓ {len(breaks) if breaks else 0} break points detected; plots saved")
    else:
        print(f"  ✓ Structural break detection skipped (plots disabled)")

    print(f"\n{'='*60}")
    print(f"Part 2 pipeline complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
