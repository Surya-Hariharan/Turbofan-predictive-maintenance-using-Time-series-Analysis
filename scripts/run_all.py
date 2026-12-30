"""Master orchestrator: run entire pipeline end-to-end.

Chains: download (if needed) → Part 2 preprocessing → train → evaluate → inference → dashboard.
Use this as the single entry point for new users.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config_loader import get_checkpoint_dir
from src.utils.helpers import ensure_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run complete pipeline: preprocessing → training → inference → dashboard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run everything for FD001
  python scripts/run_all.py --dataset FD001

  # Skip dashboard, skip Part 2 diagnostics
  python scripts/run_all.py --dataset FD002 --skip-dashboard --skip-part2

  # Full workflow with Kalman denoising
  python scripts/run_all.py --dataset FD001 --epochs 100 --use-kalman
        """,
    )
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004 (required)")
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Directory with raw CMAPSS .txt files",
    )
    parser.add_argument(
        "--skip-part2",
        action="store_true",
        help="Skip Part 2 diagnostics (stationarity/ACF/PACF/breaks)",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training (useful for inference-only on pre-trained models)",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip inference (skip prediction CSV generation)",
    )
    parser.add_argument(
        "--skip-dashboard",
        action="store_true",
        help="Skip dashboard launch",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--use-kalman", action="store_true", help="Apply Kalman denoising")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def run_command(cmd: list[str], description: str, verbose: bool = True) -> int:
    """Run a CLI command and report status."""
    if verbose:
        print(f"\n{'='*70}")
        print(f"▶ {description}")
        print(f"{'='*70}")
        print(f"  Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        print(f"\n✗ FAILED: {description}")
        print(f"  Exit code: {result.returncode}")
        return result.returncode
    
    if verbose:
        print(f"\n✓ SUCCESS: {description}")
    return 0


def main() -> None:
    args = build_arg_parser().parse_args()

    print(f"\n{'#'*70}")
    print(f"# Turbofan RUL Prediction - End-to-End Pipeline")
    print(f"# Dataset: {args.dataset}")
    print(f"{'#'*70}")

    # Part 2: Preprocessing + Diagnostics
    if not args.skip_part2:
        cmd = [
            sys.executable,
            "scripts/run_part2_pipeline.py",
            "--dataset",
            args.dataset,
            "--data-dir",
            args.data_dir,
        ]
        if run_command(cmd, "Part 2: Preprocessing & Diagnostics") != 0:
            print("\n⚠ Part 2 failed, but continuing with training...")

    # Training
    if not args.skip_train:
        cmd = [
            sys.executable,
            "scripts/train.py",
            "--dataset",
            args.dataset,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--seed",
            str(args.seed),
        ]
        if args.use_kalman:
            cmd.append("--use-kalman")
        
        if run_command(cmd, "Training: BiLSTM model") != 0:
            print("\n✗ Training failed. Aborting.")
            return

    # Inference
    if not args.skip_inference:
        model_path = get_checkpoint_dir() / f"bilstm_{args.dataset.upper()}.pt"
        if not model_path.exists():
            print(f"\n⚠ Model checkpoint not found at {model_path}")
            print(f"  Skipping inference (run training first)")
        else:
            cmd = [
                sys.executable,
                "scripts/inference.py",
                "--dataset",
                args.dataset,
                "--model-path",
                str(model_path),
                "--model-type",
                "bilstm",
            ]
            if run_command(cmd, "Inference: Generate predictions on test set") != 0:
                print("\n⚠ Inference failed, but continuing to dashboard...")

    # Dashboard
    if not args.skip_dashboard:
        print(f"\n{'='*70}")
        print(f"▶ Launching Dashboard (Ctrl+C to exit)")
        print(f"{'='*70}")
        print(f"  Browser will open at http://127.0.0.1:8050")
        print(f"  If not, navigate to that URL manually.\n")
        
        cmd = [sys.executable, "src/dashboard/app.py"]
        run_command(cmd, "Dashboard: Launch Plotly Dash", verbose=False)

    print(f"\n{'#'*70}")
    print(f"# Pipeline complete!")
    print(f"{'#'*70}\n")


if __name__ == "__main__":
    main()
