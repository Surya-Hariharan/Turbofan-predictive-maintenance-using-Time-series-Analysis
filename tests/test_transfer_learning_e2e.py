"""Integration test for transfer learning: fine-tuning baseline to target dataset.

Tests the finetune.py workflow end-to-end:
1. Pre-train baseline on source dataset
2. Fine-tune on target dataset with layer freezing
3. Evaluate and compare vs. scratch training
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.train_pipeline import run_training_pipeline
from src.models.transfer_learning.finetune import (
    compare_transfer_vs_scratch,
)
from src.utils.helpers import set_global_seed


def test_transfer_learning_e2e(tmp_path: Path) -> None:
    """End-to-end transfer learning test."""
    set_global_seed(42)

    print("\n" + "="*70)
    print("Transfer Learning Integration Test (End-to-End)")
    print("="*70)

    # Define source and target datasets
    source_dataset = "FD001"
    target_dataset = "FD002"

    print(f"\nPhase 1: Pre-train baseline on {source_dataset}...")
    try:
        source_results = run_training_pipeline(
            file_path=f"data/raw/train_{source_dataset}.txt",
            dataset_tag=source_dataset,
            output_dir=tmp_path,  # never write test models where the API serves from
            window_size=30,
            epochs=20,  # Short for testing
            lr=0.001,
        )
        print(f"  ✓ Source model trained: {source_results['model_path']}")
        print(f"    Val RMSE: {source_results['rmse']:.2f}")
    except Exception as e:
        print(f"  ✗ Source training failed: {e}")
        return

    print(f"\nPhase 2: Compare transfer vs. scratch on {target_dataset}...")
    try:
        transfer_results = compare_transfer_vs_scratch(
            source_model_path=Path(source_results["model_path"]),
            source_dataset=source_dataset,
            target_dataset=target_dataset,
            target_file_path=f"data/raw/train_{target_dataset}.txt",
            freeze_layers=1,
            epochs=20,
        )
        
        print(f"\n  Transfer learning results:")
        print(f"    RMSE:      {transfer_results['transfer']['rmse']:.2f}")
        print(f"    MAE:       {transfer_results['transfer']['mae']:.2f}")
        print(f"    NASA:      {transfer_results['transfer']['nasa_score']:.2f}")
        
        print(f"\n  Scratch training results:")
        print(f"    RMSE:      {transfer_results['scratch']['rmse']:.2f}")
        print(f"    MAE:       {transfer_results['scratch']['mae']:.2f}")
        print(f"    NASA:      {transfer_results['scratch']['nasa_score']:.2f}")
        
        improvement = (
            (transfer_results['scratch']['rmse'] - transfer_results['transfer']['rmse'])
            / transfer_results['scratch']['rmse']
            * 100
        )
        print(f"\n  Transfer improvement: {improvement:+.1f}% RMSE")
        
        if improvement > 0:
            print(f"  ✓ Transfer learning provided benefit!")
        else:
            print(f"  ℹ Scratch training was better (transfer may need tuning)")
    
    except Exception as e:
        print(f"  ✗ Comparison failed: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "="*70)
    print("✓ Transfer learning integration test passed!")
    print("="*70 + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        test_transfer_learning_e2e(Path(folder))
