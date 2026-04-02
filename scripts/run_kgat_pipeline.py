from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_kg import run_build_kg
from scripts.preprocess import run_preprocess
from scripts.split_data import run_split
from src.data.kgat_loader import load_kgat_artifacts, validate_kgat_artifacts


def run_full_kgat_pipeline(
    dataset: str = "FD001",
    raw_data_dir: str | Path = REPO_ROOT / "data" / "raw",
    processed_dir: str | Path = REPO_ROOT / "data" / "processed",
    kg_dir: str | Path = REPO_ROOT / "data" / "kg",
    max_rul: int = 130,
    min_user_interactions: int = 10,
    min_item_interactions: int = 5,
    quantile_bins: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, int]:
    preprocess_out = run_preprocess(
        dataset=dataset,
        raw_data_dir=raw_data_dir,
        processed_dir=processed_dir,
        kg_dir=kg_dir,
        max_rul=max_rul,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
        quantile_bins=quantile_bins,
    )

    split_out = run_split(
        dataset=dataset,
        interactions_file=preprocess_out["interactions_path"],
        kg_dir=kg_dir,
        test_size=test_size,
        random_state=random_state,
    )

    run_build_kg(
        dataset=dataset,
        metadata_file=preprocess_out["metadata_path"],
        mappings_file=preprocess_out["mappings_path"],
        kg_dir=kg_dir,
    )

    artifacts = load_kgat_artifacts(dataset=dataset, kg_dir=kg_dir)
    summary = validate_kgat_artifacts(artifacts)

    print("KGAT data pipeline completed successfully")
    print("Processed interactions:", preprocess_out["interactions_path"])
    print("Train split:", split_out["train_txt_path"])
    print("Test split:", split_out["test_txt_path"])
    print("Validation summary:", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run complete KGAT data pipeline for CMAPSS.")
    parser.add_argument("--dataset", default="FD001")
    parser.add_argument("--raw-data-dir", default=str(REPO_ROOT / "data" / "raw"))
    parser.add_argument("--processed-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--kg-dir", default=str(REPO_ROOT / "data" / "kg"))
    parser.add_argument("--max-rul", type=int, default=130)
    parser.add_argument("--min-user-interactions", type=int, default=10)
    parser.add_argument("--min-item-interactions", type=int, default=5)
    parser.add_argument("--quantile-bins", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    run_full_kgat_pipeline(
        dataset=args.dataset,
        raw_data_dir=args.raw_data_dir,
        processed_dir=args.processed_dir,
        kg_dir=args.kg_dir,
        max_rul=args.max_rul,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        quantile_bins=args.quantile_bins,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
