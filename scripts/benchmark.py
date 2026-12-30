"""Reproduce the README results: python scripts/benchmark.py --dataset FD001"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data.ingestion import DATASETS
from src.pipeline.benchmark import metrics_path, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Train every model with every seed and score the test engines.")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=["FD001"])
    args = parser.parse_args()

    for dataset in args.dataset:
        report = run_benchmark(dataset, load_config())
        for name, result in report["models"].items():
            rmse = result["capped"]["rmse"]
            print(f"{dataset} {name:9s} RMSE {rmse['mean']:.2f} ± {rmse['std'] or 0:.2f}")
        print(f"Saved {metrics_path(dataset)}")


if __name__ == "__main__":
    main()
