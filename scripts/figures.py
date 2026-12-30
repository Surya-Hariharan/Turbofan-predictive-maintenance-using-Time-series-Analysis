"""Draw the README figures from saved results: python scripts/figures.py"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, project_path
from src.data.ingestion import DATASETS
from src.pipeline import figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the README figures. Run benchmark.py for each dataset first.")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()

    data = load_config()["data"]
    first, max_rul = args.dataset[0], data["max_rul"]
    folder = project_path("results_dir") / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name, figure in {
        "model_comparison": figures.model_comparison(args.dataset),
        "predicted_vs_true": figures.predicted_vs_true(args.dataset, "bilstm", max_rul),
        "engine_trajectories": figures.engine_trajectories(first, "bilstm"),
        "health_index": figures.health_index_curves(first, data["n_regimes"][first], max_rul),
    }.items():
        figure.savefig(folder / f"{name}.png", dpi=150)
        print(f"Saved {folder / name}.png")


if __name__ == "__main__":
    main()
