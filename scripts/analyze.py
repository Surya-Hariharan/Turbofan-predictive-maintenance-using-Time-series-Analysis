"""Time-series diagnostics: python scripts/analyze.py --dataset FD001"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data.ingestion import DATASETS
from src.pipeline.diagnostics import run_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the health index of every training engine.")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=["FD001"])
    args = parser.parse_args()

    for dataset in args.dataset:
        report = run_diagnostics(dataset, load_config())
        print(f"{dataset}: {report['engines']} engines")
        for name, value in report["health_index"].items():
            print(f"  {name:40s} {value:6.2f}")
        for name, value in report["share_of_engines"].items():
            print(f"  {name:40s} {value:6.0%}")
        for name in ("acf", "pacf"):
            lags = report[f"differenced_median_{name}_by_lag"][1:4]
            print(f"  {f'median_{name}_of_changes_lags_1_to_3':40s} {'  '.join(f'{value:.2f}' for value in lags)}")
        print(f"  {'median_cycles_left_at_last_break':40s} {report['median_cycles_left_at_last_break']}")


if __name__ == "__main__":
    main()
