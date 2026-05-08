"""Knowledge Graph construction for KGAT input.

Generates sensor-operation-rul triplets and entity/relation files for graph training.
Currently a stub—actual KG generation depends on domain knowledge of sensor relationships.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ingestion import load_cmapss
from src.utils.helpers import ensure_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build knowledge graph from CMAPSS data.")
    parser.add_argument("--dataset", default="FD001", help="FD001/FD002/FD003/FD004")
    parser.add_argument("--data-dir", default="data/raw", help="Raw CMAPSS files location")
    parser.add_argument("--output-dir", default="data/kg", help="Save KG files here")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    ensure_dir(args.output_dir)

    # Load data
    raw_path = Path(args.data_dir) / f"train_{args.dataset}.txt"
    if not raw_path.exists():
        raw_path = Path(args.data_dir) / "CMaps" / f"train_{args.dataset}.txt"
    
    if not raw_path.exists():
        raise FileNotFoundError(f"Cannot locate {args.dataset}")

    df = load_cmapss(str(raw_path))
    print(f"Loaded {len(df)} rows, {len(df.columns)} sensors")

    # Extract entity and relation stubs
    sensors = [col for col in df.columns if col.startswith("sensor_")]
    n_sensors = len(sensors)
    
    print(f"\nKnowledge Graph Generation Stub")
    print(f"Dataset: {args.dataset}")
    print(f"Entities: {n_sensors} sensors + engine operatingconditions")
    print(f"Relations: sensor~operates, sensor~degrades, engine~has_rul")

    # TODO: Generate actual triplet files
    # For now, just create placeholders
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    entities_file = output_dir / f"{args.dataset}_entities.txt"
    relations_file = output_dir / f"{args.dataset}_relations.txt"
    triplets_file = output_dir / f"{args.dataset}_triplets.txt"

    # Write placeholder headers
    with open(entities_file, "w") as f:
        f.write("# TODO: Entity list (sensor_id, op_cond, rul_bin)\n")
    
    with open(relations_file, "w") as f:
        f.write("# TODO: Relation list (sensor~operates, sensor~degrades, engine~rul)\n")
    
    with open(triplets_file, "w") as f:
        f.write("# TODO: Triplet list (head, relation, tail)\n")

    print(f"\nPlaceholder files created (TODO: implement triplet generation)")
    print(f"  {entities_file}")
    print(f"  {relations_file}")
    print(f"  {triplets_file}")


if __name__ == "__main__":
    main()
