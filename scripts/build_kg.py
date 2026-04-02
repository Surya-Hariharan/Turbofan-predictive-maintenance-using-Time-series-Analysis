from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def save_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(content, fp, indent=2)


def build_kg(
    metadata: pd.DataFrame,
    item2id: dict[str, int],
) -> tuple[list[tuple[int, int, int]], dict[str, int], dict[str, int]]:
    entity2id: dict[str, int] = {}

    # Keep item IDs aligned with entity IDs to match KGAT conventions.
    for item_raw, item_id in sorted(item2id.items(), key=lambda kv: int(kv[1])):
        entity2id[f"item::{item_raw}"] = int(item_id)

    relation_cols = [
        col
        for col in metadata.columns
        if col not in {"item", "item_raw", "interaction_count"}
    ]

    relation2id: dict[str, int] = {
        f"has_{col}": idx for idx, col in enumerate(relation_cols)
    }

    triples: set[tuple[int, int, int]] = set()

    for row in metadata.itertuples(index=False):
        row_map = row._asdict()
        item_raw = str(int(row_map["item_raw"]))
        head_token = f"item::{item_raw}"

        if head_token not in entity2id:
            continue

        head_id = entity2id[head_token]

        for col in relation_cols:
            relation_name = f"has_{col}"
            relation_id = relation2id[relation_name]

            value = row_map[col]
            if pd.isna(value):
                continue

            tail_token = f"{col}::{value}"
            if tail_token not in entity2id:
                entity2id[tail_token] = len(entity2id)

            tail_id = entity2id[tail_token]
            triples.add((head_id, relation_id, tail_id))

    triples_sorted = sorted(triples, key=lambda x: (x[0], x[1], x[2]))
    return triples_sorted, entity2id, relation2id


def write_kg_txt(path: Path, triples: list[tuple[int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for head, relation, tail in triples:
            fp.write(f"{head} {relation} {tail}\n")


def run_build_kg(
    dataset: str = "FD001",
    metadata_file: str | Path = REPO_ROOT / "data" / "processed" / "item_metadata_FD001.csv",
    mappings_file: str | Path = REPO_ROOT / "data" / "kg" / "mappings_FD001.json",
    kg_dir: str | Path = REPO_ROOT / "data" / "kg",
) -> dict[str, Path | dict[str, int]]:
    metadata_path = Path(metadata_file)
    mappings_path = Path(mappings_file)
    kg_dir = Path(kg_dir)
    kg_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(metadata_path)
    mappings = load_json(mappings_path)

    if "item2id" not in mappings:
        raise KeyError("Expected item2id in mappings file.")

    item2id = {str(k): int(v) for k, v in mappings["item2id"].items()}

    triples, entity2id, relation2id = build_kg(metadata=metadata, item2id=item2id)

    kg_txt_path = kg_dir / f"kg_final_{dataset}.txt"
    entity_path = kg_dir / f"entity2id_{dataset}.json"
    relation_path = kg_dir / f"relation2id_{dataset}.json"
    summary_path = kg_dir / f"kg_summary_{dataset}.json"

    write_kg_txt(kg_txt_path, triples)
    save_json(entity_path, entity2id)
    save_json(relation_path, relation2id)

    summary = {
        "dataset": dataset,
        "num_triples": len(triples),
        "num_entities": len(entity2id),
        "num_relations": len(relation2id),
        "item_entities": len(item2id),
    }
    save_json(summary_path, summary)

    return {
        "kg_txt_path": kg_txt_path,
        "entity_path": entity_path,
        "relation_path": relation_path,
        "summary_path": summary_path,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build KGAT triples (head, relation, tail).")
    parser.add_argument("--dataset", default="FD001", help="Dataset tag, e.g. FD001")
    parser.add_argument("--metadata-file", default=str(REPO_ROOT / "data" / "processed" / "item_metadata_FD001.csv"))
    parser.add_argument("--mappings-file", default=str(REPO_ROOT / "data" / "kg" / "mappings_FD001.json"))
    parser.add_argument("--kg-dir", default=str(REPO_ROOT / "data" / "kg"))
    args = parser.parse_args()

    result = run_build_kg(
        dataset=args.dataset,
        metadata_file=args.metadata_file,
        mappings_file=args.mappings_file,
        kg_dir=args.kg_dir,
    )
    print("Saved KG triples:", result["kg_txt_path"])
    print("Saved entity mapping:", result["entity_path"])
    print("Saved relation mapping:", result["relation_path"])
    print("Summary:", result["summary"])


if __name__ == "__main__":
    main()
