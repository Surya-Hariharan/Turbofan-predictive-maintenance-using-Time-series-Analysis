from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_pairs(path: Path, column_names: tuple[str, str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    rows: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            left, right = line.split()
            rows.append((int(left), int(right)))

    return pd.DataFrame(rows, columns=list(column_names))


def _read_triples(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    rows: list[tuple[int, int, int]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            head, relation, tail = line.split()
            rows.append((int(head), int(relation), int(tail)))

    return pd.DataFrame(rows, columns=["head", "relation", "tail"])


def load_kgat_artifacts(dataset: str = "FD001", kg_dir: str | Path = "data/kg") -> dict[str, Any]:
    """Load KGAT formatted files and mappings for a dataset split."""
    kg_path = Path(kg_dir)
    if not kg_path.is_absolute():
        kg_path = REPO_ROOT / kg_path

    train_file = kg_path / f"train_{dataset}.txt"
    test_file = kg_path / f"test_{dataset}.txt"
    kg_file = kg_path / f"kg_final_{dataset}.txt"
    mapping_file = kg_path / f"mappings_{dataset}.json"
    entity_file = kg_path / f"entity2id_{dataset}.json"
    relation_file = kg_path / f"relation2id_{dataset}.json"

    with mapping_file.open("r", encoding="utf-8") as fp:
        mappings = json.load(fp)

    with entity_file.open("r", encoding="utf-8") as fp:
        entity2id = json.load(fp)

    with relation_file.open("r", encoding="utf-8") as fp:
        relation2id = json.load(fp)

    train_df = _read_pairs(train_file, ("user", "item"))
    test_df = _read_pairs(test_file, ("user", "item"))
    kg_df = _read_triples(kg_file)

    return {
        "dataset": dataset,
        "kg_dir": str(kg_path),
        "train": train_df,
        "test": test_df,
        "kg": kg_df,
        "mappings": mappings,
        "entity2id": entity2id,
        "relation2id": relation2id,
    }


def validate_kgat_artifacts(artifacts: dict[str, Any]) -> dict[str, int]:
    """Validate indexing consistency across KGAT files and return summary counts."""
    mappings = artifacts["mappings"]
    train_df = artifacts["train"]
    test_df = artifacts["test"]
    kg_df = artifacts["kg"]

    user_ids = {int(v) for v in mappings["user2id"].values()}
    item_ids = {int(v) for v in mappings["item2id"].values()}

    bad_train_users = int((~train_df["user"].isin(user_ids)).sum())
    bad_train_items = int((~train_df["item"].isin(item_ids)).sum())
    bad_test_users = int((~test_df["user"].isin(user_ids)).sum())
    bad_test_items = int((~test_df["item"].isin(item_ids)).sum())
    missing_item_heads = int((~kg_df["head"].isin(item_ids)).sum())

    summary = {
        "num_train_rows": int(len(train_df)),
        "num_test_rows": int(len(test_df)),
        "num_kg_rows": int(len(kg_df)),
        "num_users": int(len(user_ids)),
        "num_items": int(len(item_ids)),
        "num_entities": int(len(artifacts["entity2id"])),
        "num_relations": int(len(artifacts["relation2id"])),
        "bad_train_users": bad_train_users,
        "bad_train_items": bad_train_items,
        "bad_test_users": bad_test_users,
        "bad_test_items": bad_test_items,
        "missing_item_heads": missing_item_heads,
    }

    if any(summary[key] > 0 for key in [
        "bad_train_users",
        "bad_train_items",
        "bad_test_users",
        "bad_test_items",
        "missing_item_heads",
    ]):
        raise ValueError(f"KGAT artifact validation failed: {summary}")

    return summary
