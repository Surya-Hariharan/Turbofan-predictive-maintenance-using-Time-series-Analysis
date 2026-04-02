from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ingestion import load_cmapss
from src.data.preprocessing import add_rul_column


def resolve_raw_path(dataset: str, data_dir: Path) -> Path:
    file_name = f"train_{dataset}.txt"
    candidates = [
        data_dir / file_name,
        data_dir / "CMaps" / file_name,
        REPO_ROOT / file_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Unable to locate {file_name}. Checked: {candidates}")


def bucketize_quantiles(series: pd.Series, q: int, prefix: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()

    if valid.empty or valid.nunique() <= 1:
        return pd.Series([f"{prefix}_0"] * len(series), index=series.index)

    bins = int(min(q, valid.nunique()))
    try:
        categories = pd.qcut(valid, q=bins, duplicates="drop")
    except ValueError:
        categories = pd.cut(valid, bins=max(2, bins), include_lowest=True)

    codes = categories.cat.codes.astype(int)
    label_map = {code: f"{prefix}_{code}" for code in sorted(codes.unique())}

    output = pd.Series([f"{prefix}_0"] * len(series), index=series.index, dtype="object")
    output.loc[valid.index] = codes.map(label_map)
    return output


def filter_sparse(
    interactions: pd.DataFrame,
    min_user_interactions: int,
    min_item_interactions: int,
) -> pd.DataFrame:
    filtered = interactions.copy()

    while True:
        prev_len = len(filtered)

        user_counts = filtered["engine_id"].value_counts()
        keep_users = user_counts[user_counts >= min_user_interactions].index
        filtered = filtered[filtered["engine_id"].isin(keep_users)]

        item_counts = filtered["cycle"].value_counts()
        keep_items = item_counts[item_counts >= min_item_interactions].index
        filtered = filtered[filtered["cycle"].isin(keep_items)]

        if len(filtered) == prev_len:
            break

    return filtered.reset_index(drop=True)


def build_interactions_and_metadata(
    dataset: str,
    max_rul: int,
    min_user_interactions: int,
    min_item_interactions: int,
    quantile_bins: int,
    raw_data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]], dict[str, int]]:
    train_path = resolve_raw_path(dataset=dataset, data_dir=raw_data_dir)
    train_df = load_cmapss(str(train_path))
    train_df = add_rul_column(train_df, max_rul=max_rul)

    required_cols = ["engine_id", "cycle", "rul", "op_setting_1", "sensor_4", "sensor_11"]
    interactions = train_df[required_cols].dropna().copy()

    interactions["engine_id"] = interactions["engine_id"].astype(int)
    interactions["cycle"] = interactions["cycle"].astype(int)

    interactions = filter_sparse(
        interactions,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
    )

    if interactions.empty:
        raise ValueError("No interactions left after sparse filtering. Reduce thresholds.")

    users = sorted(interactions["engine_id"].unique().tolist())
    items = sorted(interactions["cycle"].unique().tolist())

    user2id = {str(user): idx for idx, user in enumerate(users)}
    item2id = {str(item): idx for idx, item in enumerate(items)}

    interactions["user"] = interactions["engine_id"].astype(str).map(user2id)
    interactions["item"] = interactions["cycle"].astype(str).map(item2id)
    interactions = interactions[["user", "item", "engine_id", "cycle", "rul", "op_setting_1", "sensor_4", "sensor_11"]]

    item_meta = (
        interactions.groupby("cycle", as_index=False)
        .agg(
            rul_mean=("rul", "mean"),
            op1_mean=("op_setting_1", "mean"),
            sensor4_mean=("sensor_4", "mean"),
            sensor11_mean=("sensor_11", "mean"),
            interaction_count=("user", "size"),
        )
        .sort_values("cycle")
        .reset_index(drop=True)
    )

    item_meta["rul_bucket"] = bucketize_quantiles(item_meta["rul_mean"], quantile_bins, "rul")
    item_meta["op1_bucket"] = bucketize_quantiles(item_meta["op1_mean"], max(3, min(quantile_bins, 6)), "op1")
    item_meta["sensor4_bucket"] = bucketize_quantiles(item_meta["sensor4_mean"], quantile_bins, "sensor4")
    item_meta["sensor11_bucket"] = bucketize_quantiles(item_meta["sensor11_mean"], quantile_bins, "sensor11")

    item_meta["item_raw"] = item_meta["cycle"].astype(int)
    item_meta["item"] = item_meta["item_raw"].astype(str).map(item2id)

    metadata = item_meta[
        [
            "item",
            "item_raw",
            "interaction_count",
            "rul_bucket",
            "op1_bucket",
            "sensor4_bucket",
            "sensor11_bucket",
        ]
    ].copy()

    stats = {
        "dataset": dataset,
        "train_rows": int(len(train_df)),
        "interaction_rows": int(len(interactions)),
        "num_users": int(len(users)),
        "num_items": int(len(items)),
        "min_user_interactions": int(interactions.groupby("user").size().min()),
        "min_item_interactions": int(interactions.groupby("item").size().min()),
    }

    mappings = {
        "user2id": user2id,
        "item2id": item2id,
    }

    return interactions, metadata, mappings, stats


def run_preprocess(
    dataset: str = "FD001",
    max_rul: int = 130,
    min_user_interactions: int = 10,
    min_item_interactions: int = 5,
    quantile_bins: int = 5,
    raw_data_dir: str | Path = REPO_ROOT / "data" / "raw",
    processed_dir: str | Path = REPO_ROOT / "data" / "processed",
    kg_dir: str | Path = REPO_ROOT / "data" / "kg",
) -> dict[str, Path | dict[str, int]]:
    raw_data_dir = Path(raw_data_dir)
    processed_dir = Path(processed_dir)
    kg_dir = Path(kg_dir)

    processed_dir.mkdir(parents=True, exist_ok=True)
    kg_dir.mkdir(parents=True, exist_ok=True)

    interactions, metadata, mappings, stats = build_interactions_and_metadata(
        dataset=dataset,
        max_rul=max_rul,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
        quantile_bins=quantile_bins,
        raw_data_dir=raw_data_dir,
    )

    interactions_path = processed_dir / f"interactions_{dataset}.csv"
    metadata_path = processed_dir / f"item_metadata_{dataset}.csv"
    mappings_path = kg_dir / f"mappings_{dataset}.json"
    stats_path = kg_dir / f"preprocess_stats_{dataset}.json"

    interactions.to_csv(interactions_path, index=False)
    metadata.to_csv(metadata_path, index=False)

    with mappings_path.open("w", encoding="utf-8") as fp:
        json.dump(mappings, fp, indent=2)

    with stats_path.open("w", encoding="utf-8") as fp:
        json.dump(stats, fp, indent=2)

    return {
        "interactions_path": interactions_path,
        "metadata_path": metadata_path,
        "mappings_path": mappings_path,
        "stats_path": stats_path,
        "stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CMAPSS into KGAT-ready interactions and metadata.")
    parser.add_argument("--dataset", default="FD001", help="Dataset tag, e.g. FD001")
    parser.add_argument("--max-rul", type=int, default=130)
    parser.add_argument("--min-user-interactions", type=int, default=10)
    parser.add_argument("--min-item-interactions", type=int, default=5)
    parser.add_argument("--quantile-bins", type=int, default=5)
    parser.add_argument("--raw-data-dir", default=str(REPO_ROOT / "data" / "raw"))
    parser.add_argument("--processed-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--kg-dir", default=str(REPO_ROOT / "data" / "kg"))
    args = parser.parse_args()

    result = run_preprocess(
        dataset=args.dataset,
        max_rul=args.max_rul,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        quantile_bins=args.quantile_bins,
        raw_data_dir=args.raw_data_dir,
        processed_dir=args.processed_dir,
        kg_dir=args.kg_dir,
    )
    print("Saved interactions:", result["interactions_path"])
    print("Saved item metadata:", result["metadata_path"])
    print("Saved mappings:", result["mappings_path"])
    print("Saved stats:", result["stats_path"])
    print("Summary:", result["stats"])


if __name__ == "__main__":
    main()
