from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parents[1]


def split_interactions_per_user(
    interactions: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    grouped = interactions.groupby("user", sort=False)
    for user_id, group in grouped:
        if len(group) < 2:
            train_parts.append(group)
            continue

        train_group, test_group = train_test_split(
            group,
            test_size=test_size,
            random_state=random_state + int(user_id),
            shuffle=True,
        )

        if train_group.empty:
            train_group = test_group.iloc[:1]
            test_group = test_group.iloc[1:]

        train_parts.append(train_group)
        if not test_group.empty:
            test_parts.append(test_group)

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=interactions.columns)

    return train_df, test_df


def write_kgat_interactions_txt(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for user, item in df[["user", "item"]].itertuples(index=False):
            fp.write(f"{int(user)} {int(item)}\n")


def run_split(
    dataset: str = "FD001",
    interactions_file: str | Path = REPO_ROOT / "data" / "processed" / "interactions_FD001.csv",
    kg_dir: str | Path = REPO_ROOT / "data" / "kg",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Path | int]:
    interactions_path = Path(interactions_file)
    kg_dir = Path(kg_dir)
    kg_dir.mkdir(parents=True, exist_ok=True)

    interactions = pd.read_csv(interactions_path)
    required_cols = {"user", "item"}
    missing = required_cols - set(interactions.columns)
    if missing:
        raise ValueError(f"Missing required columns in interactions file: {missing}")

    interactions = interactions.dropna(subset=["user", "item"]).copy()
    interactions["user"] = interactions["user"].astype(int)
    interactions["item"] = interactions["item"].astype(int)

    train_df, test_df = split_interactions_per_user(
        interactions=interactions,
        test_size=test_size,
        random_state=random_state,
    )

    train_txt_path = kg_dir / f"train_{dataset}.txt"
    test_txt_path = kg_dir / f"test_{dataset}.txt"
    train_csv_path = kg_dir / f"train_{dataset}.csv"
    test_csv_path = kg_dir / f"test_{dataset}.csv"

    write_kgat_interactions_txt(train_df, train_txt_path)
    write_kgat_interactions_txt(test_df, test_txt_path)

    train_df.to_csv(train_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)

    return {
        "train_txt_path": train_txt_path,
        "test_txt_path": test_txt_path,
        "train_csv_path": train_csv_path,
        "test_csv_path": test_csv_path,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Split interactions into train/test files for KGAT.")
    parser.add_argument("--dataset", default="FD001", help="Dataset tag, e.g. FD001")
    parser.add_argument("--interactions-file", default=str(REPO_ROOT / "data" / "processed" / "interactions_FD001.csv"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--kg-dir", default=str(REPO_ROOT / "data" / "kg"))
    args = parser.parse_args()

    result = run_split(
        dataset=args.dataset,
        interactions_file=args.interactions_file,
        kg_dir=args.kg_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print("Saved train file:", result["train_txt_path"])
    print("Saved test file:", result["test_txt_path"])
    print("Train interactions:", result["train_rows"])
    print("Test interactions:", result["test_rows"])


if __name__ == "__main__":
    main()
