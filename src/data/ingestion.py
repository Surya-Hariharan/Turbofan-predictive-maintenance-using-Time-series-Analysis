"""Find, read and check the NASA C-MAPSS files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import project_path

DATASETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = [f"op_setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
FEATURES = SETTINGS + SENSORS
COLUMNS = ["engine_id", "cycle", *FEATURES]


def find_file(kind: str, dataset: str, data_dir: str | Path | None = None) -> Path:
    """Locate a raw file. ``kind`` is ``train``, ``test`` or ``RUL``."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Use one of: {', '.join(DATASETS)}")
    folder = Path(data_dir) if data_dir is not None else project_path("data_dir")
    name = f"{kind}_{dataset}.txt"
    for path in (folder / name, folder / "CMaps" / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f"{name} not found in {folder}. See 'Get the data' in README.md.")


def load_cmapss(path: str | Path) -> pd.DataFrame:
    """Read a train or test file and check that it is usable.

    Raises:
        ValueError: wrong column count, missing cells, or cycles that are not
            1, 2, 3, ... for every engine
    """
    df = pd.read_csv(path, sep=r"\s+", header=None).dropna(axis=1, how="all")
    if len(df.columns) != len(COLUMNS):
        raise ValueError(f"{Path(path).name}: expected {len(COLUMNS)} columns, got {len(df.columns)}")
    df.columns = COLUMNS
    if df.isna().any().any():
        raise ValueError(f"{Path(path).name}: missing values in {df.columns[df.isna().any()].tolist()}")
    df = df.sort_values(["engine_id", "cycle"], ignore_index=True)
    if (df["cycle"] != df.groupby("engine_id").cumcount() + 1).any():
        raise ValueError(f"{Path(path).name}: cycles must run 1, 2, 3, ... for every engine")
    return df


def load_train(dataset: str, max_rul: int, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Training engines, which run to failure, with a capped ``rul`` label."""
    df = load_cmapss(find_file("train", dataset, data_dir))
    last_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["rul"] = (last_cycle - df["cycle"]).clip(upper=max_rul)
    return df


def load_test(dataset: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Test engines, which stop before failure, with their true uncapped ``rul``."""
    df = load_cmapss(find_file("test", dataset, data_dir))
    final_rul = np.loadtxt(find_file("RUL", dataset, data_dir), ndmin=1)
    engines = df["engine_id"].unique()
    if len(engines) != len(final_rul):
        raise ValueError(f"{dataset}: {len(engines)} test engines but {len(final_rul)} RUL values")
    last_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["rul"] = df["engine_id"].map(dict(zip(engines, final_rul, strict=True))) + last_cycle - df["cycle"]
    return df
