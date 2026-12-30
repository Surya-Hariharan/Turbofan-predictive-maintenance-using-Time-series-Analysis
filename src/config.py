"""Project configuration and small helpers shared by every module."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Read the YAML configuration."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def project_path(name: str) -> Path:
    """Return a folder from the ``paths`` section, e.g. ``checkpoint_dir``.

    Relative values start at the repository root, not the working directory.
    """
    return REPO_ROOT / load_config()["paths"][name]


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so that a run can be repeated."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(data: Any, path: str | Path) -> Path:
    """Write JSON, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
