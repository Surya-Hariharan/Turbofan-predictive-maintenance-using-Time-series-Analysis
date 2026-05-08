from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def ensure_dir(path: str | Path) -> Path:
	"""Create a directory if it does not exist and return Path."""
	directory = Path(path)
	directory.mkdir(parents=True, exist_ok=True)
	return directory


def set_global_seed(seed: int = 42) -> None:
	"""Set deterministic seeds for reproducible experiments."""
	random.seed(seed)
	np.random.seed(seed)

	try:
		import torch

		torch.manual_seed(seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False
	except ImportError:
		pass


def save_json(data: dict[str, Any], path: str | Path) -> Path:
	"""Save JSON-serializable dictionary to disk."""
	output_path = Path(path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with open(output_path, "w", encoding="utf-8") as handle:
		json.dump(data, handle, indent=2)
	return output_path


def save_artifact(obj: Any, path: str | Path) -> Path:
	"""Persist a Python object with joblib."""
	output_path = Path(path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(obj, output_path)
	return output_path


def load_artifact(path: str | Path) -> Any:
	"""Load a joblib artifact from disk."""
	return joblib.load(path)

