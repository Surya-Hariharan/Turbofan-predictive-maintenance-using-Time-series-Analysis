"""
Configuration loader for YAML-based pipeline configuration.

Loads and validates configuration files for:
- Data preprocessing (configs/data_config.yaml)
- Model hyperparameters (configs/model_config.yaml)
- Training settings (configs/training_config.yaml)

Provides typed dict returns and helpful error messages if configs are missing.

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, TypedDict, Union

import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Typed config dictionaries (for IDE type hints)
# ──────────────────────────────────────────────────────────────────────────────

class DataConfig(TypedDict, total=False):
    """Data configuration structure."""
    datasets: list[str]
    raw_data_dir: str
    processed_data_dir: str
    scaler_dir: str
    experiments_dir: str
    preprocessing: dict
    stationarity: dict
    acf_pacf: dict


class ModelConfig(TypedDict, total=False):
    """Model configuration structure."""
    models: dict[str, Any]
    lstm: dict
    cnn_lstm: dict
    kalman: dict
    transfer_learning: dict


class TrainingConfig(TypedDict, total=False):
    """Training configuration structure."""
    training: dict
    paths: dict


# ──────────────────────────────────────────────────────────────────────────────
# Configuration loader functions
# ──────────────────────────────────────────────────────────────────────────────

def load_config(
    path: Union[str, Path],
    required: bool = True,
) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Generic loader for any YAML configuration file. Validates that the file
    exists and is valid YAML.
    
    Parameters
    ----------
    path : str or Path
        Path to YAML configuration file (relative to repo root or absolute).
    required : bool, default=True
        If True, raise FileNotFoundError if file doesn't exist.
        If False, return empty dict if file missing.
    
    Returns
    -------
    dict
        Loaded YAML configuration as dictionary.
    
    Raises
    ------
    FileNotFoundError
        If file doesn't exist and required=True.
    yaml.YAMLError
        If YAML is malformed.
    
    Examples
    --------
    >>> from src.utils.config_loader import load_config
    >>> 
    >>> cfg = load_config("configs/data_config.yaml")
    >>> print(f"Datasets: {cfg['datasets']}")
    >>> 
    >>> # Load with error handling
    >>> try:
    ...     cfg = load_config("configs/custom.yaml", required=False)
    ...     if cfg:
    ...         print("Custom config loaded")
    ... except yaml.YAMLError as e:
    ...     print(f"Invalid YAML: {e}")
    """
    config_path = Path(path)
    
    # Try to resolve relative to repo root if not found
    if not config_path.is_absolute() and not config_path.exists():
        repo_root = Path(__file__).resolve().parents[2]  # src/utils/config_loader.py -> repo root
        config_path = repo_root / path
    
    # Handle missing file
    if not config_path.exists():
        if required:
            raise FileNotFoundError(
                f"Configuration file not found: {path}\n"
                f"Expected at: {config_path.resolve()}\n"
                f"Current working directory: {Path.cwd()}"
            )
        else:
            return {}
    
    # Load YAML
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Handle empty files
        if config is None:
            config = {}
        
        return config
    
    except yaml.YAMLError as e:
        raise yaml.YAMLError(
            f"Failed to parse YAML file: {config_path}\n"
            f"Error: {e}"
        )
    except Exception as e:
        raise RuntimeError(
            f"Error reading configuration file: {config_path}\n"
            f"Error: {e}"
        )


def get_data_config(required: bool = True) -> DataConfig:
    """
    Load data preprocessing configuration.
    
    Loads configs/data_config.yaml with datasets, preprocessing settings,
    stationarity test parameters, and ACF/PACF diagnostics.
    
    Parameters
    ----------
    required : bool, default=True
        If True, raise FileNotFoundError if config missing.
    
    Returns
    -------
    DataConfig
        Data configuration dictionary.
    
    Examples
    --------
    >>> from src.utils.config_loader import get_data_config
    >>> 
    >>> data_cfg = get_data_config()
    >>> print(f"Datasets: {data_cfg['datasets']}")
    >>> print(f"Max RUL: {data_cfg['preprocessing']['max_rul']}")
    """
    return load_config("configs/data_config.yaml", required=required)  # type: ignore


def get_model_config(required: bool = True) -> ModelConfig:
    """
    Load model configuration.
    
    Loads configs/model_config.yaml with hyperparameters for LSTM,
    CNN-LSTM, Kalman filter, and transfer learning models.
    
    Parameters
    ----------
    required : bool, default=True
        If True, raise FileNotFoundError if config missing.
    
    Returns
    -------
    ModelConfig
        Model configuration dictionary.
    
    Examples
    --------
    >>> from src.utils.config_loader import get_model_config
    >>> 
    >>> model_cfg = get_model_config()
    >>> lstm_units = model_cfg['lstm']['units']
    >>> dropout = model_cfg['lstm']['dropout']
    """
    return load_config("configs/model_config.yaml", required=required)  # type: ignore


def get_training_config(required: bool = True) -> TrainingConfig:
    """
    Load training configuration.
    
    Loads configs/training_config.yaml with training hyperparameters
    (epochs, batch size, learning rate, etc.) and path settings.
    
    Parameters
    ----------
    required : bool, default=True
        If True, raise FileNotFoundError if config missing.
    
    Returns
    -------
    TrainingConfig
        Training configuration dictionary.
    
    Examples
    --------
    >>> from src.utils.config_loader import get_training_config
    >>> 
    >>> train_cfg = get_training_config()
    >>> epochs = train_cfg['training']['epochs']
    >>> batch_size = train_cfg['training']['batch_size']
    >>> checkpoint_dir = train_cfg['paths']['checkpoint_dir']
    """
    return load_config("configs/training_config.yaml", required=required)  # type: ignore


def get_checkpoint_dir() -> Path:
    """Return the one directory that training writes to and serving reads from.

    Uses paths.checkpoint_dir from training_config.yaml. A relative value is
    resolved against the repository root, not the current working directory.
    """
    configured = get_training_config(required=False).get("paths", {}).get("checkpoint_dir")
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / (configured or "models/checkpoints")


# ──────────────────────────────────────────────────────────────────────────────
# Utility: validate configuration structure
# ──────────────────────────────────────────────────────────────────────────────

def validate_config_keys(
    config: Dict[str, Any],
    required_keys: list[str],
    config_name: str = "config",
) -> None:
    """
    Validate that required keys exist in configuration.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary to validate.
    required_keys : list of str
        Keys that must be present.
    config_name : str, default='config'
        Name of config for error messages.
    
    Raises
    ------
    ValueError
        If any required keys are missing.
    
    Examples
    --------
    >>> from src.utils.config_loader import get_training_config, validate_config_keys
    >>> 
    >>> cfg = get_training_config()
    >>> validate_config_keys(
    ...     cfg,
    ...     required_keys=['training', 'paths'],
    ...     config_name='training_config'
    ... )
    """
    missing = [k for k in required_keys if k not in config]
    
    if missing:
        raise ValueError(
            f"{config_name} missing required keys: {missing}\n"
            f"Available keys: {list(config.keys())}"
        )
