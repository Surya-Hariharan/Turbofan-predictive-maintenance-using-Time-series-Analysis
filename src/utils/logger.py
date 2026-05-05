"""
Structured logging utility with Rich support and fallback to plain logging.

Provides a centralized logger factory for the Turbofan pipeline with:
- Rich-formatted console output (if rich installed)
- Plain console fallback (if rich not available)
- File logging to logs/pipeline_{timestamp}.log
- Consistent formatting across all modules

Log levels:
  DEBUG   — shape/dtype info, detailed variable inspection
  INFO    — step completions, model initializations
  WARNING — missing data, small samples, unusual configurations
  ERROR   — model failures, file I/O errors, invalid states

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────────
# Rich formatter support (with fallback)
# ──────────────────────────────────────────────────────────────────────────────

try:
    from rich.logging import RichHandler
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


# ──────────────────────────────────────────────────────────────────────────────
# Logger configuration
# ──────────────────────────────────────────────────────────────────────────────

def _ensure_logs_dir() -> Path:
    """Create logs directory if it doesn't exist."""
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True, parents=True)
    return logs_dir


def get_logger(
    name: str,
    level: int = logging.DEBUG,
    file_output: bool = True,
    timestamp: Optional[str] = None,
) -> logging.Logger:
    """
    Get or create a structured logger with Rich console support.
    
    Provides a logger with both console and file handlers. If Rich is installed,
    console output is formatted with colors and styling; otherwise uses plain text.
    
    Parameters
    ----------
    name : str
        Logger name (typically __name__ of calling module).
    level : int, default=logging.DEBUG
        Logging level threshold (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    file_output : bool, default=True
        If True, write logs to logs/pipeline_{timestamp}.log
    timestamp : str, optional
        Custom timestamp for log file. If None, uses current datetime.
    
    Returns
    -------
    logging.Logger
        Configured logger instance.
    
    Examples
    --------
    >>> from src.utils.logger import get_logger
    >>> 
    >>> logger = get_logger(__name__)
    >>> logger.info("Pipeline started")
    >>> logger.debug(f"Loaded {n_samples} samples, shape {data.shape}")
    >>> logger.warning("Missing values detected in sensors")
    >>> logger.error("Model training failed")
    >>> 
    >>> # Get logger at WARNING level for production
    >>> prod_logger = get_logger("production", level=logging.WARNING)
    """
    # Get or create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers = []
    logger.propagate = False
    
    # Format specification
    format_str = (
        "%(asctime)s | "
        "%(name)s:%(lineno)d | "
        "%(levelname)-8s | "
        "%(message)s"
    )
    formatter = logging.Formatter(format_str, datefmt="%Y-%m-%d %H:%M:%S")
    
    # ──────────────────────────────────────────────────────────────────────────
    # Console handler (Rich or plain)
    # ──────────────────────────────────────────────────────────────────────────
    
    if HAS_RICH:
        console_handler = RichHandler(
            level=level,
            show_time=True,
            show_level=True,
            show_path=True,
            markup=True,
        )
        console_handler.setFormatter(formatter)
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    
    # ──────────────────────────────────────────────────────────────────────────
    # File handler (if enabled)
    # ──────────────────────────────────────────────────────────────────────────
    
    if file_output:
        logs_dir = _ensure_logs_dir()
        
        # Use provided timestamp or generate current timestamp
        ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = logs_dir / f"pipeline_{ts}.log"
        
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)  # Always capture DEBUG to file
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# ──────────────────────────────────────────────────────────────────────────────
# Convenience function: root logger
# ──────────────────────────────────────────────────────────────────────────────

def get_root_logger(
    level: int = logging.INFO,
    file_output: bool = True,
) -> logging.Logger:
    """
    Get the root logger for the pipeline.
    
    Use this as the main logger for orchestration scripts.
    
    Parameters
    ----------
    level : int, default=logging.INFO
        Logging level for root logger.
    file_output : bool, default=True
        If True, log to file.
    
    Returns
    -------
    logging.Logger
        Root logger instance.
    
    Examples
    --------
    >>> from src.utils.logger import get_root_logger
    >>> logger = get_root_logger(level=logging.INFO)
    >>> logger.info("Starting Part 2 pipeline…")
    """
    return get_logger("turbofan", level=level, file_output=file_output)
