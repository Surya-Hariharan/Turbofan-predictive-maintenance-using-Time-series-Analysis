"""
NASA Asymmetric Scoring Function for CMAPSS RUL Predictions.

Implements the official NASA scoring function from the Prognostics Center
of Excellence (PCoE) used to evaluate RUL predictions on the CMAPSS dataset.

The asymmetric score penalizes late predictions more heavily than early ones,
reflecting the practical requirement that predicting failure too late is more
costly than predicting it early.

Scoring formula:
  If d < 0 (early):  s_i = exp(-d/13) - 1
  If d ≥ 0 (late):   s_i = exp(d/10) - 1
  where d = y_pred - y_true (RUL error)
  
  Total score = sum(s_i) over all test engines
  
  Perfect prediction: score = 0
  Lower scores are better (negative is possible for early predictions).

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Core scoring function
# ──────────────────────────────────────────────────────────────────────────────

def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute NASA asymmetric score for RUL predictions.
    
    Implements the official NASA PCoE scoring function that penalizes
    late predictions more heavily than early ones.
    
    Parameters
    ----------
    y_true : np.ndarray
        True RUL values (ground truth). Shape (n_samples,).
    y_pred : np.ndarray
        Predicted RUL values. Shape (n_samples,). Must match y_true length.
    
    Returns
    -------
    float
        NASA asymmetric score. Lower is better. Perfect prediction = 0.
    
    Notes
    -----
    Score components:
    - Early prediction (d < 0):  exp(-d/13) - 1, penalizes by ~7.7% per unit
    - Late prediction (d ≥ 0):   exp(d/10) - 1,  penalizes by ~10.5% per unit
    
    The asymmetry reflects practical failure prediction: predicting failure
    too early allows preventive action with margin, but late prediction is
    dangerous and costly.
    
    Examples
    --------
    >>> from src.evaluation.nasa_score import nasa_score
    >>> 
    >>> y_true = np.array([50, 75, 100, 30])
    >>> y_pred = np.array([48, 80, 95, 35])  # mostly good, one late
    >>> 
    >>> score = nasa_score(y_true, y_pred)
    >>> print(f"NASA Score: {score:.2f}")
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have same shape. "
            f"Got {y_true.shape} and {y_pred.shape}"
        )
    
    # Compute error: positive means late prediction
    d = y_pred - y_true
    
    # Apply asymmetric penalty
    scores = np.zeros_like(d)
    
    # Early predictions (d < 0): lighter penalty
    early_mask = d < 0
    scores[early_mask] = np.exp(-d[early_mask] / 13.0) - 1.0
    
    # Late predictions (d >= 0): heavier penalty
    late_mask = ~early_mask
    scores[late_mask] = np.exp(d[late_mask] / 10.0) - 1.0
    
    # Total score (sum over all predictions)
    total_score = float(np.sum(scores))
    
    return total_score


# ──────────────────────────────────────────────────────────────────────────────
# Per-engine scoring
# ──────────────────────────────────────────────────────────────────────────────

def nasa_score_per_engine(
    df: pd.DataFrame,
    pred_col: str = 'rul_pred',
    true_col: str = 'rul',
    engine_col: str = 'engine_id',
) -> pd.DataFrame:
    """
    Compute NASA score per test engine with contribution analysis.
    
    Breaks down the total NASA score by engine, showing each engine's
    contribution to the overall score and as a percentage.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with predictions and ground truth. One row per engine.
    pred_col : str, default='rul_pred'
        Column name for predicted RUL values.
    true_col : str, default='rul'
        Column name for true RUL values.
    engine_col : str, default='engine_id'
        Column name for engine identifiers.
    
    Returns
    -------
    pd.DataFrame
        Columns:
        - engine_id: Engine identifier
        - true_rul: Ground truth RUL
        - pred_rul: Predicted RUL
        - error_d: Prediction error (pred - true)
        - engine_score: NASA score for this engine
        - contribution_pct: Percentage contribution to total score
    
    Examples
    --------
    >>> from src.evaluation.nasa_score import nasa_score_per_engine
    >>> 
    >>> results = pd.DataFrame({
    ...     'engine_id': [1, 2, 3, 4],
    ...     'rul_pred': [48, 80, 95, 35],
    ...     'rul': [50, 75, 100, 30],
    ... })
    >>> 
    >>> per_engine = nasa_score_per_engine(results)
    >>> print(per_engine[['engine_id', 'engine_score', 'contribution_pct']])
    """
    df = df.copy()
    
    # Validate columns
    missing_cols = [c for c in [pred_col, true_col, engine_col] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataframe: {missing_cols}")
    
    # Compute per-engine errors
    df['error_d'] = df[pred_col] - df[true_col]
    
    # Compute per-engine scores
    def score_row(error_d):
        if error_d < 0:
            return np.exp(-error_d / 13.0) - 1.0
        else:
            return np.exp(error_d / 10.0) - 1.0
    
    df['engine_score'] = df['error_d'].apply(score_row)
    
    # Compute contributions
    total_score = df['engine_score'].sum()
    if total_score != 0:
        df['contribution_pct'] = 100.0 * df['engine_score'] / total_score
    else:
        # All engines perfect
        df['contribution_pct'] = 0.0
    
    # Return relevant columns
    result = df[[
        engine_col, true_col, pred_col,
        'error_d', 'engine_score', 'contribution_pct'
    ]].copy()
    
    result.columns = [
        'engine_id', 'true_rul', 'pred_rul',
        'error_d', 'engine_score', 'contribution_pct'
    ]
    
    return result.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Score interpretation
# ──────────────────────────────────────────────────────────────────────────────

def interpret_nasa_score(score: float) -> str:
    """
    Generate human-readable interpretation of NASA score.
    
    Parameters
    ----------
    score : float
        NASA asymmetric score value.
    
    Returns
    -------
    str
        Interpretation text.
    
    Examples
    --------
    >>> from src.evaluation.nasa_score import interpret_nasa_score
    >>> 
    >>> print(interpret_nasa_score(0.0))
    Perfect prediction
    >>> print(interpret_nasa_score(50.0))
    Poor (likely many late predictions)
    """
    if score == 0.0:
        return "Perfect prediction"
    elif score < 0:
        return f"Excellent (early predictions): {score:.2f}"
    elif score < 10:
        return f"Good (minor errors): {score:.2f}"
    elif score < 50:
        return f"Moderate (mix of early and late errors): {score:.2f}"
    elif score < 200:
        return f"Poor (significant late predictions): {score:.2f}"
    else:
        return f"Very poor (major late predictions): {score:.2f}"


# ──────────────────────────────────────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────────────────────────────────────

def plot_nasa_score_breakdown(
    engine_scores: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Create visualization of per-engine NASA score breakdown.
    
    Generates a figure with:
    1. Bar chart of per-engine scores
    2. Pie chart of contribution percentages
    
    Parameters
    ----------
    engine_scores : pd.DataFrame
        Output from nasa_score_per_engine().
        Must have columns: engine_id, engine_score, contribution_pct.
    save_path : str or Path, optional
        If provided, save figure to this path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    
    Examples
    --------
    >>> from src.evaluation.nasa_score import (
    ...     nasa_score_per_engine, plot_nasa_score_breakdown
    ... )
    >>> 
    >>> per_engine = nasa_score_per_engine(results_df)
    >>> fig = plot_nasa_score_breakdown(
    ...     per_engine,
    ...     save_path='experiments/nasa_score_breakdown.png'
    ... )
    >>> plt.show()
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Prepare data
    engines = engine_scores['engine_id'].astype(str).tolist()
    scores = engine_scores['engine_score'].values
    contributions = engine_scores['contribution_pct'].values
    
    # Bar chart: per-engine scores
    colors = ['green' if s < 0 else 'orange' if s < 50 else 'red' for s in scores]
    axes[0].bar(engines, scores, color=colors, alpha=0.7, edgecolor='black')
    axes[0].axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    axes[0].set_xlabel('Engine ID', fontsize=11)
    axes[0].set_ylabel('NASA Score', fontsize=11)
    axes[0].set_title('Per-Engine NASA Score', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (engine, score) in enumerate(zip(engines, scores)):
        axes[0].text(i, score, f'{score:.1f}', ha='center',
                    va='bottom' if score >= 0 else 'top', fontsize=9)
    
    # Pie chart: contribution %
    # Only show engines with non-zero contribution
    nonzero_mask = contributions != 0
    if nonzero_mask.sum() > 0:
        axes[1].pie(
            contributions[nonzero_mask],
            labels=[engines[i] for i in range(len(engines)) if nonzero_mask[i]],
            autopct='%1.1f%%',
            startangle=90,
            colors=plt.cm.Set3(np.linspace(0, 1, nonzero_mask.sum())),
        )
    axes[1].set_title('Contribution to Total Score', fontsize=12, fontweight='bold')
    
    # Overall title
    total_score = scores.sum()
    fig.suptitle(f'NASA Score Breakdown | Total: {total_score:.2f}',
                 fontsize=13, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
