"""
Health Index (HI) Computation Module.

Reduces 14-dimensional sensor space to 1D scalar Health Index for univariate
time series modeling (ARIMA, SARIMA, regime-switching models).

Two approaches:
1. PCA-based: First principal component (unsupervised, maximum variance)
2. Weighted: Linear combination with RUL-correlated weights (supervised)

Part 3 specification requirement: All classical TSA models operate on HI.

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class HealthIndexResult:
    """Results from health index computation."""
    health_index: pd.Series
    method: str
    variance_explained: Optional[float]
    weights: Optional[Dict[str, float]]
    correlation_with_rul: float
    is_monotonic: bool
    metadata: Dict


@dataclass
class ValidationMetrics:
    """Health index validation metrics."""
    correlation_with_rul: float
    spearman_correlation: float
    monotonicity_score: float
    per_engine_monotonicity: Dict[int, float]
    sign_correct: bool
    interpretation: str


def compute_health_index_pca(
    df: pd.DataFrame,
    sensor_columns: Optional[List[str]] = None,
    engine_id_col: str = 'engine_id',
    rul_col: str = 'rul',
    n_components: int = 1,
    flip_sign_for_degradation: bool = True,
) -> HealthIndexResult:
    """
    Compute Health Index using PCA (first principal component).
    
    Implements Part 3 HI construction via PCA. Reduces multi-sensor space
    to 1D scalar suitable for univariate TSA (ARIMA, SARIMA, VAR).
    
    Algorithm:
    1. Normalize sensors (StandardScaler, already done in preprocessing)
    2. Apply PCA with n_components=1
    3. Extract first PC as Health Index
    4. Flip sign if corr(HI, RUL) < 0 (convention: HI decreases as RUL decreases)
    
    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe with normalized sensors
    sensor_columns : list of str, optional
        Sensor column names. If None, auto-detects columns starting with 'sensor_'
    engine_id_col : str, default='engine_id'
        Engine identifier column
    rul_col : str, default='rul'
        RUL column name
    n_components : int, default=1
        Number of PCA components (always 1 for Health Index)
    flip_sign_for_degradation : bool, default=True
        If True, ensure HI decreases as RUL decreases (flip sign if needed)
    
    Returns
    -------
    HealthIndexResult
        Dataclass with health_index series, variance explained, and metadata
    
    Examples
    --------
    >>> from src.features.health_index import compute_health_index_pca
    >>> 
    >>> # After preprocessing
    >>> hi_result = compute_health_index_pca(
    ...     df_train,
    ...     sensor_columns=['sensor_2', 'sensor_3', 'sensor_4', ...],
    ...     flip_sign_for_degradation=True
    ... )
    >>> 
    >>> # Add to dataframe
    >>> df_train['health_index'] = hi_result.health_index
    >>> 
    >>> print(f"Variance explained: {hi_result.variance_explained:.2%}")
    >>> print(f"Correlation with RUL: {hi_result.correlation_with_rul:.3f}")
    """
    # Auto-detect sensor columns if not provided
    if sensor_columns is None:
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
    
    if not sensor_columns:
        raise ValueError("No sensor columns found. Provide sensor_columns parameter.")
    
    # Check RUL column exists
    if rul_col not in df.columns:
        raise ValueError(f"RUL column '{rul_col}' not found in dataframe.")
    
    # Extract sensor matrix
    sensor_matrix = df[sensor_columns].values
    
    # Handle NaN/inf
    if np.any(~np.isfinite(sensor_matrix)):
        raise ValueError("Sensor matrix contains NaN or inf. Run preprocessing first.")
    
    # Fit PCA
    pca = PCA(n_components=n_components)
    hi_values = pca.fit_transform(sensor_matrix)
    
    # Extract first component as 1D series
    hi_1d = hi_values[:, 0]
    
    # Create series with same index as input
    health_index = pd.Series(hi_1d, index=df.index, name='health_index')
    
    # Check correlation with RUL
    rul_values = df[rul_col].values
    corr_with_rul = np.corrcoef(health_index, rul_values)[0, 1]
    original_corr = corr_with_rul
    
    # Flip sign if needed (convention: HI decreases as RUL decreases)
    sign_flipped = flip_sign_for_degradation and (original_corr > 0)
    if sign_flipped:
        health_index = -health_index
        corr_with_rul = -corr_with_rul
    
    # Check monotonicity (per engine, HI should generally decrease over time)
    is_monotonic = _check_monotonicity(df, health_index, engine_id_col)
    
    # Get PCA weights (loadings)
    weights = dict(zip(sensor_columns, pca.components_[0]))
    
    # Variance explained
    variance_explained = pca.explained_variance_ratio_[0]
    
    # Metadata
    metadata = {
        'n_samples': len(df),
        'n_sensors': len(sensor_columns),
        'sensor_columns': sensor_columns,
        'pca_mean': pca.mean_.tolist(),
        'sign_flipped': sign_flipped,
    }
    
    return HealthIndexResult(
        health_index=health_index,
        method='pca',
        variance_explained=variance_explained,
        weights=weights,
        correlation_with_rul=corr_with_rul,
        is_monotonic=is_monotonic,
        metadata=metadata,
    )


def compute_health_index_weighted(
    df: pd.DataFrame,
    sensor_columns: Optional[List[str]] = None,
    engine_id_col: str = 'engine_id',
    rul_col: str = 'rul',
    weighting_method: str = 'correlation',
    flip_sign_for_degradation: bool = True,
) -> HealthIndexResult:
    """
    Compute Health Index using weighted sensor combination.
    
    Alternative to PCA: explicit weighted sum with interpretable weights.
    Weights determined by correlation with RUL (supervised approach).
    
    HI = Σ w_i · sensor_i
    
    Where w_i = |corr(sensor_i, RUL)| / Σ|corr(sensor_j, RUL)|
    
    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe with normalized sensors
    sensor_columns : list of str, optional
        Sensor column names
    engine_id_col : str, default='engine_id'
        Engine identifier column
    rul_col : str, default='rul'
        RUL column name
    weighting_method : str, default='correlation'
        Weighting scheme: 'correlation' (RUL-based), 'uniform' (equal weights)
    flip_sign_for_degradation : bool, default=True
        Ensure HI decreases as RUL decreases
    
    Returns
    -------
    HealthIndexResult
        Dataclass with health_index series and weights
    
    Examples
    --------
    >>> hi_result = compute_health_index_weighted(
    ...     df_train,
    ...     weighting_method='correlation'
    ... )
    >>> 
    >>> # View sensor contributions
    >>> for sensor, weight in sorted(hi_result.weights.items(), 
    ...                              key=lambda x: abs(x[1]), reverse=True):
    ...     print(f"{sensor}: {weight:.4f}")
    """
    # Auto-detect sensor columns
    if sensor_columns is None:
        sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
    
    if not sensor_columns:
        raise ValueError("No sensor columns found.")
    
    if rul_col not in df.columns:
        raise ValueError(f"RUL column '{rul_col}' not found.")
    
    # Extract data
    sensor_matrix = df[sensor_columns].values
    rul_values = df[rul_col].values
    
    # Compute weights
    if weighting_method == 'correlation':
        # Weight by absolute correlation with RUL
        correlations = []
        for col in sensor_columns:
            corr = np.corrcoef(df[col].values, rul_values)[0, 1]
            correlations.append(corr)
        
        correlations = np.array(correlations)
        
        # Use absolute values, normalize to sum to 1
        abs_corr = np.abs(correlations)
        weights_array = abs_corr / abs_corr.sum()
        
    elif weighting_method == 'uniform':
        # Equal weights
        weights_array = np.ones(len(sensor_columns)) / len(sensor_columns)
    
    else:
        raise ValueError(f"Unknown weighting_method: {weighting_method}")
    
    # Compute weighted health index
    health_index_values = sensor_matrix @ weights_array
    
    # Create series
    health_index = pd.Series(health_index_values, index=df.index, name='health_index')
    
    # Check correlation with RUL
    corr_with_rul = np.corrcoef(health_index, rul_values)[0, 1]
    
    # Flip sign if needed
    if flip_sign_for_degradation and corr_with_rul > 0:
        health_index = -health_index
        corr_with_rul = -corr_with_rul
        weights_array = -weights_array
    
    # Check monotonicity
    is_monotonic = _check_monotonicity(df, health_index, engine_id_col)
    
    # Convert weights to dict
    weights = dict(zip(sensor_columns, weights_array))
    
    # Metadata
    metadata = {
        'n_samples': len(df),
        'n_sensors': len(sensor_columns),
        'sensor_columns': sensor_columns,
        'weighting_method': weighting_method,
    }
    
    return HealthIndexResult(
        health_index=health_index,
        method='weighted',
        variance_explained=None,
        weights=weights,
        correlation_with_rul=corr_with_rul,
        is_monotonic=is_monotonic,
        metadata=metadata,
    )


def validate_health_index(
    df: pd.DataFrame,
    health_index: pd.Series,
    engine_id_col: str = 'engine_id',
    rul_col: str = 'rul',
    plot_examples: bool = True,
    save_path: Optional[Union[str, Path]] = None,
) -> ValidationMetrics:
    """
    Validate Health Index quality.
    
    Checks:
    1. Correlation with RUL (should be negative for degradation)
    2. Spearman correlation (monotonicity-robust)
    3. Per-engine monotonicity (HI should decrease over cycles)
    4. Sign convention (HI ↓ as RUL ↓)
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with engine_id and RUL columns
    health_index : pd.Series
        Computed health index series
    engine_id_col : str, default='engine_id'
        Engine identifier column
    rul_col : str, default='rul'
        RUL column name
    plot_examples : bool, default=True
        If True, plot HI trajectories for 6 example engines
    save_path : str or Path, optional
        If provided, save validation plots
    
    Returns
    -------
    ValidationMetrics
        Dataclass with correlation, monotonicity scores, interpretation
    
    Examples
    --------
    >>> metrics = validate_health_index(
    ...     df_train,
    ...     hi_result.health_index,
    ...     plot_examples=True,
    ...     save_path='experiments/hi_validation.png'
    ... )
    >>> 
    >>> print(f"Correlation with RUL: {metrics.correlation_with_rul:.3f}")
    >>> print(f"Monotonicity score: {metrics.monotonicity_score:.2%}")
    >>> print(f"Sign correct: {metrics.sign_correct}")
    """
    # Align indices
    health_index = health_index.loc[df.index]
    rul_values = df[rul_col].values
    
    # 1. Pearson correlation
    pearson_corr = np.corrcoef(health_index, rul_values)[0, 1]
    
    # 2. Spearman correlation (rank-based, monotonicity-robust)
    spearman_corr, _ = stats.spearmanr(health_index, rul_values)
    
    # 3. Per-engine monotonicity
    engine_ids = df[engine_id_col].unique()
    per_engine_monotonicity = {}
    monotonic_fractions = []
    
    for engine_id in engine_ids:
        mask = df[engine_id_col] == engine_id
        hi_engine = health_index[mask].values
        
        # Compute monotonicity score (fraction of decreasing consecutive pairs)
        if len(hi_engine) > 1:
            diffs = np.diff(hi_engine)
            # For degradation, expect HI to decrease (negative diffs)
            n_decreasing = (diffs < 0).sum()
            monotonicity = n_decreasing / len(diffs)
            
            per_engine_monotonicity[engine_id] = monotonicity
            monotonic_fractions.append(monotonicity)
    
    # Overall monotonicity score
    monotonicity_score = np.mean(monotonic_fractions)
    
    # 4. Sign convention check
    sign_correct = pearson_corr < 0
    
    # Generate interpretation
    interpretations = []
    
    if abs(pearson_corr) > 0.7:
        interpretations.append(f"Strong correlation with RUL (r={pearson_corr:.3f})")
    elif abs(pearson_corr) > 0.4:
        interpretations.append(f"Moderate correlation with RUL (r={pearson_corr:.3f})")
    else:
        interpretations.append(f"Weak correlation with RUL (r={pearson_corr:.3f})")
    
    if monotonicity_score > 0.7:
        interpretations.append(f"Highly monotonic ({monotonicity_score:.1%} decreasing)")
    elif monotonicity_score > 0.5:
        interpretations.append(f"Moderately monotonic ({monotonicity_score:.1%} decreasing)")
    else:
        interpretations.append(f"Low monotonicity ({monotonicity_score:.1%} decreasing)")
    
    if sign_correct:
        interpretations.append("Sign convention correct (HI ↓ as RUL ↓)")
    else:
        interpretations.append("WARNING: Sign convention violated (HI ↑ as RUL ↓)")
    
    interpretation = "; ".join(interpretations)
    
    # Plot validation examples
    if plot_examples or save_path:
        _plot_health_index_validation(
            df,
            health_index,
            engine_id_col,
            rul_col,
            save_path,
        )
    
    return ValidationMetrics(
        correlation_with_rul=pearson_corr,
        spearman_correlation=spearman_corr,
        monotonicity_score=monotonicity_score,
        per_engine_monotonicity=per_engine_monotonicity,
        sign_correct=sign_correct,
        interpretation=interpretation,
    )


def _check_monotonicity(
    df: pd.DataFrame,
    health_index: pd.Series,
    engine_id_col: str,
    threshold: float = 0.6,
) -> bool:
    """
    Check if health index is monotonically decreasing on average.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with engine IDs
    health_index : pd.Series
        Health index series
    engine_id_col : str
        Engine ID column
    threshold : float, default=0.6
        Fraction of engines that must be > 60% monotonic
    
    Returns
    -------
    bool
        True if majority of engines show monotonic decrease
    """
    engine_ids = df[engine_id_col].unique()
    monotonic_count = 0
    
    for engine_id in engine_ids:
        mask = df[engine_id_col] == engine_id
        hi_engine = health_index[mask].values
        
        if len(hi_engine) > 1:
            diffs = np.diff(hi_engine)
            n_decreasing = (diffs < 0).sum()
            monotonicity = n_decreasing / len(diffs)
            
            if monotonicity > threshold:
                monotonic_count += 1
    
    fraction_monotonic = monotonic_count / len(engine_ids)
    return fraction_monotonic > 0.7


def _plot_health_index_validation(
    df: pd.DataFrame,
    health_index: pd.Series,
    engine_id_col: str,
    rul_col: str,
    save_path: Optional[Union[str, Path]] = None,
    n_examples: int = 6,
) -> None:
    """
    Plot Health Index trajectories for validation.
    
    Creates 2-row figure:
    - Top row: HI vs cycle for 6 example engines
    - Bottom row: HI vs RUL scatter plot
    """
    engine_ids = df[engine_id_col].unique()
    selected_engines = np.random.choice(engine_ids, size=min(n_examples, len(engine_ids)), replace=False)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    # Plot HI trajectories for example engines
    for idx, engine_id in enumerate(selected_engines):
        mask = df[engine_id_col] == engine_id
        hi_engine = health_index[mask]
        
        axes[idx].plot(hi_engine.values, linewidth=1.5, alpha=0.8)
        axes[idx].set_title(f'Engine {engine_id} HI Trajectory', fontsize=11)
        axes[idx].set_xlabel('Cycle')
        axes[idx].set_ylabel('Health Index')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].axhline(0, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
    
    # Remove unused subplots if fewer than 6 engines
    for idx in range(len(selected_engines), len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        trajectory_path = save_path.parent / f"{save_path.stem}_trajectories.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(trajectory_path, dpi=150, bbox_inches='tight')
    
    plt.close()
    
    # Plot HI vs RUL scatter
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.scatter(df[rul_col], health_index, alpha=0.3, s=10)
    ax.set_xlabel('RUL (cycles)', fontsize=12)
    ax.set_ylabel('Health Index', fontsize=12)
    ax.set_title('Health Index vs RUL', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # Add correlation text
    corr = np.corrcoef(health_index, df[rul_col])[0, 1]
    ax.text(0.05, 0.95, f'Pearson r = {corr:.3f}', 
            transform=ax.transAxes, fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        scatter_path = save_path.parent / f"{save_path.stem}_scatter.png"
        plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
    
    plt.close()
