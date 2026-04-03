"""
Structural Break Detection Module.

Implements Part 2.4 of the TSA preprocessing specification:
- CUSUM test for parameter instability detection
- Chow test for structural break validation
- Bai-Perron multiple breakpoint detection
- Comprehensive breakpoint analysis and reporting

Turbofan engines transition from healthy → degrading regime at fault initiation.
This appears as a structural break in sensor dynamics, justifying TAR/SETAR/STAR
regime-switching models.

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
from scipy import stats
from statsmodels.stats.diagnostic import breaks_cusumolsresid


@dataclass
class CUSUMResult:
    """Results from CUSUM test for parameter instability."""
    series_name: str
    test_statistic: float
    p_value: Optional[float]
    has_structural_break: bool
    breakpoint_candidates: List[int]
    interpretation: str


@dataclass
class ChowResult:
    """Results from Chow test for structural break."""
    series_name: str
    breakpoint_index: int
    f_statistic: float
    p_value: float
    df1: int
    df2: int
    has_structural_break: bool
    interpretation: str


@dataclass
class BaiPerronResult:
    """Results from Bai-Perron multiple breakpoint detection."""
    series_name: str
    n_breakpoints: int
    breakpoint_indices: List[int]
    breakpoint_cycles: List[int]
    method: str
    penalty: float
    interpretation: str


def cusum_test(
    residuals: Union[pd.Series, np.ndarray],
    significance_level: float = 0.05,
) -> CUSUMResult:
    """
    CUSUM test for parameter instability in time series residuals.
    
    Implements Part 2.4 CUSUM test. Detects gradual parameter shifts in
    ARIMA model residuals, indicating regime change (healthy → degrading).
    
    The CUSUM (Cumulative Sum) statistic accumulates deviations from zero.
    Large positive or negative cumulative sums indicate parameter instability.
    
    H0: Parameters are stable over time
    H1: Parameters shift at some point (structural break)
    
    Parameters
    ----------
    residuals : pd.Series or np.ndarray
        ARIMA model residuals to test for parameter instability
    significance_level : float, default=0.05
        Significance level for hypothesis test
    
    Returns
    -------
    CUSUMResult
        Dataclass containing test statistic, p-value, breakpoint candidates
    
    Examples
    --------
    >>> from statsmodels.tsa.arima.model import ARIMA
    >>> from src.evaluation.structural_breaks import cusum_test
    >>> 
    >>> # Fit ARIMA to sensor data
    >>> model = ARIMA(df['sensor_2'], order=(1,1,1)).fit()
    >>> residuals = model.resid
    >>> 
    >>> # Test for parameter instability
    >>> result = cusum_test(residuals)
    >>> if result.has_structural_break:
    ...     print(f"Structural break detected at cycles: {result.breakpoint_candidates}")
    """
    # Handle series name
    if isinstance(residuals, pd.Series):
        series_name = residuals.name if residuals.name else "residuals"
        resid_data = residuals.dropna().values
        resid_index = residuals.dropna().index
    else:
        series_name = "residuals"
        resid_data = residuals[~np.isnan(residuals)]
        resid_index = np.arange(len(resid_data))
    
    if len(resid_data) < 10:
        return CUSUMResult(
            series_name=series_name,
            test_statistic=0.0,
            p_value=None,
            has_structural_break=False,
            breakpoint_candidates=[],
            interpretation="Series too short for CUSUM test (need >= 10 observations)",
        )
    
    # Compute CUSUM statistic using statsmodels
    # This function returns (test_statistic, p_value)
    try:
        cusum_stat, p_value = breaks_cusumolsresid(resid_data)
    except Exception as e:
        # Fallback: manual CUSUM calculation
        standardized = (resid_data - np.mean(resid_data)) / np.std(resid_data)
        cusum = np.cumsum(standardized)
        cusum_stat = np.max(np.abs(cusum)) / np.sqrt(len(resid_data))
        p_value = None  # No p-value for manual calculation
    
    # Determine if structural break exists
    # Critical value for CUSUM at 5% significance is approximately 0.948 * sqrt(n)
    critical_value = 0.948 * np.sqrt(len(resid_data))
    
    if p_value is not None:
        has_break = p_value < significance_level
    else:
        has_break = cusum_stat > critical_value
    
    # Find potential breakpoint locations (peaks in cumsum)
    standardized = (resid_data - np.mean(resid_data)) / np.std(resid_data)
    cusum_series = np.cumsum(standardized)
    
    # Look for significant excursions in CUSUM
    threshold = 0.5 * critical_value
    excursion_indices = np.where(np.abs(cusum_series) > threshold)[0]
    
    # Group consecutive indices and take midpoint of each group
    breakpoint_candidates = []
    if len(excursion_indices) > 0:
        # Find groups of consecutive indices
        splits = np.where(np.diff(excursion_indices) > 1)[0] + 1
        groups = np.split(excursion_indices, splits)
        
        # Take midpoint of each group
        for group in groups:
            if len(group) > 0:
                midpoint_idx = group[len(group) // 2]
                breakpoint_candidates.append(int(resid_index[midpoint_idx]))
    
    # Generate interpretation
    if has_break:
        if breakpoint_candidates:
            interpretation = (
                f"CUSUM test detects parameter instability (p={p_value:.4f}). "
                f"Candidate breakpoints at indices {breakpoint_candidates}. "
                f"This suggests regime change (e.g., fault initiation in turbofan engine)."
            )
        else:
            interpretation = (
                f"CUSUM test detects parameter instability (p={p_value:.4f}), "
                f"but no clear breakpoint identified. Consider using Bai-Perron test."
            )
    else:
        interpretation = (
            f"CUSUM test shows no significant parameter instability (p={p_value:.4f}). "
            f"Parameters appear stable over time."
        )
    
    return CUSUMResult(
        series_name=series_name,
        test_statistic=float(cusum_stat),
        p_value=float(p_value) if p_value is not None else None,
        has_structural_break=has_break,
        breakpoint_candidates=breakpoint_candidates,
        interpretation=interpretation,
    )


def chow_test(
    y: Union[pd.Series, np.ndarray],
    X: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    breakpoint_index: int = None,
    significance_level: float = 0.05,
) -> ChowResult:
    """
    Chow test for structural break at a known/suspected breakpoint.
    
    Implements Part 2.4 Chow test. Tests if regression coefficients differ
    significantly before vs after a specified breakpoint.
    
    Use when you KNOW or SUSPECT a breakpoint location (e.g., from domain
    knowledge, CUSUM test, or visual inspection).
    
    H0: Coefficients are equal in both sub-periods
    H1: Coefficients differ (structural break exists)
    
    Parameters
    ----------
    y : pd.Series or np.ndarray
        Dependent variable (time series)
    X : pd.DataFrame or np.ndarray, optional
        Independent variables. If None, uses AR(1) model: y_t = beta * y_{t-1}
    breakpoint_index : int
        Index where suspected breakpoint occurs (splits data into two periods)
    significance_level : float, default=0.05
        Significance level for F-test
    
    Returns
    -------
    ChowResult
        Dataclass containing F-statistic, p-value, and interpretation
    
    Examples
    --------
    >>> from src.evaluation.structural_breaks import chow_test
    >>> 
    >>> # Test if sensor dynamics change at cycle 100
    >>> result = chow_test(
    ...     df['sensor_2'],
    ...     breakpoint_index=100
    ... )
    >>> 
    >>> if result.has_structural_break:
    ...     print(f"Structural break confirmed at cycle {result.breakpoint_index}")
    ...     print(f"F-statistic: {result.f_statistic:.2f}, p-value: {result.p_value:.4f}")
    """
    # Handle series name
    if isinstance(y, pd.Series):
        series_name = y.name if y.name else "series"
        y_data = y.dropna().values
    else:
        series_name = "series"
        y_data = y[~np.isnan(y)]
    
    n = len(y_data)
    
    # Validation
    if breakpoint_index is None:
        raise ValueError("breakpoint_index must be specified for Chow test")
    
    if breakpoint_index <= 5 or breakpoint_index >= n - 5:
        return ChowResult(
            series_name=series_name,
            breakpoint_index=breakpoint_index,
            f_statistic=0.0,
            p_value=1.0,
            df1=0,
            df2=0,
            has_structural_break=False,
            interpretation="Breakpoint too close to series boundaries (need >= 5 obs on each side)",
        )
    
    # If no X provided, use AR(1) model
    if X is None:
        # Create lagged variable: X = y_{t-1}, y = y_t
        X_data = y_data[:-1].reshape(-1, 1)
        y_data = y_data[1:]
        n = len(y_data)
        # Adjust breakpoint for lagged data
        breakpoint_index = breakpoint_index - 1
        if breakpoint_index <= 0:
            breakpoint_index = 1
    else:
        if isinstance(X, pd.DataFrame):
            X_data = X.values
        else:
            X_data = X
        
        # Ensure X and y have same length
        if len(X_data) != len(y_data):
            min_len = min(len(X_data), len(y_data))
            X_data = X_data[:min_len]
            y_data = y_data[:min_len]
            n = min_len
    
    # Add intercept to X
    X_with_intercept = np.column_stack([np.ones(n), X_data])
    k = X_with_intercept.shape[1]  # Number of parameters (including intercept)
    
    # Split data at breakpoint
    X1 = X_with_intercept[:breakpoint_index]
    y1 = y_data[:breakpoint_index]
    X2 = X_with_intercept[breakpoint_index:]
    y2 = y_data[breakpoint_index:]
    
    n1, n2 = len(y1), len(y2)
    
    # Fit full model (pooled)
    try:
        beta_full = np.linalg.lstsq(X_with_intercept, y_data, rcond=None)[0]
        residuals_full = y_data - X_with_intercept @ beta_full
        SSR_full = np.sum(residuals_full ** 2)
    except np.linalg.LinAlgError:
        return ChowResult(
            series_name=series_name,
            breakpoint_index=breakpoint_index,
            f_statistic=0.0,
            p_value=1.0,
            df1=k,
            df2=n - 2*k,
            has_structural_break=False,
            interpretation="Singular matrix encountered (multicollinearity or insufficient data)",
        )
    
    # Fit sub-models
    try:
        beta1 = np.linalg.lstsq(X1, y1, rcond=None)[0]
        residuals1 = y1 - X1 @ beta1
        SSR1 = np.sum(residuals1 ** 2)
        
        beta2 = np.linalg.lstsq(X2, y2, rcond=None)[0]
        residuals2 = y2 - X2 @ beta2
        SSR2 = np.sum(residuals2 ** 2)
    except np.linalg.LinAlgError:
        return ChowResult(
            series_name=series_name,
            breakpoint_index=breakpoint_index,
            f_statistic=0.0,
            p_value=1.0,
            df1=k,
            df2=n - 2*k,
            has_structural_break=False,
            interpretation="Singular matrix in sub-models (insufficient data in sub-periods)",
        )
    
    # Compute Chow F-statistic
    SSR_restricted = SSR_full
    SSR_unrestricted = SSR1 + SSR2
    
    # F = [(SSR_r - SSR_u) / k] / [SSR_u / (n - 2k)]
    numerator = (SSR_restricted - SSR_unrestricted) / k
    denominator = SSR_unrestricted / (n - 2*k)
    
    if denominator == 0:
        f_stat = 0.0
        p_value = 1.0
    else:
        f_stat = numerator / denominator
        
        # Degrees of freedom
        df1 = k
        df2 = n - 2*k
        
        # P-value from F-distribution
        p_value = 1 - stats.f.cdf(f_stat, df1, df2)
    
    # Interpretation
    has_break = p_value < significance_level
    
    if has_break:
        interpretation = (
            f"Chow test rejects coefficient equality (F={f_stat:.2f}, p={p_value:.4f}). "
            f"Structural break confirmed at index {breakpoint_index}. "
            f"Model parameters differ significantly before vs after this point."
        )
    else:
        interpretation = (
            f"Chow test fails to reject coefficient equality (F={f_stat:.2f}, p={p_value:.4f}). "
            f"No significant structural break at index {breakpoint_index}."
        )
    
    return ChowResult(
        series_name=series_name,
        breakpoint_index=breakpoint_index,
        f_statistic=float(f_stat),
        p_value=float(p_value),
        df1=int(df1),
        df2=int(df2),
        has_structural_break=has_break,
        interpretation=interpretation,
    )


def detect_multiple_breakpoints(
    series: Union[pd.Series, np.ndarray],
    method: str = 'pelt',
    penalty: float = 3.0,
    min_size: int = 10,
    max_breakpoints: Optional[int] = None,
) -> BaiPerronResult:
    """
    Bai-Perron multiple breakpoint detection using ruptures library.
    
    Implements Part 2.4 multiple breakpoint detection. Automatically detects
    ALL structural breaks in a time series without prior knowledge of locations.
    
    Uses change point detection algorithms from ruptures:
    - PELT (Pruned Exact Linear Time): Fast, exact, optimal for many breakpoints
    - Binseg (Binary Segmentation): Fast approximation, good for few breakpoints
    - BottomUp: Hierarchical merging, good for clustered breakpoints
    
    For turbofan engines: detects fault initiation cycle + subsequent regime changes.
    
    Parameters
    ----------
    series : pd.Series or np.ndarray
        Time series to analyze (typically sensor measurements or residuals)
    method : str, default='pelt'
        Detection algorithm: 'pelt', 'binseg', or 'bottomup'
    penalty : float, default=3.0
        Penalty for adding breakpoints (higher = fewer breakpoints).
        Typical range: 1.0 (many breakpoints) to 10.0 (few breakpoints)
    min_size : int, default=10
        Minimum number of samples between breakpoints
    max_breakpoints : int, optional
        Maximum number of breakpoints to detect (only for binseg/bottomup)
    
    Returns
    -------
    BaiPerronResult
        Dataclass containing breakpoint indices, cycles, and interpretation
    
    Examples
    --------
    >>> from src.evaluation.structural_breaks import detect_multiple_breakpoints
    >>> 
    >>> # Detect all breakpoints in sensor trajectory
    >>> result = detect_multiple_breakpoints(
    ...     df[df['engine_id'] == 1]['sensor_2'],
    ...     method='pelt',
    ...     penalty=5.0
    ... )
    >>> 
    >>> print(f"Detected {result.n_breakpoints} breakpoints")
    >>> print(f"Breakpoint cycles: {result.breakpoint_cycles}")
    >>> 
    >>> # First breakpoint is likely fault initiation
    >>> if result.n_breakpoints > 0:
    ...     fault_initiation_cycle = result.breakpoint_cycles[0]
    ...     print(f"Fault initiated at cycle {fault_initiation_cycle}")
    """
    # Handle series name and index
    if isinstance(series, pd.Series):
        series_name = series.name if series.name else "series"
        series_data = series.dropna().values
        series_index = series.dropna().index.values
    else:
        series_name = "series"
        series_data = series[~np.isnan(series)]
        series_index = np.arange(len(series_data))
    
    n = len(series_data)
    
    if n < 2 * min_size:
        return BaiPerronResult(
            series_name=series_name,
            n_breakpoints=0,
            breakpoint_indices=[],
            breakpoint_cycles=[],
            method=method,
            penalty=penalty,
            interpretation=f"Series too short for breakpoint detection (need >= {2*min_size} observations)",
        )
    
    # Select algorithm
    if method.lower() == 'pelt':
        algo = rpt.Pelt(model='rbf', min_size=min_size, jump=1)
    elif method.lower() == 'binseg':
        if max_breakpoints is None:
            max_breakpoints = max(1, n // (2 * min_size))
        algo = rpt.Binseg(model='rbf', min_size=min_size, jump=1)
    elif method.lower() == 'bottomup':
        if max_breakpoints is None:
            max_breakpoints = max(1, n // (2 * min_size))
        algo = rpt.BottomUp(model='rbf', min_size=min_size, jump=1)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'pelt', 'binseg', or 'bottomup'")
    
    # Fit algorithm
    algo.fit(series_data.reshape(-1, 1))
    
    # Predict breakpoints
    if method.lower() == 'pelt':
        # PELT uses penalty parameter
        breakpoint_positions = algo.predict(pen=penalty)
    else:
        # Binseg and BottomUp use n_bkps
        breakpoint_positions = algo.predict(n_bkps=max_breakpoints)
    
    # Remove the final breakpoint (always equals len(series))
    if breakpoint_positions and breakpoint_positions[-1] == n:
        breakpoint_positions = breakpoint_positions[:-1]
    
    # Convert positions to indices
    breakpoint_indices = [int(pos) for pos in breakpoint_positions]
    
    # Convert indices to original cycle numbers
    breakpoint_cycles = [int(series_index[idx]) for idx in breakpoint_indices]
    
    # Generate interpretation
    n_breaks = len(breakpoint_indices)
    
    if n_breaks == 0:
        interpretation = (
            f"No structural breaks detected (penalty={penalty}). "
            f"Series appears to have stable dynamics throughout."
        )
    elif n_breaks == 1:
        interpretation = (
            f"One structural break detected at cycle {breakpoint_cycles[0]}. "
            f"This likely represents fault initiation (transition from healthy to degrading regime)."
        )
    else:
        interpretation = (
            f"{n_breaks} structural breaks detected at cycles {breakpoint_cycles}. "
            f"First breakpoint (cycle {breakpoint_cycles[0]}) likely indicates fault initiation. "
            f"Subsequent breakpoints may represent progressive degradation stages."
        )
    
    return BaiPerronResult(
        series_name=series_name,
        n_breakpoints=n_breaks,
        breakpoint_indices=breakpoint_indices,
        breakpoint_cycles=breakpoint_cycles,
        method=method,
        penalty=penalty,
        interpretation=interpretation,
    )


def analyze_breakpoints(
    df: pd.DataFrame,
    engine_id: int,
    sensor_cols: List[str],
    cycle_col: str = 'cycle',
    engine_col: str = 'engine_id',
    output_dir: Optional[Union[str, Path]] = None,
    cusum_significance: float = 0.05,
    chow_significance: float = 0.05,
    bai_perron_penalty: float = 3.0,
) -> Dict[str, any]:
    """
    Comprehensive breakpoint analysis for a single engine trajectory.
    
    Runs all three breakpoint detection methods:
    1. CUSUM test on ARIMA residuals (if available)
    2. Chow test at suspected breakpoint
    3. Bai-Perron multiple breakpoint detection
    
    Generates visual report showing all detected breakpoints overlaid on
    sensor trajectories.
    
    Parameters
    ----------
    df : pd.DataFrame
        Full dataset containing engine trajectories
    engine_id : int
        Specific engine ID to analyze
    sensor_cols : list of str
        Sensor column names to analyze
    cycle_col : str, default='cycle'
        Column name for time/cycle index
    engine_col : str, default='engine_id'
        Column name for engine ID
    output_dir : str or Path, optional
        Directory to save analysis plots and report
    cusum_significance : float, default=0.05
        Significance level for CUSUM test
    chow_significance : float, default=0.05
        Significance level for Chow test
    bai_perron_penalty : float, default=3.0
        Penalty parameter for Bai-Perron detection
    
    Returns
    -------
    dict
        Dictionary containing all breakpoint detection results
    
    Examples
    --------
    >>> from src.evaluation.structural_breaks import analyze_breakpoints
    >>> 
    >>> # Analyze breakpoints for engine 1
    >>> sensor_cols = [c for c in df.columns if c.startswith('sensor_')]
    >>> results = analyze_breakpoints(
    ...     df,
    ...     engine_id=1,
    ...     sensor_cols=sensor_cols,
    ...     output_dir='experiments/breakpoint_analysis/engine_1'
    ... )
    >>> 
    >>> # Get fault initiation cycle
    >>> if results['bai_perron']['sensor_2'].n_breakpoints > 0:
    ...     fault_cycle = results['bai_perron']['sensor_2'].breakpoint_cycles[0]
    ...     print(f"Engine 1 fault initiated at cycle {fault_cycle}")
    """
    # Filter to specific engine
    engine_df = df[df[engine_col] == engine_id].copy()
    engine_df = engine_df.sort_values(cycle_col).reset_index(drop=True)
    
    n_cycles = len(engine_df)
    
    if n_cycles < 20:
        return {
            'engine_id': engine_id,
            'n_cycles': n_cycles,
            'error': 'Insufficient data (need >= 20 cycles)',
        }
    
    # Create output directory
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'engine_id': engine_id,
        'n_cycles': n_cycles,
        'cusum': {},
        'chow': {},
        'bai_perron': {},
        'consensus_breakpoints': [],
    }
    
    # Run Bai-Perron for each sensor (primary method)
    for sensor in sensor_cols:
        if sensor not in engine_df.columns:
            continue
        
        series = engine_df.set_index(cycle_col)[sensor]
        
        bp_result = detect_multiple_breakpoints(
            series,
            method='pelt',
            penalty=bai_perron_penalty,
            min_size=5,
        )
        results['bai_perron'][sensor] = bp_result
    
    # Find consensus breakpoints (appear in multiple sensors)
    all_breakpoints = []
    for sensor, bp_result in results['bai_perron'].items():
        all_breakpoints.extend(bp_result.breakpoint_cycles)
    
    if all_breakpoints:
        # Count frequency of each breakpoint (within ±3 cycles)
        unique_breakpoints = []
        for bp in sorted(set(all_breakpoints)):
            # Check if already have a nearby breakpoint
            is_duplicate = False
            for ubp in unique_breakpoints:
                if abs(bp - ubp) <= 3:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_breakpoints.append(bp)
        
        # Count how many sensors detected each breakpoint
        consensus = []
        for ubp in unique_breakpoints:
            count = sum(
                1 for sensor, bp_result in results['bai_perron'].items()
                if any(abs(bc - ubp) <= 3 for bc in bp_result.breakpoint_cycles)
            )
            if count >= max(2, len(sensor_cols) // 3):  # At least 2 sensors or 1/3 of sensors
                consensus.append((ubp, count))
        
        results['consensus_breakpoints'] = sorted(consensus, key=lambda x: x[0])
    
    # Run Chow test at first consensus breakpoint (if exists)
    if results['consensus_breakpoints']:
        suspected_breakpoint_cycle = results['consensus_breakpoints'][0][0]
        suspected_breakpoint_idx = int(engine_df[engine_df[cycle_col] == suspected_breakpoint_cycle].index[0])
        
        for sensor in sensor_cols:
            if sensor not in engine_df.columns:
                continue
            
            series = engine_df[sensor]
            
            chow_result = chow_test(
                series,
                breakpoint_index=suspected_breakpoint_idx,
                significance_level=chow_significance,
            )
            results['chow'][sensor] = chow_result
    
    # Generate visualization
    if output_dir:
        n_sensors = len(sensor_cols)
        n_cols = min(3, n_sensors)
        n_rows = (n_sensors + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
        if n_sensors == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        fig.suptitle(f'Structural Break Analysis - Engine {engine_id}', 
                     fontsize=16, fontweight='bold')
        
        for idx, sensor in enumerate(sensor_cols):
            if sensor not in engine_df.columns:
                continue
            
            ax = axes[idx]
            
            # Plot sensor trajectory
            cycles = engine_df[cycle_col].values
            values = engine_df[sensor].values
            ax.plot(cycles, values, 'b-', linewidth=1, alpha=0.7, label='Sensor value')
            
            # Overlay Bai-Perron breakpoints
            if sensor in results['bai_perron']:
                bp_result = results['bai_perron'][sensor]
                for bp_cycle in bp_result.breakpoint_cycles:
                    ax.axvline(bp_cycle, color='red', linestyle='--', 
                              linewidth=2, alpha=0.7, label='Breakpoint')
            
            # Overlay consensus breakpoints
            for bp_cycle, count in results['consensus_breakpoints']:
                ax.axvline(bp_cycle, color='green', linestyle='-', 
                          linewidth=3, alpha=0.5)
                ax.text(bp_cycle, ax.get_ylim()[1]*0.95, f'{count} sensors',
                       rotation=90, verticalalignment='top', fontsize=8)
            
            ax.set_title(f'{sensor}\n{results["bai_perron"].get(sensor, BaiPerronResult("", 0, [], [], "", 0, "")).n_breakpoints} breakpoints detected',
                        fontsize=10)
            ax.set_xlabel('Cycle')
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)
            
            # Remove duplicate labels
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            if by_label:
                ax.legend(by_label.values(), by_label.keys(), fontsize=8)
        
        # Hide unused subplots
        for idx in range(n_sensors, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'breakpoint_analysis_engine_{engine_id}.png', 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        # Generate markdown report
        report_path = output_dir / f'breakpoint_report_engine_{engine_id}.md'
        with open(report_path, 'w') as f:
            f.write(f"# Structural Break Analysis Report\n\n")
            f.write(f"**Engine ID**: {engine_id}\n")
            f.write(f"**Total Cycles**: {n_cycles}\n")
            f.write(f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Consensus breakpoints
            f.write("## Consensus Breakpoints\n\n")
            if results['consensus_breakpoints']:
                f.write("Breakpoints detected by multiple sensors (high confidence):\n\n")
                for bp_cycle, count in results['consensus_breakpoints']:
                    f.write(f"- **Cycle {bp_cycle}**: Detected by {count}/{len(sensor_cols)} sensors\n")
                
                f.write(f"\n**Likely Fault Initiation Cycle**: {results['consensus_breakpoints'][0][0]}\n\n")
            else:
                f.write("No consensus breakpoints detected across sensors.\n\n")
            
            # Bai-Perron results per sensor
            f.write("## Bai-Perron Detection Results\n\n")
            f.write("| Sensor | Breakpoints | Cycles |\n")
            f.write("|--------|-------------|--------|\n")
            for sensor, bp_result in results['bai_perron'].items():
                cycles_str = ', '.join(map(str, bp_result.breakpoint_cycles)) if bp_result.breakpoint_cycles else 'None'
                f.write(f"| {sensor} | {bp_result.n_breakpoints} | {cycles_str} |\n")
            
            # Chow test results (if available)
            if results['chow']:
                f.write("\n## Chow Test Validation\n\n")
                f.write(f"Testing breakpoint at cycle {results['consensus_breakpoints'][0][0]}:\n\n")
                f.write("| Sensor | F-statistic | P-value | Confirmed |\n")
                f.write("|--------|-------------|---------|----------|\n")
                for sensor, chow_result in results['chow'].items():
                    confirmed = "✓" if chow_result.has_structural_break else "✗"
                    f.write(f"| {sensor} | {chow_result.f_statistic:.2f} | "
                           f"{chow_result.p_value:.4f} | {confirmed} |\n")
            
            f.write("\n## Interpretation\n\n")
            if results['consensus_breakpoints']:
                first_bp = results['consensus_breakpoints'][0][0]
                f.write(f"The engine likely transitioned from healthy to degrading regime at **cycle {first_bp}**.\n")
                f.write(f"This represents the fault initiation point.\n\n")
                
                if len(results['consensus_breakpoints']) > 1:
                    f.write(f"Additional breakpoints at cycles {[bp for bp, _ in results['consensus_breakpoints'][1:]]} ")
                    f.write(f"suggest progressive degradation stages.\n\n")
                
                f.write(f"**Implications for modeling**:\n")
                f.write(f"- Use TAR/SETAR/STAR models with threshold at cycle ~{first_bp}\n")
                f.write(f"- Fit separate ARIMA models for pre-fault and post-fault regimes\n")
                f.write(f"- Consider regime-switching models for RUL prediction\n")
            else:
                f.write("No clear regime transitions detected. Engine may exhibit:\n")
                f.write("- Gradual degradation without distinct fault initiation\n")
                f.write("- Insufficient degradation signal in sensor data\n")
                f.write("- Noise masking true breakpoints (try adjusting penalty parameter)\n")
    
    return results
