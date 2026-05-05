"""
Residual Diagnostics for RUL Prediction Models.

Comprehensive residual analysis including:
1. Diagnostic plots (residuals vs fitted, histogram, Q-Q, time series)
2. Statistical tests (Ljung-Box, Jarque-Bera, Levene, ARCH-LM)
3. Markdown report generation with embedded plots

All analysis uses matplotlib for visualization (no seaborn dependency).

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import jarque_bera, levene
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# ──────────────────────────────────────────────────────────────────────────────
# Core residual computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """
    Compute residuals from predictions.
    
    Parameters
    ----------
    y_true : np.ndarray
        True values. Shape (n,).
    y_pred : np.ndarray
        Predicted values. Shape (n,).
    
    Returns
    -------
    np.ndarray
        Residuals (y_true - y_pred). Shape (n,).
    
    Examples
    --------
    >>> from src.evaluation.residual_analysis import compute_residuals
    >>> residuals = compute_residuals(y_true, y_pred)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have same shape. "
            f"Got {y_true.shape} and {y_pred.shape}"
        )
    
    return y_true - y_pred


# ──────────────────────────────────────────────────────────────────────────────
# Diagnostic plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = 'model',
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Create 2×2 residual diagnostic plots.
    
    Plots:
    1. Residuals vs predicted values (check heteroskedasticity)
    2. Histogram of residuals (check normality)
    3. Q-Q plot (check normality visually)
    4. Residuals over time (check autocorrelation)
    
    Parameters
    ----------
    y_true : np.ndarray
        True values. Shape (n,).
    y_pred : np.ndarray
        Predicted values. Shape (n,).
    model_name : str, default='model'
        Name of model for plot titles.
    save_path : str or Path, optional
        If provided, save figure to this path.
    
    Returns
    -------
    plt.Figure
        2×2 matplotlib figure with diagnostic plots.
    
    Examples
    --------
    >>> from src.evaluation.residual_analysis import plot_residual_diagnostics
    >>> 
    >>> fig = plot_residual_diagnostics(
    ...     y_true, y_pred,
    ...     model_name='LSTM',
    ...     save_path='experiments/residual_diagnostics.png'
    ... )
    >>> plt.show()
    """
    residuals = compute_residuals(y_true, y_pred)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # ──────────────────────────────────────────────────────────────────────────
    # Plot 1: Residuals vs Predicted (heteroskedasticity check)
    # ──────────────────────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.scatter(y_pred_arr, residuals, alpha=0.6, s=40, color='steelblue')
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    
    # Add LOWESS-like trend line (simple moving average)
    if len(residuals) > 50:
        sorted_idx = np.argsort(y_pred_arr)
        window = len(residuals) // 10
        y_sorted = residuals[sorted_idx]
        x_sorted = y_pred_arr[sorted_idx]
        trend = np.convolve(y_sorted, np.ones(window)/window, mode='valid')
        x_trend = x_sorted[window//2:window//2+len(trend)]
        ax.plot(x_trend, trend, color='orange', linewidth=2, label='Trend')
    
    ax.set_xlabel('Fitted Values', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title(f'1. Residuals vs Fitted\n({model_name})', fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Plot 2: Histogram of residuals (normality check)
    # ──────────────────────────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.hist(residuals, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    
    # Overlay normal distribution
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 100)
    ax.plot(x, len(residuals) * (residuals.max() - residuals.min()) / 30 *
            stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal PDF')
    
    ax.set_xlabel('Residuals', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_title(f'2. Histogram of Residuals\n({model_name})', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    
    # ──────────────────────────────────────────────────────────────────────────
    # Plot 3: Q-Q plot (normality visual check)
    # ──────────────────────────────────────────────────────────────────────────
    ax = axes[1, 0]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title(f'3. Q-Q Plot\n({model_name})', fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3)
    
    # ──────────────────────────────────────────────────────────────────────────
    # Plot 4: Residuals over time (autocorrelation check)
    # ──────────────────────────────────────────────────────────────────────────
    ax = axes[1, 1]
    ax.plot(range(len(residuals)), residuals, color='steelblue', linewidth=1.5, alpha=0.7)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    
    # Add confidence band (±2σ)
    sigma = residuals.std()
    ax.fill_between(range(len(residuals)), -2*sigma, 2*sigma, alpha=0.2, color='green')
    
    ax.set_xlabel('Time Index', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title(f'4. Residuals Over Time\n({model_name})', fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3)
    
    # Overall title
    fig.suptitle('Residual Diagnostics', fontsize=13, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Statistical tests for residual assumptions
# ──────────────────────────────────────────────────────────────────────────────

def check_residual_assumptions(
    residuals: np.ndarray,
    significance: float = 0.05,
) -> dict:
    """
    Run battery of residual assumption tests.
    
    Tests:
    1. Ljung-Box: Autocorrelation (H0: no autocorrelation)
    2. Jarque-Bera: Normality (H0: normal distribution)
    3. Levene: Homoskedasticity (H0: constant variance)
    4. ARCH-LM: ARCH effects (conditional heteroskedasticity)
    
    Parameters
    ----------
    residuals : np.ndarray
        Residual values. Shape (n,).
    significance : float, default=0.05
        Significance level for hypothesis tests.
    
    Returns
    -------
    dict
        Keys: test name (lowercase). Values: {
            'statistic': float,
            'pvalue': float,
            'passed': bool,  (True if fail to reject H0 at significance level)
            'interpretation': str
        }
    
    Examples
    --------
    >>> from src.evaluation.residual_analysis import (
    ...     compute_residuals, check_residual_assumptions
    ... )
    >>> 
    >>> residuals = compute_residuals(y_true, y_pred)
    >>> results = check_residual_assumptions(residuals, significance=0.05)
    >>> 
    >>> for test_name, result in results.items():
    ...     status = "✓" if result['passed'] else "✗"
    ...     print(f"{status} {test_name}: p={result['pvalue']:.4f}")
    """
    residuals = np.asarray(residuals, dtype=float)
    
    results = {}
    
    # ──────────────────────────────────────────────────────────────────────────
    # 1. Ljung-Box test (autocorrelation)
    # ──────────────────────────────────────────────────────────────────────────
    try:
        # Test at lag 10
        lb_result = acorr_ljungbox(residuals, lags=[10], return_df=True)
        if not lb_result.empty:
            lb_stat = lb_result['lb_stat'].values[0]
            lb_pval = lb_result['lb_pvalue'].values[0]
        else:
            lb_stat, lb_pval = np.nan, np.nan
        
        results['ljung_box'] = {
            'statistic': float(lb_stat),
            'pvalue': float(lb_pval),
            'passed': lb_pval > significance,
            'interpretation': (
                'No significant autocorrelation (good)' if lb_pval > significance
                else 'Autocorrelation detected (violates assumption)'
            )
        }
    except Exception as e:
        results['ljung_box'] = {
            'statistic': np.nan, 'pvalue': np.nan, 'passed': None,
            'interpretation': f'Error: {str(e)}'
        }
    
    # ──────────────────────────────────────────────────────────────────────────
    # 2. Jarque-Bera test (normality)
    # ──────────────────────────────────────────────────────────────────────────
    try:
        jb_stat, jb_pval = jarque_bera(residuals)
        results['jarque_bera'] = {
            'statistic': float(jb_stat),
            'pvalue': float(jb_pval),
            'passed': jb_pval > significance,
            'interpretation': (
                'Residuals appear normal (good)' if jb_pval > significance
                else 'Non-normality detected (residuals not normal)'
            )
        }
    except Exception as e:
        results['jarque_bera'] = {
            'statistic': np.nan, 'pvalue': np.nan, 'passed': None,
            'interpretation': f'Error: {str(e)}'
        }
    
    # ──────────────────────────────────────────────────────────────────────────
    # 3. Levene test (homoskedasticity)
    # ──────────────────────────────────────────────────────────────────────────
    try:
        # Split residuals into two groups
        split_idx = len(residuals) // 2
        group1 = residuals[:split_idx]
        group2 = residuals[split_idx:]
        
        levene_stat, levene_pval = levene(group1, group2)
        results['levene'] = {
            'statistic': float(levene_stat),
            'pvalue': float(levene_pval),
            'passed': levene_pval > significance,
            'interpretation': (
                'Constant variance (homoskedastic, good)' if levene_pval > significance
                else 'Variance not constant (heteroskedastic)'
            )
        }
    except Exception as e:
        results['levene'] = {
            'statistic': np.nan, 'pvalue': np.nan, 'passed': None,
            'interpretation': f'Error: {str(e)}'
        }
    
    # ──────────────────────────────────────────────────────────────────────────
    # 4. ARCH-LM test (ARCH effects / conditional heteroskedasticity)
    # ──────────────────────────────────────────────────────────────────────────
    try:
        from statsmodels.stats.diagnostic import het_arch
        
        # ARCH-LM with lag 5
        lm_stat, lm_pval = het_arch(residuals, nlags=5)[0], het_arch(residuals, nlags=5)[1]
        results['arch_lm'] = {
            'statistic': float(lm_stat),
            'pvalue': float(lm_pval),
            'passed': lm_pval > significance,
            'interpretation': (
                'No ARCH effects (good)' if lm_pval > significance
                else 'ARCH effects detected (conditional heteroskedasticity)'
            )
        }
    except Exception as e:
        results['arch_lm'] = {
            'statistic': np.nan, 'pvalue': np.nan, 'passed': None,
            'interpretation': f'Error: {str(e)}'
        }
    
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Report generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_residual_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = 'model',
    output_dir: Union[str, Path] = 'experiments',
) -> Path:
    """
    Generate comprehensive residual analysis report (Markdown + plots).
    
    Creates:
    1. Diagnostic plots saved to PNG
    2. Markdown report with test results and interpretation
    
    Parameters
    ----------
    y_true : np.ndarray
        True values.
    y_pred : np.ndarray
        Predicted values.
    model_name : str, default='model'
        Name of model for report title.
    output_dir : str or Path, default='experiments'
        Directory to save report and plots.
    
    Returns
    -------
    Path
        Path to generated markdown report.
    
    Examples
    --------
    >>> from src.evaluation.residual_analysis import generate_residual_report
    >>> 
    >>> report_path = generate_residual_report(
    ...     y_true, y_pred,
    ...     model_name='LSTM_FD001',
    ...     output_dir='experiments/part3_models'
    ... )
    >>> print(f"Report saved to: {report_path}")
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute residuals and test results
    residuals = compute_residuals(y_true, y_pred)
    test_results = check_residual_assumptions(residuals, significance=0.05)
    
    # Generate plots
    plot_path = output_dir / f"residual_diagnostics_{model_name}.png"
    fig = plot_residual_diagnostics(y_true, y_pred, model_name=model_name, save_path=plot_path)
    plt.close(fig)
    
    # Generate markdown report
    report_path = output_dir / f"residual_report_{model_name}.md"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        # Header
        f.write(f"# Residual Analysis Report\n\n")
        f.write(f"**Model:** {model_name}\n\n")
        f.write(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Summary statistics
        f.write("## Summary Statistics\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Number of samples | {len(residuals)} |\n")
        f.write(f"| Mean residual | {residuals.mean():.6f} |\n")
        f.write(f"| Std deviation | {residuals.std():.6f} |\n")
        f.write(f"| Min residual | {residuals.min():.6f} |\n")
        f.write(f"| Max residual | {residuals.max():.6f} |\n")
        f.write(f"| 25th percentile | {np.percentile(residuals, 25):.6f} |\n")
        f.write(f"| Median | {np.percentile(residuals, 50):.6f} |\n")
        f.write(f"| 75th percentile | {np.percentile(residuals, 75):.6f} |\n\n")
        
        # Diagnostic plots
        f.write("## Diagnostic Plots\n\n")
        f.write(f"![Residual Diagnostics]({plot_path.name})\n\n")
        
        # Test results
        f.write("## Assumption Tests\n\n")
        f.write(
            "Below are statistical tests for residual assumptions. "
            "✓ indicates assumption is satisfied, ✗ indicates violation.\n\n"
        )
        
        for test_name, result in test_results.items():
            if result['passed'] is None:
                status_icon = "⚠"
            elif result['passed']:
                status_icon = "✓"
            else:
                status_icon = "✗"
            
            f.write(f"### {status_icon} {test_name.replace('_', ' ').title()}\n\n")
            f.write(f"- **Statistic:** {result['statistic']:.6f}\n")
            f.write(f"- **P-value:** {result['pvalue']:.6f}\n")
            f.write(f"- **Interpretation:** {result['interpretation']}\n\n")
        
        # Interpretation
        f.write("## Interpretation\n\n")
        n_passed = sum(1 for r in test_results.values() if r['passed'] is True)
        n_total = sum(1 for r in test_results.values() if r['passed'] is not None)
        
        if n_passed == n_total:
            f.write(
                "✓ **All assumptions satisfied.** Residuals meet the requirements for "
                "classical regression and time series models.\n\n"
            )
        elif n_passed >= n_total * 0.75:
            f.write(
                "⚠ **Most assumptions satisfied.** Minor violations detected; "
                "model predictions may still be valid but should be interpreted with caution.\n\n"
            )
        else:
            f.write(
                "✗ **Multiple assumption violations detected.** "
                "Consider model refinement or alternative approaches.\n\n"
            )
        
        # Footer
        f.write(f"---\n")
        f.write(f"Report generated by Turbofan RUL Forecasting Pipeline\n")
    
    return report_path
