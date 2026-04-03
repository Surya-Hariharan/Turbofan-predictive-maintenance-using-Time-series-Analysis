"""
Stationarity Testing Module for Time Series Analysis

Implements comprehensive stationarity battery required for ARIMA/SARIMA modeling:
- ADF (Augmented Dickey-Fuller) test
- KPSS (Kwiatkowski-Phillips-Schmidt-Shin) test  
- Phillips-Perron test

All tests integrated into production pipeline for automated preprocessing diagnostics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch.unitroot import PhillipsPerron
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings('ignore', category=RuntimeWarning)


@dataclass
class StationarityResult:
    """Results from a single stationarity test."""
    series_name: str
    test_statistic: float
    p_value: float
    critical_values: dict[str, float]
    is_stationary: bool
    test_type: Literal['ADF', 'KPSS', 'Phillips-Perron']


class StationarityTester:
    """
    Comprehensive stationarity testing battery for time series.
    
    Implements three complementary tests to diagnose non-stationarity:
    - ADF: H0 = unit root (non-stationary), reject if p < 0.05
    - KPSS: H0 = stationary, reject if p < 0.05  
    - Phillips-Perron: H0 = unit root, robust to heteroskedasticity
    
    Decision logic:
        ADF reject + KPSS not reject → STATIONARY (d=0)
        ADF not reject + KPSS reject → NON-STATIONARY (d=1)
        Both reject → FRACTIONALLY INTEGRATED or STRUCTURAL BREAK
        Neither reject → INSUFFICIENT DATA
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize stationarity tester.
        
        Args:
            significance_level: Threshold for statistical significance (default: 0.05)
        """
        self.significance_level = significance_level
    
    def run_adf_test(
        self,
        series: pd.Series | np.ndarray,
        regression: str = 'ct',
        autolag: str = 'AIC',
        maxlag: int | None = None,
    ) -> StationarityResult:
        """
        Augmented Dickey-Fuller test for unit root.
        
        H0: Series has a unit root (non-stationary)
        H1: Series is stationary
        
        Reject H0 if p < significance_level → series is stationary
        
        Args:
            series: Time series data
            regression: Deterministic terms to include:
                'c' = constant only
                'ct' = constant + trend (recommended for degrading sensors)
                'ctt' = constant + linear + quadratic trend
                'n' = no deterministic terms
            autolag: Method for automatic lag selection ('AIC', 'BIC', 't-stat', None)
            maxlag: Maximum lag order to consider
        
        Returns:
            StationarityResult with test statistics and decision
        """
        if isinstance(series, pd.Series):
            series_name = series.name or "unknown"
            series = series.dropna().values
        else:
            series_name = "array"
            series = series[~np.isnan(series)]
        
        adf_result = adfuller(
            series,
            maxlag=maxlag,
            regression=regression,
            autolag=autolag,
        )
        
        test_stat = adf_result[0]
        p_value = adf_result[1]
        critical_vals = adf_result[4]
        
        # ADF: reject H0 (unit root) if p < significance → stationary
        is_stationary = p_value < self.significance_level
        
        return StationarityResult(
            series_name=series_name,
            test_statistic=test_stat,
            p_value=p_value,
            critical_values=critical_vals,
            is_stationary=is_stationary,
            test_type='ADF',
        )
    
    def run_kpss_test(
        self,
        series: pd.Series | np.ndarray,
        regression: str = 'ct',
        nlags: str | int = 'auto',
    ) -> StationarityResult:
        """
        KPSS test for stationarity (opposite null from ADF).
        
        H0: Series is stationary
        H1: Series has a unit root (non-stationary)
        
        Reject H0 if p < significance_level → series is NON-stationary
        
        Args:
            series: Time series data
            regression: Deterministic terms:
                'c' = constant (level stationarity)
                'ct' = constant + trend (trend stationarity)
            nlags: Number of lags for Newey-West correction:
                'auto' = automatic selection (recommended)
                integer = specific number of lags
        
        Returns:
            StationarityResult with test statistics and decision
        """
        if isinstance(series, pd.Series):
            series_name = series.name or "unknown"
            series = series.dropna().values
        else:
            series_name = "array"
            series = series[~np.isnan(series)]
        
        kpss_result = kpss(series, regression=regression, nlags=nlags)
        
        test_stat = kpss_result[0]
        p_value = kpss_result[1]
        critical_vals = kpss_result[3]
        
        # KPSS: reject H0 (stationary) if p < significance → NON-stationary
        # Invert logic: stationary if we DON'T reject H0
        is_stationary = p_value >= self.significance_level
        
        return StationarityResult(
            series_name=series_name,
            test_statistic=test_stat,
            p_value=p_value,
            critical_values=critical_vals,
            is_stationary=is_stationary,
            test_type='KPSS',
        )
    
    def run_phillips_perron_test(
        self,
        series: pd.Series | np.ndarray,
        lags: int | None = None,
        trend: str = 'ct',
    ) -> StationarityResult:
        """
        Phillips-Perron test for unit root (robust to heteroskedasticity).
        
        Preferred over ADF when ARCH effects present in residuals.
        H0: Series has a unit root (non-stationary)
        
        Args:
            series: Time series data
            lags: Number of lags for Newey-West adjustment (None = automatic)
            trend: Deterministic terms ('c', 'ct', 'ctt', 'n')
        
        Returns:
            StationarityResult with test statistics and decision
        """
        if isinstance(series, pd.Series):
            series_name = series.name or "unknown"
            series = series.dropna().values
        else:
            series_name = "array"
            series = series[~np.isnan(series)]
        
        pp = PhillipsPerron(series, lags=lags, trend=trend)
        
        test_stat = pp.stat
        p_value = pp.pvalue
        critical_vals = pp.critical_values
        
        # PP: reject H0 (unit root) if p < significance → stationary
        is_stationary = p_value < self.significance_level
        
        return StationarityResult(
            series_name=series_name,
            test_statistic=test_stat,
            p_value=p_value,
            critical_values=critical_vals,
            is_stationary=is_stationary,
            test_type='Phillips-Perron',
        )


def test_all_sensors(
    df: pd.DataFrame,
    sensor_cols: list[str],
    significance_level: float = 0.05,
) -> pd.DataFrame:
    """
    Run complete stationarity battery on all sensor columns.
    
    Tests each sensor with ADF, KPSS, and Phillips-Perron tests.
    Applies decision logic to determine differencing requirement.
    
    Decision logic:
        needs_differencing = (adf_p > 0.05) OR (kpss_p < 0.05)
        suggested_d = 1 if needs_differencing else 0
    
    Args:
        df: DataFrame containing sensor columns
        sensor_cols: List of sensor column names to test
        significance_level: Significance threshold (default: 0.05)
    
    Returns:
        DataFrame with columns:
            - sensor: sensor name
            - adf_statistic: ADF test statistic
            - adf_pvalue: ADF p-value
            - kpss_statistic: KPSS test statistic  
            - kpss_pvalue: KPSS p-value
            - pp_statistic: Phillips-Perron test statistic
            - pp_pvalue: Phillips-Perron p-value
            - adf_is_stationary: ADF decision
            - kpss_is_stationary: KPSS decision
            - pp_is_stationary: PP decision
            - needs_differencing: Final recommendation (d=1 if True)
            - suggested_d: 0 or 1
    """
    tester = StationarityTester(significance_level=significance_level)
    results = []
    
    for sensor in sensor_cols:
        if sensor not in df.columns:
            continue
        
        series = df[sensor].dropna()
        
        if len(series) < 20:
            # Skip series with insufficient data
            continue
        
        # Run all three tests
        adf_result = tester.run_adf_test(series)
        kpss_result = tester.run_kpss_test(series)
        pp_result = tester.run_phillips_perron_test(series)
        
        # Decision logic: needs differencing if ADF suggests unit root OR KPSS rejects stationarity
        needs_diff = (adf_result.p_value > significance_level) or (
            kpss_result.p_value < significance_level
        )
        suggested_d = 1 if needs_diff else 0
        
        results.append({
            'sensor': sensor,
            'adf_statistic': adf_result.test_statistic,
            'adf_pvalue': adf_result.p_value,
            'kpss_statistic': kpss_result.test_statistic,
            'kpss_pvalue': kpss_result.p_value,
            'pp_statistic': pp_result.test_statistic,
            'pp_pvalue': pp_result.p_value,
            'adf_is_stationary': adf_result.is_stationary,
            'kpss_is_stationary': kpss_result.is_stationary,
            'pp_is_stationary': pp_result.is_stationary,
            'needs_differencing': needs_diff,
            'suggested_d': suggested_d,
        })
    
    return pd.DataFrame(results)


def generate_stationarity_report(
    test_results: pd.DataFrame,
    output_dir: str | Path,
    dataset_name: str = "CMAPSS",
    create_plots: bool = False,
) -> None:
    """
    Generate comprehensive stationarity report with summary tables and visualizations.
    
    Creates:
    1. CSV file with full test results
    2. Markdown report with interpretation
    3. (Optional) Visualization plots
    
    Args:
        test_results: DataFrame from test_all_sensors()
        output_dir: Directory to save report files
        dataset_name: Name of dataset for report title
        create_plots: If True, generate visualization plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save CSV
    csv_path = output_dir / f"stationarity_tests_{dataset_name}.csv"
    test_results.to_csv(csv_path, index=False)
    
    # Generate markdown report
    md_path = output_dir / f"stationarity_report_{dataset_name}.md"
    
    with open(md_path, 'w') as f:
        f.write(f"# Stationarity Analysis Report - {dataset_name}\n\n")
        
        # Summary statistics
        total_sensors = len(test_results)
        needs_diff_count = test_results['needs_differencing'].sum()
        
        f.write("## Summary\n\n")
        f.write(f"- **Total sensors tested:** {total_sensors}\n")
        f.write(f"- **Sensors requiring differencing (d=1):** {needs_diff_count} ({needs_diff_count/total_sensors*100:.1f}%)\n")
        f.write(f"- **Stationary sensors (d=0):** {total_sensors - needs_diff_count} ({(total_sensors-needs_diff_count)/total_sensors*100:.1f}%)\n\n")
        
        # Decision logic explanation
        f.write("## Decision Logic\n\n")
        f.write("```\n")
        f.write("needs_differencing = (adf_p > 0.05) OR (kpss_p < 0.05)\n")
        f.write("suggested_d = 1 if needs_differencing else 0\n")
        f.write("```\n\n")
        
        # Test interpretations
        f.write("## Test Interpretations\n\n")
        f.write("| Test | H0 (Null Hypothesis) | Reject H0 if | Interpretation |\n")
        f.write("|------|---------------------|--------------|----------------|\n")
        f.write("| **ADF** | Unit root present (non-stationary) | p < 0.05 | Series is stationary |\n")
        f.write("| **KPSS** | Series is stationary | p < 0.05 | Series is non-stationary |\n")
        f.write("| **Phillips-Perron** | Unit root present | p < 0.05 | Series is stationary |\n\n")
        
        # Results table
        f.write("## Test Results\n\n")
        f.write("| Sensor | ADF p-value | KPSS p-value | PP p-value | Needs Differencing | Suggested d |\n")
        f.write("|--------|-------------|--------------|------------|-------------------|-------------|\n")
        
        for _, row in test_results.iterrows():
            f.write(
                f"| {row['sensor']} | "
                f"{row['adf_pvalue']:.4f} | "
                f"{row['kpss_pvalue']:.4f} | "
                f"{row['pp_pvalue']:.4f} | "
                f"{'Yes' if row['needs_differencing'] else 'No'} | "
                f"{row['suggested_d']} |\n"
            )
        
        f.write("\n## Sensors Requiring Differencing\n\n")
        non_stationary = test_results[test_results['needs_differencing']]
        if len(non_stationary) > 0:
            for sensor in non_stationary['sensor']:
                f.write(f"- `{sensor}`\n")
        else:
            f.write("*All sensors are stationary.*\n")
        
        f.write(f"\n---\n*Report generated from {csv_path.name}*\n")
    
    print(f"✓ Stationarity report saved:")
    print(f"  CSV: {csv_path}")
    print(f"  Report: {md_path}")
    
    # Optional: create visualization
    if create_plots and len(test_results) > 0:
        _create_stationarity_plots(test_results, output_dir, dataset_name)


def _create_stationarity_plots(
    test_results: pd.DataFrame,
    output_dir: Path,
    dataset_name: str,
) -> None:
    """Helper function to create stationarity visualization plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Stationarity Test Results - {dataset_name}', fontsize=16)
    
    # Plot 1: ADF p-values
    ax1 = axes[0, 0]
    test_results.plot.barh(
        x='sensor',
        y='adf_pvalue',
        ax=ax1,
        color=['red' if p > 0.05 else 'green' for p in test_results['adf_pvalue']],
        legend=False,
    )
    ax1.axvline(0.05, color='black', linestyle='--', linewidth=2, label='α = 0.05')
    ax1.set_xlabel('ADF p-value')
    ax1.set_title('ADF Test (H0: unit root)')
    ax1.legend()
    
    # Plot 2: KPSS p-values
    ax2 = axes[0, 1]
    test_results.plot.barh(
        x='sensor',
        y='kpss_pvalue',
        ax=ax2,
        color=['red' if p < 0.05 else 'green' for p in test_results['kpss_pvalue']],
        legend=False,
    )
    ax2.axvline(0.05, color='black', linestyle='--', linewidth=2, label='α = 0.05')
    ax2.set_xlabel('KPSS p-value')
    ax2.set_title('KPSS Test (H0: stationary)')
    ax2.legend()
    
    # Plot 3: Phillips-Perron p-values
    ax3 = axes[1, 0]
    test_results.plot.barh(
        x='sensor',
        y='pp_pvalue',
        ax=ax3,
        color=['red' if p > 0.05 else 'green' for p in test_results['pp_pvalue']],
        legend=False,
    )
    ax3.axvline(0.05, color='black', linestyle='--', linewidth=2, label='α = 0.05')
    ax3.set_xlabel('Phillips-Perron p-value')
    ax3.set_title('Phillips-Perron Test (H0: unit root)')
    ax3.legend()
    
    # Plot 4: Summary (needs differencing)
    ax4 = axes[1, 1]
    diff_counts = test_results['needs_differencing'].value_counts()
    diff_counts.index = ['Stationary (d=0)', 'Non-Stationary (d=1)']
    diff_counts.plot.pie(
        ax=ax4,
        autopct='%1.1f%%',
        colors=['green', 'red'],
        startangle=90,
    )
    ax4.set_ylabel('')
    ax4.set_title('Overall Stationarity Status')
    
    plt.tight_layout()
    plot_path = output_dir / f"stationarity_plots_{dataset_name}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Plot: {plot_path}")
