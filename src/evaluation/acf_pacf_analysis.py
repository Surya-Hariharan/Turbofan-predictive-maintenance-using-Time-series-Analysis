"""
ACF/PACF Analysis and Time Series Diagnostics Module.

Implements Part 2.3 of the TSA preprocessing specification:
- ACF/PACF plotting with ARIMA order suggestions
- Ljung-Box Q test for residual autocorrelation
- Periodogram/spectral analysis for seasonal period detection
- Comprehensive time series diagnostic reports

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox


@dataclass
class ACFPACFResult:
    """Results from ACF/PACF analysis."""
    series_name: str
    suggested_p: int
    suggested_q: int
    acf_cutoff_lag: Optional[int]
    pacf_cutoff_lag: Optional[int]
    interpretation: str
    acf_values: np.ndarray
    pacf_values: np.ndarray


@dataclass
class LjungBoxResult:
    """Results from Ljung-Box Q test."""
    series_name: str
    test_lags: List[int]
    lb_statistics: List[float]
    p_values: List[float]
    is_white_noise: bool
    interpretation: str


@dataclass
class PeriodogramResult:
    """Results from periodogram analysis."""
    series_name: str
    frequencies: np.ndarray
    power_spectrum: np.ndarray
    dominant_frequency: float
    suggested_seasonal_period: Optional[int]
    peak_power: float
    interpretation: str


def plot_acf_pacf(
    series: Union[pd.Series, np.ndarray],
    lags: int = 40,
    alpha: float = 0.05,
    return_values: bool = True,
    save_path: Optional[Union[str, Path]] = None,
) -> ACFPACFResult:
    """
    Plot ACF and PACF and suggest ARIMA(p,d,q) orders.
    
    Implements Part 2.3 ACF/PACF diagnostics for ARIMA parameter selection.
    
    ACF interpretation:
    - Sharp cutoff at lag q → MA(q) component
    - Exponential decay → AR component present
    
    PACF interpretation:
    - Sharp cutoff at lag p → AR(p) component
    - Exponential decay → MA component present
    
    Parameters
    ----------
    series : pd.Series or np.ndarray
        Time series to analyze (should be stationary or differenced)
    lags : int, default=40
        Number of lags to compute and plot
    alpha : float, default=0.05
        Significance level for confidence intervals
    return_values : bool, default=True
        If True, compute and return ACF/PACF arrays
    save_path : str or Path, optional
        If provided, save the plot to this path
    
    Returns
    -------
    ACFPACFResult
        Dataclass containing suggested orders, cutoff lags, and interpretation
    
    Examples
    --------
    >>> from src.evaluation.acf_pacf_analysis import plot_acf_pacf
    >>> result = plot_acf_pacf(
    ...     df['sensor_2'].diff().dropna(),
    ...     lags=40,
    ...     save_path='experiments/acf_pacf/sensor_2.png'
    ... )
    >>> print(f"Suggested ARIMA order: ({result.suggested_p}, d, {result.suggested_q})")
    """
    # Handle series name
    if isinstance(series, pd.Series):
        series_name = series.name if series.name else "series"
        series_data = series.dropna().values
    else:
        series_name = "array"
        series_data = series[~np.isnan(series)]
    
    # Check minimum length
    if len(series_data) < lags + 1:
        lags = len(series_data) - 1
    
    # Create figure with two subplots
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f'ACF/PACF Analysis: {series_name}', fontsize=14, fontweight='bold')
    
    # Plot ACF
    plot_acf(series_data, lags=lags, alpha=alpha, ax=axes[0], zero=False)
    axes[0].set_title('Autocorrelation Function (ACF)', fontsize=12)
    axes[0].set_xlabel('Lag')
    axes[0].set_ylabel('Correlation')
    axes[0].grid(True, alpha=0.3)
    
    # Plot PACF
    plot_pacf(series_data, lags=lags, alpha=alpha, ax=axes[1], zero=False, method='ywm')
    axes[1].set_title('Partial Autocorrelation Function (PACF)', fontsize=12)
    axes[1].set_xlabel('Lag')
    axes[1].set_ylabel('Correlation')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.close()
    
    # Compute ACF/PACF values for analysis
    from statsmodels.tsa.stattools import acf, pacf
    
    acf_vals = acf(series_data, nlags=lags, alpha=alpha, fft=False)
    pacf_vals = pacf(series_data, nlags=lags, alpha=alpha, method='ywm')
    
    # Extract confidence bounds (1.96 / sqrt(n) for 95% CI)
    conf_bound = 1.96 / np.sqrt(len(series_data))
    
    # Detect cutoff lag for ACF (suggests MA order q)
    acf_cutoff = None
    for lag in range(1, len(acf_vals)):
        if abs(acf_vals[lag]) < conf_bound:
            # Found first insignificant lag
            # Check if next 2-3 lags are also insignificant
            if lag < len(acf_vals) - 3:
                next_vals = acf_vals[lag:lag+3]
                if all(abs(v) < conf_bound for v in next_vals):
                    acf_cutoff = lag - 1  # Cutoff is at previous lag
                    break
    
    # Detect cutoff lag for PACF (suggests AR order p)
    pacf_cutoff = None
    for lag in range(1, len(pacf_vals)):
        if abs(pacf_vals[lag]) < conf_bound:
            # Check next 2-3 lags
            if lag < len(pacf_vals) - 3:
                next_vals = pacf_vals[lag:lag+3]
                if all(abs(v) < conf_bound for v in next_vals):
                    pacf_cutoff = lag - 1
                    break
    
    # Suggest ARIMA orders
    # MA order q from ACF cutoff
    suggested_q = min(acf_cutoff if acf_cutoff else 0, 5)  # Cap at 5
    
    # AR order p from PACF cutoff
    suggested_p = min(pacf_cutoff if pacf_cutoff else 0, 5)  # Cap at 5
    
    # Generate interpretation
    interpretations = []
    
    if acf_cutoff and acf_cutoff <= 3:
        interpretations.append(f"ACF cuts off at lag {acf_cutoff} → MA({acf_cutoff}) component")
    elif acf_cutoff is None or acf_cutoff > 10:
        # Check for exponential decay
        early_acf = acf_vals[1:min(6, len(acf_vals))]
        if len(early_acf) > 2 and early_acf[0] > 0.5 and all(early_acf[i] > early_acf[i+1] for i in range(len(early_acf)-1)):
            interpretations.append("ACF decays exponentially → AR component present")
        else:
            interpretations.append("ACF shows slow decay → possible non-stationarity or long memory")
    
    if pacf_cutoff and pacf_cutoff <= 3:
        interpretations.append(f"PACF cuts off at lag {pacf_cutoff} → AR({pacf_cutoff}) component")
    elif pacf_cutoff is None or pacf_cutoff > 10:
        # Check for exponential decay
        early_pacf = pacf_vals[1:min(6, len(pacf_vals))]
        if len(early_pacf) > 2 and early_pacf[0] > 0.5 and all(early_pacf[i] > early_pacf[i+1] for i in range(len(early_pacf)-1)):
            interpretations.append("PACF decays exponentially → MA component present")
    
    if not interpretations:
        interpretations.append("No clear AR or MA pattern detected")
    
    interpretation = "; ".join(interpretations)
    
    return ACFPACFResult(
        series_name=series_name,
        suggested_p=suggested_p,
        suggested_q=suggested_q,
        acf_cutoff_lag=acf_cutoff,
        pacf_cutoff_lag=pacf_cutoff,
        interpretation=interpretation,
        acf_values=acf_vals,
        pacf_values=pacf_vals,
    )


def ljung_box_test(
    residuals: Union[pd.Series, np.ndarray],
    lags: Optional[List[int]] = None,
    significance_level: float = 0.05,
) -> LjungBoxResult:
    """
    Ljung-Box Q test for residual autocorrelation.
    
    Implements Part 2.3 post-model residual diagnostics. Tests if residuals
    are white noise (no autocorrelation), which validates model adequacy.
    
    H0: Residuals are independently distributed (white noise)
    H1: Residuals exhibit serial correlation
    
    If p > 0.05: Residuals are white noise → model is adequate
    If p < 0.05: Residuals are autocorrelated → increase ARIMA p or q
    
    Parameters
    ----------
    residuals : pd.Series or np.ndarray
        Model residuals to test
    lags : list of int, optional
        Lag values to test. If None, uses [5, 10, 20]
    significance_level : float, default=0.05
        Significance level for hypothesis test
    
    Returns
    -------
    LjungBoxResult
        Dataclass containing test statistics, p-values, and interpretation
    
    Examples
    --------
    >>> from statsmodels.tsa.arima.model import ARIMA
    >>> from src.evaluation.acf_pacf_analysis import ljung_box_test
    >>> 
    >>> # Fit ARIMA model
    >>> model = ARIMA(series, order=(1,1,1)).fit()
    >>> residuals = model.resid
    >>> 
    >>> # Test residuals
    >>> result = ljung_box_test(residuals, lags=[5, 10, 20])
    >>> print(f"White noise: {result.is_white_noise}")
    >>> print(result.interpretation)
    """
    # Handle series name
    if isinstance(residuals, pd.Series):
        series_name = residuals.name if residuals.name else "residuals"
        resid_data = residuals.dropna().values
    else:
        series_name = "residuals"
        resid_data = residuals[~np.isnan(residuals)]
    
    # Default lags
    if lags is None:
        lags = [5, 10, 20]
    
    # Ensure lags don't exceed series length
    max_lag = len(resid_data) - 1
    lags = [lag for lag in lags if lag < max_lag]
    
    if not lags:
        # Series too short
        return LjungBoxResult(
            series_name=series_name,
            test_lags=[],
            lb_statistics=[],
            p_values=[],
            is_white_noise=False,
            interpretation="Series too short for Ljung-Box test",
        )
    
    # Run Ljung-Box test
    lb_result = acorr_ljungbox(resid_data, lags=lags, return_df=False)
    lb_stats = lb_result[0]  # Test statistics
    p_values = lb_result[1]   # P-values
    
    # Check if all p-values > significance level (white noise)
    is_white_noise = all(p > significance_level for p in p_values)
    
    # Generate interpretation
    if is_white_noise:
        interpretation = (
            f"All p-values > {significance_level}: residuals are white noise. "
            f"Model captures all autocorrelation structure (adequate fit)."
        )
    else:
        # Find first failing lag
        failing_lags = [lags[i] for i, p in enumerate(p_values) if p < significance_level]
        interpretation = (
            f"Significant autocorrelation at lags {failing_lags}: residuals NOT white noise. "
            f"Consider increasing ARIMA p or q, or check for structural breaks."
        )
    
    return LjungBoxResult(
        series_name=series_name,
        test_lags=lags,
        lb_statistics=lb_stats.tolist(),
        p_values=p_values.tolist(),
        is_white_noise=is_white_noise,
        interpretation=interpretation,
    )


def periodogram_analysis(
    series: Union[pd.Series, np.ndarray],
    sampling_frequency: float = 1.0,
    significance_threshold: float = 0.8,
    save_path: Optional[Union[str, Path]] = None,
) -> PeriodogramResult:
    """
    Periodogram/spectral analysis to detect seasonal periods.
    
    Implements Part 2.3 frequency domain analysis for SARIMA seasonal
    component (P,D,Q,s) where s is the seasonal period.
    
    Identifies dominant frequencies in the power spectrum and suggests
    seasonal period s for SARIMA models.
    
    Parameters
    ----------
    series : pd.Series or np.ndarray
        Time series to analyze
    sampling_frequency : float, default=1.0
        Sampling frequency (cycles per time unit). For cycle-based data, use 1.0.
    significance_threshold : float, default=0.8
        Power threshold (as fraction of max power) to identify dominant frequencies
    save_path : str or Path, optional
        If provided, save the periodogram plot to this path
    
    Returns
    -------
    PeriodogramResult
        Dataclass containing frequencies, power spectrum, and suggested seasonal period
    
    Examples
    --------
    >>> from src.evaluation.acf_pacf_analysis import periodogram_analysis
    >>> result = periodogram_analysis(
    ...     df['sensor_2'],
    ...     save_path='experiments/periodogram/sensor_2.png'
    ... )
    >>> if result.suggested_seasonal_period:
    ...     print(f"Seasonal period: {result.suggested_seasonal_period} cycles")
    ...     # Use in SARIMA(p,d,q)(P,D,Q,s)
    """
    # Handle series name
    if isinstance(series, pd.Series):
        series_name = series.name if series.name else "series"
        series_data = series.dropna().values
    else:
        series_name = "array"
        series_data = series[~np.isnan(series)]
    
    # Compute periodogram
    freqs, power = signal.periodogram(series_data, fs=sampling_frequency, scaling='spectrum')
    
    # Remove zero frequency (DC component)
    freqs = freqs[1:]
    power = power[1:]
    
    if len(power) == 0:
        return PeriodogramResult(
            series_name=series_name,
            frequencies=freqs,
            power_spectrum=power,
            dominant_frequency=0.0,
            suggested_seasonal_period=None,
            peak_power=0.0,
            interpretation="Series too short for periodogram analysis",
        )
    
    # Find dominant frequency (highest peak)
    peak_idx = np.argmax(power)
    dominant_freq = freqs[peak_idx]
    peak_power = power[peak_idx]
    
    # Convert frequency to period: period = 1 / frequency
    if dominant_freq > 0:
        suggested_period = int(round(1.0 / dominant_freq))
        
        # Validate period (should be reasonable)
        if suggested_period < 2 or suggested_period > len(series_data) // 3:
            suggested_period = None
            period_interpretation = "No clear seasonal pattern detected"
        else:
            period_interpretation = f"Dominant frequency: {dominant_freq:.4f} → Seasonal period: {suggested_period} cycles"
    else:
        suggested_period = None
        period_interpretation = "No dominant frequency detected"
    
    # Check if peak is significant
    if peak_power < significance_threshold * np.max(power):
        period_interpretation += " (weak signal, may not be significant)"
    
    # Create plot
    if save_path or True:  # Always generate plot data
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle(f'Spectral Analysis: {series_name}', fontsize=14, fontweight='bold')
        
        # Time domain
        axes[0].plot(series_data, linewidth=0.8)
        axes[0].set_title('Time Series', fontsize=12)
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('Value')
        axes[0].grid(True, alpha=0.3)
        
        # Frequency domain
        axes[1].semilogy(freqs, power, linewidth=1.5)
        axes[1].axvline(dominant_freq, color='red', linestyle='--', 
                       label=f'Dominant freq: {dominant_freq:.4f}')
        axes[1].set_title('Power Spectrum (Periodogram)', fontsize=12)
        axes[1].set_xlabel('Frequency (cycles/sample)')
        axes[1].set_ylabel('Power')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.close()
    
    return PeriodogramResult(
        series_name=series_name,
        frequencies=freqs,
        power_spectrum=power,
        dominant_frequency=dominant_freq,
        suggested_seasonal_period=suggested_period,
        peak_power=peak_power,
        interpretation=period_interpretation,
    )


def analyze_time_series(
    series: Union[pd.Series, np.ndarray],
    name: str = "series",
    output_dir: Optional[Union[str, Path]] = None,
    include_stationarity: bool = True,
    include_acf_pacf: bool = True,
    include_periodogram: bool = True,
    stationarity_results: Optional[pd.DataFrame] = None,
) -> Dict[str, any]:
    """
    Comprehensive time series diagnostic report.
    
    Runs all Phase 2 and Phase 3 diagnostics and generates a unified report:
    - Stationarity tests (ADF, KPSS, PP)
    - ACF/PACF analysis
    - Periodogram analysis
    - Model order suggestions
    
    Parameters
    ----------
    series : pd.Series or np.ndarray
        Time series to analyze
    name : str, default="series"
        Series name for reporting
    output_dir : str or Path, optional
        Directory to save diagnostic plots and report
    include_stationarity : bool, default=True
        Run stationarity tests
    include_acf_pacf : bool, default=True
        Run ACF/PACF analysis
    include_periodogram : bool, default=True
        Run periodogram analysis
    stationarity_results : pd.DataFrame, optional
        Pre-computed stationarity results (to avoid re-running)
    
    Returns
    -------
    dict
        Dictionary containing all diagnostic results and suggested model orders
    
    Examples
    --------
    >>> from src.evaluation.acf_pacf_analysis import analyze_time_series
    >>> 
    >>> # Comprehensive analysis of one sensor
    >>> results = analyze_time_series(
    ...     df['sensor_2'],
    ...     name='sensor_2',
    ...     output_dir='experiments/diagnostics/sensor_2'
    ... )
    >>> 
    >>> # Print model suggestions
    >>> print(f"Suggested ARIMA order: ({results['suggested_p']}, "
    ...       f"{results['suggested_d']}, {results['suggested_q']})")
    >>> if results['suggested_seasonal_period']:
    ...     print(f"Seasonal period: {results['suggested_seasonal_period']}")
    """
    # Ensure series has a name
    if isinstance(series, pd.Series):
        if not series.name:
            series.name = name
    
    # Create output directory
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'series_name': name,
        'series_length': len(series),
        'series_mean': np.nanmean(series),
        'series_std': np.nanstd(series),
    }
    
    # 1. Stationarity tests
    if include_stationarity:
        if stationarity_results is None:
            # Run stationarity tests using analysis module functions
            from src.analysis.stationarity import run_adf_test, run_kpss_test, run_phillips_perron_test
            
            adf = run_adf_test(series)
            kpss = run_kpss_test(series)
            pp = run_phillips_perron_test(series)
            
            # Extract p-values from dictionaries
            results['adf_pvalue'] = adf.get('pval', np.nan)
            results['kpss_pvalue'] = kpss.get('pval', np.nan)
            results['pp_pvalue'] = pp.get('pval', np.nan)
            
            # Determine stationarity: ADF reject_h0 (p < 0.05) and NOT KPSS reject_h0
            adf_stationary = adf.get('reject_h0', False)
            kpss_stationary = not kpss.get('reject_h0', True)  # KPSS: reject means non-stationary
            results['is_stationary'] = adf_stationary and kpss_stationary
            results['suggested_d'] = 0 if results['is_stationary'] else 1
        else:
            # Use pre-computed results
            row = stationarity_results[stationarity_results['sensor'] == name]
            if not row.empty:
                row = row.iloc[0]
                results['adf_pvalue'] = row['adf_pvalue']
                results['kpss_pvalue'] = row['kpss_pvalue']
                results['pp_pvalue'] = row['pp_pvalue']
                results['is_stationary'] = not row['needs_differencing']
                results['suggested_d'] = row['suggested_d']
            else:
                results['suggested_d'] = 1  # Default if not found
    
    # If non-stationary, difference before ACF/PACF
    analysis_series = series
    if 'suggested_d' in results and results['suggested_d'] > 0:
        if isinstance(series, pd.Series):
            analysis_series = series.diff().dropna()
        else:
            analysis_series = np.diff(series)
    
    # 2. ACF/PACF analysis
    if include_acf_pacf:
        acf_result = plot_acf_pacf(
            analysis_series,
            lags=min(40, len(analysis_series) // 3),
            save_path=output_dir / f'acf_pacf_{name}.png' if output_dir else None,
        )
        results['suggested_p'] = acf_result.suggested_p
        results['suggested_q'] = acf_result.suggested_q
        results['acf_interpretation'] = acf_result.interpretation
        results['acf_result'] = acf_result
    
    # 3. Periodogram analysis
    if include_periodogram:
        periodogram_result = periodogram_analysis(
            series,  # Use original series (not differenced)
            save_path=output_dir / f'periodogram_{name}.png' if output_dir else None,
        )
        results['suggested_seasonal_period'] = periodogram_result.suggested_seasonal_period
        results['dominant_frequency'] = periodogram_result.dominant_frequency
        results['periodogram_interpretation'] = periodogram_result.interpretation
        results['periodogram_result'] = periodogram_result
    
    # 4. Generate markdown report
    if output_dir:
        report_path = output_dir / f'diagnostic_report_{name}.md'
        with open(report_path, 'w') as f:
            f.write(f"# Time Series Diagnostic Report: {name}\n\n")
            f.write(f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Series Statistics\n\n")
            f.write(f"- Length: {results['series_length']}\n")
            f.write(f"- Mean: {results['series_mean']:.4f}\n")
            f.write(f"- Std Dev: {results['series_std']:.4f}\n\n")
            
            if include_stationarity:
                f.write("## Stationarity Tests\n\n")
                f.write(f"- ADF p-value: {results.get('adf_pvalue', 'N/A'):.4f}\n")
                f.write(f"- KPSS p-value: {results.get('kpss_pvalue', 'N/A'):.4f}\n")
                f.write(f"- PP p-value: {results.get('pp_pvalue', 'N/A'):.4f}\n")
                f.write(f"- **Is Stationary**: {results.get('is_stationary', False)}\n")
                f.write(f"- **Suggested d**: {results.get('suggested_d', 1)}\n\n")
            
            if include_acf_pacf:
                f.write("## ACF/PACF Analysis\n\n")
                f.write(f"- **Suggested p (AR order)**: {results['suggested_p']}\n")
                f.write(f"- **Suggested q (MA order)**: {results['suggested_q']}\n")
                f.write(f"- Interpretation: {results['acf_interpretation']}\n\n")
            
            if include_periodogram:
                f.write("## Spectral Analysis\n\n")
                f.write(f"- Dominant Frequency: {results['dominant_frequency']:.4f}\n")
                if results['suggested_seasonal_period']:
                    f.write(f"- **Suggested Seasonal Period**: {results['suggested_seasonal_period']}\n")
                else:
                    f.write("- No clear seasonal pattern detected\n")
                f.write(f"- Interpretation: {results['periodogram_interpretation']}\n\n")
            
            # Model recommendations
            f.write("## Model Recommendations\n\n")
            
            p = results.get('suggested_p', 0)
            d = results.get('suggested_d', 1)
            q = results.get('suggested_q', 0)
            
            f.write(f"### ARIMA Model\n")
            f.write(f"**Suggested order: ARIMA({p}, {d}, {q})**\n\n")
            
            if results.get('suggested_seasonal_period'):
                s = results['suggested_seasonal_period']
                f.write(f"### SARIMA Model\n")
                f.write(f"**Suggested order: SARIMA({p}, {d}, {q})(1, 1, 1, {s})**\n")
                f.write(f"(Start with simple seasonal components, then tune)\n\n")
            
            f.write("## Plots Generated\n\n")
            f.write(f"- ACF/PACF: `acf_pacf_{name}.png`\n")
            f.write(f"- Periodogram: `periodogram_{name}.png`\n")
    
    return results
