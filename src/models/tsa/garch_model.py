"""
GARCH (Generalized Autoregressive Conditional Heteroskedasticity) Module.

Implements Part 2.5 of the TSA preprocessing specification:
- ARCH-LM test for heteroskedasticity detection
- GARCH(1,1) volatility modeling
- Conditional variance forecasting
- Residual diagnostics for model validation

Turbofan sensor noise increases as components degrade (heteroskedasticity).
GARCH models time-varying variance for correct prediction intervals.

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import ConstantMean, GARCH, Normal
from scipy import stats
from statsmodels.stats.diagnostic import het_arch


@dataclass
class ARCHLMResult:
    """Results from ARCH-LM test for heteroskedasticity."""
    series_name: str
    test_statistic: float
    p_value: float
    lags_tested: int
    has_arch_effects: bool
    interpretation: str


@dataclass
class GARCHForecast:
    """Results from GARCH model forecast."""
    series_name: str
    mean_forecast: np.ndarray
    variance_forecast: np.ndarray
    confidence_intervals: Dict[float, Tuple[np.ndarray, np.ndarray]]
    horizon: int


@dataclass
class GARCHDiagnostics:
    """Diagnostics from GARCH model fit."""
    series_name: str
    standardized_residuals: np.ndarray
    is_white_noise: bool
    has_remaining_arch: bool
    normality_test_pvalue: float
    ljung_box_pvalues: List[float]
    interpretation: str


def arch_lm_test(
    residuals: Union[pd.Series, np.ndarray],
    lags: int = 5,
    significance_level: float = 0.05,
) -> ARCHLMResult:
    """
    ARCH-LM test for heteroskedasticity (time-varying variance).
    
    Implements Part 2.5 ARCH-LM test. Detects ARCH effects (volatility clustering)
    in time series residuals, which violates constant-variance assumptions of
    linear models and requires GARCH modeling.
    
    H0: No ARCH effects (homoskedastic, constant variance)
    H1: ARCH effects present (heteroskedastic, time-varying variance)
    
    If p < 0.05 → ARCH effects detected → fit GARCH model
    If p > 0.05 → No ARCH effects → linear model assumptions OK
    
    Parameters
    ----------
    residuals : pd.Series or np.ndarray
        ARIMA model residuals to test for ARCH effects
    lags : int, default=5
        Number of lags to include in test
    significance_level : float, default=0.05
        Significance level for hypothesis test
    
    Returns
    -------
    ARCHLMResult
        Dataclass containing test statistic, p-value, and interpretation
    
    Examples
    --------
    >>> from statsmodels.tsa.arima.model import ARIMA
    >>> from src.models.tsa.garch_model import arch_lm_test
    >>> 
    >>> # Fit ARIMA model
    >>> model = ARIMA(df['sensor_2'], order=(1,1,1)).fit()
    >>> residuals = model.resid
    >>> 
    >>> # Test for ARCH effects
    >>> result = arch_lm_test(residuals, lags=5)
    >>> 
    >>> if result.has_arch_effects:
    ...     print("ARCH effects detected → fit GARCH model")
    ... else:
    ...     print("No ARCH effects → linear model OK")
    """
    # Handle series name
    if isinstance(residuals, pd.Series):
        series_name = residuals.name if residuals.name else "residuals"
        resid_data = residuals.dropna().values
    else:
        series_name = "residuals"
        resid_data = residuals[~np.isnan(residuals)]
    
    n = len(resid_data)
    
    if n < lags + 10:
        return ARCHLMResult(
            series_name=series_name,
            test_statistic=0.0,
            p_value=1.0,
            lags_tested=lags,
            has_arch_effects=False,
            interpretation=f"Series too short for ARCH-LM test (need >= {lags + 10} observations)",
        )
    
    # Run ARCH-LM test using statsmodels
    # het_arch returns (lm_statistic, lm_pvalue, f_statistic, f_pvalue)
    try:
        lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(resid_data, nlags=lags)
    except Exception as e:
        return ARCHLMResult(
            series_name=series_name,
            test_statistic=0.0,
            p_value=1.0,
            lags_tested=lags,
            has_arch_effects=False,
            interpretation=f"ARCH-LM test failed: {str(e)}",
        )
    
    # Determine if ARCH effects present
    has_arch = lm_pvalue < significance_level
    
    # Generate interpretation
    if has_arch:
        interpretation = (
            f"ARCH-LM test detects heteroskedasticity (LM={lm_stat:.2f}, p={lm_pvalue:.4f}). "
            f"Residual variance changes over time (volatility clustering). "
            f"Fit GARCH model to capture time-varying variance for correct prediction intervals."
        )
    else:
        interpretation = (
            f"ARCH-LM test shows no significant ARCH effects (LM={lm_stat:.2f}, p={lm_pvalue:.4f}). "
            f"Residual variance appears constant (homoskedastic). "
            f"Linear model constant-variance assumption is satisfied."
        )
    
    return ARCHLMResult(
        series_name=series_name,
        test_statistic=float(lm_stat),
        p_value=float(lm_pvalue),
        lags_tested=lags,
        has_arch_effects=has_arch,
        interpretation=interpretation,
    )


class GARCHForecaster:
    """
    GARCH(1,1) volatility forecaster for time-varying variance modeling.
    
    Implements Part 2.5 GARCH modeling. Fits GARCH(1,1) to capture volatility
    clustering (time-varying variance) in time series residuals.
    
    GARCH(1,1) equation:
        σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
    
    Where:
        σ²_t = Conditional variance at time t
        ε²_{t-1} = Squared residual at t-1 (recent shock)
        σ²_{t-1} = Previous conditional variance (persistence)
        ω, α, β = Parameters (ω > 0, α ≥ 0, β ≥ 0, α+β < 1)
    
    Use when ARCH-LM test detects heteroskedasticity in ARIMA residuals.
    
    Attributes
    ----------
    model : arch.univariate.ARCHModel
        Fitted GARCH model
    fitted_values : pd.Series
        Fitted conditional mean
    conditional_volatility : pd.Series
        Fitted conditional standard deviation (σ_t)
    
    Examples
    --------
    >>> from src.models.tsa.garch_model import GARCHForecaster, arch_lm_test
    >>> 
    >>> # Test for ARCH effects
    >>> arch_result = arch_lm_test(arima_residuals)
    >>> 
    >>> if arch_result.has_arch_effects:
    ...     # Fit GARCH model
    ...     garch = GARCHForecaster()
    ...     garch.fit(arima_residuals)
    ...     
    ...     # Forecast volatility
    ...     forecast = garch.forecast(horizon=10, confidence_levels=[0.95, 0.99])
    ...     
    ...     # Get prediction intervals
    ...     lower_95, upper_95 = forecast.confidence_intervals[0.95]
    """
    
    def __init__(
        self,
        p: int = 1,
        q: int = 1,
        mean_model: str = 'Zero',
        distribution: str = 'normal',
    ):
        """
        Initialize GARCH forecaster.
        
        Parameters
        ----------
        p : int, default=1
            ARCH order (number of lagged squared residuals)
        q : int, default=1
            GARCH order (number of lagged conditional variances)
        mean_model : str, default='Zero'
            Mean model: 'Zero', 'Constant', 'AR', 'ARX'
        distribution : str, default='normal'
            Error distribution: 'normal', 't', 'ged', 'skewt'
        """
        self.p = p
        self.q = q
        self.mean_model = mean_model
        self.distribution = distribution
        self.model = None
        self.result = None
        self.fitted_values = None
        self.conditional_volatility = None
    
    def fit(
        self,
        series: Union[pd.Series, np.ndarray],
        verbose: bool = False,
    ) -> 'GARCHForecaster':
        """
        Fit GARCH model to time series.
        
        Parameters
        ----------
        series : pd.Series or np.ndarray
            Time series to model (typically ARIMA residuals)
        verbose : bool, default=False
            If True, print model summary
        
        Returns
        -------
        self : GARCHForecaster
            Fitted model
        """
        # Handle series format
        if isinstance(series, pd.Series):
            series_data = series.dropna()
        else:
            series_data = pd.Series(series[~np.isnan(series)])
        
        # Create GARCH model
        self.model = arch_model(
            series_data,
            mean=self.mean_model,
            vol='GARCH',
            p=self.p,
            q=self.q,
            dist=self.distribution,
        )
        
        # Fit model
        self.result = self.model.fit(disp='off' if not verbose else 'final')
        
        # Extract fitted values
        self.fitted_values = self.result.conditional_mean
        self.conditional_volatility = self.result.conditional_volatility
        
        if verbose:
            print(self.result.summary())
        
        return self
    
    def forecast(
        self,
        horizon: int = 1,
        confidence_levels: Optional[List[float]] = None,
        reindex: bool = False,
    ) -> GARCHForecast:
        """
        Forecast mean and variance for future periods.
        
        Parameters
        ----------
        horizon : int, default=1
            Number of periods to forecast
        confidence_levels : list of float, optional
            Confidence levels for prediction intervals (e.g., [0.95, 0.99])
        reindex : bool, default=False
            If True, reindex forecast to align with input series
        
        Returns
        -------
        GARCHForecast
            Dataclass containing mean forecast, variance forecast, and intervals
        """
        if self.result is None:
            raise ValueError("Model must be fitted before forecasting. Call fit() first.")
        
        if confidence_levels is None:
            confidence_levels = [0.95]
        
        # Generate forecast
        forecast_result = self.result.forecast(horizon=horizon, reindex=reindex)
        
        # Extract mean and variance forecasts
        mean_forecast = forecast_result.mean.values[-1, :]
        variance_forecast = forecast_result.variance.values[-1, :]
        
        # Compute prediction intervals
        confidence_intervals = {}
        
        for conf_level in confidence_levels:
            z_score = stats.norm.ppf((1 + conf_level) / 2)
            std_forecast = np.sqrt(variance_forecast)
            
            lower = mean_forecast - z_score * std_forecast
            upper = mean_forecast + z_score * std_forecast
            
            confidence_intervals[conf_level] = (lower, upper)
        
        series_name = self.fitted_values.name if hasattr(self.fitted_values, 'name') else "series"
        
        return GARCHForecast(
            series_name=series_name,
            mean_forecast=mean_forecast,
            variance_forecast=variance_forecast,
            confidence_intervals=confidence_intervals,
            horizon=horizon,
        )
    
    def get_parameters(self) -> Dict[str, float]:
        """
        Get fitted GARCH parameters.
        
        Returns
        -------
        dict
            Dictionary with ω (omega), α (alpha), β (beta) parameters
        """
        if self.result is None:
            raise ValueError("Model must be fitted before getting parameters.")
        
        params = self.result.params
        
        param_dict = {}
        
        for name, value in params.items():
            if 'omega' in name.lower():
                param_dict['omega'] = value
            elif 'alpha' in name.lower():
                param_dict['alpha'] = value
            elif 'beta' in name.lower():
                param_dict['beta'] = value
        
        return param_dict
    
    def plot_volatility(
        self,
        save_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Plot fitted conditional volatility over time.
        
        Parameters
        ----------
        save_path : str or Path, optional
            If provided, save plot to this path
        """
        if self.conditional_volatility is None:
            raise ValueError("Model must be fitted before plotting.")
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        axes[0].plot(self.fitted_values.index, self.fitted_values.values, 
                    linewidth=0.8, alpha=0.7)
        axes[0].set_title('Fitted Mean', fontsize=12)
        axes[0].set_ylabel('Value')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(self.conditional_volatility.index, 
                    self.conditional_volatility.values,
                    linewidth=1.2, color='red', alpha=0.7)
        axes[1].set_title('Conditional Volatility (σ_t)', fontsize=12)
        axes[1].set_xlabel('Time')
        axes[1].set_ylabel('Volatility')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.close()


def diagnose_garch_fit(
    model: GARCHForecaster,
    residuals: Optional[Union[pd.Series, np.ndarray]] = None,
    arch_lags: int = 5,
    ljung_box_lags: Optional[List[int]] = None,
    significance_level: float = 0.05,
    save_path: Optional[Union[str, Path]] = None,
) -> GARCHDiagnostics:
    """
    Diagnose GARCH model fit quality.
    
    Implements Part 2.5 GARCH diagnostics. Validates that:
    1. Standardized residuals are white noise (no autocorrelation)
    2. No remaining ARCH effects (heteroskedasticity removed)
    3. Standardized residuals approximately normal
    
    Parameters
    ----------
    model : GARCHForecaster
        Fitted GARCH model
    residuals : pd.Series or np.ndarray, optional
        Original residuals (if not available in model)
    arch_lags : int, default=5
        Number of lags for ARCH-LM test on standardized residuals
    ljung_box_lags : list of int, optional
        Lags for Ljung-Box test. If None, uses [5, 10, 20]
    significance_level : float, default=0.05
        Significance level for all tests
    save_path : str or Path, optional
        If provided, save diagnostic plots to this path
    
    Returns
    -------
    GARCHDiagnostics
        Dataclass containing all diagnostic test results
    
    Examples
    --------
    >>> from src.models.tsa.garch_model import GARCHForecaster, diagnose_garch_fit
    >>> 
    >>> # Fit GARCH model
    >>> garch = GARCHForecaster()
    >>> garch.fit(arima_residuals)
    >>> 
    >>> # Diagnose fit
    >>> diagnostics = diagnose_garch_fit(garch, save_path='experiments/garch_diagnostics.png')
    >>> 
    >>> if diagnostics.is_white_noise and not diagnostics.has_remaining_arch:
    ...     print("GARCH model is adequate")
    ... else:
    ...     print("GARCH model needs improvement")
    """
    if model.result is None:
        raise ValueError("Model must be fitted before diagnostics.")
    
    standardized_resid = model.result.std_resid
    series_name = standardized_resid.name if hasattr(standardized_resid, 'name') else "residuals"
    
    arch_result = arch_lm_test(standardized_resid, lags=arch_lags)
    has_remaining_arch = arch_result.has_arch_effects
    
    if ljung_box_lags is None:
        ljung_box_lags = [5, 10, 20]
    
    from statsmodels.stats.diagnostic import acorr_ljungbox
    
    valid_lags = [lag for lag in ljung_box_lags if lag < len(standardized_resid)]
    
    if valid_lags:
        lb_result = acorr_ljungbox(standardized_resid, lags=valid_lags, return_df=False)
        lb_pvalues = lb_result[1].tolist()
        is_white_noise = all(p > significance_level for p in lb_pvalues)
    else:
        lb_pvalues = []
        is_white_noise = True
    
    from scipy.stats import jarque_bera
    jb_stat, jb_pvalue = jarque_bera(standardized_resid)
    
    interpretations = []
    
    if is_white_noise:
        interpretations.append("Standardized residuals show no autocorrelation (white noise)")
    else:
        interpretations.append("WARNING: Standardized residuals still autocorrelated (increase GARCH order)")
    
    if not has_remaining_arch:
        interpretations.append("No remaining ARCH effects (heteroskedasticity captured)")
    else:
        interpretations.append("WARNING: ARCH effects remain (increase GARCH order or try EGARCH/TGARCH)")
    
    if jb_pvalue > significance_level:
        interpretations.append(f"Residuals approximately normal (JB p={jb_pvalue:.4f})")
    else:
        interpretations.append(f"Residuals deviate from normality (JB p={jb_pvalue:.4f}, consider t-distribution)")
    
    interpretation = "; ".join(interpretations)
    
    if save_path:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].plot(standardized_resid, linewidth=0.8)
        axes[0, 0].axhline(0, color='black', linestyle='--', linewidth=0.8)
        axes[0, 0].axhline(2, color='red', linestyle='--', alpha=0.5)
        axes[0, 0].axhline(-2, color='red', linestyle='--', alpha=0.5)
        axes[0, 0].set_title('Standardized Residuals', fontsize=12)
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].hist(standardized_resid, bins=30, density=True, alpha=0.7, edgecolor='black')
        x_range = np.linspace(standardized_resid.min(), standardized_resid.max(), 100)
        axes[0, 1].plot(x_range, stats.norm.pdf(x_range, 0, 1), 'r-', linewidth=2, label='N(0,1)')
        axes[0, 1].set_title(f'Distribution (JB p={jb_pvalue:.4f})', fontsize=12)
        axes[0, 1].set_xlabel('Value')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        stats.probplot(standardized_resid, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot (Normality Check)', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3)
        
        from statsmodels.graphics.tsaplots import plot_acf
        plot_acf(standardized_resid ** 2, lags=min(40, len(standardized_resid)//3), 
                ax=axes[1, 1], alpha=0.05)
        axes[1, 1].set_title('ACF of Squared Std. Residuals\n(Remaining ARCH?)', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return GARCHDiagnostics(
        series_name=series_name,
        standardized_residuals=standardized_resid.values,
        is_white_noise=is_white_noise,
        has_remaining_arch=has_remaining_arch,
        normality_test_pvalue=float(jb_pvalue),
        ljung_box_pvalues=lb_pvalues,
        interpretation=interpretation,
    )
