"""
Phase 5 Validation: GARCH/Volatility Modeling Tests.

Tests ARCH-LM heteroskedasticity detection, GARCH(1,1) forecasting,
and residual diagnostics on synthetic series with known volatility patterns.

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.models.tsa.garch_model import (
    arch_lm_test,
    GARCHForecaster,
    diagnose_garch_fit,
)


def generate_garch_series(
    n: int = 500,
    omega: float = 0.1,
    alpha: float = 0.3,
    beta: float = 0.6,
    seed: int = 42,
) -> pd.Series:
    """
    Generate synthetic GARCH(1,1) time series.
    
    GARCH(1,1): σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
    
    Parameters
    ----------
    n : int
        Series length
    omega : float
        Constant term (long-run variance component)
    alpha : float
        ARCH parameter (shock persistence)
    beta : float
        GARCH parameter (volatility persistence)
    seed : int
        Random seed
    
    Returns
    -------
    pd.Series
        Synthetic series with GARCH volatility
    """
    np.random.seed(seed)
    
    eps = np.zeros(n)
    sigma2 = np.zeros(n)
    
    # Initialize
    sigma2[0] = omega / (1 - alpha - beta)
    eps[0] = np.random.normal(0, np.sqrt(sigma2[0]))
    
    # Generate GARCH process
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t-1]**2 + beta * sigma2[t-1]
        eps[t] = np.random.normal(0, np.sqrt(sigma2[t]))
    
    return pd.Series(eps, name='garch_series')


def generate_constant_variance_series(
    n: int = 500,
    sigma: float = 1.0,
    seed: int = 42,
) -> pd.Series:
    """
    Generate white noise with constant variance (no ARCH effects).
    
    Parameters
    ----------
    n : int
        Series length
    sigma : float
        Constant standard deviation
    seed : int
        Random seed
    
    Returns
    -------
    pd.Series
        White noise series
    """
    np.random.seed(seed)
    eps = np.random.normal(0, sigma, n)
    return pd.Series(eps, name='white_noise')


def test_arch_lm_on_garch_series():
    """
    Test 1: ARCH-LM detects heteroskedasticity in GARCH series.
    
    Expected: p-value < 0.05, has_arch_effects=True
    """
    print("\n" + "="*70)
    print("TEST 1: ARCH-LM Test on GARCH(1,1) Series")
    print("="*70)
    
    # Generate GARCH series with strong volatility clustering
    garch_series = generate_garch_series(
        n=500,
        omega=0.1,
        alpha=0.3,
        beta=0.6,
        seed=42
    )
    
    print(f"\nGenerated GARCH(1,1) series: n={len(garch_series)}")
    print(f"True parameters: ω=0.1, α=0.3, β=0.6 (α+β=0.9, persistent volatility)")
    
    # Run ARCH-LM test
    result = arch_lm_test(garch_series, lags=5)
    
    print(f"\nARCH-LM Test Results:")
    print(f"  Series name     : {result.series_name}")
    print(f"  Test statistic  : {result.test_statistic:.4f}")
    print(f"  P-value         : {result.p_value:.6f}")
    print(f"  Lags tested     : {result.lags_tested}")
    print(f"  ARCH effects?   : {result.has_arch_effects}")
    print(f"\nInterpretation:")
    print(f"  {result.interpretation}")
    
    # Validation
    if result.has_arch_effects:
        print("\n✓ PASS: ARCH-LM correctly detects heteroskedasticity")
    else:
        print("\n✗ FAIL: ARCH-LM should detect ARCH effects in GARCH series")
    
    return result


def test_arch_lm_on_white_noise():
    """
    Test 2: ARCH-LM does NOT detect heteroskedasticity in white noise.
    
    Expected: p-value > 0.05, has_arch_effects=False
    """
    print("\n" + "="*70)
    print("TEST 2: ARCH-LM Test on White Noise (Constant Variance)")
    print("="*70)
    
    # Generate white noise
    white_noise = generate_constant_variance_series(n=500, sigma=1.0, seed=99)
    
    print(f"\nGenerated white noise: n={len(white_noise)}, σ=1.0 (constant)")
    
    # Run ARCH-LM test
    result = arch_lm_test(white_noise, lags=5)
    
    print(f"\nARCH-LM Test Results:")
    print(f"  Test statistic  : {result.test_statistic:.4f}")
    print(f"  P-value         : {result.p_value:.6f}")
    print(f"  ARCH effects?   : {result.has_arch_effects}")
    print(f"\nInterpretation:")
    print(f"  {result.interpretation}")
    
    # Validation
    if not result.has_arch_effects:
        print("\n✓ PASS: ARCH-LM correctly finds no heteroskedasticity")
    else:
        print("\n✗ FAIL: ARCH-LM should NOT detect ARCH effects in white noise")
        print("  (Note: may fail occasionally due to random chance)")
    
    return result


def test_garch_model_fit_and_forecast():
    """
    Test 3: Fit GARCH(1,1) model and generate forecasts.
    
    Expected: Model fits successfully, forecasts reasonable variance
    """
    print("\n" + "="*70)
    print("TEST 3: GARCH(1,1) Model Fitting and Forecasting")
    print("="*70)
    
    # Generate GARCH series
    garch_series = generate_garch_series(n=500, omega=0.1, alpha=0.3, beta=0.6, seed=42)
    
    print(f"\nFitting GARCH(1,1) model to synthetic data...")
    
    # Fit GARCH model
    forecaster = GARCHForecaster(p=1, q=1, mean_model='Zero', distribution='normal')
    forecaster.fit(garch_series, verbose=True)
    
    print(f"\n✓ Model fitted successfully")
    
    # Get fitted parameters
    params = forecaster.get_parameters()
    
    print(f"\nEstimated Parameters:")
    print(f"  ω (omega): {params.get('omega', 'N/A'):.6f}")
    print(f"  α (alpha): {params.get('alpha', 'N/A'):.6f}")
    print(f"  β (beta) : {params.get('beta', 'N/A'):.6f}")
    
    if 'alpha' in params and 'beta' in params:
        persistence = params['alpha'] + params['beta']
        print(f"  α+β      : {persistence:.6f} (persistence, should be < 1)")
    
    print(f"\nTrue Parameters (for reference):")
    print(f"  ω = 0.1, α = 0.3, β = 0.6")
    
    # Generate forecast
    print(f"\nGenerating 10-step ahead forecast...")
    forecast = forecaster.forecast(horizon=10, confidence_levels=[0.95, 0.99])
    
    print(f"\nForecast Results:")
    print(f"  Horizon         : {forecast.horizon}")
    print(f"  Mean forecast   : {forecast.mean_forecast}")
    print(f"  Variance forecast: {forecast.variance_forecast}")
    
    print(f"\n95% Prediction Intervals (first 3 steps):")
    lower_95, upper_95 = forecast.confidence_intervals[0.95]
    for i in range(min(3, len(lower_95))):
        print(f"  Step {i+1}: [{lower_95[i]:8.4f}, {upper_95[i]:8.4f}]")
    
    print(f"\n✓ PASS: GARCH model fit and forecast completed")
    
    return forecaster, forecast


def test_garch_diagnostics():
    """
    Test 4: GARCH residual diagnostics.
    
    Expected: Standardized residuals white noise, no remaining ARCH
    """
    print("\n" + "="*70)
    print("TEST 4: GARCH Residual Diagnostics")
    print("="*70)
    
    # Generate GARCH series
    garch_series = generate_garch_series(n=500, omega=0.1, alpha=0.3, beta=0.6, seed=42)
    
    # Fit GARCH model
    forecaster = GARCHForecaster(p=1, q=1)
    forecaster.fit(garch_series, verbose=False)
    
    print(f"\nRunning diagnostics on fitted GARCH(1,1) model...")
    
    # Diagnose fit (with plot saving)
    output_dir = project_root / "experiments" / "garch_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "test_garch_diagnostics.png"
    
    diagnostics = diagnose_garch_fit(
        forecaster,
        arch_lags=5,
        ljung_box_lags=[5, 10, 20],
        save_path=plot_path,
    )
    
    print(f"\nDiagnostic Results:")
    print(f"  Series name           : {diagnostics.series_name}")
    print(f"  White noise?          : {diagnostics.is_white_noise}")
    print(f"  Remaining ARCH?       : {diagnostics.has_remaining_arch}")
    print(f"  Normality (JB p-val) : {diagnostics.normality_test_pvalue:.4f}")
    print(f"  Ljung-Box p-values   : {[f'{p:.4f}' for p in diagnostics.ljung_box_pvalues]}")
    
    print(f"\nInterpretation:")
    print(f"  {diagnostics.interpretation}")
    
    print(f"\nDiagnostic plots saved to: {plot_path}")
    
    # Validation
    if diagnostics.is_white_noise and not diagnostics.has_remaining_arch:
        print("\n✓ PASS: GARCH model adequately captures volatility")
    else:
        print("\n✗ WARNING: GARCH model may need adjustment")
        if not diagnostics.is_white_noise:
            print("  - Standardized residuals still autocorrelated")
        if diagnostics.has_remaining_arch:
            print("  - ARCH effects remain (consider higher order or EGARCH)")
    
    return diagnostics


def test_workflow_integration():
    """
    Test 5: Complete ARIMA + GARCH workflow.
    
    Simulates real-world usage: fit ARIMA → test residuals → fit GARCH if needed
    """
    print("\n" + "="*70)
    print("TEST 5: Complete ARIMA + GARCH Workflow")
    print("="*70)
    
    # Generate AR(1) series with GARCH errors
    np.random.seed(99)
    n = 500
    
    # AR(1) mean: y_t = 0.7 * y_{t-1} + ε_t
    # ε_t ~ GARCH(1,1)
    garch_errors = generate_garch_series(n=n, omega=0.05, alpha=0.2, beta=0.7, seed=99)
    
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.7 * y[t-1] + garch_errors[t]
    
    series = pd.Series(y, name='ar1_garch_errors')
    
    print(f"\nGenerated AR(1) series with GARCH(1,1) errors: n={len(series)}")
    print(f"True model: y_t = 0.7·y_{t-1} + ε_t, ε_t ~ GARCH(1,1)")
    
    # Step 1: Fit ARIMA model
    print(f"\nStep 1: Fitting ARIMA(1,0,0) model...")
    arima = ARIMA(series, order=(1, 0, 0)).fit()
    residuals = arima.resid
    
    print(f"  ✓ ARIMA fitted, AR coefficient: {arima.params[1]:.4f} (true: 0.7)")
    
    # Step 2: Test residuals for ARCH effects
    print(f"\nStep 2: Testing ARIMA residuals for ARCH effects...")
    arch_result = arch_lm_test(residuals, lags=5)
    
    print(f"  ARCH-LM p-value: {arch_result.p_value:.6f}")
    print(f"  ARCH effects detected: {arch_result.has_arch_effects}")
    
    # Step 3: Fit GARCH if needed
    if arch_result.has_arch_effects:
        print(f"\nStep 3: ARCH effects detected → Fitting GARCH(1,1) to residuals...")
        
        garch = GARCHForecaster(p=1, q=1, mean_model='Zero')
        garch.fit(residuals, verbose=False)
        
        params = garch.get_parameters()
        print(f"  ✓ GARCH fitted")
        print(f"  Estimated: ω={params.get('omega', 0):.4f}, "
              f"α={params.get('alpha', 0):.4f}, β={params.get('beta', 0):.4f}")
        print(f"  True:      ω=0.05, α=0.2, β=0.7")
        
        # Step 4: Validate GARCH fit
        print(f"\nStep 4: Validating GARCH fit...")
        diagnostics = diagnose_garch_fit(garch, arch_lags=5, save_path=None)
        
        print(f"  Standardized residuals white noise: {diagnostics.is_white_noise}")
        print(f"  Remaining ARCH effects: {diagnostics.has_remaining_arch}")
        
        if diagnostics.is_white_noise and not diagnostics.has_remaining_arch:
            print(f"\n✓ PASS: Complete workflow successful")
            print(f"  - ARIMA captures conditional mean")
            print(f"  - GARCH captures conditional variance")
            print(f"  - Standardized residuals are white noise")
        else:
            print(f"\n✗ WARNING: Model may need refinement")
    else:
        print(f"\n✓ No ARCH effects detected → GARCH not needed")
        print(f"  ARIMA residuals have constant variance")
    
    print(f"\n{'='*70}")


def main():
    """Run all Phase 5 tests."""
    print("╔" + "="*68 + "╗")
    print("║" + " "*10 + "PHASE 5 VALIDATION: GARCH/VOLATILITY MODELING" + " "*13 + "║")
    print("╚" + "="*68 + "╝")
    
    try:
        # Test 1: ARCH-LM on GARCH series
        test_arch_lm_on_garch_series()
        
        # Test 2: ARCH-LM on white noise
        test_arch_lm_on_white_noise()
        
        # Test 3: GARCH model fitting
        test_garch_model_fit_and_forecast()
        
        # Test 4: GARCH diagnostics
        test_garch_diagnostics()
        
        # Test 5: Integration workflow
        test_workflow_integration()
        
        # Summary
        print("\n" + "="*70)
        print("PHASE 5 VALIDATION SUMMARY")
        print("="*70)
        print("\nAll tests completed. Check results above for details.")
        print("\nPhase 5 deliverables:")
        print("  ✓ arch_lm_test() - Heteroskedasticity detection")
        print("  ✓ GARCHForecaster - GARCH(1,1) volatility modeling")
        print("  ✓ diagnose_garch_fit() - Residual validation")
        print("  ✓ Complete ARIMA + GARCH workflow")
        
        print("\nNext steps:")
        print("  → Phase 6: Health index computation (PCA, weighted aggregation)")
        print("  → Phase 7: Feature engineering (rolling stats, lags, rates)")
        print("  → Phase 8: Integration into training pipeline")
        
    except Exception as e:
        print(f"\n✗ ERROR during validation: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
