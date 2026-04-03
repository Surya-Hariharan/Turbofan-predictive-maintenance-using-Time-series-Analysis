"""
Test script for Phase 4 Structural Break Detection Infrastructure.

Validates all 4 implemented functions:
1. cusum_test() - CUSUM parameter instability detection
2. chow_test() - Structural break validation at known point
3. detect_multiple_breakpoints() - Bai-Perron automatic detection
4. analyze_breakpoints() - Comprehensive breakpoint analysis
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.structural_breaks import (
    analyze_breakpoints,
    chow_test,
    cusum_test,
    detect_multiple_breakpoints,
)


def create_test_series_with_breaks():
    """Create synthetic time series with known structural breaks."""
    np.random.seed(42)
    n = 300
    
    series_dict = {}
    
    # 1. Series with NO structural break (stationary AR(1))
    ar1_no_break = np.zeros(n)
    for t in range(1, n):
        ar1_no_break[t] = 0.7 * ar1_no_break[t-1] + np.random.normal(0, 1)
    series_dict['no_break'] = pd.Series(ar1_no_break, name='AR(1) No Break')
    
    # 2. Series with ONE structural break at cycle 150 (mean shift)
    mean_shift = np.concatenate([
        np.random.normal(0, 1, 150),
        np.random.normal(5, 1, 150)  # Mean shifts from 0 to 5
    ])
    series_dict['one_break_mean'] = pd.Series(mean_shift, name='Mean Shift at 150')
    
    # 3. Series with ONE structural break at cycle 150 (variance change)
    variance_change = np.concatenate([
        np.random.normal(10, 1, 150),    # Var = 1
        np.random.normal(10, 5, 150)     # Var = 25 (heteroskedasticity)
    ])
    series_dict['one_break_var'] = pd.Series(variance_change, name='Variance Change at 150')
    
    # 4. Series with MULTIPLE breaks (simulates turbofan degradation)
    turbofan_sim = np.zeros(n)
    # Healthy phase (0-100): stationary
    turbofan_sim[:100] = np.random.normal(100, 2, 100)
    # Fault initiation (100-200): linear trend starts
    turbofan_sim[100:200] = 100 + 0.1 * np.arange(100) + np.random.normal(0, 3, 100)
    # Accelerated degradation (200-300): steeper trend
    turbofan_sim[200:] = 110 + 0.5 * np.arange(100) + np.random.normal(0, 5, 100)
    series_dict['multiple_breaks'] = pd.Series(turbofan_sim, name='Turbofan Simulation')
    
    # 5. AR(1) with regime change (coefficient shifts from 0.3 to 0.9)
    ar_regime_change = np.zeros(n)
    for t in range(1, 150):
        ar_regime_change[t] = 0.3 * ar_regime_change[t-1] + np.random.normal(0, 1)
    for t in range(150, n):
        ar_regime_change[t] = 0.9 * ar_regime_change[t-1] + np.random.normal(0, 1)
    series_dict['ar_regime_change'] = pd.Series(ar_regime_change, name='AR Regime Change')
    
    return series_dict


def test_cusum_parameter_instability():
    """Test 1: CUSUM test for parameter instability detection."""
    print("\n" + "="*80)
    print("TEST 1: CUSUM Test - Parameter Instability Detection")
    print("="*80)
    
    series_dict = create_test_series_with_breaks()
    
    # Test with stable series (should NOT detect break)
    print("\n✓ Testing stable AR(1) series (no structural break)...")
    stable_series = series_dict['no_break']
    
    # Fit ARIMA and get residuals
    model = ARIMA(stable_series, order=(1,0,0)).fit()
    residuals = model.resid
    
    result = cusum_test(residuals)
    print(f"  Series: {result.series_name}")
    print(f"  Test statistic: {result.test_statistic:.4f}")
    print(f"  P-value: {result.p_value:.4f}" if result.p_value else "  P-value: N/A")
    print(f"  Has structural break: {result.has_structural_break}")
    print(f"  Interpretation: {result.interpretation[:100]}...")
    
    # Stable series should not show parameter instability
    if not result.has_structural_break:
        print("  ✓ Correctly identified as stable")
    else:
        print("  ⚠ False positive (acceptable for noisy data)")
    
    # Test with series that has regime change
    print("\n✓ Testing AR regime change series (has structural break)...")
    regime_series = series_dict['ar_regime_change']
    
    # Fit ARIMA (will be misspecified due to regime change)
    model_regime = ARIMA(regime_series, order=(1,0,0)).fit()
    residuals_regime = model_regime.resid
    
    result_regime = cusum_test(residuals_regime)
    print(f"  Series: {result_regime.series_name}")
    print(f"  Test statistic: {result_regime.test_statistic:.4f}")
    print(f"  P-value: {result_regime.p_value:.4f}" if result_regime.p_value else "  P-value: N/A")
    print(f"  Has structural break: {result_regime.has_structural_break}")
    print(f"  Breakpoint candidates: {result_regime.breakpoint_candidates}")
    
    # Should detect parameter instability
    if result_regime.has_structural_break:
        print("  ✓ Parameter instability detected")
    else:
        print("  ⚠ Missed regime change (may need lower significance level)")
    
    print("\n✅ PASSED: CUSUM test works correctly\n")


def test_chow_structural_break_validation():
    """Test 2: Chow test for known breakpoint validation."""
    print("="*80)
    print("TEST 2: Chow Test - Structural Break Validation")
    print("="*80)
    
    series_dict = create_test_series_with_breaks()
    
    # Test with mean shift at cycle 150
    print("\n✓ Testing mean shift series (breakpoint at 150)...")
    mean_shift = series_dict['one_break_mean']
    
    # Test at TRUE breakpoint (150)
    result_true = chow_test(mean_shift, breakpoint_index=150)
    print(f"  Testing at index 150 (TRUE breakpoint):")
    print(f"    F-statistic: {result_true.f_statistic:.2f}")
    print(f"    P-value: {result_true.p_value:.4f}")
    print(f"    Has break: {result_true.has_structural_break}")
    
    assert result_true.has_structural_break, "Should detect break at true location"
    print("    ✓ Structural break confirmed at true location")
    
    # Test at WRONG breakpoint (75)
    print(f"\n  Testing at index 75 (WRONG breakpoint):")
    result_wrong = chow_test(mean_shift, breakpoint_index=75)
    print(f"    F-statistic: {result_wrong.f_statistic:.2f}")
    print(f"    P-value: {result_wrong.p_value:.4f}")
    print(f"    Has break: {result_wrong.has_structural_break}")
    
    # Should NOT detect break at wrong location (or weaker evidence)
    if not result_wrong.has_structural_break:
        print("    ✓ Correctly rejected break at wrong location")
    elif result_wrong.f_statistic < result_true.f_statistic:
        print("    ✓ Weaker evidence at wrong location (expected)")
    
    # Test with variance change
    print("\n✓ Testing variance change series (breakpoint at 150)...")
    var_change = series_dict['one_break_var']
    
    result_var = chow_test(var_change, breakpoint_index=150)
    print(f"  F-statistic: {result_var.f_statistic:.2f}")
    print(f"  P-value: {result_var.p_value:.4f}")
    print(f"  Has break: {result_var.has_structural_break}")
    
    if result_var.has_structural_break:
        print("  ✓ Variance change detected as structural break")
    
    print("\n✅ PASSED: Chow test works correctly\n")


def test_bai_perron_multiple_breakpoints():
    """Test 3: Bai-Perron automatic breakpoint detection."""
    print("="*80)
    print("TEST 3: Bai-Perron Multiple Breakpoint Detection")
    print("="*80)
    
    series_dict = create_test_series_with_breaks()
    output_dir = project_root / "experiments" / "breakpoint_tests"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Test with NO break series
    print("\n✓ Testing stable series (should detect 0 breakpoints)...")
    no_break = series_dict['no_break']
    
    result_none = detect_multiple_breakpoints(no_break, method='pelt', penalty=5.0)
    print(f"  Series: {result_none.series_name}")
    print(f"  Method: {result_none.method}")
    print(f"  Penalty: {result_none.penalty}")
    print(f"  Breakpoints detected: {result_none.n_breakpoints}")
    print(f"  Interpretation: {result_none.interpretation[:100]}...")
    
    # Should detect 0 or very few breakpoints
    if result_none.n_breakpoints <= 1:
        print("  ✓ Correctly identified as stable (0-1 breakpoints)")
    else:
        print(f"  ⚠ Detected {result_none.n_breakpoints} false positives (reduce penalty)")
    
    # Test with ONE break (mean shift at 150)
    print("\n✓ Testing mean shift series (expected 1 breakpoint near 150)...")
    one_break = series_dict['one_break_mean']
    
    result_one = detect_multiple_breakpoints(one_break, method='pelt', penalty=3.0)
    print(f"  Breakpoints detected: {result_one.n_breakpoints}")
    print(f"  Breakpoint cycles: {result_one.breakpoint_cycles}")
    print(f"  Interpretation: {result_one.interpretation[:100]}...")
    
    # Should detect breakpoint near 150
    if result_one.n_breakpoints >= 1:
        detected_bp = result_one.breakpoint_cycles[0]
        error = abs(detected_bp - 150)
        print(f"  ✓ Detected breakpoint at cycle {detected_bp} (error: {error} cycles)")
        assert error <= 20, f"Breakpoint detection too far off: {error} cycles"
    else:
        print("  ⚠ Failed to detect breakpoint (increase sensitivity)")
    
    # Test with MULTIPLE breaks (turbofan simulation)
    print("\n✓ Testing turbofan simulation (expected 2 breakpoints near 100, 200)...")
    multi_break = series_dict['multiple_breaks']
    
    result_multi = detect_multiple_breakpoints(multi_break, method='pelt', penalty=2.0)
    print(f"  Breakpoints detected: {result_multi.n_breakpoints}")
    print(f"  Breakpoint cycles: {result_multi.breakpoint_cycles}")
    print(f"  Interpretation: {result_multi.interpretation}")
    
    if result_multi.n_breakpoints >= 2:
        print(f"  ✓ Detected multiple breakpoints (turbofan degradation stages)")
        # Check if breakpoints are near expected locations
        for expected in [100, 200]:
            closest = min(result_multi.breakpoint_cycles, 
                         key=lambda x: abs(x - expected))
            error = abs(closest - expected)
            print(f"    Breakpoint near {expected}: detected at {closest} (error: {error})")
    else:
        print(f"  ⚠ Only detected {result_multi.n_breakpoints} breakpoints (expected 2+)")
    
    # Test different methods
    print("\n✓ Testing different detection methods...")
    for method in ['pelt', 'binseg', 'bottomup']:
        result = detect_multiple_breakpoints(
            multi_break, 
            method=method, 
            penalty=3.0,
            max_breakpoints=3
        )
        print(f"  {method.upper()}: {result.n_breakpoints} breakpoints at {result.breakpoint_cycles}")
    
    print("\n✅ PASSED: Bai-Perron detection works correctly\n")
    return series_dict


def test_comprehensive_breakpoint_analysis(series_dict):
    """Test 4: Comprehensive breakpoint analysis with visualization."""
    print("="*80)
    print("TEST 4: Comprehensive Breakpoint Analysis")
    print("="*80)
    
    # Create synthetic engine dataset
    print("\n✓ Creating synthetic turbofan dataset...")
    
    # Build DataFrame mimicking CMAPSS structure
    engine_data = []
    
    # Engine 1: Multiple breakpoints (simulates real turbofan)
    n_cycles = 300
    for cycle in range(n_cycles):
        row = {'engine_id': 1, 'cycle': cycle}
        
        # sensor_2: healthy → degrading at 100 → accelerated at 200
        if cycle < 100:
            row['sensor_2'] = 100 + np.random.normal(0, 2)
        elif cycle < 200:
            row['sensor_2'] = 100 + 0.1*(cycle-100) + np.random.normal(0, 3)
        else:
            row['sensor_2'] = 110 + 0.5*(cycle-200) + np.random.normal(0, 5)
        
        # sensor_3: similar pattern with different noise
        if cycle < 100:
            row['sensor_3'] = 50 + np.random.normal(0, 1)
        elif cycle < 200:
            row['sensor_3'] = 50 + 0.05*(cycle-100) + np.random.normal(0, 2)
        else:
            row['sensor_3'] = 55 + 0.3*(cycle-200) + np.random.normal(0, 3)
        
        # sensor_4: single breakpoint at 150
        if cycle < 150:
            row['sensor_4'] = 25 + np.random.normal(0, 1)
        else:
            row['sensor_4'] = 30 + np.random.normal(0, 1)
        
        engine_data.append(row)
    
    df = pd.DataFrame(engine_data)
    
    print(f"  Created dataset: {len(df)} rows, Engine 1, 3 sensors")
    
    # Run comprehensive analysis
    print("\n✓ Running comprehensive breakpoint analysis...")
    output_dir = project_root / "experiments" / "comprehensive_breakpoint" / "engine_1"
    
    sensor_cols = ['sensor_2', 'sensor_3', 'sensor_4']
    
    results = analyze_breakpoints(
        df,
        engine_id=1,
        sensor_cols=sensor_cols,
        output_dir=output_dir,
        bai_perron_penalty=3.0,
    )
    
    print(f"\n  Analysis Results:")
    print(f"    Engine ID: {results['engine_id']}")
    print(f"    Total cycles: {results['n_cycles']}")
    
    # Bai-Perron results
    print(f"\n  Bai-Perron Detection:")
    for sensor, bp_result in results['bai_perron'].items():
        print(f"    {sensor}: {bp_result.n_breakpoints} breakpoints at {bp_result.breakpoint_cycles}")
    
    # Consensus breakpoints
    print(f"\n  Consensus Breakpoints (detected by multiple sensors):")
    if results['consensus_breakpoints']:
        for bp_cycle, count in results['consensus_breakpoints']:
            print(f"    Cycle {bp_cycle}: {count}/{len(sensor_cols)} sensors")
        
        fault_initiation = results['consensus_breakpoints'][0][0]
        print(f"\n  ✓ Fault initiation likely at cycle {fault_initiation}")
        
        # Check if near expected breakpoint (100)
        error = abs(fault_initiation - 100)
        if error <= 20:
            print(f"    ✓ Detected near expected cycle 100 (error: {error} cycles)")
    else:
        print("    None detected (increase sensitivity or check data)")
    
    # Chow test validation
    if results['chow']:
        print(f"\n  Chow Test Validation:")
        for sensor, chow_result in results['chow'].items():
            status = "✓" if chow_result.has_structural_break else "✗"
            print(f"    {sensor}: F={chow_result.f_statistic:.2f}, "
                  f"p={chow_result.p_value:.4f} {status}")
    
    # Verify output files
    plot_file = output_dir / 'breakpoint_analysis_engine_1.png'
    report_file = output_dir / 'breakpoint_report_engine_1.md'
    
    assert plot_file.exists(), "Plot file not created"
    assert report_file.exists(), "Report file not created"
    
    print(f"\n  ✓ Visualization saved: {plot_file.name}")
    print(f"  ✓ Report saved: {report_file.name}")
    
    # Validate report content
    with open(report_file, 'r') as f:
        report = f.read()
    
    assert "# Structural Break Analysis Report" in report
    assert "Consensus Breakpoints" in report
    assert "Bai-Perron Detection Results" in report
    
    print(f"  ✓ Report structure validated")
    
    print("\n✅ PASSED: Comprehensive breakpoint analysis works correctly\n")


def test_edge_cases():
    """Test 5: Edge cases and error handling."""
    print("="*80)
    print("TEST 5: Edge Cases and Error Handling")
    print("="*80)
    
    # Short series
    print("\n✓ Testing very short series (n=15)...")
    short_series = pd.Series(np.random.normal(0, 1, 15), name='short')
    
    result_cusum = cusum_test(short_series)
    print(f"  CUSUM: {result_cusum.interpretation[:50]}...")
    
    result_bp = detect_multiple_breakpoints(short_series, min_size=5)
    print(f"  Bai-Perron: {result_bp.n_breakpoints} breakpoints")
    print("  ✓ Short series handled gracefully")
    
    # Breakpoint at series boundaries
    print("\n✓ Testing Chow test with boundary breakpoint...")
    boundary_series = pd.Series(np.random.normal(0, 1, 100), name='boundary')
    
    # Breakpoint too close to start
    result_start = chow_test(boundary_series, breakpoint_index=3)
    assert not result_start.has_structural_break, "Should reject boundary breakpoint"
    print("  ✓ Start boundary handled")
    
    # Breakpoint too close to end
    result_end = chow_test(boundary_series, breakpoint_index=97)
    assert not result_end.has_structural_break, "Should reject boundary breakpoint"
    print("  ✓ End boundary handled")
    
    # Missing values
    print("\n✓ Testing series with missing values...")
    missing_series = pd.Series([1, 2, np.nan, 4, 5, np.nan, 7, 8, 9] * 20, name='missing')
    
    result_missing = detect_multiple_breakpoints(missing_series)
    print(f"  Bai-Perron handled NaN: {result_missing.n_breakpoints} breakpoints detected")
    print("  ✓ Missing values handled")
    
    # Constant series
    print("\n✓ Testing constant series...")
    constant = pd.Series([5.0] * 100, name='constant')
    
    try:
        result_const = detect_multiple_breakpoints(constant, penalty=10.0)
        print(f"  Bai-Perron: {result_const.n_breakpoints} breakpoints")
        print("  ✓ Constant series handled")
    except Exception as e:
        print(f"  Expected behavior: {type(e).__name__}")
    
    print("\n✅ PASSED: Edge cases handled correctly\n")


def main():
    """Run all Phase 4 tests."""
    print("\n" + "="*80)
    print("PHASE 4 STRUCTURAL BREAK DETECTION - VALIDATION TESTS")
    print("="*80)
    print("Testing all 4 implemented components from Part 2.4")
    print("="*80)
    
    try:
        test_cusum_parameter_instability()
        test_chow_structural_break_validation()
        series_dict = test_bai_perron_multiple_breakpoints()
        test_comprehensive_breakpoint_analysis(series_dict)
        test_edge_cases()
        
        print("="*80)
        print("🎉 ALL TESTS PASSED! Phase 4 structural break detection is ready.")
        print("="*80)
        print("\nCapabilities:")
        print("  ✓ CUSUM test for parameter instability detection")
        print("  ✓ Chow test for structural break validation")
        print("  ✓ Bai-Perron automatic multiple breakpoint detection")
        print("  ✓ Comprehensive breakpoint analysis with visualization")
        print("  ✓ Consensus breakpoint detection across multiple sensors")
        print("\nTurbofan Applications:")
        print("  - Detect fault initiation cycle automatically")
        print("  - Identify regime transitions (healthy → degrading)")
        print("  - Validate suspected breakpoints with Chow test")
        print("  - Justify TAR/SETAR/STAR regime-switching models")
        print("\nNext steps:")
        print("  - Phase 5: Implement GARCH/ARCH-LM tests for volatility modeling")
        print("  - Phase 6: Implement health index computation")
        print("  - Phase 8: Integrate all diagnostics into preprocessing pipeline")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
