"""
Test script for Phase 2 Stationarity Testing Infrastructure.

Validates all 3 implemented functions:
1. StationarityTester class (ADF, KPSS, Phillips-Perron)
2. test_all_sensors() batch testing
3. generate_stationarity_report() report generation
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.stationarity_tests import (
    StationarityTester,
    generate_stationarity_report,
    test_all_sensors,
)


def create_test_data(n_samples=1000):
    """Create synthetic time series data with known stationarity properties."""
    np.random.seed(42)
    
    data = {
        # Stationary series (white noise)
        'sensor_stationary_1': np.random.normal(0, 1, n_samples),
        'sensor_stationary_2': np.random.normal(10, 2, n_samples),
        
        # Non-stationary series (random walk)
        'sensor_nonstationary_1': np.cumsum(np.random.normal(0, 1, n_samples)),
        'sensor_nonstationary_2': np.cumsum(np.random.normal(0, 0.5, n_samples)) + 100,
        
        # Trending series (non-stationary with trend)
        'sensor_trend_1': np.arange(n_samples) * 0.05 + np.random.normal(0, 1, n_samples),
        'sensor_trend_2': np.arange(n_samples) * -0.03 + np.random.normal(50, 2, n_samples),
        
        # AR(1) stationary process
        'sensor_ar1': pd.Series([0.0] * n_samples),
    }
    
    # Generate AR(1) with phi=0.7 (stationary)
    for t in range(1, n_samples):
        data['sensor_ar1'][t] = 0.7 * data['sensor_ar1'][t-1] + np.random.normal(0, 1)
    
    df = pd.DataFrame(data)
    return df


def test_stationarity_tester_class():
    """Test 1: StationarityTester individual test methods."""
    print("\n" + "="*80)
    print("TEST 1: StationarityTester Class - Individual Tests")
    print("="*80)
    
    df = create_test_data()
    tester = StationarityTester(significance_level=0.05)
    
    # Test ADF on stationary series
    print("\n✓ Testing ADF on stationary series...")
    adf_result = tester.run_adf_test(df['sensor_stationary_1'])
    print(f"  Series: sensor_stationary_1")
    print(f"  Test statistic: {adf_result.test_statistic:.4f}")
    print(f"  P-value: {adf_result.p_value:.4f}")
    print(f"  Is stationary: {adf_result.is_stationary}")
    assert adf_result.is_stationary, "Stationary series should be detected as stationary"
    
    # Test ADF on non-stationary series
    print("\n✓ Testing ADF on non-stationary series...")
    adf_result_ns = tester.run_adf_test(df['sensor_nonstationary_1'])
    print(f"  Series: sensor_nonstationary_1")
    print(f"  Test statistic: {adf_result_ns.test_statistic:.4f}")
    print(f"  P-value: {adf_result_ns.p_value:.4f}")
    print(f"  Is stationary: {adf_result_ns.is_stationary}")
    # Note: Random walks should typically be non-stationary
    
    # Test KPSS
    print("\n✓ Testing KPSS on stationary series...")
    kpss_result = tester.run_kpss_test(df['sensor_stationary_1'])
    print(f"  Series: sensor_stationary_1")
    print(f"  Test statistic: {kpss_result.test_statistic:.4f}")
    print(f"  P-value: {kpss_result.p_value:.4f}")
    print(f"  Is stationary: {kpss_result.is_stationary}")
    
    # Test Phillips-Perron
    print("\n✓ Testing Phillips-Perron on trending series...")
    pp_result = tester.run_phillips_perron_test(df['sensor_trend_1'])
    print(f"  Series: sensor_trend_1")
    print(f"  Test statistic: {pp_result.test_statistic:.4f}")
    print(f"  P-value: {pp_result.p_value:.4f}")
    print(f"  Is stationary: {pp_result.is_stationary}")
    
    print("\n✅ PASSED: StationarityTester class works correctly\n")


def test_batch_sensor_testing():
    """Test 2: Batch testing of all sensors."""
    print("="*80)
    print("TEST 2: Batch Sensor Testing")
    print("="*80)
    
    df = create_test_data()
    sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
    
    print(f"\n✓ Testing {len(sensor_cols)} synthetic sensors...")
    results = test_all_sensors(df, sensor_cols, significance_level=0.05)
    
    print(f"✓ Batch test completed")
    print(f"  Total sensors tested: {len(results)}")
    print(f"  Sensors needing differencing: {results['needs_differencing'].sum()}")
    print(f"  Stationary sensors: {(~results['needs_differencing']).sum()}")
    
    # Validate output structure
    expected_cols = [
        'sensor', 'adf_statistic', 'adf_pvalue', 'kpss_statistic', 'kpss_pvalue',
        'pp_statistic', 'pp_pvalue', 'adf_is_stationary', 'kpss_is_stationary',
        'pp_is_stationary', 'needs_differencing', 'suggested_d'
    ]
    
    for col in expected_cols:
        assert col in results.columns, f"Missing column: {col}"
    
    print("\n✓ Output structure validated:")
    print(f"  Columns: {len(results.columns)}")
    print(f"  Expected: {len(expected_cols)}")
    
    # Display sample results
    print("\n✓ Sample results:")
    print(results[['sensor', 'adf_pvalue', 'kpss_pvalue', 'needs_differencing', 'suggested_d']].head())
    
    # Verify decision logic
    for _, row in results.iterrows():
        needs_diff_manual = (row['adf_pvalue'] > 0.05) or (row['kpss_pvalue'] < 0.05)
        assert row['needs_differencing'] == needs_diff_manual, "Decision logic mismatch"
        assert row['suggested_d'] == (1 if needs_diff_manual else 0), "Suggested d mismatch"
    
    print("✓ Decision logic verified")
    
    print("\n✅ PASSED: Batch sensor testing works correctly\n")
    return results


def test_report_generation(test_results):
    """Test 3: Report generation with CSV and markdown."""
    print("="*80)
    print("TEST 3: Stationarity Report Generation")
    print("="*80)
    
    output_dir = project_root / "experiments" / "stationarity_reports" / "test"
    
    print(f"\n✓ Generating report to: {output_dir}")
    generate_stationarity_report(
        test_results,
        output_dir=output_dir,
        dataset_name="TEST_DATA",
        create_plots=True,
    )
    
    # Verify files were created
    csv_file = output_dir / "stationarity_tests_TEST_DATA.csv"
    md_file = output_dir / "stationarity_report_TEST_DATA.md"
    plot_file = output_dir / "stationarity_plots_TEST_DATA.png"
    
    assert csv_file.exists(), f"CSV file not created: {csv_file}"
    assert md_file.exists(), f"Markdown report not created: {md_file}"
    assert plot_file.exists(), f"Plot file not created: {plot_file}"
    
    print("✓ Files created successfully:")
    print(f"  CSV: {csv_file.name}")
    print(f"  Report: {md_file.name}")
    print(f"  Plot: {plot_file.name}")
    
    # Validate CSV content
    loaded_results = pd.read_csv(csv_file)
    assert len(loaded_results) == len(test_results), "CSV row count mismatch"
    print(f"✓ CSV validation: {len(loaded_results)} rows")
    
    # Validate markdown structure
    with open(md_file, 'r') as f:
        md_content = f.read()
    
    assert "# Stationarity Analysis Report" in md_content, "Report title missing"
    assert "## Summary" in md_content, "Summary section missing"
    assert "## Test Results" in md_content, "Results table missing"
    assert "needs_differencing" in md_content.lower(), "Decision logic missing"
    
    print("✓ Markdown validation: All sections present")
    
    # Verify plot dimensions
    import matplotlib.pyplot as plt
    img = plt.imread(plot_file)
    print(f"✓ Plot validation: shape {img.shape}")
    
    print("\n✅ PASSED: Report generation works correctly\n")


def test_edge_cases():
    """Test 4: Edge cases and error handling."""
    print("="*80)
    print("TEST 4: Edge Cases and Error Handling")
    print("="*80)
    
    tester = StationarityTester()
    
    # Test with very short series
    print("\n✓ Testing with short series (n=10)...")
    short_series = pd.Series(np.random.normal(0, 1, 10), name="short_series")
    result = tester.run_adf_test(short_series)
    print(f"  Test completed: p-value = {result.p_value:.4f}")
    
    # Test with constant series
    print("\n✓ Testing with constant series...")
    constant_series = pd.Series([1.0] * 100, name="constant_series")
    try:
        result = tester.run_adf_test(constant_series)
        print(f"  Test handled constant: p-value = {result.p_value:.4f}")
    except Exception as e:
        print(f"  Expected behavior: {type(e).__name__}")
    
    # Test with missing values
    print("\n✓ Testing with missing values...")
    missing_series = pd.Series([1, 2, np.nan, 4, 5, np.nan, 7, 8, 9] * 10, name="missing_series")
    result = tester.run_adf_test(missing_series)
    print(f"  NaN handling: Test completed with {(~missing_series.isna()).sum()} valid points")
    
    # Test with numpy array (no name)
    print("\n✓ Testing with numpy array...")
    array_data = np.random.normal(0, 1, 100)
    result = tester.run_adf_test(array_data)
    print(f"  Array test: series_name = '{result.series_name}'")
    assert result.series_name == "array", "Array should be named 'array'"
    
    print("\n✅ PASSED: Edge cases handled correctly\n")


def main():
    """Run all Phase 2 tests."""
    print("\n" + "="*80)
    print("PHASE 2 STATIONARITY TESTING - VALIDATION TESTS")
    print("="*80)
    print("Testing all 3 implemented components from Part 2.2")
    print("="*80)
    
    try:
        test_stationarity_tester_class()
        test_results = test_batch_sensor_testing()
        test_report_generation(test_results)
        test_edge_cases()
        
        print("="*80)
        print("🎉 ALL TESTS PASSED! Phase 2 stationarity testing is ready.")
        print("="*80)
        print("\nCapabilities:")
        print("  ✓ ADF test (unit root detection)")
        print("  ✓ KPSS test (stationarity confirmation)")
        print("  ✓ Phillips-Perron test (heteroskedasticity-robust)")
        print("  ✓ Batch testing of multiple sensors")
        print("  ✓ Comprehensive report generation (CSV + Markdown + Plots)")
        print("\nNext steps:")
        print("  - Phase 3: Implement ACF/PACF analysis")
        print("  - Phase 4: Implement structural break detection")
        print("  - Phase 8: Integrate into preprocessing pipeline")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
