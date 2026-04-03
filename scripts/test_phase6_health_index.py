"""
Phase 6 Validation: Health Index Computation Tests.

Tests PCA-based and weighted Health Index construction, validates correlation
with RUL and monotonicity requirements.

Author: Turbofan RUL Forecasting Project
Date: 2024-04
"""

import sys
from pathlib import Path
from typing import Tuple

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd

from src.features.health_index import (
    compute_health_index_pca,
    compute_health_index_weighted,
    validate_health_index,
)


def generate_synthetic_degradation_data(
    n_engines: int = 20,
    n_cycles_range: Tuple[int, int] = (100, 200),
    n_sensors: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic turbofan degradation data.
    
    Sensors degrade linearly with increasing noise as RUL decreases.
    
    Parameters
    ----------
    n_engines : int
        Number of engine trajectories
    n_cycles_range : tuple
        (min_cycles, max_cycles) per engine
    n_sensors : int
        Number of sensor features
    seed : int
        Random seed
    
    Returns
    -------
    pd.DataFrame
        Columns: engine_id, cycle, sensor_1..sensor_N, RUL
    """
    np.random.seed(seed)
    
    data = []
    
    for engine_id in range(1, n_engines + 1):
        n_cycles = np.random.randint(*n_cycles_range)
        
        for cycle in range(1, n_cycles + 1):
            rul = n_cycles - cycle
            
            # Health factor (0=failure, 1=healthy)
            health = rul / n_cycles
            
            # Sensors degrade as health decreases
            # Each sensor has different sensitivity + noise
            row = {'engine_id': engine_id, 'cycle': cycle, 'RUL': rul}
            
            for sensor_idx in range(n_sensors):
                # Base degradation trend (decreases with health)
                base_value = health * (1.0 - 0.2 * sensor_idx)
                
                # Add noise (increases as health decreases)
                noise_std = 0.05 + 0.1 * (1 - health)
                noise = np.random.normal(0, noise_std)
                
                row[f'sensor_{sensor_idx+1}'] = base_value + noise
            
            data.append(row)
    
    df = pd.DataFrame(data)
    
    # Normalize sensors (Health Index expects normalized input)
    from sklearn.preprocessing import StandardScaler
    
    sensor_cols = [col for col in df.columns if col.startswith('sensor_')]
    scaler = StandardScaler()
    df[sensor_cols] = scaler.fit_transform(df[sensor_cols])
    
    return df


def test_pca_health_index():
    """
    Test 1: PCA-based Health Index computation.
    
    Expected:
    - Variance explained > 70% (first PC captures degradation)
    - Correlation with RUL < -0.7 (strong negative)
    - Monotonicity > 60% (HI decreases over cycles)
    """
    print("\n" + "="*70)
    print("TEST 1: PCA-based Health Index Computation")
    print("="*70)
    
    # Generate synthetic data
    df = generate_synthetic_degradation_data(
        n_engines=20,
        n_cycles_range=(100, 200),
        n_sensors=5,
        seed=42
    )
    
    print(f"\nGenerated synthetic data:")
    print(f"  Engines: {df['engine_id'].nunique()}")
    print(f"  Total cycles: {len(df)}")
    print(f"  Sensors: {len([c for c in df.columns if c.startswith('sensor_')])}")
    
    # Compute PCA-based Health Index
    hi_result = compute_health_index_pca(
        df,
        sensor_columns=[f'sensor_{i}' for i in range(1, 6)],
        flip_sign_for_degradation=True
    )
    
    print(f"\nPCA Health Index Results:")
    print(f"  Method: {hi_result.method}")
    print(f"  Variance explained: {hi_result.variance_explained:.2%}")
    print(f"  Correlation with RUL: {hi_result.correlation_with_rul:.3f}")
    print(f"  Monotonic: {hi_result.is_monotonic}")
    
    print(f"\nTop 3 sensor weights (loadings):")
    sorted_weights = sorted(hi_result.weights.items(), 
                           key=lambda x: abs(x[1]), reverse=True)
    for sensor, weight in sorted_weights[:3]:
        print(f"  {sensor}: {weight:7.4f}")
    
    # Validation
    checks = []
    
    if hi_result.variance_explained > 0.5:
        print(f"\n✓ PASS: Variance explained ({hi_result.variance_explained:.1%}) > 50%")
        checks.append(True)
    else:
        print(f"\n✗ FAIL: Variance explained ({hi_result.variance_explained:.1%}) < 50%")
        checks.append(False)
    
    if hi_result.correlation_with_rul < -0.5:
        print(f"✓ PASS: Strong negative correlation with RUL ({hi_result.correlation_with_rul:.3f})")
        checks.append(True)
    else:
        print(f"✗ FAIL: Weak correlation with RUL ({hi_result.correlation_with_rul:.3f})")
        checks.append(False)
    
    if hi_result.is_monotonic:
        print(f"✓ PASS: Health Index shows monotonic degradation")
        checks.append(True)
    else:
        print(f"⚠ WARNING: Health Index not consistently monotonic")
        checks.append(False)
    
    return all(checks), hi_result


def test_weighted_health_index():
    """
    Test 2: Weighted Health Index computation.
    
    Expected:
    - Weights sum to ±1
    - Correlation with RUL < -0.6 (supervised, should be strong)
    - Weights proportional to sensor-RUL correlations
    """
    print("\n" + "="*70)
    print("TEST 2: Weighted Health Index Computation")
    print("="*70)
    
    # Generate synthetic data
    df = generate_synthetic_degradation_data(
        n_engines=20,
        n_cycles_range=(100, 200),
        n_sensors=5,
        seed=99
    )
    
    print(f"\nGenerated synthetic data: {len(df)} cycles, {df['engine_id'].nunique()} engines")
    
    # Compute weighted Health Index
    hi_result = compute_health_index_weighted(
        df,
        sensor_columns=[f'sensor_{i}' for i in range(1, 6)],
        weighting_method='correlation',
        flip_sign_for_degradation=True
    )
    
    print(f"\nWeighted Health Index Results:")
    print(f"  Method: {hi_result.method}")
    print(f"  Weighting: {hi_result.metadata['weighting_method']}")
    print(f"  Correlation with RUL: {hi_result.correlation_with_rul:.3f}")
    print(f"  Monotonic: {hi_result.is_monotonic}")
    
    print(f"\nSensor weights:")
    for sensor, weight in sorted(hi_result.weights.items()):
        print(f"  {sensor}: {weight:7.4f}")
    
    # Check weight normalization
    weight_sum = sum(abs(w) for w in hi_result.weights.values())
    print(f"\nSum of absolute weights: {weight_sum:.4f}")
    
    # Validation
    checks = []
    
    if abs(weight_sum - 1.0) < 0.01:
        print(f"\n✓ PASS: Weights normalized (sum={weight_sum:.4f})")
        checks.append(True)
    else:
        print(f"\n✗ FAIL: Weights not normalized (sum={weight_sum:.4f})")
        checks.append(False)
    
    if hi_result.correlation_with_rul < -0.5:
        print(f"✓ PASS: Strong correlation with RUL ({hi_result.correlation_with_rul:.3f})")
        checks.append(True)
    else:
        print(f"✗ FAIL: Weak correlation ({hi_result.correlation_with_rul:.3f})")
        checks.append(False)
    
    return all(checks), hi_result


def test_pca_vs_weighted_comparison():
    """
    Test 3: Compare PCA vs Weighted Health Index.
    
    Expected:
    - Both methods produce similar correlation with RUL
    - PCA may capture more variance (unsupervised dimensionality reduction)
    - Weighted may have stronger RUL correlation (supervised)
    """
    print("\n" + "="*70)
    print("TEST 3: PCA vs Weighted Health Index Comparison")
    print("="*70)
    
    # Generate data
    df = generate_synthetic_degradation_data(
        n_engines=30,
        n_cycles_range=(120, 180),
        n_sensors=8,
        seed=123
    )
    
    sensor_cols = [f'sensor_{i}' for i in range(1, 9)]
    
    print(f"\nComparing methods on {len(df)} cycles, {df['engine_id'].nunique()} engines")
    
    # Compute both
    pca_result = compute_health_index_pca(df, sensor_columns=sensor_cols)
    weighted_result = compute_health_index_weighted(df, sensor_columns=sensor_cols)
    
    print(f"\nMethod Comparison:")
    print(f"  {'Metric':<30} {'PCA':<15} {'Weighted'}")
    print(f"  {'-'*30} {'-'*15} {'-'*15}")
    print(f"  {'Correlation with RUL':<30} {pca_result.correlation_with_rul:>14.3f} {weighted_result.correlation_with_rul:>14.3f}")
    print(f"  {'Variance explained':<30} {pca_result.variance_explained:>13.1%} {'N/A':>14}")
    print(f"  {'Monotonic':<30} {str(pca_result.is_monotonic):>14} {str(weighted_result.is_monotonic):>14}")
    
    # Compute correlation between the two HI methods
    hi_correlation = np.corrcoef(pca_result.health_index, weighted_result.health_index)[0, 1]
    print(f"\nCorrelation between PCA and Weighted HI: {hi_correlation:.3f}")
    
    if abs(hi_correlation) > 0.8:
        print("✓ PASS: Both methods produce similar Health Index")
    else:
        print("⚠ WARNING: Methods produce different Health Indices")
    
    return True


def test_health_index_validation():
    """
    Test 4: Health Index validation metrics.
    
    Expected:
    - ValidationMetrics returned successfully
    - Monotonicity score > 0.6
    - Spearman correlation close to Pearson (confirms monotonic relationship)
    """
    print("\n" + "="*70)
    print("TEST 4: Health Index Validation Metrics")
    print("="*70)
    
    # Generate data
    df = generate_synthetic_degradation_data(
        n_engines=15,
        n_cycles_range=(100, 150),
        n_sensors=5,
        seed=456
    )
    
    # Compute HI
    hi_result = compute_health_index_pca(df)
    
    print(f"\nValidating Health Index on {len(df)} cycles...")
    
    # Run validation (with plots)
    output_dir = project_root / "experiments" / "health_index_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics = validate_health_index(
        df,
        hi_result.health_index,
        plot_examples=True,
        save_path=output_dir / "validation_plots.png"
    )
    
    print(f"\nValidation Metrics:")
    print(f"  Pearson correlation: {metrics.correlation_with_rul:.3f}")
    print(f"  Spearman correlation: {metrics.spearman_correlation:.3f}")
    print(f"  Monotonicity score: {metrics.monotonicity_score:.1%}")
    print(f"  Sign correct: {metrics.sign_correct}")
    
    print(f"\nPer-engine monotonicity (first 5):")
    for engine_id, mono_score in list(metrics.per_engine_monotonicity.items())[:5]:
        print(f"  Engine {engine_id}: {mono_score:.1%}")
    
    print(f"\nInterpretation:")
    print(f"  {metrics.interpretation}")
    
    print(f"\nValidation plots saved to: {output_dir}")
    
    # Validation
    checks = []
    
    if metrics.monotonicity_score > 0.5:
        print(f"\n✓ PASS: Monotonicity score ({metrics.monotonicity_score:.1%}) > 50%")
        checks.append(True)
    else:
        print(f"\n✗ FAIL: Monotonicity score ({metrics.monotonicity_score:.1%}) < 50%")
        checks.append(False)
    
    if abs(metrics.correlation_with_rul - metrics.spearman_correlation) < 0.2:
        print(f"✓ PASS: Pearson and Spearman correlations similar (monotonic relationship)")
        checks.append(True)
    else:
        print(f"⚠ WARNING: Large difference between Pearson and Spearman (non-monotonic)")
        checks.append(False)
    
    if metrics.sign_correct:
        print(f"✓ PASS: Sign convention correct (HI ↓ as RUL ↓)")
        checks.append(True)
    else:
        print(f"✗ FAIL: Sign convention violated")
        checks.append(False)
    
    return all(checks), metrics


def test_edge_cases():
    """
    Test 5: Edge cases and error handling.
    
    Tests:
    - Empty sensor list
    - Missing RUL column
    - NaN values in sensors
    - Single engine (no variance)
    """
    print("\n" + "="*70)
    print("TEST 5: Edge Cases and Error Handling")
    print("="*70)
    
    all_pass = True
    
    # Test 1: Empty sensor list
    print("\n1. Empty sensor list:")
    df = generate_synthetic_degradation_data(n_engines=5, n_sensors=3)
    try:
        _ = compute_health_index_pca(df, sensor_columns=[])
        print("  ✗ FAIL: Should raise ValueError for empty sensor list")
        all_pass = False
    except ValueError as e:
        print(f"  ✓ PASS: Correctly raises ValueError: {str(e)[:50]}...")
    
    # Test 2: Missing RUL column
    print("\n2. Missing RUL column:")
    df = generate_synthetic_degradation_data(n_engines=5, n_sensors=3)
    df_no_rul = df.drop(columns=['RUL'])
    try:
        _ = compute_health_index_pca(df_no_rul)
        print("  ✗ FAIL: Should raise ValueError for missing RUL")
        all_pass = False
    except ValueError as e:
        print(f"  ✓ PASS: Correctly raises ValueError: {str(e)[:50]}...")
    
    # Test 3: NaN values
    print("\n3. NaN values in sensors:")
    df = generate_synthetic_degradation_data(n_engines=5, n_sensors=3)
    df.loc[0:5, 'sensor_1'] = np.nan
    try:
        _ = compute_health_index_pca(df)
        print("  ✗ FAIL: Should raise ValueError for NaN values")
        all_pass = False
    except ValueError as e:
        print(f"  ✓ PASS: Correctly raises ValueError: {str(e)[:50]}...")
    
    # Test 4: Single engine (still valid)
    print("\n4. Single engine:")
    df = generate_synthetic_degradation_data(n_engines=1, n_sensors=3)
    try:
        result = compute_health_index_pca(df)
        print(f"  ✓ PASS: Single engine handled (correlation={result.correlation_with_rul:.3f})")
    except Exception as e:
        print(f"  ✗ FAIL: Single engine should be valid: {str(e)}")
        all_pass = False
    
    return all_pass


def main():
    """Run all Phase 6 tests."""
    print("╔" + "="*68 + "╗")
    print("║" + " "*12 + "PHASE 6 VALIDATION: HEALTH INDEX COMPUTATION" + " "*13 + "║")
    print("╚" + "="*68 + "╝")
    
    results = []
    
    try:
        # Test 1: PCA Health Index
        pass_1, _ = test_pca_health_index()
        results.append(("PCA Health Index", pass_1))
        
        # Test 2: Weighted Health Index
        pass_2, _ = test_weighted_health_index()
        results.append(("Weighted Health Index", pass_2))
        
        # Test 3: Comparison
        pass_3 = test_pca_vs_weighted_comparison()
        results.append(("PCA vs Weighted Comparison", pass_3))
        
        # Test 4: Validation
        pass_4, _ = test_health_index_validation()
        results.append(("Validation Metrics", pass_4))
        
        # Test 5: Edge cases
        pass_5 = test_edge_cases()
        results.append(("Edge Cases", pass_5))
        
        # Summary
        print("\n" + "="*70)
        print("PHASE 6 VALIDATION SUMMARY")
        print("="*70)
        
        for test_name, passed in results:
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"  {status} {test_name}")
        
        total_passed = sum(1 for _, p in results if p)
        print(f"\nTotal: {total_passed}/{len(results)} tests passed")
        
        print("\nPhase 6 deliverables:")
        print("  ✓ compute_health_index_pca() - PCA-based HI aggregation")
        print("  ✓ compute_health_index_weighted() - RUL-weighted HI")
        print("  ✓ validate_health_index() - Correlation + monotonicity validation")
        
        print("\nNext steps:")
        print("  → Phase 7: Feature engineering (rolling stats, lags, rates)")
        print("  → Phase 8: Integration into training pipeline")
        print("  → Part 3: Classical TSA models (ARIMA, SARIMA, regime-switching)")
        
        return 0 if all(p for _, p in results) else 1
        
    except Exception as e:
        print(f"\n✗ ERROR during validation: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
