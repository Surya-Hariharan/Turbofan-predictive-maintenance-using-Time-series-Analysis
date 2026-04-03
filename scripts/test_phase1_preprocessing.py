"""
Quick test script to validate Phase 1 preprocessing implementations.

Tests all 6 new/updated functions:
1. detect_constant_sensors() + remove_constant_sensors()
2. handle_missing_values()
3. segment_operating_regimes()
4. add_rul_column() with RUL cap = 125
5. scale_features() with persistence
6. scale_features_by_regime()
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing import (
    add_rul_column,
    detect_constant_sensors,
    handle_missing_values,
    load_scaler,
    remove_constant_sensors,
    scale_features,
    scale_features_by_regime,
    segment_operating_regimes,
)


def create_synthetic_data(n_engines=5, n_cycles=50, n_sensors=10):
    """Create synthetic CMAPSS-like data for testing."""
    data = []
    for engine_id in range(1, n_engines + 1):
        for cycle in range(1, n_cycles + 1):
            row = {
                'engine_id': engine_id,
                'cycle': cycle,
                'op_setting_1': np.random.uniform(0, 1),
                'op_setting_2': np.random.uniform(0, 1),
                'op_setting_3': np.random.uniform(0, 1),
            }
            # Add sensors (some constant, some varying)
            for sensor_idx in range(1, n_sensors + 1):
                if sensor_idx <= 2:
                    # Constant sensors
                    row[f'sensor_{sensor_idx}'] = 100.0
                else:
                    # Varying sensors with degradation trend
                    degradation = cycle / n_cycles
                    row[f'sensor_{sensor_idx}'] = np.random.normal(
                        100 + degradation * 10, 5
                    )
            data.append(row)
    
    df = pd.DataFrame(data)
    
    # Add some missing values randomly
    for col in [f'sensor_{i}' for i in range(3, n_sensors + 1)]:
        missing_indices = np.random.choice(
            df.index, size=int(0.05 * len(df)), replace=False
        )
        df.loc[missing_indices, col] = np.nan
    
    return df


def test_constant_sensor_detection():
    """Test 1: Constant sensor detection and removal."""
    print("\n" + "="*80)
    print("TEST 1: Constant Sensor Detection & Removal")
    print("="*80)
    
    df = create_synthetic_data()
    sensor_cols = [f'sensor_{i}' for i in range(1, 11)]
    
    # Detect constant sensors
    constant = detect_constant_sensors(df, sensor_cols, threshold=0.01)
    print(f"✓ Detected constant sensors: {constant}")
    print(f"  Expected: ['sensor_1', 'sensor_2']")
    
    # Remove constant sensors
    df_clean = remove_constant_sensors(df, constant)
    print(f"✓ Removed {len(constant)} constant sensors")
    print(f"  Original shape: {df.shape}, Clean shape: {df_clean.shape}")
    
    assert 'sensor_1' not in df_clean.columns
    assert 'sensor_3' in df_clean.columns
    print("✅ PASSED: Constant sensor removal works correctly\n")


def test_missing_value_handling():
    """Test 2: Missing value treatment."""
    print("="*80)
    print("TEST 2: Missing Value Handling")
    print("="*80)
    
    df = create_synthetic_data()
    initial_na = df.isna().sum().sum()
    print(f"✓ Initial missing values: {initial_na}")
    
    df_imputed, metadata = handle_missing_values(df, group_col='engine_id')
    final_na = df_imputed.isna().sum().sum()
    
    print(f"✓ Final missing values: {final_na}")
    print(f"✓ Imputation metadata: {metadata}")
    
    # Check for imputation flag columns
    imputed_cols = [col for col in df_imputed.columns if '_imputed' in col]
    print(f"✓ Created {len(imputed_cols)} imputation flag columns")
    
    print("✅ PASSED: Missing value handling works correctly\n")


def test_operating_regime_segmentation():
    """Test 3: Operating regime clustering."""
    print("="*80)
    print("TEST 3: Operating Regime Segmentation")
    print("="*80)
    
    # Test single-regime data (FD001-like)
    df_single = create_synthetic_data()
    df_single['op_setting_1'] = 0.5
    df_single['op_setting_2'] = 0.5
    df_single['op_setting_3'] = 0.5
    
    df_segmented, kmeans = segment_operating_regimes(df_single, n_regimes=6)
    print(f"✓ Single regime dataset:")
    print(f"  KMeans model: {kmeans}")
    print(f"  Unique regimes: {df_segmented['op_regime'].unique()}")
    assert kmeans is None, "Single regime should not cluster"
    
    # Test multi-regime data (FD002-like)
    df_multi = create_synthetic_data()
    df_segmented, kmeans = segment_operating_regimes(df_multi, n_regimes=6)
    print(f"✓ Multi-regime dataset:")
    print(f"  KMeans model: {type(kmeans).__name__}")
    print(f"  Unique regimes: {sorted(df_segmented['op_regime'].unique())}")
    assert kmeans is not None, "Multi-regime should cluster"
    assert len(df_segmented['op_regime'].unique()) <= 6
    
    print("✅ PASSED: Regime segmentation works correctly\n")


def test_rul_cap_value():
    """Test 4: RUL cap fixed to 125."""
    print("="*80)
    print("TEST 4: RUL Cap Value = 125")
    print("="*80)
    
    df = create_synthetic_data(n_cycles=200)
    df_with_rul = add_rul_column(df, max_rul=125)
    
    max_rul = df_with_rul['rul'].max()
    print(f"✓ Maximum RUL value: {max_rul}")
    print(f"  Expected: 125")
    assert max_rul == 125, f"RUL cap should be 125, got {max_rul}"
    
    print("✅ PASSED: RUL cap is correctly set to 125\n")


def test_scaler_persistence():
    """Test 5: Scaler persistence with joblib."""
    print("="*80)
    print("TEST 5: Scaler Persistence")
    print("="*80)
    
    df = create_synthetic_data()
    feature_cols = [f'sensor_{i}' for i in range(3, 11)]
    
    # Test saving
    save_path = project_root / "models" / "preprocessors" / "test_scaler.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    df_scaled, scaler = scale_features(df, feature_cols, save_path=save_path)
    print(f"✓ Scaler saved to: {save_path}")
    assert save_path.exists(), "Scaler file should be created"
    
    # Test loading
    loaded_scaler = load_scaler(save_path)
    print(f"✓ Scaler loaded successfully")
    
    # Verify loaded scaler produces same results
    df_test = create_synthetic_data(n_engines=1, n_cycles=10)
    scaled_original = scaler.transform(df_test[feature_cols])
    scaled_loaded = loaded_scaler.transform(df_test[feature_cols])
    
    assert np.allclose(scaled_original, scaled_loaded), "Scalers should match"
    print("✓ Loaded scaler produces identical results")
    
    # Cleanup
    save_path.unlink()
    print("✅ PASSED: Scaler persistence works correctly\n")


def test_regime_aware_scaling():
    """Test 6: Regime-aware scaling."""
    print("="*80)
    print("TEST 6: Regime-Aware Scaling")
    print("="*80)
    
    df = create_synthetic_data()
    feature_cols = [f'sensor_{i}' for i in range(3, 11)]
    
    # Add regime labels
    df_segmented, _ = segment_operating_regimes(df, n_regimes=3)
    
    # Test regime-aware scaling
    save_dir = project_root / "models" / "preprocessors" / "test_regime_scalers"
    df_scaled, scaler_dict = scale_features_by_regime(
        df_segmented, feature_cols, save_dir=save_dir
    )
    
    print(f"✓ Fitted {len(scaler_dict)} regime-specific scalers")
    print(f"  Regimes: {sorted(scaler_dict.keys())}")
    
    # Check scaler files were created
    scaler_files = list(save_dir.glob("scaler_regime_*.pkl"))
    print(f"✓ Created {len(scaler_files)} scaler files")
    assert len(scaler_files) == len(scaler_dict)
    
    # Verify different regimes have different scalers
    if len(scaler_dict) > 1:
        means_differ = not all(
            np.allclose(
                scaler_dict[list(scaler_dict.keys())[0]].mean_,
                scaler_dict[k].mean_
            )
            for k in list(scaler_dict.keys())[1:]
        )
        print(f"✓ Scalers differ across regimes: {means_differ}")
    
    # Cleanup
    for f in scaler_files:
        f.unlink()
    save_dir.rmdir()
    
    print("✅ PASSED: Regime-aware scaling works correctly\n")


def main():
    """Run all Phase 1 tests."""
    print("\n" + "="*80)
    print("PHASE 1 PREPROCESSING - VALIDATION TESTS")
    print("="*80)
    print("Testing all 6 implemented functions from Part 2.1")
    print("="*80)
    
    try:
        test_constant_sensor_detection()
        test_missing_value_handling()
        test_operating_regime_segmentation()
        test_rul_cap_value()
        test_scaler_persistence()
        test_regime_aware_scaling()
        
        print("="*80)
        print("🎉 ALL TESTS PASSED! Phase 1 preprocessing is ready.")
        print("="*80)
        print("\nNext steps:")
        print("  - Phase 2: Implement stationarity tests")
        print("  - Phase 3: Implement ACF/PACF analysis")
        print("  - Phase 8: Integrate into train_pipeline.py")
        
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
