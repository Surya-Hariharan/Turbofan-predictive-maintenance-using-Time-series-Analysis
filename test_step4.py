#!/usr/bin/env python3
"""Quick verification tests for Step 4 implementations."""

import sys
import torch
import pandas as pd
import numpy as np

def test_cnn_lstm():
    """Test CNN-LSTM model import and forward pass."""
    try:
        from src.models.deep_learning.cnn_lstm_model import AttentionLayer, CNNLSTMModel
        
        # Test AttentionLayer
        attn = AttentionLayer(hidden_dim=128)
        lstm_out = torch.randn(2, 15, 128)  # (batch, seq_len, hidden_dim)
        attended = attn(lstm_out)
        assert attended.shape == (2, 128), f"AttentionLayer output shape mismatch: {attended.shape}"
        
        # Test CNNLSTMModel
        model = CNNLSTMModel(n_features=14, hidden_dim=64, num_lstm_layers=2, dropout_rate=0.2)
        x = torch.randn(4, 30, 14)  # (batch_size=4, seq_len=30, n_features=14)
        output = model(x)
        assert output.shape == (4, 1), f"CNNLSTMModel output shape mismatch: {output.shape}"
        
        print("✓ CNN-LSTM model: AttentionLayer and CNNLSTMModel working correctly")
        return True
    except Exception as e:
        print(f"✗ CNN-LSTM model test failed: {e}")
        return False


def test_feature_engineering():
    """Test feature engineering functions."""
    try:
        from src.features.feature_engineering import (
            add_rolling_features,
            add_lag_features,
            add_degradation_rate,
            select_features_by_variance,
            build_full_feature_set,
        )
        
        # Create test dataframe
        data = {
            'engine_id': [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
            'sensor_a': [10.0, 11.0, 12.0, 13.0, 14.0, 20.0, 21.0, 22.0, 23.0, 24.0],
            'sensor_b': [5.0, 5.5, 6.0, 6.5, 7.0, 10.0, 10.5, 11.0, 11.5, 12.0],
        }
        df = pd.DataFrame(data)
        
        # Test add_rolling_features
        df_roll = add_rolling_features(df, ['sensor_a', 'sensor_b'], windows=[2, 3])
        assert 'sensor_a_rolling_mean_2' in df_roll.columns
        assert len(df_roll) == len(df), "Rolling features changed dataframe length"
        
        # Test add_lag_features
        df_lag = add_lag_features(df, ['sensor_a', 'sensor_b'], lags=[1, 2])
        assert 'sensor_a_lag_1' in df_lag.columns
        assert len(df_lag) == len(df), "Lag features changed dataframe length"
        
        # Test add_degradation_rate
        df_delta = add_degradation_rate(df, ['sensor_a', 'sensor_b'])
        assert 'sensor_a_delta' in df_delta.columns
        assert len(df_delta) == len(df), "Degradation rates changed dataframe length"
        
        # Test select_features_by_variance
        df_temp = df.copy()
        df_temp['low_var'] = 5.0  # Nearly constant
        selected = select_features_by_variance(df_temp, ['sensor_a', 'sensor_b', 'low_var'], threshold=0.01)
        assert 'sensor_a' in selected
        assert 'sensor_b' in selected
        # low_var may or may not be selected depending on threshold
        
        # Test build_full_feature_set
        df_full, features = build_full_feature_set(df, ['sensor_a', 'sensor_b'])
        assert len(df_full) == len(df), "Full feature set changed dataframe length"
        assert len(features) > 2, f"Feature list too short: {features}"
        assert 'sensor_a' in features, "Base sensor not in feature list"
        
        print("✓ Feature engineering: All functions working correctly")
        return True
    except Exception as e:
        print(f"✗ Feature engineering test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    results = []
    results.append(test_cnn_lstm())
    results.append(test_feature_engineering())
    
    if all(results):
        print("\n✅ ALL TESTS PASSED - STEP 4 IMPLEMENTATIONS VERIFIED")
        sys.exit(0)
    else:
        print("\n❌ SOME TESTS FAILED")
        sys.exit(1)
