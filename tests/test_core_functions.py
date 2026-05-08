"""Unit tests for core pipeline functions."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import load_cmapss
from src.data.preprocessing import add_rul_column
from src.data.windowing import create_engine_windows
from src.models.kalman.kalman_filter import kalman_smooth_1d
from src.evaluation.nasa_score import nasa_score


class TestAddRulColumn:
    """Tests for RUL column creation."""

    def test_add_rul_column_basic(self):
        """Test RUL calculation with basic DataFrame."""
        df = pd.DataFrame({
            "engine_id": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
            "sensor_1": [100, 101, 102, 50, 51],
        })
        result = add_rul_column(df, max_rul=100)
        
        # Engine 1: max_cycle=3
        # Cycle 1: RUL = 3 - 1 = 2
        # Cycle 2: RUL = 3 - 2 = 1
        # Cycle 3: RUL = 3 - 3 = 0
        # Engine 2: max_cycle=2
        # Cycle 1: RUL = 2 - 1 = 1
        # Cycle 2: RUL = 2 - 2 = 0
        assert list(result["rul"]) == [2, 1, 0, 1, 0]

    def test_add_rul_column_clipping(self):
        """Test RUL clipping at max_rul."""
        df = pd.DataFrame({
            "engine_id": [1, 1, 1],
            "cycle": [1, 2, 3],
            "sensor_1": [100, 101, 102],
        })
        result = add_rul_column(df, max_rul=1)
        
        # RUL values should be clipped at max_rul=1
        assert result["rul"].max() == 1
        assert list(result["rul"]) == [1, 1, 0]

    def test_add_rul_column_no_negative(self):
        """Test that RUL is never negative."""
        df = pd.DataFrame({
            "engine_id": [1, 1, 1],
            "cycle": [1, 2, 3],
            "sensor_1": [100, 101, 102],
        })
        result = add_rul_column(df, max_rul=10)
        
        assert (result["rul"] >= 0).all()


class TestKalmanSmooth:
    """Tests for Kalman smoothing."""

    def test_kalman_smooth_1d_basic(self):
        """Test 1D Kalman filter."""
        series = np.array([1.0, 1.1, 0.9, 1.2, 1.0])
        smoothed = kalman_smooth_1d(series, process_variance=1e-5, measurement_variance=1e-2)
        
        # Smoothed series should have same length
        assert len(smoothed) == len(series)
        # Smoothed should be "smoother" (less variance)
        assert np.std(smoothed) <= np.std(series)

    def test_kalman_smooth_1d_constant_series(self):
        """Test Kalman filter on constant series."""
        series = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        smoothed = kalman_smooth_1d(series, process_variance=1e-5, measurement_variance=1e-2)
        
        # Should stay approximately constant
        assert np.allclose(smoothed, 1.0, atol=0.01)

    def test_kalman_smooth_1d_preserves_trend(self):
        """Test that Kalman filter preserves upward trend."""
        series = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        smoothed = kalman_smooth_1d(series, process_variance=1e-5, measurement_variance=1e-2)
        
        # Smoothed should still be increasing
        assert smoothed[-1] > smoothed[0]


class TestCreateEngineWindows:
    """Tests for windowing function."""

    def test_create_engine_windows_basic(self):
        """Test basic window creation."""
        df = pd.DataFrame({
            "engine_id": [1, 1, 1, 1, 1],
            "cycle": [1, 2, 3, 4, 5],
            "sensor_1": [10.0, 11.0, 12.0, 13.0, 14.0],
            "sensor_2": [20.0, 21.0, 22.0, 23.0, 24.0],
            "rul": [4, 3, 2, 1, 0],
        })
        
        X, y = create_engine_windows(
            df,
            feature_columns=["sensor_1", "sensor_2"],
            target_column="rul",
            window_size=2,
        )
        
        # With 5 samples and window_size=2:
        # Windows: [1,2], [2,3], [3,4], [4,5] → 4 windows
        assert X.shape[0] == 4
        assert X.shape[1] == 2  # window_size
        assert X.shape[2] == 2  # n_features
        assert len(y) == 4

    def test_create_engine_windows_multi_engine(self):
        """Test that windows don't cross engine boundaries."""
        df = pd.DataFrame({
            "engine_id": [1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 1, 2, 3],
            "sensor_1": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            "rul": [2, 1, 0, 2, 1, 0],
        })
        
        X, y = create_engine_windows(
            df,
            feature_columns=["sensor_1"],
            target_column="rul",
            window_size=2,
        )
        
        # Engine 1: 3 samples → 2 windows
        # Engine 2: 3 samples → 2 windows
        # Total: 4 windows (no cross-engine)
        assert X.shape[0] == 4

    def test_create_engine_windows_insufficient_samples(self):
        """Test behavior when engine has fewer samples than window_size."""
        df = pd.DataFrame({
            "engine_id": [1],
            "cycle": [1],
            "sensor_1": [10.0],
            "rul": [4],
        })
        
        X, y = create_engine_windows(
            df,
            feature_columns=["sensor_1"],
            target_column="rul",
            window_size=5,
        )
        
        # Should produce 0 windows (insufficient samples)
        assert X.shape[0] == 0
        assert len(y) == 0


class TestNasaScore:
    """Tests for NASA asymmetric scoring function."""

    def test_nasa_score_perfect_prediction(self):
        """Test NASA score when prediction is perfect."""
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([10.0, 20.0, 30.0])
        
        score = nasa_score(y_true, y_pred)
        assert np.isclose(score, 0.0)

    def test_nasa_score_early_prediction(self):
        """Test NASA score for early prediction (prediction < true)."""
        y_true = np.array([100.0])
        y_pred = np.array([90.0])  # Predicted 10 units too early
        
        score = nasa_score(y_true, y_pred)
        # d = 90 - 100 = -10
        # loss = exp(-(-10)/13) - 1 = exp(10/13) - 1 ≈ 0.238
        assert score > 0
        assert score < 1  # Early predictions penalized lightly

    def test_nasa_score_late_prediction(self):
        """Test NASA score for late prediction (prediction > true)."""
        y_true = np.array([100.0])
        y_pred = np.array([110.0])  # Predicted 10 units too late
        
        score = nasa_score(y_true, y_pred)
        # d = 110 - 100 = 10
        # loss = exp(10/10) - 1 = exp(1) - 1 ≈ 1.718
        assert score > 1  # Late predictions penalized heavily

    def test_nasa_score_late_heavier_than_early(self):
        """Test that late predictions are penalized more than early."""
        y_true = np.array([100.0, 100.0])
        y_early = np.array([90.0])  # 10 units early
        y_late = np.array([110.0])  # 10 units late
        
        score_early = nasa_score(y_true[:1], y_early)
        score_late = nasa_score(y_true[1:], y_late)
        
        # Late should have higher (worse) score
        assert score_late > score_early

    def test_nasa_score_array_input(self):
        """Test NASA score with array inputs."""
        y_true = np.array([50.0, 100.0, 150.0])
        y_pred = np.array([45.0, 105.0, 160.0])
        
        score = nasa_score(y_true, y_pred)
        assert isinstance(score, (float, np.floating))
        assert score >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
