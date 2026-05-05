
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
from dotenv import load_dotenv

load_dotenv()

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.preprocessing import add_rul_column, remove_constant_sensors, handle_missing_values, scale_features, detect_constant_sensors
from src.features.health_index import compute_health_index_pca
from src.analysis.stationarity import run_adf_test, run_kpss_test, run_pp_test
from src.models.tsa.regime_switching import fit_tar
from src.models.deep_learning.lstm_model import BiLSTMModel
from src.data.windowing import create_engine_windows
from src.evaluation.nasa_score import nasa_score

def print_step(step_name, status):
    color = "\033[92m" if status == "PASSED" else "\033[91m"
    reset = "\033[0m"
    print(f"Step: {step_name:<50} | Status: {color}{status}{reset}")

def generate_synthetic_cmapss(n_engines=100, avg_cycles=200):
    """Generate synthetic CMAPSS-shaped data."""
    data_list = []
    for engine_id in range(1, n_engines + 1):
        n_cycles = int(np.random.normal(avg_cycles, 20))
        n_cycles = max(50, n_cycles)
        
        cycles = np.arange(1, n_cycles + 1)
        # 3 operating settings
        op_settings = np.random.normal(0, 1, (n_cycles, 3))
        
        # 21 sensors
        sensors = np.zeros((n_cycles, 21))
        for i in range(21):
            if i in [0, 4, 5, 9, 15, 17, 18]: # Constant sensors
                sensors[:, i] = np.random.normal(10, 0.001, n_cycles)
            else:
                # Add trend
                trend = np.linspace(0, np.random.choice([-1, 1]) * 5, n_cycles)
                noise = np.random.normal(0, 0.5, n_cycles)
                sensors[:, i] = 100 + trend + noise
        
        df_engine = pd.DataFrame(sensors, columns=[f"sensor_{i+1}" for i in range(21)])
        df_engine.insert(0, "engine_id", engine_id)
        df_engine.insert(1, "cycle", cycles)
        for i in range(3):
            df_engine[f"op_setting_{i+1}"] = op_settings[:, i]
            
        data_list.append(df_engine)
        
    return pd.concat(data_list, ignore_index=True)

def main():
    print("\n" + "="*80)
    print("RUNNING INTEGRATION TEST (SYNTHETIC DATA)")
    print("="*80 + "\n")

    try:
        # 1. Generate synthetic data
        df = generate_synthetic_cmapss(n_engines=100)
        assert len(df) > 0, "No data generated"
        print_step("Generate synthetic data", "PASSED")
        
        # 2. Preprocessing
        # Constant sensor removal
        const_sensors = detect_constant_sensors(df, threshold=0.01)
        df_clean = remove_constant_sensors(df, const_sensors)
        # Imputation (synthetic data has no NaNs but function should run)
        df_clean, _ = handle_missing_values(df_clean)
        # Scaling
        sensor_cols = [c for c in df_clean.columns if c.startswith("sensor_")]
        df_scaled, _ = scale_features(df_clean, sensor_cols)
        # RUL calculation
        df_final = add_rul_column(df_scaled, max_rul=125)
        
        assert "rul" in df_final.columns, "RUL column missing"
        print_step("Run preprocessing (sensors, imputation, scaling, RUL)", "PASSED")

        # 3. Compute Health Index
        # compute_health_index_pca returns a HealthIndexResult dataclass
        hi_res = compute_health_index_pca(df_final, sensor_cols, rul_col='rul')
        df_final["health_index"] = hi_res.health_index
        assert "health_index" in df_final.columns, "Health Index missing"
        print_step("Compute Health Index", "PASSED")

        # 4. Run stationarity tests on 3 sensors
        sensors_to_test = sensor_cols[:3]
        engine_1_data = df_final[df_final["engine_id"] == 1]
        for s in sensors_to_test:
            res_adf = run_adf_test(engine_1_data[s])
            res_kpss = run_kpss_test(engine_1_data[s])
            assert "pval" in res_adf and "pval" in res_kpss
        print_step("Run stationarity tests on 3 sensors", "PASSED")

        # 5. Fit ARIMA(1,1,1) on HI of engine 1
        series_hi = engine_1_data["health_index"]
        # statsmodels ARIMA
        arima_model = ARIMA(series_hi, order=(1, 1, 1))
        arima_results = arima_model.fit()
        assert arima_results.aic is not None
        print_step("Fit ARIMA(1,1,1) on HI of engine 1", "PASSED")

        # 6. Fit TAR on HI of engine 1
        # src.models.tsa.regime_switching.fit_tar
        # p=1, max_delay=3, holdout=10
        tar_res = fit_tar(series_hi, p=1, max_delay=3, holdout=10)
        assert tar_res.model_type == "TAR"
        print_step("Fit TAR on HI of engine 1", "PASSED")

        # 7. Build windowed dataset, train BiLSTM for 2 epochs
        window_size = 30
        X, y = create_engine_windows(df_final, sensor_cols, target_column="rul", window_size=window_size)
        
        # Convert to tensors
        X_tensor = torch.from_numpy(X).float()
        y_tensor = torch.from_numpy(y).float().view(-1, 1)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        model = BiLSTMModel(input_size=len(sensor_cols), hidden_size=32, num_layers=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        model.train()
        for epoch in range(2):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        print_step("Build windowed dataset, train BiLSTM for 2 epochs", "PASSED")

        # 8. Run inference, compute RMSE + NASA score
        model.eval()
        with torch.no_grad():
            preds = model(X_tensor).numpy().flatten()
        
        rmse = np.sqrt(mean_squared_error(y, preds))
        score = nasa_score(y, preds)
        
        assert rmse >= 0
        assert isinstance(score, float)
        print_step("Run inference, compute RMSE + NASA score", "PASSED")

        # 9. Assert all outputs have expected shapes/types
        assert isinstance(df_final, pd.DataFrame)
        assert X.ndim == 3
        assert y.ndim == 1
        print_step("Assert all outputs have expected shapes/types", "PASSED")

        print("\n" + "="*80)
        print("ALL INTEGRATION TESTS PASSED")
        print("="*80 + "\n")

    except Exception as e:
        print(f"\nFAILED with error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
