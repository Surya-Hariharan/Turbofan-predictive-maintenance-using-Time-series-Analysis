
import os
import sys
import pandas as pd
import numpy as np

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.ingestion import load_cmapss
from src.data.preprocessing import detect_constant_sensors, add_rul_column

def verify_dataset(file_path):
    print(f"\nVerifying: {file_path}")
    if not os.path.exists(file_path):
        print(f"FAILED: File {file_path} not found.")
        return

    try:
        df = load_cmapss(file_path)
        n_engines = df['engine_id'].nunique()
        n_rows = len(df)
        
        # Check cycles
        engine_cycles = df.groupby('engine_id')['cycle'].max()
        avg_cycles = engine_cycles.mean()
        min_cycles = engine_cycles.min()
        max_cycles = engine_cycles.max()
        
        # Check constant sensors
        const_sensors = detect_constant_sensors(df, threshold=1e-6)
        
        # Check missing values
        missing_vals = df.isnull().sum().sum()
        
        print(f"  - Engines: {n_engines}")
        print(f"  - Total Rows: {n_rows}")
        print(f"  - Avg Cycles per Engine: {avg_cycles:.1f}")
        print(f"  - Cycle Range: [{min_cycles}, {max_cycles}]")
        print(f"  - Missing Values: {missing_vals}")
        print(f"  - Constant Sensors: {len(const_sensors)} ({', '.join(const_sensors)})")
        
        if n_rows > 0 and missing_vals == 0:
            print("  - Status: PASSED")
        else:
            print("  - Status: WARNING (Check details)")
            
    except Exception as e:
        print(f"  - Status: FAILED with error: {str(e)}")

def main():
    data_dir = os.path.join("data", "raw", "CMaps")
    datasets = ["FD001", "FD002", "FD003", "FD004"]
    
    print("="*60)
    print("CMAPSS DATA QUALITY VERIFICATION")
    print("="*60)
    
    for ds in datasets:
        train_file = os.path.join(data_dir, f"train_{ds}.txt")
        verify_dataset(train_file)
        
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
