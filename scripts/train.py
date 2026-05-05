
import os
import sys
import torch
import joblib
import argparse

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.train_pipeline import prepare_train_val_data
from src.models.deep_learning.trainer import train_model

def main():
    parser = argparse.ArgumentParser(description="Train BiLSTM model on CMAPSS data.")
    parser.add_argument("--dataset", type=str, default="FD001", help="Dataset name (FD001, FD002, FD003, FD004)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--window_size", type=int, default=30, help="Window size")
    parser.add_argument("--max_rul", type=int, default=125, help="Maximum RUL value for clipping")
    
    args = parser.parse_args()
    
    dataset_file = f"train_{args.dataset}.txt"
    model_save_path = os.path.join("models", "lstm", f"bilstm_{args.dataset}.pt")
    scaler_save_path = os.path.join("models", "lstm", f"scaler_{args.dataset}.joblib")
    
    os.makedirs(os.path.join("models", "lstm"), exist_ok=True)
    
    print(f"\nStarting training on {args.dataset}...")
    
    try:
        X_train, y_train, X_val, y_val, scaler = prepare_train_val_data(
            dataset_file,
            window_size=args.window_size,
            max_rul=args.max_rul
        )
        
        model = train_model(
            X_train,
            y_train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )
        
        # Save model and scaler
        torch.save(model.state_dict(), model_save_path)
        joblib.dump(scaler, scaler_save_path)
        
        print(f"\nTraining complete!")
        print(f"Model saved to: {model_save_path}")
        print(f"Scaler saved to: {scaler_save_path}")
        
    except Exception as e:
        print(f"\nTraining FAILED: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
