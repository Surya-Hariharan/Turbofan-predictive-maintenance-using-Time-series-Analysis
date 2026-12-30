"""Train a model: python scripts/train.py --dataset FD001 --model bilstm"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data.ingestion import DATASETS
from src.models.networks import MODELS
from src.models.trainer import LOSSES
from src.pipeline.training import checkpoint_path, train


def main() -> None:
    config = load_config()
    training = config["training"]
    parser = argparse.ArgumentParser(description="Train a model and save its checkpoint.")
    parser.add_argument("--dataset", choices=DATASETS, default="FD001")
    parser.add_argument("--model", choices=MODELS, default="bilstm")
    parser.add_argument("--epochs", type=int, default=training["epochs"])
    parser.add_argument("--seed", type=int, default=training["seed"])
    parser.add_argument("--loss", choices=LOSSES, default=training["loss"])
    parser.add_argument("--kalman", action="store_true", default=config["data"]["kalman"]["enabled"])
    args = parser.parse_args()
    training.update(epochs=args.epochs, loss=args.loss)
    config["data"]["kalman"]["enabled"] = args.kalman

    predictor, _ = train(args.dataset, args.model, config, args.seed)
    validation = predictor.info["validation"]
    print(f"Best epoch {predictor.info['best_epoch']} of {predictor.info['epochs']}")
    print(f"Validation: RMSE {validation['rmse']:.2f}, MAE {validation['mae']:.2f}, R² {validation['r2']:.3f}")
    print(f"Saved {checkpoint_path(args.dataset, args.model)}")


if __name__ == "__main__":
    main()
