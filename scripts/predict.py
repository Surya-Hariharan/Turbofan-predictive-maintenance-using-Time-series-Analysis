"""Predict the test engines: python scripts/predict.py --dataset FD001 --model bilstm"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ingestion import DATASETS
from src.models.networks import MODELS
from src.models.predictor import Predictor
from src.pipeline.inference import predict_test_set, save_predictions, score
from src.pipeline.training import checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a trained model on the official test engines.")
    parser.add_argument("--dataset", choices=DATASETS, default="FD001")
    parser.add_argument("--model", choices=MODELS, default="bilstm")
    args = parser.parse_args()

    predictor = Predictor.load(checkpoint_path(args.dataset, args.model))
    predictions = predict_test_set(predictor, args.dataset)
    path = save_predictions(predictions, args.dataset, args.model)

    print(f"{args.model} on {args.dataset}: {predictions['engine_id'].nunique()} test engines, last cycle of each")
    for target, metrics in score(predictions, predictor.info["max_rul"]).items():
        print(
            f"  {target:8s} RMSE {metrics['rmse']:6.2f}  MAE {metrics['mae']:6.2f}  "
            f"R² {metrics['r2']:.3f}  NASA {metrics['nasa']:.0f}"
        )
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
