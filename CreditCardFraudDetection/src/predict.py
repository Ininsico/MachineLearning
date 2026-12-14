"""Batch prediction with a trained Credit Card Fraud Detection model.

Run from the project directory:

    python -m src.predict --input path/to/raw.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR
from .data import build_features


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict with a trained Credit Card Fraud Detection model.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "best_model.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Raw CSV with the same columns as the training data.",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "predictions.csv"),
        help="Where to write predictions.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    features = build_features(frame)
    missing = [
        column for column in bundle["feature_columns"] if column not in features.columns
    ]
    if missing:
        raise ValueError("Input is missing required columns: " + ", ".join(missing))
    predictions = bundle["model"].predict(features[bundle["feature_columns"]])
    output = frame.copy()
    output[f"predicted_{bundle['target']}"] = predictions
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output):,} predictions to {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
