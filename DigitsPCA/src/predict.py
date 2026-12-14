"""Predict digits through the trained PCA pipeline.

Run from the project directory:

    python -m src.predict --input path/to/raw_digits.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR
from .data import build_features


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict digits with the PCA pipeline.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "pca_pipeline.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument("--input", required=True, help="CSV with 64 pixel columns.")
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "digits_predictions.csv"),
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
        raise ValueError("Input is missing pixel columns: " + ", ".join(missing))
    predictions = bundle["pipeline"].predict(features[bundle["feature_columns"]])
    output = frame.copy()
    output["predicted_digit"] = predictions
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output):,} predictions to {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
