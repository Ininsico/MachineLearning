"""Batch prediction with a trained AQI model bundle.

Run from the project directory:

    python -m src.predict --input data/final_dataset.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import MODEL_DIR, RESULTS_DIR
from .features import FEATURE_COLUMNS, build_features


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Predict AQI for raw daily rows using a saved model bundle."
    )
    parser.add_argument(
        "--model",
        default=str(MODEL_DIR / "best_model.joblib"),
        help="Path to the joblib model bundle produced by src.train.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV with the same raw columns as the training dataset.",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "predictions.csv"),
        help="Where to write the CSV with the predicted AQI column.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    features = build_features(frame)

    missing = [column for column in bundle["feature_columns"] if column not in features.columns]
    if missing:
        raise ValueError(
            "Input is missing features expected by the model: " + ", ".join(missing)
        )

    predictions = bundle["model"].predict(features[bundle["feature_columns"]])
    output = frame.copy()
    output["predicted_AQI"] = predictions

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output):,} predictions to {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
