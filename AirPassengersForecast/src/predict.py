"""Forecast passengers for a CSV of monthly rows.

Run from the project directory:

    python -m src.predict --input data/airline-passengers.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR
from .data import build_features, load_raw


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Forecast monthly passengers.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "best_model.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV with Month and Passengers history (at least 13 rows).",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "forecasts.csv"),
        help="Where to write the CSV with predicted passengers.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = load_raw(args.input)
    features = build_features(frame)
    mask = features.notna().all(axis=1)
    output = frame.loc[mask].copy()
    output["predicted_Passengers"] = bundle["model"].predict(
        features.loc[mask, bundle["feature_columns"]]
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output):,} forecasts to {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
