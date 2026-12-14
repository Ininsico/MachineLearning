"""Predict ratings for user/movie pairs.

Run from the project directory:

    python -m src.predict --input data/pairs.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict movie ratings.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "recommender.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV with user_id and movie_id columns.",
    )
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "rating_predictions.csv"),
        help="Where to write predictions.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    required = {bundle["user_column"], bundle["movie_column"]}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Input is missing required columns: " + ", ".join(missing))

    output = frame.copy()
    output[f"predicted_{bundle['target']}"] = bundle["model"].predict(
        frame[[bundle["user_column"], bundle["movie_column"]]]
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output):,} rating predictions to {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
