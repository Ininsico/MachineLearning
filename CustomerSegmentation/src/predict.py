"""Assign customers to learned segments.

Run from the project directory:

    python -m src.predict --input data/Mall_Customers.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR
from .data import FEATURE_COLUMNS, build_features


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Assign customers to segments.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "kmeans.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument("--input", required=True, help="CSV with mall customer rows.")
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "segments.csv"),
        help="Where to write the CSV with the cluster column.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    features = build_features(frame)[bundle["feature_columns"]]
    scaled = bundle["scaler"].transform(features)
    output = frame.copy()
    output["cluster"] = bundle["model"].predict(scaled)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Assigned {len(output):,} customers to {bundle['model'].n_clusters} segments")
    print(f"Wrote {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
