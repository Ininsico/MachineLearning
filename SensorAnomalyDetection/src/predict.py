"""Score sensor readings for anomalies.

Run from the project directory:

    python -m src.predict --input data/readings.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR
from .data import build_features
from .modeling import anomaly_scores


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score sensor readings.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "detector.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument("--input", required=True, help="CSV with sensor reading columns.")
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "anomaly_predictions.csv"),
        help="Where to write the scored CSV.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    features = build_features(frame)[bundle["feature_columns"]]
    scores = anomaly_scores(bundle["model"], features)
    output = frame.copy()
    output["anomaly_score"] = scores
    output["predicted_anomaly"] = (bundle["model"].predict(features) == -1).astype(int)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    flagged = int(output["predicted_anomaly"].sum())
    print(f"Flagged {flagged:,} of {len(output):,} readings as anomalies")
    print(f"Wrote {output_path}")
    return output


def main(argv=None) -> None:
    run_prediction(parse_args(argv))


if __name__ == "__main__":
    main()
