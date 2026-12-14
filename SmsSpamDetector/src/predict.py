"""Classify raw SMS messages as ham or spam.

Run from the project directory:

    python -m src.predict --input data/sms_spam.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .config import RESULTS_DIR
from .data import TEXT_COLUMN, get_text


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Classify SMS messages.")
    parser.add_argument(
        "--model",
        default=str(RESULTS_DIR / "models" / "best_model.joblib"),
        help="Path to the joblib bundle produced by src.train.",
    )
    parser.add_argument("--input", required=True, help="CSV containing a message column.")
    parser.add_argument(
        "--output",
        default=str(RESULTS_DIR / "predictions.csv"),
        help="Where to write the CSV with the predicted label.",
    )
    return parser.parse_args(argv)


def run_prediction(args) -> pd.DataFrame:
    bundle = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    if bundle["text_column"] not in frame.columns:
        raise ValueError(
            f"Input must contain a {bundle['text_column']!r} column"
        )
    predictions = bundle["model"].predict(get_text(frame))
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
