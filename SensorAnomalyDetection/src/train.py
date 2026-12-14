"""Fit and evaluate an Isolation Forest on the sensor stream.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import DEFAULT_SEED, RESULTS_DIR
from .data import FEATURE_COLUMNS, TARGET, build_features, get_target, load_raw
from .model import build_detector
from .modeling import (
    anomaly_scores,
    evaluate_anomalies,
    plot_anomaly_scatter,
    plot_score_distribution,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Detect anomalies in sensor readings.")
    parser.add_argument("--data", default=None, help="Optional raw CSV path.")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Artifact directory.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--contamination", type=float, default=0.03)
    return parser.parse_args(argv)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw(Path(args.data) if args.data else None)
    features = build_features(frame)
    labels = get_target(frame)
    print(
        f"Rows: {len(frame):,} | injected anomalies: {int(labels.sum()):,} ({labels.mean():.2%})"
    )

    detector = build_detector(seed=args.seed, contamination=args.contamination)
    detector.fit(features)
    raw_predictions = detector.predict(features)
    predictions = (raw_predictions == -1).astype(int)
    scores = anomaly_scores(detector, features)
    metrics = evaluate_anomalies(labels, predictions, scores)

    bundle = {
        "model": detector,
        "feature_columns": FEATURE_COLUMNS,
        "target": TARGET,
        "contamination": float(args.contamination),
    }
    bundle_path = model_dir / "detector.joblib"
    joblib.dump(bundle, bundle_path)

    metrics_payload = {
        "dataset": {
            "rows": int(len(frame)),
            "anomaly_rate": float(labels.mean()),
            "features": FEATURE_COLUMNS,
            "seed": int(args.seed),
            "contamination": float(args.contamination),
        },
        "test_metrics": metrics,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    scores_frame = frame.copy()
    scores_frame["anomaly_score"] = scores
    scores_frame["predicted_anomaly"] = predictions
    scores_path = out_dir / "scored_readings.csv"
    scores_frame.to_csv(scores_path, index=False)

    plot_score_distribution(scores, labels, figure_dir / "score_distribution.png")
    plot_anomaly_scatter(
        features, predictions, labels, figure_dir / "anomaly_scatter.png"
    )

    print(
        "Detection: "
        + " | ".join(f"{name} {value:.4f}" for name, value in metrics.items())
    )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, scores_path, figure_dir):
        print(f"  {artifact}")

    return metrics_payload


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
