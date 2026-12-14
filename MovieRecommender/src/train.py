"""Train the matrix-factorization recommender and generate recommendations.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_SEED, RESULTS_DIR
from .data import TARGET, load_raw
from .model import MatrixFactorization
from .modeling import plot_predictions, plot_training_curve, rating_metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a movie recommender.")
    parser.add_argument("--data", default=None, help="Optional ratings CSV path.")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Artifact directory.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--factors", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args(argv)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw(Path(args.data) if args.data else None)
    rng = np.random.default_rng(args.seed)
    test_mask = rng.random(len(frame)) < args.test_size
    train = frame.loc[~test_mask].reset_index(drop=True)
    test = frame.loc[test_mask].reset_index(drop=True)
    print(
        f"Ratings: {len(frame):,} | train {len(train):,} | test {len(test):,} | users {frame['user_id'].nunique()} | movies {frame['movie_id'].nunique()}"
    )

    global_mean = float(train[TARGET].mean())
    baseline_predictions = np.full(len(test), global_mean)
    baseline_metrics = rating_metrics(test[TARGET], baseline_predictions)

    model = MatrixFactorization(
        n_factors=args.factors,
        epochs=args.epochs,
        seed=args.seed,
    ).fit(train)
    predictions = model.predict(test)
    model_metrics = rating_metrics(test[TARGET], predictions)

    bundle = {
        "model": model,
        "user_column": "user_id",
        "movie_column": "movie_id",
        "target": TARGET,
        "metadata": {
            "rows_train": int(len(train)),
            "rows_test": int(len(test)),
            "factors": int(args.factors),
            "epochs": int(args.epochs),
            "seed": int(args.seed),
            "baseline_metrics": baseline_metrics,
            "model_metrics": model_metrics,
        },
    }
    bundle_path = model_dir / "recommender.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "dataset": {
            "rows": int(len(frame)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "users": int(frame["user_id"].nunique()),
            "movies": int(frame["movie_id"].nunique()),
            "test_size": float(args.test_size),
            "seed": int(args.seed),
        },
        "global_mean": global_mean,
        "baseline_global_mean": baseline_metrics,
        "matrix_factorization": model_metrics,
        "training_history": [float(value) for value in model.history_],
        "factors": int(args.factors),
        "epochs": int(args.epochs),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions_path = out_dir / "predictions_test.csv"
    pd.DataFrame(
        {
            "user_id": test["user_id"].to_numpy(),
            "movie_id": test["movie_id"].to_numpy(),
            "observed": test[TARGET].to_numpy(),
            "predicted": predictions,
        }
    ).to_csv(predictions_path, index=False)

    genre_lookup = frame.drop_duplicates("movie_id").set_index("movie_id")["genre"]
    recommendations = []
    for user_id in sorted(frame["user_id"].unique())[:10]:
        rated = set(train.loc[train["user_id"] == user_id, "movie_id"])
        candidates = np.array(
            [movie for movie in sorted(frame["movie_id"].unique()) if movie not in rated]
        )
        pairs = pd.DataFrame(
            {"user_id": np.full(len(candidates), user_id), "movie_id": candidates}
        )
        scores = model.predict(pairs)
        top = np.argsort(scores)[-args.top_k :][::-1]
        for rank, index in enumerate(top, start=1):
            recommendations.append(
                {
                    "user_id": int(user_id),
                    "rank": rank,
                    "movie_id": int(candidates[index]),
                    "genre": int(genre_lookup.loc[candidates[index]]),
                    "predicted_rating": round(float(scores[index]), 3),
                }
            )
    recommendations_path = out_dir / "recommendations.csv"
    pd.DataFrame(recommendations).to_csv(recommendations_path, index=False)

    plot_training_curve(model.history_, figure_dir / "training_curve.png")
    plot_predictions(
        test[TARGET], predictions, figure_dir / "predictions_vs_actual.png"
    )

    print(
        "Baseline (global mean): "
        f"RMSE {baseline_metrics['rmse']:.3f} | MAE {baseline_metrics['mae']:.3f}"
    )
    print(
        "Matrix factorization: "
        f"RMSE {model_metrics['rmse']:.3f} | MAE {model_metrics['mae']:.3f} | R2 {model_metrics['r2']:.3f}"
    )
    print(
        f"Recommendations for the first 10 users written ({len(recommendations)} rows)"
    )
    print("\nArtifacts:")
    for artifact in (
        metrics_path,
        bundle_path,
        predictions_path,
        recommendations_path,
        figure_dir,
    ):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
