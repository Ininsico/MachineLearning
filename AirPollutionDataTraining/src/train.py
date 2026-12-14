"""Train, cross-validate, evaluate, and persist AQI models.

Run from the project directory:

    python -m src.train
    python -m src.train --split temporal --tune
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import (
    DEFAULT_CV_FOLDS,
    DEFAULT_DATA_PATH,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    RESULTS_DIR,
    TARGET_COLUMN,
)
from .data import attach_date_index, load_dataset, split_dataset
from .evaluation import (
    cross_validate_models,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_model_comparison,
    plot_predictions,
    plot_residuals,
    regression_metrics,
)
from .features import FEATURE_COLUMNS, build_features, get_target
from .models import build_model_zoo, tune_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and evaluate AQI regression models."
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Path to the raw daily dataset (CSV).",
    )
    parser.add_argument(
        "--out",
        default=str(RESULTS_DIR),
        help="Directory for metrics, model bundle, predictions, and figures.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of rows held out for final evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for splitting and model fitting.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--split",
        choices=["random", "temporal"],
        default="random",
        help="Hold-out strategy: shuffled random split or last-N-days temporal split.",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated subset of models to evaluate (default: all).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run randomized hyper-parameter search before cross-validation.",
    )
    parser.add_argument(
        "--tune-iter",
        type=int,
        default=15,
        help="Randomized-search iterations per tunable model.",
    )
    return parser.parse_args(argv)


def _metrics_from(metrics: dict) -> dict:
    return {key: float(value) for key, value in metrics.items()}


def run_training(args) -> dict:
    data_path = Path(args.data)
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {data_path}")
    frame = attach_date_index(load_dataset(data_path))
    print(f"  {len(frame):,} rows | {frame['observed_on'].min().date()} to {frame['observed_on'].max().date()}")

    train_df, test_df = split_dataset(
        frame, test_size=args.test_size, seed=args.seed, strategy=args.split
    )
    X_train = build_features(train_df)
    y_train = get_target(train_df)
    X_test = build_features(test_df)
    y_test = get_target(test_df)
    print(
        f"Split: {args.split} | train {len(train_df):,} rows | test {len(test_df):,} rows"
    )

    model_names = None
    if args.models:
        model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    zoo = build_model_zoo(seed=args.seed, names=model_names)

    if args.tune:
        print(f"Tuning tunable models ({args.tune_iter} randomized-search iterations)...")
        zoo = {
            name: tune_model(
                name,
                model,
                X_train,
                y_train,
                folds=args.folds,
                seed=args.seed,
                n_iter=args.tune_iter,
            )
            for name, model in zoo.items()
        }

    print(f"Cross-validating {len(zoo)} model(s) with {args.folds}-fold CV...")
    cv_results = cross_validate_models(
        zoo, X_train, y_train, folds=args.folds, seed=args.seed
    )

    best_name = str(cv_results.iloc[0]["model"])
    best_model = zoo[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    test_metrics = regression_metrics(y_test, y_pred)

    bundle = {
        "model": best_model,
        "feature_columns": list(FEATURE_COLUMNS),
        "target": TARGET_COLUMN,
        "metadata": {
            "trained_on": str(data_path),
            "rows_train": int(len(train_df)),
            "rows_test": int(len(test_df)),
            "split": args.split,
            "seed": int(args.seed),
            "cv_folds": int(args.folds),
            "cv_results": cv_results.to_dict(orient="records"),
            "test_metrics": test_metrics,
        },
    }
    bundle_path = model_dir / "best_model.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "dataset": {
            "path": str(data_path),
            "rows": int(len(frame)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "split": args.split,
            "test_size": float(args.test_size),
            "seed": int(args.seed),
            "folds": int(args.folds),
        },
        "features": list(FEATURE_COLUMNS),
        "target": TARGET_COLUMN,
        "cv_results": cv_results.to_dict(orient="records"),
        "best_model": best_name,
        "test_metrics": _metrics_from(test_metrics),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions = pd.DataFrame(
        {
            "observed_on": test_df["observed_on"].to_numpy(),
            "AQI": y_test.to_numpy(),
            "predicted_AQI": y_pred,
            "residual": y_test.to_numpy() - y_pred,
        }
    )
    predictions_path = out_dir / "predictions_test.csv"
    predictions.to_csv(predictions_path, index=False)

    plot_correlation_heatmap(frame, figure_dir / "correlation_heatmap.png")
    plot_model_comparison(cv_results, figure_dir / "model_comparison.png")
    plot_predictions(
        y_test,
        y_pred,
        figure_dir / "predictions_vs_actual.png",
        title=f"{best_name} — hold-out test",
    )
    plot_residuals(y_test, y_pred, figure_dir / "residuals.png")
    importance = plot_feature_importance(
        best_model, FEATURE_COLUMNS, figure_dir / "feature_importance.png"
    )
    if importance is not None:
        importance.to_csv(out_dir / "feature_importance.csv", index=False)

    display = cv_results.rename(
        columns={
            "cv_rmse_mean": "CV RMSE",
            "cv_rmse_std": "RMSE std",
            "cv_mae_mean": "CV MAE",
            "cv_r2_mean": "CV R2",
            "cv_r2_std": "R2 std",
            "rank": "#",
        }
    )
    print("\nCross-validation results (sorted by RMSE):")
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model: {best_name}")
    print(
        "Hold-out test: "
        f"RMSE {test_metrics['rmse']:.3f} | "
        f"MAE {test_metrics['mae']:.3f} | "
        f"R2 {test_metrics['r2']:.4f}"
    )
    print("\nArtifacts:")
    for artifact in (
        metrics_path,
        bundle_path,
        predictions_path,
        figure_dir,
    ):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
