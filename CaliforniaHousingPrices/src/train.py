"""Train, benchmark, and evaluate the California Housing Prices regressors.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEFAULT_SEED, RESULTS_DIR
from .data import TARGET, build_features, get_target, load_raw
from .modeling import (
    cross_validate_models,
    plot_feature_importance,
    plot_model_comparison,
    plot_predictions,
    plot_residuals,
    regression_metrics,
)
from .models import build_models


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train California Housing Prices regressors.")
    parser.add_argument("--data", default=None, help="Optional raw dataset path.")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Artifact directory.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args(argv)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw(Path(args.data) if args.data else None)
    X = build_features(frame)
    y = get_target(frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )
    print(f"Rows: {len(frame):,} | train {len(X_train):,} | test {len(X_test):,}")

    models = build_models(seed=args.seed)
    cv_results = cross_validate_models(
        models, X_train, y_train, folds=args.folds, seed=args.seed
    )
    best_name = str(cv_results.iloc[0]["model"])
    best_model = models[best_name].fit(X_train, y_train)
    predictions = best_model.predict(X_test)
    test_metrics = regression_metrics(y_test, predictions)

    bundle = {
        "model": best_model,
        "feature_columns": list(X.columns),
        "target": TARGET,
        "metadata": {
            "best_model": best_name,
            "rows_train": int(len(X_train)),
            "rows_test": int(len(X_test)),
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
            "rows": int(len(frame)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "seed": int(args.seed),
            "test_size": float(args.test_size),
            "folds": int(args.folds),
        },
        "target": TARGET,
        "features": list(X.columns),
        "cv_results": cv_results.to_dict(orient="records"),
        "best_model": best_name,
        "test_metrics": test_metrics,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            "observed": y_test.to_numpy(),
            "predicted": predictions,
            "residual": y_test.to_numpy() - predictions,
        }
    ).to_csv(out_dir / "predictions_test.csv", index=False)

    plot_model_comparison(cv_results, figure_dir / "model_comparison.png")
    plot_predictions(y_test, predictions, figure_dir / "predictions_vs_actual.png")
    plot_residuals(y_test, predictions, figure_dir / "residuals.png")
    importance = plot_feature_importance(
        best_model, list(X.columns), figure_dir / "feature_importance.png"
    )
    if importance is not None:
        importance.to_csv(out_dir / "feature_importance.csv", index=False)

    display = cv_results.rename(
        columns={
            "cv_rmse_mean": "CV RMSE",
            "cv_rmse_std": "RMSE std",
            "cv_mae_mean": "CV MAE",
            "cv_mae_std": "MAE std",
            "cv_r2_mean": "CV R2",
            "cv_r2_std": "R2 std",
            "rank": "#",
        }
    )
    print("\nCross-validation results:")
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model: {best_name}")
    print(
        "Hold-out test: "
        + " | ".join(f"{name} {value:.4f}" for name, value in test_metrics.items())
    )
    print("\nArtifacts:")
    for artifact in (
        metrics_path,
        bundle_path,
        out_dir / "predictions_test.csv",
        figure_dir,
    ):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
