"""Train and evaluate one-step-ahead airline passenger forecasts.

Run from the project directory:

    python -m src.train
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import DEFAULT_SEED, RESULTS_DIR
from .data import TARGET, build_supervised, load_raw
from .modeling import (
    plot_forecast,
    plot_model_comparison,
    plot_residuals,
    regression_metrics,
    time_series_cv,
)
from .models import build_models


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Forecast monthly airline passengers.")
    parser.add_argument("--data", default=None, help="Optional raw dataset path.")
    parser.add_argument("--out", default=str(RESULTS_DIR), help="Artifact directory.")
    parser.add_argument("--horizon", type=int, default=24, help="Months in the hold-out set.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--splits", type=int, default=4)
    return parser.parse_args(argv)


def run_training(args) -> dict:
    out_dir = Path(args.out)
    model_dir = out_dir / "models"
    figure_dir = out_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw(Path(args.data) if args.data else None)
    X, y, aligned = build_supervised(frame)
    if args.horizon < 1 or args.horizon >= len(X):
        raise ValueError("horizon must be between 1 and the number of supervised rows")

    split = len(X) - args.horizon
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(
        f"Rows: {len(frame):,} | supervised {len(X):,} | train {len(X_train):,} | test {len(X_test):,}"
    )

    models = build_models(seed=args.seed)
    cv_results = time_series_cv(models, X_train, y_train, splits=args.splits)
    best_name = str(cv_results.iloc[0]["model"])
    best_model = models[best_name].fit(X_train, y_train)
    predictions = best_model.predict(X_test)

    baseline_predictions = X_test["lag_12"].to_numpy()
    test_metrics = regression_metrics(y_test, predictions)
    baseline_metrics = regression_metrics(y_test, baseline_predictions)

    bundle = {
        "model": best_model,
        "feature_columns": list(X.columns),
        "target": TARGET,
        "metadata": {
            "best_model": best_name,
            "rows_train": int(len(X_train)),
            "rows_test": int(len(X_test)),
            "seed": int(args.seed),
            "cv_results": cv_results.to_dict(orient="records"),
            "test_metrics": test_metrics,
            "baseline_metrics": baseline_metrics,
        },
    }
    bundle_path = model_dir / "best_model.joblib"
    joblib.dump(bundle, bundle_path)

    metrics = {
        "dataset": {
            "rows": int(len(frame)),
            "supervised_rows": int(len(X)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "horizon": int(args.horizon),
            "seed": int(args.seed),
            "splits": int(args.splits),
            "period": f"{frame['Month'].min().date()} to {frame['Month'].max().date()}",
        },
        "features": list(X.columns),
        "target": TARGET,
        "cv_results": cv_results.to_dict(orient="records"),
        "best_model": best_name,
        "test_metrics": test_metrics,
        "baseline_seasonal_naive": baseline_metrics,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions_path = out_dir / "predictions_test.csv"
    pd.DataFrame(
        {
            "Month": aligned["Month"].iloc[split:].to_numpy(),
            "observed": y_test.to_numpy(),
            "predicted": predictions,
            "baseline_seasonal_naive": baseline_predictions,
        }
    ).to_csv(predictions_path, index=False)

    plot_model_comparison(cv_results, figure_dir / "model_comparison.png")
    plot_forecast(
        aligned["Month"].iloc[split:].to_numpy(),
        y_test.to_numpy(),
        predictions,
        baseline_predictions,
        figure_dir / "forecast.png",
        title=f"{best_name} - last {args.horizon} months hold-out",
    )
    plot_residuals(y_test, predictions, figure_dir / "residuals.png")

    display = cv_results.rename(
        columns={
            "cv_rmse_mean": "CV RMSE",
            "cv_rmse_std": "RMSE std",
            "cv_mae_mean": "CV MAE",
            "cv_r2_mean": "CV R2",
            "rank": "#",
        }
    )
    print("\nTime-series CV results:")
    print(display.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nBest model: {best_name}")
    print(
        "Hold-out test: "
        f"RMSE {test_metrics['rmse']:.1f} | MAE {test_metrics['mae']:.1f} | R2 {test_metrics['r2']:.3f}"
    )
    print(
        "Seasonal naive baseline: "
        f"RMSE {baseline_metrics['rmse']:.1f} | MAE {baseline_metrics['mae']:.1f} | R2 {baseline_metrics['r2']:.3f}"
    )
    print("\nArtifacts:")
    for artifact in (metrics_path, bundle_path, predictions_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
