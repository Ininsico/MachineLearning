"""Train, benchmark, and evaluate the Credit Card Fraud Detection classifiers.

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
    evaluate_predictions,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    positive_scores,
)
from .models import build_models


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Credit Card Fraud Detection classifiers.")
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
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    print(
        f"Rows: {len(frame):,} | train {len(X_train):,} | test {len(X_test):,} | classes {y.nunique()}"
    )

    models = build_models(seed=args.seed)
    cv_results = cross_validate_models(
        models, X_train, y_train, folds=args.folds, seed=args.seed
    )
    best_name = str(cv_results.iloc[0]["model"])
    best_model = models[best_name].fit(X_train, y_train)
    predictions = best_model.predict(X_test)
    y_score = positive_scores(best_model, X_test)
    test_metrics = evaluate_predictions(y_test, predictions, y_score)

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
        {"observed": y_test.to_numpy(), "predicted": predictions}
    ).to_csv(out_dir / "predictions_test.csv", index=False)

    plot_model_comparison(cv_results, figure_dir / "model_comparison.png")
    plot_confusion_matrix(
        y_test,
        predictions,
        figure_dir / "confusion_matrix.png",
        labels=sorted(pd.unique(y_test)),
    )
    importance = plot_feature_importance(
        best_model, list(X.columns), figure_dir / "feature_importance.png"
    )
    if importance is not None:
        importance.to_csv(out_dir / "feature_importance.csv", index=False)

    display = cv_results.rename(
        columns={
            "cv_accuracy_mean": "CV acc",
            "cv_accuracy_std": "acc std",
            "cv_precision_macro_mean": "CV P",
            "cv_precision_macro_std": "P std",
            "cv_recall_macro_mean": "CV R",
            "cv_recall_macro_std": "R std",
            "cv_f1_macro_mean": "CV F1",
            "cv_f1_macro_std": "F1 std",
            "cv_roc_auc_mean": "CV AUC",
            "cv_roc_auc_std": "AUC std",
            "cv_average_precision_mean": "CV AP",
            "cv_average_precision_std": "AP std",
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
