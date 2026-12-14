"""Train, benchmark, and evaluate SMS spam classifiers.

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
from .data import TARGET, get_target, get_text, load_raw
from .modeling import (
    cross_validate_models,
    evaluate_predictions,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_top_tokens,
    positive_scores,
    top_token_frame,
)
from .models import build_models


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train SMS spam classifiers.")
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
    texts = get_text(frame)
    target = get_target(frame)
    texts_train, texts_test, y_train, y_test = train_test_split(
        texts, target, test_size=args.test_size, random_state=args.seed, stratify=target
    )
    print(
        f"Rows: {len(frame):,} | train {len(texts_train):,} | test {len(texts_test):,} | spam rate {target.eq('spam').mean():.2%}"
    )

    models = build_models(seed=args.seed)
    cv_results = cross_validate_models(
        models, texts_train, y_train, folds=args.folds, seed=args.seed
    )
    best_name = str(cv_results.iloc[0]["model"])
    best_model = models[best_name].fit(texts_train, y_train)
    predictions = best_model.predict(texts_test)
    y_score = positive_scores(best_model, texts_test)
    test_metrics = evaluate_predictions(y_test, predictions, y_score)

    bundle = {
        "model": best_model,
        "target": TARGET,
        "text_column": "message",
        "metadata": {
            "best_model": best_name,
            "rows_train": int(len(texts_train)),
            "rows_test": int(len(texts_test)),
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
            "train_rows": int(len(texts_train)),
            "test_rows": int(len(texts_test)),
            "spam_rate": float(target.eq("spam").mean()),
            "seed": int(args.seed),
            "test_size": float(args.test_size),
            "folds": int(args.folds),
        },
        "target": TARGET,
        "cv_results": cv_results.to_dict(orient="records"),
        "best_model": best_name,
        "test_metrics": test_metrics,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    predictions_path = out_dir / "predictions_test.csv"
    pd.DataFrame(
        {
            "message": texts_test.to_numpy(),
            "observed": y_test.to_numpy(),
            "predicted": predictions,
        }
    ).to_csv(predictions_path, index=False)

    plot_model_comparison(cv_results, figure_dir / "model_comparison.png")
    plot_confusion_matrix(y_test, predictions, figure_dir / "confusion_matrix.png")
    tokens = top_token_frame(best_model, n=15)
    if tokens is not None:
        tokens.to_csv(out_dir / "top_tokens.csv", index=False)
        plot_top_tokens(tokens, figure_dir / "top_tokens.png")

    display = cv_results.rename(
        columns={
            "cv_accuracy_mean": "CV acc",
            "cv_accuracy_std": "acc std",
            "cv_precision_mean": "CV P",
            "cv_precision_std": "P std",
            "cv_recall_mean": "CV R",
            "cv_recall_std": "R std",
            "cv_f1_mean": "CV F1",
            "cv_f1_std": "F1 std",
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
    for artifact in (metrics_path, bundle_path, predictions_path, figure_dir):
        print(f"  {artifact}")

    return metrics


def main(argv=None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
