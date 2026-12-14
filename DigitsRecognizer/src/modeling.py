"""Cross-validation, metrics, and plots for classification."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

sns.set_theme(style="whitegrid", context="notebook")
PLOT_DPI = 150
SELECTION_METRIC = "cv_f1_macro_mean"


def positive_scores(model, X):
    """Return class-1 scores when available (probabilities or decision margins)."""
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    return None


def evaluate_predictions(y_true, y_pred, y_score=None) -> dict:
    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        try:
            values["roc_auc"] = float(roc_auc_score(y_true, y_score))
            values["average_precision"] = float(
                average_precision_score(y_true, y_score)
            )
        except ValueError:
            pass
    return values


def cross_validate_models(models, X, y, folds: int = 5, seed: int = 42) -> pd.DataFrame:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        scores = []
        for train_index, valid_index in splitter.split(X, y):
            estimator = clone(model).fit(X.iloc[train_index], y.iloc[train_index])
            predictions = estimator.predict(X.iloc[valid_index])
            y_score = positive_scores(estimator, X.iloc[valid_index])
            scores.append(
                evaluate_predictions(y.iloc[valid_index], predictions, y_score)
            )
        frame = pd.DataFrame(scores)
        row = {"model": name}
        for metric in frame.columns:
            row[f"cv_{metric}_mean"] = float(frame[metric].mean())
            row[f"cv_{metric}_std"] = float(frame[metric].std(ddof=0))
        rows.append(row)
    results = (
        pd.DataFrame(rows)
        .sort_values(SELECTION_METRIC, ascending=False)
        .reset_index(drop=True)
    )
    results.insert(0, "rank", range(1, len(results) + 1))
    return results


def feature_importance_frame(model, feature_names):
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        values = (
            np.abs(coefficients).mean(axis=0)
            if coefficients.ndim > 1
            else np.abs(coefficients)
        )
    else:
        return None
    if len(values) != len(feature_names):
        return None
    frame = pd.DataFrame({"feature": list(feature_names), "importance": values})
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_model_comparison(results, path, metric=SELECTION_METRIC, label="macro F1"):
    ordered = results.sort_values(metric, ascending=True)
    colors = ["#3b6ea5"] * len(ordered)
    colors[-1] = "#c8553d"
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.55 * len(ordered) + 1.5)))
    ax.barh(ordered["model"], ordered[metric], color=colors, alpha=0.9)
    for index, value in enumerate(ordered[metric]):
        ax.text(value, index, f" {value:.3f}", va="center", fontsize=9)
    ax.set_xlabel(f"Cross-validated {label} (higher is better)")
    ax.set_title("Model comparison - 5-fold cross-validation")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, path, labels=None):
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Hold-out confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(model, feature_names, path):
    frame = feature_importance_frame(model, feature_names)
    if frame is None:
        return None
    ordered = frame.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(ordered) + 1.5))
    ax.barh(ordered["feature"], ordered["importance"], color="#3b6ea5", alpha=0.9)
    ax.set_xlabel("Importance (tree gain or |coefficient|)")
    ax.set_title("Feature importance - best model")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return frame
