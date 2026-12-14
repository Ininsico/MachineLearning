"""Cross-validation, metrics, and plots for regression."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

PLOT_DPI = 150
SELECTION_METRIC = "cv_rmse_mean"


def regression_metrics(y_true, y_pred) -> dict:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(truth, predicted))),
        "mae": float(mean_absolute_error(truth, predicted)),
        "r2": float(r2_score(truth, predicted)),
    }


def cross_validate_models(models, X, y, folds: int = 5, seed: int = 42) -> pd.DataFrame:
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        scores = []
        for train_index, valid_index in splitter.split(X):
            estimator = clone(model).fit(X.iloc[train_index], y.iloc[train_index])
            predictions = estimator.predict(X.iloc[valid_index])
            scores.append(regression_metrics(y.iloc[valid_index], predictions))
        frame = pd.DataFrame(scores)
        row = {"model": name}
        for metric in frame.columns:
            row[f"cv_{metric}_mean"] = float(frame[metric].mean())
            row[f"cv_{metric}_std"] = float(frame[metric].std(ddof=0))
        rows.append(row)
    results = (
        pd.DataFrame(rows)
        .sort_values(SELECTION_METRIC, ascending=True)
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


def plot_model_comparison(results, path, metric=SELECTION_METRIC, label="RMSE"):
    ordered = results.sort_values(metric, ascending=False)
    colors = ["#3b6ea5"] * len(ordered)
    colors[-1] = "#c8553d"
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.55 * len(ordered) + 1.5)))
    ax.barh(ordered["model"], ordered[metric], color=colors, alpha=0.9)
    for index, value in enumerate(ordered[metric]):
        ax.text(value, index, f" {value:.3f}", va="center", fontsize=9)
    ax.set_xlabel(f"Cross-validated {label} (lower is better)")
    ax.set_title("Model comparison - 5-fold cross-validation")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_predictions(y_true, y_pred, path, title="Hold-out test predictions"):
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    metrics = regression_metrics(truth, predicted)

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(truth, predicted, s=22, alpha=0.65, edgecolor="white", linewidth=0.4)
    low = float(min(truth.min(), predicted.min()))
    high = float(max(truth.max(), predicted.max()))
    ax.plot(
        [low, high],
        [low, high],
        color="#c8553d",
        linestyle="--",
        linewidth=1.4,
        label="y = x",
    )
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    ax.set_title(
        f"{title}\nRMSE = {metrics['rmse']:.2f} | MAE = {metrics['mae']:.2f} | R2 = {metrics['r2']:.3f}"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(y_true, y_pred, path):
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = truth - predicted

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(residuals, bins=30, color="#3b6ea5", alpha=0.85, edgecolor="white")
    axes[0].axvline(0.0, color="#c8553d", linestyle="--", linewidth=1.2)
    axes[0].set_title("Residual distribution")
    axes[0].set_xlabel("Observed - predicted")
    axes[0].set_ylabel("Count")

    axes[1].scatter(predicted, residuals, s=18, alpha=0.6)
    axes[1].axhline(0.0, color="#c8553d", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals vs predictions")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")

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
