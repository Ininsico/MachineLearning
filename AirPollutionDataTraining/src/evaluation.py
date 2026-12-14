"""Metrics, cross-validation, and result plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from .config import DEFAULT_CV_FOLDS, DEFAULT_SEED

sns.set_theme(style="whitegrid", context="notebook")

PLOT_DPI = 150


def regression_metrics(y_true, y_pred) -> dict:
    """RMSE, MAE, and R² for a set of predictions."""
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(truth, predicted))),
        "mae": float(mean_absolute_error(truth, predicted)),
        "r2": float(r2_score(truth, predicted)),
    }


def cross_validate_models(
    models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    folds: int = DEFAULT_CV_FOLDS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Evaluate every candidate with shuffled K-fold CV on the training split."""
    if folds < 2:
        raise ValueError("At least 2 CV folds are required")

    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        fold_scores = []
        for train_index, valid_index in splitter.split(X):
            estimator = clone(model)
            estimator.fit(X.iloc[train_index], y.iloc[train_index])
            predictions = estimator.predict(X.iloc[valid_index])
            fold_scores.append(
                regression_metrics(y.iloc[valid_index], predictions)
            )
        scores = pd.DataFrame(fold_scores)
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": scores["rmse"].mean(),
                "cv_rmse_std": scores["rmse"].std(ddof=0),
                "cv_mae_mean": scores["mae"].mean(),
                "cv_r2_mean": scores["r2"].mean(),
                "cv_r2_std": scores["r2"].std(ddof=0),
            }
        )

    results = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))
    return results


def feature_importance_frame(model, feature_names) -> pd.DataFrame | None:
    """Extract tree importances or absolute linear coefficients, if available."""
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        return None

    frame = pd.DataFrame({"feature": list(feature_names), "importance": values})
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_model_comparison(results: pd.DataFrame, path) -> None:
    ordered = results.sort_values("cv_rmse_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.55 * len(ordered) + 1.5)))
    colors = ["#3b6ea5"] * len(ordered)
    colors[-1] = "#c8553d"
    ax.barh(
        ordered["model"],
        ordered["cv_rmse_mean"],
        xerr=ordered["cv_rmse_std"],
        color=colors,
        alpha=0.9,
        capsize=4,
    )
    for row_index, (value, model_name) in enumerate(
        zip(ordered["cv_rmse_mean"], ordered["model"])
    ):
        ax.text(
            value,
            row_index,
            f" {value:.2f}",
            va="center",
            ha="left",
            fontsize=9,
        )
    ax.set_xlabel("Cross-validated RMSE (lower is better)")
    ax.set_title("Model comparison — 5-fold CV on training split")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_predictions(y_true, y_pred, path, title: str = "Hold-out test predictions") -> None:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    metrics = regression_metrics(truth, predicted)

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(truth, predicted, s=24, alpha=0.65, edgecolor="white", linewidth=0.4)
    low = float(min(truth.min(), predicted.min()))
    high = float(max(truth.max(), predicted.max()))
    ax.plot([low, high], [low, high], color="#c8553d", linestyle="--", linewidth=1.4, label="y = x")
    ax.set_xlabel("Observed AQI")
    ax.set_ylabel("Predicted AQI")
    ax.set_title(
        f"{title}\n"
        f"RMSE = {metrics['rmse']:.2f} · MAE = {metrics['mae']:.2f} · R² = {metrics['r2']:.3f}"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(y_true, y_pred, path) -> None:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = truth - predicted

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(residuals, bins=30, color="#3b6ea5", alpha=0.85, edgecolor="white")
    axes[0].axvline(0.0, color="#c8553d", linestyle="--", linewidth=1.2)
    axes[0].set_title("Residual distribution")
    axes[0].set_xlabel("Observed − predicted AQI")
    axes[0].set_ylabel("Count")

    axes[1].scatter(predicted, residuals, s=18, alpha=0.6)
    axes[1].axhline(0.0, color="#c8553d", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals vs predictions")
    axes[1].set_xlabel("Predicted AQI")
    axes[1].set_ylabel("Residual")

    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(model, feature_names, path) -> pd.DataFrame | None:
    frame = feature_importance_frame(model, feature_names)
    if frame is None:
        return None

    ordered = frame.sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(ordered) + 1.5))
    ax.barh(ordered["feature"], ordered["importance"], color="#3b6ea5", alpha=0.9)
    ax.set_xlabel("Importance (tree gain or |coefficient|)")
    ax.set_title("Feature importance — best model")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return frame


def plot_correlation_heatmap(df: pd.DataFrame, path) -> None:
    numeric = df.select_dtypes(include="number")
    correlation = numeric.corr()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cmap="vlag",
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation matrix — raw measurements")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
