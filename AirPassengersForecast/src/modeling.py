"""Time-series cross-validation, metrics, and plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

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


def time_series_cv(models, X, y, splits: int = 4) -> pd.DataFrame:
    """Expanding-window CV that never validates on past rows."""
    splitter = TimeSeriesSplit(n_splits=splits)
    rows = []
    for name, model in models.items():
        scores = []
        for train_index, valid_index in splitter.split(X):
            estimator = clone(model).fit(X.iloc[train_index], y.iloc[train_index])
            predictions = estimator.predict(X.iloc[valid_index])
            scores.append(regression_metrics(y.iloc[valid_index], predictions))
        frame = pd.DataFrame(scores)
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": float(frame["rmse"].mean()),
                "cv_rmse_std": float(frame["rmse"].std(ddof=0)),
                "cv_mae_mean": float(frame["mae"].mean()),
                "cv_r2_mean": float(frame["r2"].mean()),
            }
        )
    results = (
        pd.DataFrame(rows)
        .sort_values(SELECTION_METRIC, ascending=True)
        .reset_index(drop=True)
    )
    results.insert(0, "rank", range(1, len(results) + 1))
    return results


def plot_model_comparison(results, path) -> None:
    ordered = results.sort_values(SELECTION_METRIC, ascending=False)
    colors = ["#3b6ea5"] * len(ordered)
    colors[-1] = "#c8553d"
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.55 * len(ordered) + 1.5)))
    ax.barh(ordered["model"], ordered[SELECTION_METRIC], color=colors, alpha=0.9)
    for index, value in enumerate(ordered[SELECTION_METRIC]):
        ax.text(value, index, f" {value:.1f}", va="center", fontsize=9)
    ax.set_xlabel("Time-series CV RMSE (lower is better)")
    ax.set_title("Model comparison - expanding-window CV")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_forecast(dates, observed, predicted, baseline, path, title="Hold-out forecast") -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(dates, observed, marker="o", markersize=3.5, color="#222222", label="actual")
    ax.plot(dates, predicted, marker="o", markersize=3.5, color="#3b6ea5", label="model")
    ax.plot(
        dates,
        baseline,
        linestyle="--",
        color="#c8553d",
        label="seasonal naive (t-12)",
    )
    ax.set_title(title)
    ax.set_xlabel("Month")
    ax.set_ylabel("Passengers")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(y_true, y_pred, path) -> None:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = truth - predicted
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(residuals, bins=20, color="#3b6ea5", alpha=0.85, edgecolor="white")
    axes[0].axvline(0.0, color="#c8553d", linestyle="--")
    axes[0].set_title("Residual distribution")
    axes[0].set_xlabel("Observed - predicted passengers")
    axes[1].scatter(predicted, residuals, s=24, alpha=0.7)
    axes[1].axhline(0.0, color="#c8553d", linestyle="--")
    axes[1].set_title("Residuals vs predictions")
    axes[1].set_xlabel("Predicted passengers")
    axes[1].set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
