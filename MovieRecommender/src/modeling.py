"""Rating metrics and recommender plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PLOT_DPI = 150


def rating_metrics(y_true, y_pred) -> dict:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(truth, predicted))),
        "mae": float(mean_absolute_error(truth, predicted)),
        "r2": float(r2_score(truth, predicted)),
    }


def plot_training_curve(history, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, len(history) + 1), history, marker="o", color="#3b6ea5")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training RMSE")
    ax.set_title("Matrix factorization convergence")
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_predictions(y_true, y_pred, path, title="Hold-out ratings") -> None:
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    metrics = rating_metrics(truth, predicted)

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(truth, predicted, s=14, alpha=0.35, edgecolor="white", linewidth=0.2)
    ax.plot([1, 5], [1, 5], color="#c8553d", linestyle="--", label="y = x")
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0.8, 5.2)
    ax.set_xlabel("Observed rating")
    ax.set_ylabel("Predicted rating")
    ax.set_title(
        f"{title}\nRMSE = {metrics['rmse']:.3f} | MAE = {metrics['mae']:.3f} | R2 = {metrics['r2']:.3f}"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
