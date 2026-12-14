"""Metrics and plots for anomaly detection."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PLOT_DPI = 150


def anomaly_scores(model, features) -> np.ndarray:
    """Higher score means more anomalous (negated IsolationForest decision function)."""
    return -np.asarray(model.decision_function(features), dtype=float)


def evaluate_anomalies(y_true, predictions, scores) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
    }


def plot_score_distribution(scores, y_true, path) -> None:
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(scores[truth == 0], bins=45, alpha=0.7, density=True, label="normal")
    ax.hist(scores[truth == 1], bins=45, alpha=0.7, density=True, label="anomaly")
    ax.set_xlabel("Anomaly score (higher = more anomalous)")
    ax.set_ylabel("Density")
    ax.set_title("Score distribution by true label")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_anomaly_scatter(features, predicted, y_true, path) -> None:
    predicted = np.asarray(predicted, dtype=int)
    y_true = np.asarray(y_true, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    axes[0].scatter(
        features["temperature_c"], features["vibration_mm_s"],
        c="lightgray", s=12, label="normal",
    )
    axes[0].scatter(
        features["temperature_c"][predicted == 1],
        features["vibration_mm_s"][predicted == 1],
        c="#c8553d", s=22, label="flagged",
    )
    axes[0].set_title("Isolation Forest flags")
    axes[0].legend()

    axes[1].scatter(
        features["temperature_c"], features["vibration_mm_s"],
        c="lightgray", s=12, label="normal",
    )
    axes[1].scatter(
        features["temperature_c"][y_true == 1],
        features["vibration_mm_s"][y_true == 1],
        c="#3b6ea5", s=22, label="injected",
    )
    axes[1].set_title("Ground-truth anomalies")
    axes[1].legend()

    for ax in axes:
        ax.set_xlabel("Temperature (C)")
        ax.set_ylabel("Vibration (mm/s)")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
