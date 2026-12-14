"""Cross-validation, metrics, and plots for spam classification."""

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
SELECTION_METRIC = "cv_f1_mean"
POSITIVE_LABEL = "spam"


def positive_scores(model, texts):
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(texts))
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(texts))
    return None


def evaluate_predictions(y_true, y_pred, y_score=None) -> dict:
    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
    }
    if y_score is not None:
        try:
            values["roc_auc"] = float(roc_auc_score(y_true, y_score))
            values["average_precision"] = float(
                average_precision_score(y_true, y_score, pos_label=POSITIVE_LABEL)
            )
        except ValueError:
            pass
    return values


def cross_validate_models(models, texts, y, folds: int = 5, seed: int = 42) -> pd.DataFrame:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        scores = []
        for train_index, valid_index in splitter.split(texts, y):
            estimator = clone(model).fit(
                texts.iloc[train_index], y.iloc[train_index]
            )
            predictions = estimator.predict(texts.iloc[valid_index])
            y_score = positive_scores(estimator, texts.iloc[valid_index])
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


def top_token_frame(model, n: int = 15):
    vectorizer = model.named_steps["tfidf"]
    estimator = model.named_steps["model"]
    names = vectorizer.get_feature_names_out()

    if hasattr(estimator, "feature_log_prob_"):
        weights = estimator.feature_log_prob_[1] - estimator.feature_log_prob_[0]
    elif hasattr(estimator, "coef_"):
        weights = np.asarray(estimator.coef_, dtype=float)
        weights = weights[0] if weights.ndim > 1 else weights
    else:
        return None

    count = min(n, len(names))
    spam_index = np.argsort(weights)[-count:][::-1]
    ham_index = np.argsort(weights)[:count]
    return pd.DataFrame(
        {
            "spam_token": names[spam_index],
            "spam_weight": weights[spam_index],
            "ham_token": names[ham_index],
            "ham_weight": -weights[ham_index],
        }
    )


def plot_model_comparison(results, path):
    ordered = results.sort_values(SELECTION_METRIC, ascending=True)
    colors = ["#3b6ea5"] * len(ordered)
    colors[-1] = "#c8553d"
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.55 * len(ordered) + 1.5)))
    ax.barh(ordered["model"], ordered[SELECTION_METRIC], color=colors, alpha=0.9)
    for index, value in enumerate(ordered[SELECTION_METRIC]):
        ax.text(value, index, f" {value:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Cross-validated spam F1 (higher is better)")
    ax.set_title("Model comparison - 5-fold cross-validation")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, path):
    labels = ["ham", "spam"]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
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


def plot_top_tokens(frame: pd.DataFrame, path, n: int = 12) -> None:
    top = frame.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * n + 1.5))
    ax.barh(top["spam_token"], top["spam_weight"], color="#c8553d", alpha=0.9)
    ax.set_xlabel("Weight towards spam")
    ax.set_title("Most spam-indicative tokens")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
