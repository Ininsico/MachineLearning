"""Classification metrics for the anomaly detector.

``compute_metrics`` returns a flat dict of overall and per-class scores (a
``prefix`` keeps the baseline and final models from colliding in one dict);
``build_comparison_table`` turns several such dicts into a display-ready
DataFrame.
"""
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
)

logger = logging.getLogger(__name__)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray = None, prefix: str = "") -> dict:
    """Compute overall plus per-class binary metrics for one model.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Hard 0/1 predictions.
        y_proba: Optional anomaly probabilities; when given, ROC-AUC and
            average precision (PR-AUC) are added.
        prefix: String prepended to every key, e.g. ``"base_"`` to keep the
            baseline and final model in one dict.

    Returns:
        Flat dict mapping metric name to float value.
    """
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="binary", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="binary", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="binary", zero_division=0)

    metrics = {
        f"{prefix}accuracy":  acc,
        f"{prefix}precision": prec,
        f"{prefix}recall":    rec,
        f"{prefix}f1_score":  f1,
    }

    if y_proba is not None:
        try:
            # Both scores are undefined if only one class is present in y_true.
            metrics[f"{prefix}roc_auc"] = roc_auc_score(y_true, y_proba)
            metrics[f"{prefix}pr_auc"]  = average_precision_score(y_true, y_proba)
        except Exception:
            pass

    # Per-class (average=None) scores; the index guard keeps the loop safe if a
    # class is absent from y_true and sklearn returns a shorter array.
    prec_pc  = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec_pc   = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_pc    = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, cls in enumerate(["Benign", "Anomaly"]):
        metrics[f"{prefix}{cls}_precision"] = prec_pc[i] if i < len(prec_pc) else 0.0
        metrics[f"{prefix}{cls}_recall"]    = rec_pc[i]  if i < len(rec_pc)  else 0.0
        metrics[f"{prefix}{cls}_f1"]        = f1_pc[i]   if i < len(f1_pc)   else 0.0

    logger.info(" %sMetrics:", prefix or "")
    for k, v in metrics.items():
        logger.info("   %-35s %.4f", k, v)

    return metrics

def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return the 2x2 confusion matrix with rows = true class, columns = predicted class."""
    return confusion_matrix(y_true, y_pred)

def get_classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: list = None) -> str:
    """Return sklearn's per-class precision/recall/F1 text report.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Hard 0/1 predictions.
        class_names: Display names for classes 0 and 1; defaults to
            ``["Benign", "Anomaly"]``.
    """
    target_names = class_names or ["Benign", "Anomaly"]
    return classification_report(y_true, y_pred, target_names=target_names, zero_division=0)

def build_comparison_table(results_dict: dict) -> pd.DataFrame:
    """Tabulate several models' metrics for display and plotting.

    Args:
        results_dict: Mapping of model name to a metrics dict (keys such as
            ``accuracy``, ``f1_score``, ``roc_auc``). Missing keys become 0.0.

    Returns:
        DataFrame indexed by model name with human-readable metric columns,
        values formatted as 4-decimal strings.
    """
    rows = []
    for model_name, metrics in results_dict.items():
        row = {"Model": model_name}
        for col in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]:
            row[col.replace("_", " ").title()] = f"{metrics.get(col, 0.0):.4f}"
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    logger.info("\n Model Comparison Table:\n%s", df.to_string())
    return df