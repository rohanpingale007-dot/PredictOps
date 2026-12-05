"""Binary classification metrics for machine-failure prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_probabilities(
    y_true: Any, probabilities: Any, *, threshold: float = 0.5
) -> dict[str, Any]:
    """Return threshold metrics and ranking metrics for positive class 1."""

    y = np.asarray(y_true).reshape(-1)
    probability = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if len(y) == 0 or len(y) != len(probability):
        raise ValueError("y_true and probabilities must have the same nonzero length.")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    if not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1].")
    if len(np.unique(y)) < 2:
        raise ValueError("ROC-AUC evaluation requires both target classes.")

    predicted = (probability >= threshold).astype(np.int64)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, predicted, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y, predicted, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
        "predicted_failures": int(predicted.sum()),
        "actual_failures": int((y == 1).sum()),
        "actual_normals": int((y == 0).sum()),
    }


def majority_class_baseline(y_true: Any) -> dict[str, Any]:
    """Evaluate an always-normal classifier, using tied zero scores for ranking."""

    y = np.asarray(y_true).reshape(-1)
    if len(y) == 0 or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y_true must be a nonempty binary vector.")
    if (y == 0).sum() < (y == 1).sum():
        raise ValueError("This helper expects class 0 to be the majority class.")
    return evaluate_probabilities(y, np.zeros(len(y), dtype=float), threshold=0.5)
