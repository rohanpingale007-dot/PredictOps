"""Training-side threshold sweeps and selection helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.models.evaluation import evaluate_probabilities


def threshold_sweep(
    y_true: Iterable[int], probabilities: Iterable[float], thresholds: Iterable[float]
) -> pd.DataFrame:
    """Calculate precision, recall, F1, and predicted positives per threshold."""

    y = np.asarray(list(y_true), dtype=np.int64)
    probability = np.asarray(list(probabilities), dtype=np.float64)
    rows = []
    for threshold in thresholds:
        metrics = evaluate_probabilities(y, probability, threshold=float(threshold))
        rows.append(
            {
                "threshold": metrics["threshold"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "predicted_failures": metrics["predicted_failures"],
            }
        )
    if not rows:
        raise ValueError("At least one threshold is required.")
    return pd.DataFrame(rows).sort_values("threshold", ignore_index=True)


def select_threshold_by_f1(
    y_true: Iterable[int], probabilities: Iterable[float]
) -> tuple[float, float]:
    """Select the highest threshold tied for best F1 using supplied validation scores.

    This helper must receive training-side out-of-fold predictions, never test
    predictions. Choosing the higher threshold on exact F1 ties is a documented
    tie-break that favors fewer predicted positives.
    """

    y = np.asarray(list(y_true), dtype=np.int64)
    probability = np.asarray(list(probabilities), dtype=np.float64)
    if len(y) == 0 or len(y) != len(probability):
        raise ValueError("y_true and probabilities must have equal nonzero lengths.")
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) < 2:
        raise ValueError("Threshold selection requires both binary classes.")
    if not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")

    precision, recall, thresholds = precision_recall_curve(y, probability, pos_label=1)
    if len(thresholds) == 0:
        raise ValueError("No probability thresholds are available.")
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    best_f1 = float(f1.max())
    best_indices = np.flatnonzero(np.isclose(f1, best_f1, rtol=0, atol=1e-12))
    # precision_recall_curve thresholds are ascending; highest threshold is
    # the most conservative among exact F1 ties.
    best_index = int(best_indices[-1])
    return float(thresholds[best_index]), best_f1
