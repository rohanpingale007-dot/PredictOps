"""Leakage-safe Logistic Regression baselines for PredictOps."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN
from src.models.evaluation import evaluate_probabilities
from src.models.thresholds import select_threshold_by_f1, threshold_sweep
from src.preprocessing.pipeline import build_preprocessing_pipeline, validate_feature_frame
from src.preprocessing.split import DatasetSplit


MODEL_RANDOM_STATE = 42
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.5
MAX_ITER = 2_000
REGULARIZATION_C = 1.0


@dataclass(frozen=True)
class LogisticExperiment:
    """One fitted model and its training-side threshold validation outputs."""

    name: str
    class_weight: str | None
    pipeline: Pipeline
    oof_probabilities: np.ndarray
    selected_threshold: float
    oof_best_f1: float
    oof_threshold_table: pd.DataFrame
    test_probabilities: np.ndarray
    test_metrics_at_05: dict[str, Any]
    test_metrics_at_selected: dict[str, Any]
    coefficient_table: pd.DataFrame
    convergence_warnings: tuple[str, ...]
    configuration: dict[str, Any]


def build_logistic_pipeline(
    *, class_weight: str | None = None, random_state: int = MODEL_RANDOM_STATE
) -> Pipeline:
    """Create a fresh preprocessing + L2 Logistic Regression pipeline."""

    if class_weight not in (None, "balanced"):
        raise ValueError("class_weight must be None or 'balanced'.")
    classifier = LogisticRegression(
        l1_ratio=0.0,
        C=REGULARIZATION_C,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=MAX_ITER,
        random_state=random_state,
    )
    return Pipeline(
        [
            ("preprocessing", build_preprocessing_pipeline()),
            ("classifier", classifier),
        ]
    )


def _validate_split(split: DatasetSplit) -> None:
    validate_feature_frame(split.X_train)
    validate_feature_frame(split.X_test)
    for X_part, y_part, ids_part in (
        (split.X_train, split.y_train, split.train_sample_ids),
        (split.X_test, split.y_test, split.test_sample_ids),
    ):
        if not isinstance(y_part, pd.Series) or y_part.name != TARGET_COLUMN:
            raise ValueError(f"Each target partition must be a Series named {TARGET_COLUMN!r}.")
        if not X_part.index.equals(y_part.index) or not X_part.index.equals(ids_part.index):
            raise ValueError("Predictors, target, and audit IDs must be aligned in each split.")
        if y_part.isna().any() or set(y_part.unique()) != {0, 1}:
            raise ValueError("Each partition must contain both binary target classes without missing values.")
    if tuple(split.X_train.columns) != PREDICTOR_COLUMNS:
        raise ValueError("Only the approved six baseline predictors may enter Logistic Regression.")
    if set(split.train_sample_ids).intersection(split.test_sample_ids):
        raise ValueError("Training and test sample IDs must be disjoint.")
    if set(split.train_positions).intersection(split.test_positions):
        raise ValueError("Training and test source positions must be disjoint.")


def _coefficient_table(model: Pipeline) -> pd.DataFrame:
    feature_names = model.named_steps["preprocessing"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_.reshape(-1)
    if len(feature_names) != len(coefficients):
        raise RuntimeError("Coefficient count does not match transformed feature names.")
    return (
        pd.DataFrame(
            {
                "feature": feature_names.astype(str),
                "coefficient": coefficients,
                "odds_ratio_per_unit": np.exp(np.clip(coefficients, -700, 700)),
                "absolute_coefficient": np.abs(coefficients),
            }
        )
        .sort_values("absolute_coefficient", ascending=False, ignore_index=True)
    )


def run_logistic_experiment(
    split: DatasetSplit,
    *,
    name: str,
    class_weight: str | None,
    random_state: int = MODEL_RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
) -> LogisticExperiment:
    """Create OOF training probabilities, select F1 threshold, then fit once.

    Every cross-validation clone contains its own preprocessing pipeline, so
    each validation fold is transformed using statistics fitted only on that
    fold's training rows. The held-out test partition is touched only after
    the threshold has been selected using out-of-fold training predictions.
    """

    _validate_split(split)
    if cv_folds < 2 or split.y_train.value_counts().min() < cv_folds:
        raise ValueError("Each class needs at least cv_folds training samples.")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    warnings_seen: list[str] = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        oof_matrix = cross_val_predict(
            build_logistic_pipeline(class_weight=class_weight, random_state=random_state),
            split.X_train,
            split.y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )
        oof_probabilities = np.asarray(oof_matrix[:, 1], dtype=np.float64)
        selected_threshold, oof_best_f1 = select_threshold_by_f1(
            split.y_train, oof_probabilities
        )

        base_thresholds = np.arange(0.05, 0.951, 0.05, dtype=np.float64)
        thresholds = sorted(set(base_thresholds.tolist() + [DEFAULT_THRESHOLD, selected_threshold]))
        oof_table = threshold_sweep(split.y_train, oof_probabilities, thresholds)

        final_pipeline = build_logistic_pipeline(
            class_weight=class_weight, random_state=random_state
        )
        final_pipeline.fit(split.X_train, split.y_train)
        test_probabilities = np.asarray(
            final_pipeline.predict_proba(split.X_test)[:, 1], dtype=np.float64
        )
    warnings_seen.extend(
        str(item.message) for item in captured if issubclass(item.category, ConvergenceWarning)
    )

    test_at_default = evaluate_probabilities(
        split.y_test, test_probabilities, threshold=DEFAULT_THRESHOLD
    )
    test_at_selected = evaluate_probabilities(
        split.y_test, test_probabilities, threshold=selected_threshold
    )
    classifier = final_pipeline.named_steps["classifier"]
    configuration: dict[str, Any] = {
        "class_weight": class_weight,
        "penalty": "l2",
        "l1_ratio": classifier.l1_ratio,
        "solver": classifier.solver,
        "C": classifier.C,
        "max_iter": classifier.max_iter,
        "random_state": random_state,
        "cv": f"StratifiedKFold(n_splits={cv_folds}, shuffle=True, random_state={random_state})",
        "threshold_selection": "maximum F1 on stratified out-of-fold training probabilities; highest threshold breaks ties",
    }
    return LogisticExperiment(
        name=name,
        class_weight=class_weight,
        pipeline=final_pipeline,
        oof_probabilities=oof_probabilities,
        selected_threshold=selected_threshold,
        oof_best_f1=oof_best_f1,
        oof_threshold_table=oof_table,
        test_probabilities=test_probabilities,
        test_metrics_at_05=test_at_default,
        test_metrics_at_selected=test_at_selected,
        coefficient_table=_coefficient_table(final_pipeline),
        convergence_warnings=tuple(warnings_seen),
        configuration=configuration,
    )


def run_logistic_experiments(split: DatasetSplit) -> dict[str, LogisticExperiment]:
    """Fit both prescribed baselines on the same train/test observations."""

    configurations = (
        ("unweighted", None),
        ("class_weighted", "balanced"),
    )
    return {
        name: run_logistic_experiment(
            split,
            name=name,
            class_weight=class_weight,
            random_state=MODEL_RANDOM_STATE,
            cv_folds=CV_FOLDS,
        )
        for name, class_weight in configurations
    }
