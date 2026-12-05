"""Leakage-safe Random Forest baselines for PredictOps."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN
from src.models.evaluation import evaluate_probabilities
from src.models.thresholds import select_threshold_by_f1, threshold_sweep
from src.preprocessing.pipeline import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, validate_feature_frame
from src.preprocessing.split import DatasetSplit


MODEL_RANDOM_STATE = 42
CV_FOLDS = 5
N_ESTIMATORS = 200
PERMUTATION_REPEATS = 5
DEFAULT_THRESHOLD = 0.5
CLASS_WEIGHT_OPTIONS: tuple[str | None, ...] = (None, "balanced", "balanced_subsample")


@dataclass(frozen=True)
class RandomForestExperiment:
    """One forest with OOF threshold selection and training-fold diagnostics."""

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
    fold_scores: pd.DataFrame
    impurity_importance: pd.DataFrame
    permutation_importance: pd.DataFrame
    tree_diagnostics: dict[str, float]
    timing: dict[str, float]
    configuration: dict[str, Any]


def build_random_forest_preprocessor() -> Pipeline:
    """Encode Type and pass numeric sensors through without scaling."""

    columns = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", list(NUMERIC_COLUMNS)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_COLUMNS),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("preprocessor", columns)])


def build_random_forest_pipeline(
    *,
    class_weight: str | None = None,
    random_state: int = MODEL_RANDOM_STATE,
    n_estimators: int = N_ESTIMATORS,
) -> Pipeline:
    """Create a fresh categorical encoder + RandomForest pipeline."""

    if class_weight not in CLASS_WEIGHT_OPTIONS:
        raise ValueError(f"class_weight must be one of {CLASS_WEIGHT_OPTIONS}.")
    if n_estimators < 1:
        raise ValueError("n_estimators must be positive.")
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=1,
    )
    return Pipeline(
        [("preprocessing", build_random_forest_preprocessor()), ("classifier", forest)]
    )


def _validate_split(split: DatasetSplit) -> None:
    validate_feature_frame(split.X_train)
    validate_feature_frame(split.X_test)
    if tuple(split.X_train.columns) != PREDICTOR_COLUMNS:
        raise ValueError("Only the approved six predictors may enter the Random Forest.")
    for X_part, y_part, ids_part in (
        (split.X_train, split.y_train, split.train_sample_ids),
        (split.X_test, split.y_test, split.test_sample_ids),
    ):
        if not isinstance(y_part, pd.Series) or y_part.name != TARGET_COLUMN:
            raise ValueError(f"Each target partition must be named {TARGET_COLUMN!r}.")
        if not X_part.index.equals(y_part.index) or not X_part.index.equals(ids_part.index):
            raise ValueError("Predictors, target, and audit IDs must be aligned.")
        if y_part.isna().any() or set(y_part.unique()) != {0, 1}:
            raise ValueError("Each target partition must contain both binary classes.")
    if set(split.train_sample_ids).intersection(split.test_sample_ids):
        raise ValueError("Training and test IDs must be disjoint.")
    if set(split.train_positions).intersection(split.test_positions):
        raise ValueError("Training and test source positions must be disjoint.")


def run_random_forest_experiment(
    split: DatasetSplit,
    *,
    name: str,
    class_weight: str | None,
    random_state: int = MODEL_RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
    n_estimators: int = N_ESTIMATORS,
    permutation_repeats: int = PERMUTATION_REPEATS,
) -> RandomForestExperiment:
    """Generate training OOF outputs, then fit once and evaluate test once."""

    _validate_split(split)
    if cv_folds < 2 or split.y_train.value_counts().min() < cv_folds:
        raise ValueError("Each class needs at least cv_folds training observations.")
    if permutation_repeats < 1:
        raise ValueError("permutation_repeats must be positive.")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    y_train = split.y_train.to_numpy(dtype=np.int64)
    oof = np.full(len(y_train), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, float | int]] = []
    permutation_values: list[np.ndarray] = []
    cv_fit_seconds = 0.0
    permutation_seconds = 0.0
    fold_depths: list[float] = []
    fold_leaves: list[float] = []

    for fold, (fit_indices, validation_indices) in enumerate(
        cv.split(split.X_train, y_train), start=1
    ):
        estimator = build_random_forest_pipeline(
            class_weight=class_weight,
            random_state=random_state,
            n_estimators=n_estimators,
        )
        X_fit = split.X_train.iloc[fit_indices]
        y_fit = split.y_train.iloc[fit_indices]
        X_validation = split.X_train.iloc[validation_indices]
        y_validation = split.y_train.iloc[validation_indices]

        started = time.perf_counter()
        estimator.fit(X_fit, y_fit)
        p_fit = estimator.predict_proba(X_fit)[:, 1]
        p_validation = estimator.predict_proba(X_validation)[:, 1]
        cv_fit_seconds += time.perf_counter() - started
        oof[validation_indices] = p_validation

        train_metrics = evaluate_probabilities(y_fit, p_fit, threshold=DEFAULT_THRESHOLD)
        validation_metrics = evaluate_probabilities(
            y_validation, p_validation, threshold=DEFAULT_THRESHOLD
        )
        fold_rows.append(
            {
                "fold": fold,
                "train_average_precision": train_metrics["average_precision"],
                "validation_average_precision": validation_metrics["average_precision"],
                "train_roc_auc": train_metrics["roc_auc"],
                "validation_roc_auc": validation_metrics["roc_auc"],
                "train_f1_at_0_5": train_metrics["f1"],
                "validation_f1_at_0_5": validation_metrics["f1"],
                "train_recall_at_0_5": train_metrics["recall"],
                "validation_recall_at_0_5": validation_metrics["recall"],
            }
        )

        forest = estimator.named_steps["classifier"]
        fold_depths.append(float(np.mean([tree.tree_.max_depth for tree in forest.estimators_])))
        fold_leaves.append(float(np.mean([tree.tree_.n_leaves for tree in forest.estimators_])))

        started = time.perf_counter()
        permutation = permutation_importance(
            estimator,
            X_validation,
            y_validation,
            scoring="average_precision",
            n_repeats=permutation_repeats,
            random_state=random_state + fold,
            n_jobs=1,
        )
        permutation_seconds += time.perf_counter() - started
        permutation_values.append(permutation.importances.T)

    if not np.isfinite(oof).all():
        raise RuntimeError("Cross-validation did not generate one OOF probability per train row.")

    selected_threshold, oof_best_f1 = select_threshold_by_f1(y_train, oof)
    candidate_thresholds = np.arange(0.05, 0.951, 0.05, dtype=np.float64)
    thresholds = sorted(set(candidate_thresholds.tolist() + [DEFAULT_THRESHOLD, selected_threshold]))
    oof_table = threshold_sweep(y_train, oof, thresholds)

    final_pipeline = build_random_forest_pipeline(
        class_weight=class_weight,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    started = time.perf_counter()
    final_pipeline.fit(split.X_train, split.y_train)
    final_fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    test_probabilities = final_pipeline.predict_proba(split.X_test)[:, 1]
    prediction_seconds = time.perf_counter() - started

    test_at_default = evaluate_probabilities(
        split.y_test, test_probabilities, threshold=DEFAULT_THRESHOLD
    )
    test_at_selected = evaluate_probabilities(
        split.y_test, test_probabilities, threshold=selected_threshold
    )

    transformed_names = final_pipeline.named_steps["preprocessing"].get_feature_names_out()
    fitted_forest = final_pipeline.named_steps["classifier"]
    impurity = pd.DataFrame(
        {"feature": transformed_names.astype(str), "importance": fitted_forest.feature_importances_}
    ).sort_values("importance", ascending=False, ignore_index=True)

    permutation_matrix = np.concatenate(permutation_values, axis=0)
    raw_feature_names = tuple(split.X_train.columns.astype(str))
    permutation_table = pd.DataFrame(
        {
            "feature": raw_feature_names,
            "importance_mean": permutation_matrix.mean(axis=0),
            "importance_std": permutation_matrix.std(axis=0, ddof=1),
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)

    tree_diagnostics = {
        "mean_depth": float(np.mean([tree.tree_.max_depth for tree in fitted_forest.estimators_])),
        "mean_leaves": float(np.mean([tree.tree_.n_leaves for tree in fitted_forest.estimators_])),
        "cv_mean_tree_depth": float(np.mean(fold_depths)),
        "cv_mean_tree_leaves": float(np.mean(fold_leaves)),
    }
    configuration: dict[str, Any] = {
        "n_estimators": n_estimators,
        "class_weight": class_weight,
        "criterion": "gini",
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "bootstrap": True,
        "random_state": random_state,
        "n_jobs": 1,
        "cv": f"StratifiedKFold(n_splits={cv_folds}, shuffle=True, random_state={random_state})",
        "threshold_selection": "maximum F1 on stratified out-of-fold training probabilities; highest threshold breaks ties",
        "permutation_scoring": "average_precision on each training-only validation fold",
        "permutation_repeats_per_fold": permutation_repeats,
    }
    return RandomForestExperiment(
        name=name,
        class_weight=class_weight,
        pipeline=final_pipeline,
        oof_probabilities=oof,
        selected_threshold=selected_threshold,
        oof_best_f1=oof_best_f1,
        oof_threshold_table=oof_table,
        test_probabilities=np.asarray(test_probabilities, dtype=np.float64),
        test_metrics_at_05=test_at_default,
        test_metrics_at_selected=test_at_selected,
        fold_scores=pd.DataFrame(fold_rows),
        impurity_importance=impurity,
        permutation_importance=permutation_table,
        tree_diagnostics=tree_diagnostics,
        timing={
            "cross_validation_fit_and_predict_seconds": float(cv_fit_seconds),
            "permutation_importance_seconds": float(permutation_seconds),
            "final_fit_seconds": float(final_fit_seconds),
            "test_predict_seconds": float(prediction_seconds),
        },
        configuration=configuration,
    )


def run_random_forest_experiments(
    split: DatasetSplit,
    *,
    random_state: int = MODEL_RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
    n_estimators: int = N_ESTIMATORS,
    permutation_repeats: int = PERMUTATION_REPEATS,
) -> dict[str, RandomForestExperiment]:
    """Fit the three requested class-weighting variants on the same split."""

    names = {
        None: "standard",
        "balanced": "balanced",
        "balanced_subsample": "balanced_subsample",
    }
    return {
        names[weight]: run_random_forest_experiment(
            split,
            name=names[weight],
            class_weight=weight,
            random_state=random_state,
            cv_folds=cv_folds,
            n_estimators=n_estimators,
            permutation_repeats=permutation_repeats,
        )
        for weight in CLASS_WEIGHT_OPTIONS
    }
