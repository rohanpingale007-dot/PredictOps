"""Leakage-safe XGBoost baselines for PredictOps."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN
from src.models.evaluation import evaluate_probabilities
from src.models.thresholds import select_threshold_by_f1, threshold_sweep
from src.preprocessing.pipeline import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, validate_feature_frame
from src.preprocessing.split import DatasetSplit


MODEL_RANDOM_STATE = 42
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.5
PERMUTATION_REPEATS = 5


@dataclass(frozen=True)
class XGBoostExperiment:
    """One fitted model, training OOF results, and fold diagnostics."""

    name: str
    pipeline: Pipeline
    configuration: dict[str, Any]
    oof_probabilities: np.ndarray
    selected_threshold: float
    oof_best_f1: float
    oof_threshold_table: pd.DataFrame
    test_probabilities: np.ndarray
    test_metrics_at_05: dict[str, Any]
    test_metrics_at_selected: dict[str, Any]
    fold_scores: pd.DataFrame
    learning_curve: pd.DataFrame
    feature_importance: pd.DataFrame
    permutation_importance: pd.DataFrame
    timing: dict[str, float]


def calculate_scale_pos_weight(y: Any) -> float:
    """Return negative/positive ratio from the labels passed by the caller."""

    labels = np.asarray(y).reshape(-1)
    if len(labels) == 0 or not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("y must be a nonempty binary target containing only 0 and 1.")
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    if positives == 0 or negatives == 0:
        raise ValueError("scale_pos_weight requires both target classes.")
    return float(negatives / positives)


def build_xgboost_preprocessor() -> Pipeline:
    """One-hot encode Type and pass sensor values through without scaling."""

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


def get_xgboost_configurations(y_train: Any, *, random_state: int = MODEL_RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Create the three requested configurations using training-only class counts."""

    scale_pos_weight = calculate_scale_pos_weight(y_train)
    shared: dict[str, Any] = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": random_state,
        "verbosity": 0,
    }
    standard = {
        **shared,
        "n_estimators": 200,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "scale_pos_weight": 1.0,
    }
    weighted = {**standard, "scale_pos_weight": scale_pos_weight}
    regularized = {
        **shared,
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 2,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
        "scale_pos_weight": 1.0,
    }
    return {"standard": standard, "class_weighted": weighted, "regularized": regularized}


def build_xgboost_pipeline(configuration: dict[str, Any]) -> Pipeline:
    """Construct an unfitted model-specific encoder and XGBClassifier pipeline."""

    return Pipeline(
        [
            ("preprocessing", build_xgboost_preprocessor()),
            ("classifier", XGBClassifier(**configuration)),
        ]
    )


def _validate_split(split: DatasetSplit) -> None:
    validate_feature_frame(split.X_train)
    validate_feature_frame(split.X_test)
    if tuple(split.X_train.columns) != PREDICTOR_COLUMNS:
        raise ValueError("Only the approved six predictors may enter XGBoost.")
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


def _fold_permutation_importance(
    preprocessor: Pipeline,
    classifier: XGBClassifier,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    *,
    repeats: int,
    random_state: int,
) -> np.ndarray:
    """Measure validation AP drop after shuffling each original raw feature."""

    transformed = preprocessor.transform(X_validation)
    baseline = average_precision_score(
        y_validation, classifier.predict_proba(transformed)[:, 1]
    )
    rng = np.random.default_rng(random_state)
    drops = np.zeros((repeats, len(PREDICTOR_COLUMNS)), dtype=np.float64)
    for feature_index, feature in enumerate(PREDICTOR_COLUMNS):
        for repeat in range(repeats):
            permuted = X_validation.copy(deep=True)
            permuted[feature] = rng.permutation(permuted[feature].to_numpy())
            p = classifier.predict_proba(preprocessor.transform(permuted))[:, 1]
            drops[repeat, feature_index] = baseline - average_precision_score(y_validation, p)
    return drops


def run_xgboost_experiment(
    split: DatasetSplit,
    *,
    name: str,
    configuration: dict[str, Any],
    cv_folds: int = CV_FOLDS,
    permutation_repeats: int = PERMUTATION_REPEATS,
) -> XGBoostExperiment:
    """Generate OOF predictions and validation diagnostics, then fit final model."""

    _validate_split(split)
    if cv_folds < 2 or split.y_train.value_counts().min() < cv_folds:
        raise ValueError("Each class needs at least cv_folds training observations.")
    if permutation_repeats < 1:
        raise ValueError("permutation_repeats must be positive.")
    if configuration.get("objective") != "binary:logistic":
        raise ValueError("Binary failure classification requires objective='binary:logistic'.")

    seed = int(configuration.get("random_state", MODEL_RANDOM_STATE))
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    y_train = split.y_train.to_numpy(dtype=np.int64)
    oof = np.full(len(y_train), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, float | int]] = []
    curve_rows: list[dict[str, float | int]] = []
    permutation_rows: list[np.ndarray] = []
    cv_fit_seconds = 0.0
    permutation_seconds = 0.0

    for fold, (fit_indices, validation_indices) in enumerate(
        cv.split(split.X_train, y_train), start=1
    ):
        X_fit = split.X_train.iloc[fit_indices]
        y_fit = split.y_train.iloc[fit_indices]
        X_validation = split.X_train.iloc[validation_indices]
        y_validation = split.y_train.iloc[validation_indices]

        preprocessor = build_xgboost_preprocessor()
        started = time.perf_counter()
        X_fit_transformed = preprocessor.fit_transform(X_fit)
        X_validation_transformed = preprocessor.transform(X_validation)
        fold_configuration = dict(configuration)
        if name == "class_weighted":
            # Do not let this fold's validation labels contribute to its
            # class-weight ratio, even though the full training set is
            # available for fitting the final model later.
            fold_configuration["scale_pos_weight"] = calculate_scale_pos_weight(y_fit)
        classifier = XGBClassifier(**fold_configuration)
        classifier.fit(
            X_fit_transformed,
            y_fit,
            eval_set=[(X_fit_transformed, y_fit), (X_validation_transformed, y_validation)],
            verbose=False,
        )
        p_fit = classifier.predict_proba(X_fit_transformed)[:, 1]
        p_validation = classifier.predict_proba(X_validation_transformed)[:, 1]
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
        results = classifier.evals_result()
        for boosting_round, (train_loss, valid_loss) in enumerate(
            zip(results["validation_0"]["logloss"], results["validation_1"]["logloss"]), start=1
        ):
            curve_rows.append(
                {"fold": fold, "round": boosting_round, "train_logloss": float(train_loss),
                 "validation_logloss": float(valid_loss)}
            )

        started = time.perf_counter()
        permutation_rows.append(
            _fold_permutation_importance(
                preprocessor,
                classifier,
                X_validation,
                y_validation,
                repeats=permutation_repeats,
                random_state=seed + fold,
            )
        )
        permutation_seconds += time.perf_counter() - started

    if not np.isfinite(oof).all():
        raise RuntimeError("Cross-validation did not generate one OOF probability per training row.")
    selected_threshold, oof_best_f1 = select_threshold_by_f1(y_train, oof)
    candidate_thresholds = np.arange(0.05, 0.951, 0.05, dtype=np.float64)
    thresholds = sorted(set(candidate_thresholds.tolist() + [DEFAULT_THRESHOLD, selected_threshold]))
    oof_table = threshold_sweep(y_train, oof, thresholds)

    pipeline = build_xgboost_pipeline(configuration)
    started = time.perf_counter()
    pipeline.fit(split.X_train, split.y_train)
    final_fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    test_probabilities = pipeline.predict_proba(split.X_test)[:, 1]
    prediction_seconds = time.perf_counter() - started
    test_default = evaluate_probabilities(split.y_test, test_probabilities, threshold=DEFAULT_THRESHOLD)
    test_selected = evaluate_probabilities(
        split.y_test, test_probabilities, threshold=selected_threshold
    )

    transformed_names = pipeline.named_steps["preprocessing"].get_feature_names_out().astype(str)
    booster = pipeline.named_steps["classifier"].get_booster()
    importance_data: dict[str, Any] = {"feature": transformed_names}
    for kind in ("gain", "weight", "cover", "total_gain", "total_cover"):
        scores = booster.get_score(importance_type=kind)
        importance_data[kind] = [float(scores.get(f"f{i}", 0.0)) for i in range(len(transformed_names))]
    importance_table = pd.DataFrame(importance_data).sort_values(
        "gain", ascending=False, ignore_index=True
    )

    permutation_matrix = np.concatenate(permutation_rows, axis=0)
    permutation_table = pd.DataFrame(
        {
            "feature": list(PREDICTOR_COLUMNS),
            "importance_mean": permutation_matrix.mean(axis=0),
            "importance_std": permutation_matrix.std(axis=0, ddof=1),
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)

    curve_frame = pd.DataFrame(curve_rows)
    learning_curve = curve_frame.groupby("round", as_index=False).agg(
        train_logloss_mean=("train_logloss", "mean"),
        train_logloss_std=("train_logloss", "std"),
        validation_logloss_mean=("validation_logloss", "mean"),
        validation_logloss_std=("validation_logloss", "std"),
    ).fillna(0.0)
    recorded_configuration = dict(configuration)
    recorded_configuration["cv_scale_pos_weight"] = (
        "recomputed from each fold's training labels" if name == "class_weighted"
        else "fixed configuration value"
    )
    return XGBoostExperiment(
        name=name,
        pipeline=pipeline,
        configuration=recorded_configuration,
        oof_probabilities=oof,
        selected_threshold=selected_threshold,
        oof_best_f1=oof_best_f1,
        oof_threshold_table=oof_table,
        test_probabilities=np.asarray(test_probabilities, dtype=np.float64),
        test_metrics_at_05=test_default,
        test_metrics_at_selected=test_selected,
        fold_scores=pd.DataFrame(fold_rows),
        learning_curve=learning_curve,
        feature_importance=importance_table,
        permutation_importance=permutation_table,
        timing={
            "cross_validation_fit_predict_seconds": float(cv_fit_seconds),
            "permutation_importance_seconds": float(permutation_seconds),
            "final_fit_seconds": float(final_fit_seconds),
            "test_predict_seconds": float(prediction_seconds),
        },
    )


def run_xgboost_experiments(
    split: DatasetSplit,
    *,
    cv_folds: int = CV_FOLDS,
    permutation_repeats: int = PERMUTATION_REPEATS,
) -> dict[str, XGBoostExperiment]:
    """Train standard, training-ratio weighted, and regularized variants."""

    _validate_split(split)
    configs = get_xgboost_configurations(split.y_train)
    return {
        name: run_xgboost_experiment(
            split,
            name=name,
            configuration=config,
            cv_folds=cv_folds,
            permutation_repeats=permutation_repeats,
        )
        for name, config in configs.items()
    }
