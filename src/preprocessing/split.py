"""Reproducible stratified train/test splitting with audit identifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN


TEST_SIZE = 0.20
RANDOM_STATE = 42


class DatasetSplitError(ValueError):
    """Raised when data cannot be split without losing alignment or schema."""


@dataclass(frozen=True)
class DatasetSplit:
    """Train/test partitions and non-predictive sample IDs for auditing."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_sample_ids: pd.Series
    test_sample_ids: pd.Series
    train_positions: np.ndarray
    test_positions: np.ndarray
    test_size: float
    random_state: int


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    sample_ids: pd.Series,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Split approved predictors and target with stratification.

    ``sample_ids`` (the source UDI values) are carried beside the partitions
    for audit traceability, never concatenated into the predictive inputs.
    Position arrays allow optional deterministic engineered candidates to be
    aligned with these exact same partitions without splitting on their values.
    """

    if not isinstance(X, pd.DataFrame) or tuple(X.columns) != PREDICTOR_COLUMNS:
        raise DatasetSplitError(
            f"X must contain exactly the approved predictors in order: {PREDICTOR_COLUMNS}"
        )
    if not X.columns.is_unique:
        raise DatasetSplitError("X cannot contain duplicate column names.")
    if not isinstance(y, pd.Series) or y.name != TARGET_COLUMN:
        raise DatasetSplitError(f"y must be a Series named {TARGET_COLUMN!r}.")
    if not isinstance(sample_ids, pd.Series):
        raise DatasetSplitError("sample_ids must be a Series kept outside X.")
    if not (len(X) == len(y) == len(sample_ids)):
        raise DatasetSplitError("X, y, and sample_ids must have the same row count.")
    if not (X.index.equals(y.index) and X.index.equals(sample_ids.index)):
        raise DatasetSplitError("X, y, and sample_ids must have exactly aligned indexes.")
    if X.empty:
        raise DatasetSplitError("Cannot split an empty dataset.")
    if sample_ids.isna().any() or not sample_ids.is_unique:
        raise DatasetSplitError("Sample IDs must be nonmissing and unique.")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        raise DatasetSplitError("The target must be complete and binary with values 0 and 1.")
    if y.value_counts().min() < 2:
        raise DatasetSplitError("Each target class needs at least two observations to split.")
    if not 0 < test_size < 1:
        raise DatasetSplitError("test_size must be strictly between 0 and 1.")

    positions = np.arange(len(X), dtype=np.int64)
    X_train, X_test, y_train, y_test, ids_train, ids_test, pos_train, pos_test = (
        train_test_split(
            X,
            y,
            sample_ids,
            positions,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
            stratify=y,
        )
    )

    if set(ids_train).intersection(set(ids_test)):
        raise DatasetSplitError("Train/test sample IDs overlap.")
    if set(pos_train).intersection(set(pos_test)):
        raise DatasetSplitError("Train/test source positions overlap.")
    if len(pos_train) + len(pos_test) != len(X):
        raise DatasetSplitError("The split did not preserve all source rows.")

    return DatasetSplit(
        X_train=X_train.copy(deep=True),
        X_test=X_test.copy(deep=True),
        y_train=y_train.copy(deep=True),
        y_test=y_test.copy(deep=True),
        train_sample_ids=ids_train.copy(deep=True),
        test_sample_ids=ids_test.copy(deep=True),
        train_positions=np.asarray(pos_train, dtype=np.int64),
        test_positions=np.asarray(pos_test, dtype=np.int64),
        test_size=test_size,
        random_state=random_state,
    )
