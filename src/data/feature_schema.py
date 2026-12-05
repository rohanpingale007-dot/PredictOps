"""Approved raw feature schema for the PredictOps machine-failure task.

This module selects model inputs and the target from the complete raw AI4I
dataset schema. It does not encode, scale, impute, or otherwise transform data.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


PREDICTOR_COLUMNS: tuple[str, ...] = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

TARGET_COLUMN = "Machine failure"

EXCLUDED_COLUMNS: dict[str, str] = {
    "UDI": (
        "Unique sequential row identifier; dataset order is not a stable "
        "machine-condition input at inference time."
    ),
    "Product ID": (
        "Unique high-cardinality identifier; its prefix and suffix ranges "
        "encode Type and assignment order, with no established transferable "
        "predictive meaning."
    ),
    "TWF": (
        "Failure-mode indicator associated with the target; its availability "
        "before prediction is not established."
    ),
    "HDF": (
        "Failure-mode indicator associated with the target; its availability "
        "before prediction is not established."
    ),
    "PWF": (
        "Failure-mode indicator associated with the target; its availability "
        "before prediction is not established."
    ),
    "OSF": (
        "Failure-mode indicator associated with the target; its availability "
        "before prediction is not established."
    ),
    "RNF": (
        "Failure-mode indicator with target exceptions; its availability "
        "before prediction is not established."
    ),
}

RAW_DATASET_COLUMNS: tuple[str, ...] = (
    "UDI",
    "Product ID",
    *PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)


class FeatureSchemaError(ValueError):
    """Raised when a DataFrame does not match the expected raw schema."""


def validate_raw_dataframe(df: pd.DataFrame) -> None:
    """Validate that ``df`` has every raw dataset column exactly once.

    Column order is flexible. Missing columns, duplicate column names, and
    unexpected columns are rejected so an upstream schema change cannot
    silently alter model inputs.
    """

    columns = list(df.columns)
    duplicates = [column for column, count in Counter(columns).items() if count > 1]
    if duplicates:
        raise FeatureSchemaError(f"Duplicate column names are not allowed: {duplicates}")

    actual = set(columns)
    expected = set(RAW_DATASET_COLUMNS)
    missing = [column for column in RAW_DATASET_COLUMNS if column not in actual]
    unexpected = [column for column in columns if column not in expected]
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing columns: {missing}")
        if unexpected:
            details.append(f"unexpected columns: {unexpected}")
        raise FeatureSchemaError("Invalid raw feature schema (" + "; ".join(details) + ")")


def select_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return copied predictors ``X`` and target ``y`` in canonical order.

    The input DataFrame is not modified. ``X`` contains only
    :data:`PREDICTOR_COLUMNS`; ``y`` contains :data:`TARGET_COLUMN`.
    """

    validate_raw_dataframe(df)
    X = df.loc[:, list(PREDICTOR_COLUMNS)].copy(deep=True)
    y = df.loc[:, TARGET_COLUMN].copy(deep=True)

    forbidden_in_X = set(EXCLUDED_COLUMNS) | {TARGET_COLUMN}
    leaked = forbidden_in_X.intersection(X.columns)
    if leaked:
        raise FeatureSchemaError(f"Excluded or target columns entered X: {sorted(leaked)}")

    return X, y
