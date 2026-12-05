"""Training-only fitted preprocessing for PredictOps classification inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.feature_schema import PREDICTOR_COLUMNS
from src.preprocessing.split import DatasetSplit


CATEGORICAL_COLUMNS: tuple[str, ...] = (PREDICTOR_COLUMNS[0],)
NUMERIC_COLUMNS: tuple[str, ...] = PREDICTOR_COLUMNS[1:]


class PreprocessingError(ValueError):
    """Raised for invalid or leaked model input data."""


@dataclass(frozen=True)
class TransformedSplit:
    """Fitted preprocessor and its train/test transformed outputs."""

    preprocessor: Pipeline
    X_train: np.ndarray
    X_test: np.ndarray
    feature_names: tuple[str, ...]


def validate_feature_frame(X: pd.DataFrame) -> None:
    """Reject schema drift, missing data, non-finite numerics, and bad dtypes."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if not X.columns.is_unique:
        raise PreprocessingError("Predictor columns must be unique.")
    if tuple(X.columns) != PREDICTOR_COLUMNS:
        raise PreprocessingError(
            f"X must contain exactly {PREDICTOR_COLUMNS}; received {tuple(X.columns)}"
        )
    if X.isna().to_numpy().any():
        raise PreprocessingError("Missing predictor values are not allowed.")
    if not is_string_dtype(X["Type"].dtype):
        raise PreprocessingError("Type must be categorical string data.")
    if not X["Type"].map(lambda value: isinstance(value, str)).all():
        raise PreprocessingError("Type values must be strings.")
    for column in NUMERIC_COLUMNS:
        if not is_numeric_dtype(X[column].dtype):
            raise PreprocessingError(f"Numeric sensor {column!r} has a nonnumeric dtype.")
    numeric = X.loc[:, list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise PreprocessingError("Numeric predictors must be finite.")


def build_preprocessing_pipeline() -> Pipeline:
    """Create an unfitted ColumnTransformer pipeline for the approved schema."""

    numeric_pipeline = Pipeline([("scale", StandardScaler())])
    categorical_pipeline = Pipeline(
        [
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_COLUMNS)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_COLUMNS)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("preprocessor", columns)])


def fit_transform_split(split: DatasetSplit) -> TransformedSplit:
    """Fit on training predictors only; transform train and held-out test."""

    validate_feature_frame(split.X_train)
    validate_feature_frame(split.X_test)
    if tuple(split.X_train.columns) != tuple(split.X_test.columns):
        raise PreprocessingError("Train and test predictor schemas differ.")

    preprocessor = build_preprocessing_pipeline()
    train_array = preprocessor.fit_transform(split.X_train)
    test_array = preprocessor.transform(split.X_test)
    train_array = np.asarray(train_array, dtype=np.float64)
    test_array = np.asarray(test_array, dtype=np.float64)
    names = tuple(str(name) for name in preprocessor.get_feature_names_out())

    if train_array.shape[1] != len(names) or test_array.shape[1] != len(names):
        raise PreprocessingError("Train/test transformed feature dimensions differ.")
    if not np.isfinite(train_array).all() or not np.isfinite(test_array).all():
        raise PreprocessingError("Transformed features contain missing or non-finite values.")

    return TransformedSplit(
        preprocessor=preprocessor,
        X_train=train_array,
        X_test=test_array,
        feature_names=names,
    )
