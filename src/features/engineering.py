"""Deterministic domain-based features for the approved PredictOps inputs.

The functions accept only the six raw C4 predictors. They reject target,
identifier, failure-mode, and other unexpected columns, preserve the input,
and do not fit or apply any learned transformation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype

from src.data.feature_schema import PREDICTOR_COLUMNS


NUMERIC_SENSOR_COLUMNS: tuple[str, ...] = PREDICTOR_COLUMNS[1:]
ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    "temp_diff_K",
    "power_W",
    "overstrain_proxy",
)


class FeatureEngineeringError(ValueError):
    """Raised when inputs cannot safely produce the requested features."""


def _validated_base_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Validate and return a deep-copied base X in canonical order."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame of approved raw predictors.")
    if not X.columns.is_unique:
        duplicate_columns = X.columns[X.columns.duplicated()].tolist()
        raise FeatureEngineeringError(
            f"Duplicate predictor columns are not allowed: {duplicate_columns}"
        )

    actual_columns = set(X.columns)
    expected_columns = set(PREDICTOR_COLUMNS)
    missing = [column for column in PREDICTOR_COLUMNS if column not in actual_columns]
    unexpected = [column for column in X.columns if column not in expected_columns]
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing approved predictors: {missing}")
        if unexpected:
            details.append(f"unexpected or excluded columns: {unexpected}")
        raise FeatureEngineeringError("Invalid raw X schema (" + "; ".join(details) + ")")

    base = X.loc[:, list(PREDICTOR_COLUMNS)].copy(deep=True)
    if base.isna().to_numpy().any():
        raise FeatureEngineeringError("Approved predictors contain missing values.")

    if not is_string_dtype(base["Type"].dtype) and not isinstance(
        base["Type"].dtype, pd.CategoricalDtype
    ):
        raise FeatureEngineeringError("Type must remain categorical text; encoding is out of scope.")
    if not set(base["Type"].unique()).issubset({"L", "M", "H"}):
        raise FeatureEngineeringError("Type contains values outside {'L', 'M', 'H'}.")

    for column in NUMERIC_SENSOR_COLUMNS:
        if not is_numeric_dtype(base[column].dtype):
            raise FeatureEngineeringError(f"Sensor {column!r} must have a numeric dtype.")
    numeric_values = base.loc[:, list(NUMERIC_SENSOR_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise FeatureEngineeringError("Numeric sensors contain positive or negative infinity.")

    if (base["Air temperature [K]"] <= 0).any():
        raise FeatureEngineeringError("Air temperature must be above 0 K.")
    if (base["Process temperature [K]"] <= 0).any():
        raise FeatureEngineeringError("Process temperature must be above 0 K.")
    if (base["Process temperature [K]"] <= base["Air temperature [K]"]).any():
        raise FeatureEngineeringError("Process temperature must exceed air temperature.")
    if (base["Rotational speed [rpm]"] <= 0).any():
        raise FeatureEngineeringError("Rotational speed must be positive.")
    if (base["Torque [Nm]"] <= 0).any():
        raise FeatureEngineeringError("Torque must be positive.")
    if (base["Tool wear [min]"] < 0).any():
        raise FeatureEngineeringError("Tool wear cannot be negative.")

    return base


def _append_finite_feature(
    base: pd.DataFrame, feature_name: str, values: np.ndarray
) -> pd.DataFrame:
    """Append one finite feature to a copy of the validated raw predictors."""

    if feature_name in base.columns:
        raise FeatureEngineeringError(f"Feature {feature_name!r} already exists in X.")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise FeatureEngineeringError(f"Calculated feature {feature_name!r} is not finite.")
    result = base.copy(deep=True)
    result[feature_name] = values
    return result


def add_temperature_difference(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of raw ``X`` with ``temp_diff_K = process − air``."""

    base = _validated_base_inputs(X)
    values = base["Process temperature [K]"].to_numpy(dtype=np.float64) - base[
        "Air temperature [K]"
    ].to_numpy(dtype=np.float64)
    return _append_finite_feature(base, "temp_diff_K", values)


def add_mechanical_power(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of raw ``X`` with power in watts from torque and RPM."""

    base = _validated_base_inputs(X)
    torque = base["Torque [Nm]"].to_numpy(dtype=np.float64)
    rpm = base["Rotational speed [rpm]"].to_numpy(dtype=np.float64)
    angular_velocity_rad_s = (2.0 * np.pi * rpm) / 60.0
    return _append_finite_feature(base, "power_W", torque * angular_velocity_rad_s)


def add_overstrain_proxy(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``Torque × Tool wear`` as an explicitly named proxy."""

    base = _validated_base_inputs(X)
    values = base["Torque [Nm]"].to_numpy(dtype=np.float64) * base[
        "Tool wear [min]"
    ].to_numpy(dtype=np.float64)
    return _append_finite_feature(base, "overstrain_proxy", values)


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return raw approved predictors plus all three validated derived features."""

    base = _validated_base_inputs(X)
    result = base.copy(deep=True)
    result["temp_diff_K"] = (
        base["Process temperature [K]"].to_numpy(dtype=np.float64)
        - base["Air temperature [K]"].to_numpy(dtype=np.float64)
    )
    torque = base["Torque [Nm]"].to_numpy(dtype=np.float64)
    rpm = base["Rotational speed [rpm]"].to_numpy(dtype=np.float64)
    result["power_W"] = torque * ((2.0 * np.pi * rpm) / 60.0)
    result["overstrain_proxy"] = torque * base["Tool wear [min]"].to_numpy(dtype=np.float64)

    engineered = result.loc[:, list(ENGINEERED_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(engineered).all():
        raise FeatureEngineeringError("One or more calculated features are not finite.")
    return result
