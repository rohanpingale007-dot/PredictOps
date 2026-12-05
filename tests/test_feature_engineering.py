"""Unit and raw-data tests for Task 4 feature engineering."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_schema import (  # noqa: E402
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    select_X_y,
)
from src.features.engineering import (  # noqa: E402
    ENGINEERED_FEATURE_COLUMNS,
    FeatureEngineeringError,
    add_mechanical_power,
    add_overstrain_proxy,
    add_temperature_difference,
    engineer_features,
)


class FeatureEngineeringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.X = pd.DataFrame(
            {
                "Type": ["L", "M", "H"],
                "Air temperature [K]": [300.0, 301.0, 299.0],
                "Process temperature [K]": [310.0, 312.0, 309.0],
                "Rotational speed [rpm]": [1500, 1200, 1800],
                "Torque [Nm]": [40.0, 50.0, 30.0],
                "Tool wear [min]": [10, 20, 0],
            }
        )

    def test_thermal_difference_calculation(self) -> None:
        result = add_temperature_difference(self.X)

        self.assertEqual(result["temp_diff_K"].tolist(), [10.0, 11.0, 10.0])
        self.assertEqual(result["temp_diff_K"].dtype, np.dtype("float64"))

    def test_mechanical_power_calculation_and_independent_formula(self) -> None:
        result = add_mechanical_power(self.X)
        independent = self.X["Torque [Nm]"].to_numpy() * self.X[
            "Rotational speed [rpm]"
        ].to_numpy() * np.pi / 30.0

        np.testing.assert_allclose(result["power_W"].to_numpy(), independent)
        self.assertEqual(result["power_W"].dtype, np.dtype("float64"))

    def test_overstrain_proxy_calculation(self) -> None:
        result = add_overstrain_proxy(self.X)

        self.assertEqual(result["overstrain_proxy"].tolist(), [400.0, 1000.0, 0.0])

    def test_combined_engineering_returns_expected_columns_in_order(self) -> None:
        result = engineer_features(self.X)

        self.assertEqual(
            tuple(result.columns), (*PREDICTOR_COLUMNS, *ENGINEERED_FEATURE_COLUMNS)
        )
        self.assertEqual(result.shape, (3, 9))
        self.assertTrue(np.isfinite(result[list(ENGINEERED_FEATURE_COLUMNS)]).all().all())

    def test_accepts_reordered_approved_predictors_and_canonicalizes(self) -> None:
        result = engineer_features(self.X.loc[:, list(reversed(PREDICTOR_COLUMNS))])

        self.assertEqual(
            tuple(result.columns), (*PREDICTOR_COLUMNS, *ENGINEERED_FEATURE_COLUMNS)
        )

    def test_rejects_missing_approved_input(self) -> None:
        with self.assertRaisesRegex(FeatureEngineeringError, "missing approved predictors"):
            engineer_features(self.X.drop(columns=["Torque [Nm]"]))

    def test_rejects_target_identifiers_and_failure_flags(self) -> None:
        for excluded in [TARGET_COLUMN, "UDI", "Product ID", *EXCLUDED_COLUMNS.keys()]:
            with self.subTest(excluded=excluded):
                contaminated = self.X.assign(**{excluded: 0})
                with self.assertRaisesRegex(FeatureEngineeringError, "unexpected or excluded"):
                    engineer_features(contaminated)

    def test_rejects_duplicate_columns(self) -> None:
        duplicated = pd.concat([self.X, self.X[["Torque [Nm]"]]], axis=1)
        duplicated.columns = list(self.X.columns) + ["Torque [Nm]"]

        with self.assertRaisesRegex(FeatureEngineeringError, "Duplicate predictor columns"):
            engineer_features(duplicated)

    def test_rejects_missing_and_infinite_numeric_inputs(self) -> None:
        for bad_value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=bad_value):
                invalid = self.X.copy(deep=True)
                invalid.loc[0, "Torque [Nm]"] = bad_value
                with self.assertRaises(FeatureEngineeringError):
                    engineer_features(invalid)

    def test_rejects_invalid_physical_domains(self) -> None:
        invalid_cases = [
            ("Rotational speed [rpm]", -1, "Rotational speed must be positive"),
            ("Torque [Nm]", 0, "Torque must be positive"),
            ("Tool wear [min]", -1, "Tool wear cannot be negative"),
            ("Process temperature [K]", 300, "must exceed air temperature"),
        ]
        for column, value, message in invalid_cases:
            with self.subTest(column=column, value=value):
                invalid = self.X.copy(deep=True)
                invalid.loc[0, column] = value
                with self.assertRaisesRegex(FeatureEngineeringError, message):
                    engineer_features(invalid)

    def test_source_frame_is_not_modified(self) -> None:
        original = self.X.copy(deep=True)

        _ = engineer_features(self.X)

        pd.testing.assert_frame_equal(self.X, original)

    def test_raw_csv_is_unchanged_and_features_have_no_leakage(self) -> None:
        raw_path = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
        raw = pd.read_csv(raw_path)
        original = raw.copy(deep=True)
        X, _ = select_X_y(raw)
        result = engineer_features(X)

        self.assertEqual(result.shape, (10_000, 9))
        self.assertFalse(set(EXCLUDED_COLUMNS).intersection(result.columns))
        self.assertNotIn(TARGET_COLUMN, result.columns)
        self.assertEqual(
            tuple(result.columns), (*PREDICTOR_COLUMNS, *ENGINEERED_FEATURE_COLUMNS)
        )
        pd.testing.assert_frame_equal(raw, original)


if __name__ == "__main__":
    unittest.main()
