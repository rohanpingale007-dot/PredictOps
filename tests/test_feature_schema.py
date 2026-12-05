"""Tests for the approved C4 raw feature schema."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_schema import (  # noqa: E402
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    RAW_DATASET_COLUMNS,
    TARGET_COLUMN,
    FeatureSchemaError,
    select_X_y,
)


class FeatureSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "UDI": [1, 2],
                "Product ID": ["L1", "M2"],
                "Type": ["L", "M"],
                "Air temperature [K]": [300.0, 301.0],
                "Process temperature [K]": [310.0, 311.0],
                "Rotational speed [rpm]": [1500, 1450],
                "Torque [Nm]": [40.0, 42.0],
                "Tool wear [min]": [10, 20],
                "Machine failure": [0, 1],
                "TWF": [0, 1],
                "HDF": [0, 0],
                "PWF": [0, 0],
                "OSF": [0, 0],
                "RNF": [0, 0],
            }
        )

    def test_selects_only_approved_predictors_and_target(self) -> None:
        X, y = select_X_y(self.frame)

        self.assertEqual(tuple(X.columns), PREDICTOR_COLUMNS)
        self.assertEqual(y.name, TARGET_COLUMN)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(len(X), len(y))
        self.assertFalse(set(EXCLUDED_COLUMNS).intersection(X.columns))
        self.assertNotIn(TARGET_COLUMN, X.columns)

    def test_accepts_column_reordering_but_returns_canonical_order(self) -> None:
        reordered = self.frame.loc[:, list(reversed(RAW_DATASET_COLUMNS))]

        X, _ = select_X_y(reordered)

        self.assertEqual(tuple(X.columns), PREDICTOR_COLUMNS)

    def test_rejects_missing_columns(self) -> None:
        incomplete = self.frame.drop(columns=["HDF"])

        with self.assertRaisesRegex(FeatureSchemaError, "missing columns.*HDF"):
            select_X_y(incomplete)

    def test_rejects_unexpected_columns(self) -> None:
        extended = self.frame.assign(unapproved_feature=[0, 0])

        with self.assertRaisesRegex(FeatureSchemaError, "unexpected columns.*unapproved_feature"):
            select_X_y(extended)

    def test_rejects_duplicate_column_names(self) -> None:
        duplicated = pd.concat([self.frame, self.frame[["TWF"]]], axis=1)
        duplicated.columns = list(self.frame.columns) + ["TWF"]

        with self.assertRaisesRegex(FeatureSchemaError, "Duplicate column names.*TWF"):
            select_X_y(duplicated)

    def test_returns_copies_and_does_not_modify_source(self) -> None:
        original = self.frame.copy(deep=True)

        X, y = select_X_y(self.frame)
        X.loc[0, "Torque [Nm]"] = -1
        y.iloc[0] = 1

        pd.testing.assert_frame_equal(self.frame, original)

    def test_real_raw_csv_matches_schema_and_has_no_leakage_in_X(self) -> None:
        raw_path = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
        raw = pd.read_csv(raw_path)
        original = raw.copy(deep=True)

        X, y = select_X_y(raw)

        self.assertEqual(X.shape, (10_000, 6))
        self.assertEqual(y.shape, (10_000,))
        self.assertEqual(tuple(X.columns), PREDICTOR_COLUMNS)
        self.assertFalse(set(EXCLUDED_COLUMNS).intersection(X.columns))
        self.assertNotIn(TARGET_COLUMN, X.columns)
        self.assertEqual(y.value_counts().to_dict(), {0: 9661, 1: 339})
        pd.testing.assert_frame_equal(raw, original)


if __name__ == "__main__":
    unittest.main()
