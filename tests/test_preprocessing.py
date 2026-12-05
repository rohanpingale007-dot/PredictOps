"""Task 5 split, preprocessing, leakage, and artifact integration tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib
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
from src.preprocessing.pipeline import (  # noqa: E402
    NUMERIC_COLUMNS,
    PreprocessingError,
    fit_transform_split,
    validate_feature_frame,
)
from src.preprocessing.prepare import create_prepared_artifacts, sha256_file  # noqa: E402
from src.preprocessing.split import (  # noqa: E402
    RANDOM_STATE,
    TEST_SIZE,
    DatasetSplitError,
    split_dataset,
)


RAW_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


class Task5SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = pd.read_csv(RAW_PATH)
        cls.raw = raw
        cls.X, cls.y = select_X_y(raw)
        cls.ids = raw["UDI"].copy(deep=True)
        cls.split = split_dataset(cls.X, cls.y, cls.ids)

    def test_expected_stratified_counts_and_shapes(self) -> None:
        split = self.split
        self.assertEqual((len(split.X_train), len(split.X_test)), (8000, 2000))
        self.assertEqual(split.y_train.value_counts().to_dict(), {0: 7729, 1: 271})
        self.assertEqual(split.y_test.value_counts().to_dict(), {0: 1932, 1: 68})
        self.assertEqual(tuple(split.X_train.columns), PREDICTOR_COLUMNS)
        self.assertEqual(tuple(split.X_test.columns), PREDICTOR_COLUMNS)
        self.assertEqual(split.test_size, TEST_SIZE)
        self.assertEqual(split.random_state, RANDOM_STATE)

    def test_train_test_rows_are_disjoint_complete_and_traceable(self) -> None:
        split = self.split
        self.assertEqual(set(split.train_sample_ids).intersection(split.test_sample_ids), set())
        self.assertEqual(set(split.train_positions).intersection(split.test_positions), set())
        self.assertEqual(
            set(split.train_positions).union(split.test_positions), set(range(len(self.X)))
        )
        self.assertEqual(len(split.train_sample_ids) + len(split.test_sample_ids), len(self.X))
        self.assertNotIn("UDI", split.X_train.columns)
        self.assertNotIn("UDI", split.X_test.columns)
        self.assertFalse(set(EXCLUDED_COLUMNS).intersection(split.X_train.columns))
        self.assertNotIn(TARGET_COLUMN, split.X_train.columns)

    def test_split_is_reproducible(self) -> None:
        repeated = split_dataset(self.X, self.y, self.ids)
        self.assertEqual(self.split.train_sample_ids.tolist(), repeated.train_sample_ids.tolist())
        self.assertEqual(self.split.test_sample_ids.tolist(), repeated.test_sample_ids.tolist())
        pd.testing.assert_frame_equal(self.split.X_train, repeated.X_train)
        pd.testing.assert_series_equal(self.split.y_test, repeated.y_test)

    def test_rejects_target_or_excluded_columns_in_predictors(self) -> None:
        contaminated = self.X.assign(**{TARGET_COLUMN: self.y.to_numpy()})
        with self.assertRaises(DatasetSplitError):
            split_dataset(contaminated, self.y, self.ids)

    def test_rejects_misaligned_target_and_ids(self) -> None:
        with self.assertRaisesRegex(DatasetSplitError, "aligned indexes"):
            split_dataset(self.X, self.y.reset_index(drop=True).iloc[::-1], self.ids)
        duplicate_ids = self.ids.copy()
        duplicate_ids.iloc[1] = duplicate_ids.iloc[0]
        with self.assertRaisesRegex(DatasetSplitError, "unique"):
            split_dataset(self.X, self.y, duplicate_ids)


class Task5PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = pd.read_csv(RAW_PATH)
        cls.X, cls.y = select_X_y(raw)
        cls.ids = raw["UDI"].copy(deep=True)
        cls.split = split_dataset(cls.X, cls.y, cls.ids)
        cls.transformed = fit_transform_split(cls.split)

    def test_transform_dimensions_names_and_finite_values(self) -> None:
        result = self.transformed
        self.assertEqual(result.X_train.shape, (8000, 8))
        self.assertEqual(result.X_test.shape, (2000, 8))
        self.assertEqual(len(result.feature_names), 8)
        self.assertTrue(np.isfinite(result.X_train).all())
        self.assertTrue(np.isfinite(result.X_test).all())
        self.assertEqual(
            result.feature_names[-3:],
            ("categorical__Type_H", "categorical__Type_L", "categorical__Type_M"),
        )

    def test_scaler_statistics_are_from_training_rows_only(self) -> None:
        fitted_columns = self.transformed.preprocessor.named_steps["preprocessor"]
        scaler = fitted_columns.named_transformers_["numeric"].named_steps["scale"]
        train_mean = self.split.X_train.loc[:, list(NUMERIC_COLUMNS)].mean().to_numpy()
        full_mean = self.X.loc[:, list(NUMERIC_COLUMNS)].mean().to_numpy()
        np.testing.assert_allclose(scaler.mean_, train_mean, rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(scaler.mean_, full_mean, rtol=0, atol=1e-12))
        self.assertEqual(int(scaler.n_samples_seen_), len(self.split.X_train))

    def test_unknown_type_is_ignored_and_transform_keeps_shape(self) -> None:
        unseen = self.split.X_test.iloc[[0]].copy(deep=True)
        unseen.loc[:, "Type"] = "UNSEEN_TYPE"
        transformed = self.transformed.preprocessor.transform(unseen)
        self.assertEqual(transformed.shape, (1, 8))
        np.testing.assert_array_equal(transformed[0, -3:], [0.0, 0.0, 0.0])

    def test_missing_infinite_and_unexpected_columns_are_rejected(self) -> None:
        missing = self.split.X_test.copy(deep=True)
        missing.iloc[0, missing.columns.get_loc("Torque [Nm]")] = np.nan
        with self.assertRaisesRegex(PreprocessingError, "Missing predictor"):
            validate_feature_frame(missing)

        infinite = self.split.X_test.copy(deep=True)
        infinite.iloc[0, infinite.columns.get_loc("Torque [Nm]")] = np.inf
        with self.assertRaisesRegex(PreprocessingError, "finite"):
            validate_feature_frame(infinite)

        leaked = self.split.X_test.assign(TWF=0)
        with self.assertRaises(PreprocessingError):
            validate_feature_frame(leaked)

    def test_repeated_fit_has_identical_outputs(self) -> None:
        repeated = fit_transform_split(self.split)
        np.testing.assert_array_equal(self.transformed.X_train, repeated.X_train)
        np.testing.assert_array_equal(self.transformed.X_test, repeated.X_test)
        self.assertEqual(self.transformed.feature_names, repeated.feature_names)

    def test_saved_preprocessor_and_split_artifacts_are_reusable(self) -> None:
        raw_hash_before = sha256_file(RAW_PATH)
        # Write to the real processed-artifact location so sandbox Windows ACLs
        # do not block writes to dynamically created temporary directories.
        output = PROJECT_ROOT / "data" / "processed"
        manifest = create_prepared_artifacts(output_directory=output)
        loaded = joblib.load(output / "preprocessor.joblib")
        with np.load(output / "test.npz", allow_pickle=False) as test_artifact:
            saved_test_X = test_artifact["X"]
            saved_y = test_artifact["y"]
            saved_ids = test_artifact["sample_ids"]
            names = tuple(test_artifact["feature_names"].tolist())

        np.testing.assert_allclose(
            loaded.transform(self.split.X_test), self.transformed.X_test
        )
        np.testing.assert_allclose(saved_test_X, self.transformed.X_test)
        np.testing.assert_array_equal(saved_y, self.split.y_test.to_numpy())
        self.assertEqual(names, self.transformed.feature_names)
        self.assertEqual(len(saved_ids), 2000)
        self.assertEqual(manifest["split"]["train_rows"], 8000)
        self.assertEqual(manifest["preprocessing"]["fit_rows"], 8000)
        self.assertEqual(
            json.loads((output / "manifest.json").read_text(encoding="utf-8")),
            manifest,
        )
        self.assertEqual(sha256_file(RAW_PATH), raw_hash_before)


if __name__ == "__main__":
    unittest.main()
