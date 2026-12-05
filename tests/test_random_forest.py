"""Tests for the Phase 2 Random Forest workflow."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN  # noqa: E402
from src.models.random_forest import (  # noqa: E402
    build_random_forest_pipeline,
    run_random_forest_experiment,
)
from src.preprocessing.split import DatasetSplit, RANDOM_STATE  # noqa: E402


def small_split() -> DatasetSplit:
    rng = np.random.default_rng(17)
    n_train, n_test = 90, 30
    total = n_train + n_test
    y_values = np.array([0] * 96 + [1] * 24)
    rng.shuffle(y_values)
    X = pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], size=total),
            "Air temperature [K]": rng.normal(300, 2, total),
            "Process temperature [K]": rng.normal(310, 2, total),
            "Rotational speed [rpm]": rng.normal(1500, 120, total),
            "Torque [Nm]": rng.normal(40, 8, total),
            "Tool wear [min]": rng.integers(0, 250, total).astype(float),
        },
        columns=list(PREDICTOR_COLUMNS),
    )
    index = pd.RangeIndex(total)
    X.index = index
    y = pd.Series(y_values, name=TARGET_COLUMN, index=index)
    ids = pd.Series(np.arange(1000, 1000 + total), index=index)
    return DatasetSplit(
        X_train=X.iloc[:n_train].copy(),
        X_test=X.iloc[n_train:].copy(),
        y_train=y.iloc[:n_train].copy(),
        y_test=y.iloc[n_train:].copy(),
        train_sample_ids=ids.iloc[:n_train].copy(),
        test_sample_ids=ids.iloc[n_train:].copy(),
        train_positions=np.arange(n_train),
        test_positions=np.arange(n_train, total),
        test_size=n_test / total,
        random_state=RANDOM_STATE,
    )


class RandomForestTests(unittest.TestCase):
    def test_pipeline_has_expected_weighting_configuration_and_no_scaler(self) -> None:
        for weight in (None, "balanced", "balanced_subsample"):
            pipeline = build_random_forest_pipeline(
                class_weight=weight, random_state=RANDOM_STATE, n_estimators=7
            )
            forest = pipeline.named_steps["classifier"]
            self.assertIsInstance(forest, RandomForestClassifier)
            self.assertEqual(forest.n_estimators, 7)
            self.assertEqual(forest.class_weight, weight)
            self.assertEqual(forest.criterion, "gini")
            self.assertEqual(forest.random_state, RANDOM_STATE)
            self.assertEqual(forest.max_features, "sqrt")
            self.assertNotIn("scale", str(pipeline.named_steps["preprocessing"]))

    def test_oof_training_test_probabilities_and_importances(self) -> None:
        split = small_split()
        result = run_random_forest_experiment(
            split,
            name="balanced",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            cv_folds=3,
            n_estimators=12,
            permutation_repeats=1,
        )
        self.assertEqual(result.oof_probabilities.shape, (90,))
        self.assertEqual(result.test_probabilities.shape, (30,))
        self.assertTrue(np.isfinite(result.oof_probabilities).all())
        self.assertTrue(np.isfinite(result.test_probabilities).all())
        self.assertTrue(((result.test_probabilities >= 0) & (result.test_probabilities <= 1)).all())
        self.assertEqual(len(result.fold_scores), 3)
        self.assertEqual(result.test_metrics_at_05["actual_failures"], int(split.y_test.sum()))
        self.assertEqual(result.test_metrics_at_selected["threshold"], result.selected_threshold)
        self.assertAlmostEqual(float(result.impurity_importance["importance"].sum()), 1.0)
        self.assertEqual(len(result.impurity_importance), 8)
        self.assertEqual(set(result.permutation_importance["feature"]), set(PREDICTOR_COLUMNS))
        self.assertEqual(result.permutation_importance["importance_mean"].notna().all(), True)

    def test_reproducible_predictions_for_fixed_random_state(self) -> None:
        split = small_split()
        first = build_random_forest_pipeline(
            class_weight=None, random_state=RANDOM_STATE, n_estimators=15
        ).fit(split.X_train, split.y_train)
        second = build_random_forest_pipeline(
            class_weight=None, random_state=RANDOM_STATE, n_estimators=15
        ).fit(split.X_train, split.y_train)
        np.testing.assert_array_equal(
            first.predict_proba(split.X_test), second.predict_proba(split.X_test)
        )

    def test_rejects_failure_flags_target_and_duplicate_schema(self) -> None:
        split = small_split()
        leaked = split.X_train.assign(TWF=0)
        with self.assertRaises(ValueError):
            run_random_forest_experiment(
                replace(split, X_train=leaked),
                name="bad",
                class_weight=None,
                n_estimators=5,
                cv_folds=3,
                permutation_repeats=1,
            )


if __name__ == "__main__":
    unittest.main()
