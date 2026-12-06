"""Tests for XGBoost configuration, leakage controls, and metrics."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, __version__

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN  # noqa: E402
from src.models.xgboost_classifier import (  # noqa: E402
    build_xgboost_pipeline,
    calculate_scale_pos_weight,
    get_xgboost_configurations,
    run_xgboost_experiment,
)
from src.preprocessing.split import DatasetSplit, RANDOM_STATE  # noqa: E402


def small_split() -> DatasetSplit:
    rng = np.random.default_rng(29)
    n_train, n_test = 90, 30
    total = n_train + n_test
    labels = np.array([0] * 96 + [1] * 24)
    rng.shuffle(labels)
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
    idx = pd.RangeIndex(total)
    X.index = idx
    y = pd.Series(labels, name=TARGET_COLUMN, index=idx)
    ids = pd.Series(np.arange(5000, 5000 + total), index=idx)
    return DatasetSplit(
        X_train=X.iloc[:n_train].copy(), X_test=X.iloc[n_train:].copy(),
        y_train=y.iloc[:n_train].copy(), y_test=y.iloc[n_train:].copy(),
        train_sample_ids=ids.iloc[:n_train].copy(), test_sample_ids=ids.iloc[n_train:].copy(),
        train_positions=np.arange(n_train), test_positions=np.arange(n_train, total),
        test_size=n_test / total, random_state=RANDOM_STATE,
    )


class XGBoostTests(unittest.TestCase):
    def test_installed_version_and_expected_model_configurations(self) -> None:
        self.assertTrue(__version__)
        y_train = np.array([0] * 70 + [1] * 10)
        configs = get_xgboost_configurations(y_train, random_state=RANDOM_STATE)
        self.assertAlmostEqual(calculate_scale_pos_weight(y_train), 7.0)
        self.assertEqual(set(configs), {"standard", "class_weighted", "regularized"})
        self.assertEqual(configs["standard"]["n_estimators"], 200)
        self.assertEqual(configs["standard"]["objective"], "binary:logistic")
        self.assertEqual(configs["class_weighted"]["scale_pos_weight"], 7.0)
        self.assertEqual(configs["regularized"]["n_estimators"], 400)
        self.assertLess(configs["regularized"]["learning_rate"], configs["standard"]["learning_rate"])

    def test_weight_ratio_rejects_invalid_or_single_class_labels(self) -> None:
        for labels in ([], [0, 0], [1, 1], [0, 2]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                calculate_scale_pos_weight(labels)

    def test_pipeline_is_xgboost_and_does_not_scale_numeric_inputs(self) -> None:
        config = get_xgboost_configurations([0] * 6 + [1] * 2)["standard"]
        pipeline = build_xgboost_pipeline(config)
        self.assertIsInstance(pipeline.named_steps["classifier"], XGBClassifier)
        self.assertNotIn("scale", str(pipeline.named_steps["preprocessing"]))

    def test_oof_test_predictions_and_importance_outputs(self) -> None:
        split = small_split()
        config = get_xgboost_configurations(split.y_train)["standard"]
        config["n_estimators"] = 12
        result = run_xgboost_experiment(
            split, name="test", configuration=config, cv_folds=3, permutation_repeats=1
        )
        self.assertEqual(result.oof_probabilities.shape, (90,))
        self.assertEqual(result.test_probabilities.shape, (30,))
        self.assertTrue(np.isfinite(result.oof_probabilities).all())
        self.assertTrue(((result.test_probabilities >= 0) & (result.test_probabilities <= 1)).all())
        self.assertEqual(len(result.fold_scores), 3)
        self.assertEqual(result.test_metrics_at_selected["threshold"], result.selected_threshold)
        self.assertEqual(set(result.feature_importance.columns),
                         {"feature", "gain", "weight", "cover", "total_gain", "total_cover"})
        self.assertEqual(len(result.feature_importance), 8)
        self.assertEqual(set(result.permutation_importance.feature), set(PREDICTOR_COLUMNS))
        self.assertEqual(len(result.learning_curve), 12)

    def test_fixed_seed_model_predictions_are_reproducible(self) -> None:
        split = small_split()
        config = get_xgboost_configurations(split.y_train)["standard"]
        config["n_estimators"] = 12
        first = build_xgboost_pipeline(config).fit(split.X_train, split.y_train)
        second = build_xgboost_pipeline(config).fit(split.X_train, split.y_train)
        np.testing.assert_array_equal(first.predict_proba(split.X_test), second.predict_proba(split.X_test))

    def test_rejects_excluded_or_target_columns_from_predictor_matrix(self) -> None:
        split = small_split()
        leaked = split.X_train.assign(TWF=0)
        config = get_xgboost_configurations(split.y_train)["standard"]
        with self.assertRaises(ValueError):
            run_xgboost_experiment(
                replace(split, X_train=leaked), name="bad", configuration=config,
                cv_folds=3, permutation_repeats=1,
            )


if __name__ == "__main__":
    unittest.main()
