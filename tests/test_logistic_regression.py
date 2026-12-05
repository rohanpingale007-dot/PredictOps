"""Tests for the Phase 2 Logistic Regression baselines and evaluation tools."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_schema import (  # noqa: E402
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    select_X_y,
)
from src.models.evaluation import evaluate_probabilities, majority_class_baseline  # noqa: E402
from src.models.logistic_regression import (  # noqa: E402
    CV_FOLDS,
    DEFAULT_THRESHOLD,
    MAX_ITER,
    REGULARIZATION_C,
    build_logistic_pipeline,
    run_logistic_experiments,
)
from src.models.thresholds import select_threshold_by_f1, threshold_sweep  # noqa: E402
from src.preprocessing.split import RANDOM_STATE, split_dataset  # noqa: E402


RAW_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


class LogisticRegressionUtilityTests(unittest.TestCase):
    def test_known_confusion_matrix_and_metrics(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.8, 0.6, 0.2])
        result = evaluate_probabilities(y_true, probabilities, threshold=0.5)

        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["roc_auc"], 0.5)
        self.assertAlmostEqual(result["average_precision"], 7 / 12)

    def test_majority_baseline_has_zero_failure_recall(self) -> None:
        result = majority_class_baseline(np.array([0, 0, 0, 1]))
        self.assertEqual(result["confusion_matrix"], [[3, 0], [1, 0]])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)

    def test_training_side_threshold_sweep_and_selection(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.8, 0.6, 0.2])
        table = threshold_sweep(y_true, probabilities, [0.2, 0.5, 0.61])
        at_point_two = table.loc[np.isclose(table["threshold"], 0.2)].iloc[0]
        self.assertAlmostEqual(at_point_two["precision"], 2 / 3)
        self.assertAlmostEqual(at_point_two["recall"], 1.0)
        self.assertAlmostEqual(at_point_two["f1"], 0.8)
        self.assertEqual(at_point_two["predicted_failures"], 3)

        threshold, best_f1 = select_threshold_by_f1(y_true, probabilities)
        self.assertAlmostEqual(threshold, 0.2)
        self.assertAlmostEqual(best_f1, 0.8)

    def test_metric_and_threshold_utilities_reject_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "Probabilities"):
            evaluate_probabilities([0, 1], [-0.1, 0.8])
        with self.assertRaisesRegex(ValueError, "both target classes"):
            evaluate_probabilities([0, 0], [0.2, 0.4])
        with self.assertRaisesRegex(ValueError, "both binary classes"):
            select_threshold_by_f1([1, 1], [0.3, 0.8])


class LogisticRegressionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = pd.read_csv(RAW_PATH)
        cls.X, cls.y = select_X_y(raw)
        cls.split = split_dataset(cls.X, cls.y, raw["UDI"].copy(deep=True))
        cls.experiments = run_logistic_experiments(cls.split)

    def test_both_reproducible_experiments_are_configured(self) -> None:
        self.assertEqual(set(self.experiments), {"unweighted", "class_weighted"})
        unweighted = self.experiments["unweighted"]
        weighted = self.experiments["class_weighted"]
        for result, expected_weight in ((unweighted, None), (weighted, "balanced")):
            classifier = result.pipeline.named_steps["classifier"]
            self.assertIsInstance(classifier, LogisticRegression)
            self.assertEqual(classifier.class_weight, expected_weight)
            self.assertEqual(classifier.l1_ratio, 0.0)
            self.assertEqual(classifier.solver, "lbfgs")
            self.assertEqual(classifier.max_iter, MAX_ITER)
            self.assertEqual(classifier.C, REGULARIZATION_C)
            self.assertEqual(classifier.random_state, RANDOM_STATE)
            self.assertEqual(result.configuration["cv"].startswith(f"StratifiedKFold(n_splits={CV_FOLDS}"), True)
            self.assertEqual(result.configuration["threshold_selection"].startswith("maximum F1 on stratified out-of-fold training probabilities"), True)

    def test_prediction_probabilities_and_test_metrics_are_valid(self) -> None:
        for result in self.experiments.values():
            self.assertEqual(result.oof_probabilities.shape, (8000,))
            self.assertEqual(result.test_probabilities.shape, (2000,))
            self.assertTrue(np.isfinite(result.oof_probabilities).all())
            self.assertTrue(np.isfinite(result.test_probabilities).all())
            self.assertTrue(((result.oof_probabilities >= 0) & (result.oof_probabilities <= 1)).all())
            self.assertTrue(((result.test_probabilities >= 0) & (result.test_probabilities <= 1)).all())
            self.assertEqual(result.test_metrics_at_05["actual_failures"], 68)
            self.assertEqual(result.test_metrics_at_05["actual_normals"], 1932)
            self.assertEqual(result.test_metrics_at_05["threshold"], DEFAULT_THRESHOLD)
            self.assertEqual(result.test_metrics_at_selected["threshold"], result.selected_threshold)
            self.assertEqual(result.oof_threshold_table.iloc[-1]["threshold"], max(result.oof_threshold_table["threshold"]))

    def test_pipeline_fits_preprocessor_only_on_training_and_excludes_leaks(self) -> None:
        for result in self.experiments.values():
            preprocessing = result.pipeline.named_steps["preprocessing"]
            columns = preprocessing.named_steps["preprocessor"]
            scaler = columns.named_transformers_["numeric"].named_steps["scale"]
            self.assertEqual(int(scaler.n_samples_seen_), 8000)
            feature_names = tuple(preprocessing.get_feature_names_out())
            self.assertEqual(len(feature_names), 8)
            self.assertFalse(set(EXCLUDED_COLUMNS).intersection(self.split.X_train.columns))
            self.assertNotIn(TARGET_COLUMN, self.split.X_train.columns)
            self.assertEqual(tuple(self.split.X_train.columns), PREDICTOR_COLUMNS)
            self.assertEqual(result.coefficient_table["feature"].nunique(), 8)
            self.assertFalse(result.coefficient_table["coefficient"].isna().any())

    def test_reconstructs_exact_saved_phase1_split_and_preprocessing(self) -> None:
        with np.load(PROCESSED_DIR / "train.npz", allow_pickle=False) as train_data:
            saved_train_ids = train_data["sample_ids"]
            saved_train_X = train_data["X"]
            saved_train_y = train_data["y"]
        with np.load(PROCESSED_DIR / "test.npz", allow_pickle=False) as test_data:
            saved_test_ids = test_data["sample_ids"]
            saved_test_X = test_data["X"]
            saved_test_y = test_data["y"]

        np.testing.assert_array_equal(saved_train_ids, self.split.train_sample_ids.to_numpy())
        np.testing.assert_array_equal(saved_test_ids, self.split.test_sample_ids.to_numpy())
        np.testing.assert_array_equal(saved_train_y, self.split.y_train.to_numpy())
        np.testing.assert_array_equal(saved_test_y, self.split.y_test.to_numpy())

        phase1_preprocessor = __import__("joblib").load(PROCESSED_DIR / "preprocessor.joblib")
        np.testing.assert_allclose(phase1_preprocessor.transform(self.split.X_train), saved_train_X)
        np.testing.assert_allclose(phase1_preprocessor.transform(self.split.X_test), saved_test_X)

    def test_no_convergence_warnings(self) -> None:
        for result in self.experiments.values():
            self.assertEqual(result.convergence_warnings, ())

    def test_fixed_seed_training_is_reproducible(self) -> None:
        first = build_logistic_pipeline(class_weight=None, random_state=RANDOM_STATE)
        second = build_logistic_pipeline(class_weight=None, random_state=RANDOM_STATE)
        first.fit(self.split.X_train, self.split.y_train)
        second.fit(self.split.X_train, self.split.y_train)
        np.testing.assert_allclose(
            first.predict_proba(self.split.X_test),
            second.predict_proba(self.split.X_test),
            rtol=0,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
