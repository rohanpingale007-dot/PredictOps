"""Integration checks for the unified Phase 2 model comparison."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_comparison import (  # noqa: E402
    MODEL_LABELS,
    build_model_comparison,
    cross_family_importance,
)


class ModelComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.comparison = build_model_comparison(PROJECT_ROOT)

    def test_all_nine_models_and_baseline_share_the_same_test_partition(self) -> None:
        result = self.comparison
        self.assertEqual(len(result.y_test), 2000)
        self.assertEqual(result.y_test.name, "Machine failure")
        self.assertEqual(result.y_test.value_counts().to_dict(), {0: 1932, 1: 68})
        self.assertEqual(result.default_metrics["Model"].tolist(), MODEL_LABELS)
        self.assertEqual(result.selected_metrics["Model"].tolist(), MODEL_LABELS)
        self.assertEqual(len(result.probabilities), 9)
        self.assertEqual(len(result.pipelines), 8)
        self.assertTrue(all(values.shape == (2000,) for values in result.probabilities.values()))

    def test_recomputed_metrics_match_prior_model_manifests(self) -> None:
        result = self.comparison
        standard = result.default_metrics.set_index("Model").loc["XGBoost — standard"]
        self.assertAlmostEqual(standard["average_precision"], 0.8352668427924781)
        self.assertAlmostEqual(standard["recall"], 48 / 68)
        self.assertEqual(standard["false_negative"], 20)
        self.assertEqual(standard["false_positive"], 5)
        weighted = result.default_metrics.set_index("Model").loc["XGBoost — weighted"]
        self.assertEqual(weighted["true_positive"], 59)
        self.assertEqual(weighted["false_positive"], 101)

    def test_frozen_thresholds_match_manifest_selection_and_include_no_baseline_selection(self) -> None:
        audit = self.comparison.threshold_audit.set_index("Model")
        selected = self.comparison.selected_metrics.set_index("Model")
        self.assertTrue(np.isnan(audit.loc["Majority baseline", "OOF threshold"]))
        self.assertAlmostEqual(audit.loc["XGBoost — standard", "OOF threshold"], 0.27015674114227295)
        self.assertAlmostEqual(selected.loc["XGBoost — standard", "recall"], 53 / 68)
        self.assertEqual(selected.loc["XGBoost — standard", "false_negative"], 15)
        self.assertEqual(selected.loc["XGBoost — standard", "false_positive"], 20)

    def test_excluded_columns_stay_out_of_pipelines_and_importance_ranks(self) -> None:
        excluded = {"UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"}
        for pipeline in self.comparison.pipelines.values():
            self.assertFalse(excluded.intersection(pipeline.feature_names_in_))
        importance = cross_family_importance(self.comparison)
        self.assertEqual(len(importance), 8 * 6)
        self.assertEqual(set(importance["Feature"]), set(self.comparison.X_test.columns))
        self.assertTrue(importance.groupby("Model")["Rank"].apply(lambda rank: set(rank) == set(range(1, 7))).all())


if __name__ == "__main__":
    unittest.main()
