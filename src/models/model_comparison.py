"""Unified, read-only comparison of the saved Phase 2 classification models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.data.feature_schema import PREDICTOR_COLUMNS, TARGET_COLUMN, select_X_y
from src.models.evaluation import evaluate_probabilities
from src.preprocessing.split import split_dataset


MODEL_ARTIFACTS: dict[str, tuple[str, str]] = {
    "Logistic Regression — standard": ("logistic_regression", "unweighted"),
    "Logistic Regression — weighted": ("logistic_regression", "class_weighted"),
    "Random Forest — standard": ("random_forest", "standard"),
    "Random Forest — balanced": ("random_forest", "balanced"),
    "Random Forest — balanced subsample": ("random_forest", "balanced_subsample"),
    "XGBoost — standard": ("xgboost", "standard"),
    "XGBoost — weighted": ("xgboost", "class_weighted"),
    "XGBoost — regularized": ("xgboost", "regularized"),
}
MODEL_LABELS = ["Majority baseline", *MODEL_ARTIFACTS]
EXPECTED_SHA256 = "f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292"


@dataclass(frozen=True)
class ModelComparison:
    """Recomputed metrics and probabilities from the existing saved artifacts."""

    X_test: pd.DataFrame
    y_test: pd.Series
    probabilities: dict[str, np.ndarray]
    default_metrics: pd.DataFrame
    selected_metrics: pd.DataFrame
    threshold_audit: pd.DataFrame
    calibration_metrics: pd.DataFrame
    fold_generalization: pd.DataFrame
    pipelines: dict[str, Any]
    source_sha256: str


def _assert_metric_match(actual: dict[str, Any], expected: dict[str, Any], model: str) -> None:
    for key in (
        "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
        "true_negative", "false_positive", "false_negative", "true_positive",
    ):
        if not np.isclose(actual[key], expected[key], rtol=0, atol=1e-12):
            raise AssertionError(f"{model} recomputed {key} does not match its saved manifest.")


def _evaluate(y_true: Any, probabilities: Any, threshold: float) -> dict[str, Any]:
    """Apply shared class-1 metrics plus specificity and balanced accuracy."""

    metrics = evaluate_probabilities(y_true, probabilities, threshold=threshold)
    specificity = metrics["true_negative"] / (
        metrics["true_negative"] + metrics["false_positive"]
    )
    metrics["specificity"] = float(specificity)
    metrics["balanced_accuracy"] = float((specificity + metrics["recall"]) / 2)
    return metrics


def _validate_saved_split(root: Path, split: Any, source_sha256: str) -> None:
    if tuple(split.X_train.columns) != PREDICTOR_COLUMNS:
        raise AssertionError("The train partition does not use the approved predictor schema.")
    if tuple(split.X_test.columns) != PREDICTOR_COLUMNS:
        raise AssertionError("The test partition does not use the approved predictor schema.")
    for part, expected_rows in (("train", 8000), ("test", 2000)):
        with np.load(root / "data" / "processed" / f"{part}.npz", allow_pickle=False) as saved:
            X_part = split.X_train if part == "train" else split.X_test
            y_part = split.y_train if part == "train" else split.y_test
            ids_part = split.train_sample_ids if part == "train" else split.test_sample_ids
            np.testing.assert_array_equal(saved["sample_ids"], ids_part.to_numpy())
            np.testing.assert_array_equal(saved["y"], y_part.to_numpy())
            if len(saved["sample_ids"]) != expected_rows:
                raise AssertionError(f"Saved {part} artifact has an unexpected row count.")
            if "X" in saved:
                if saved["X"].shape[0] != len(X_part):
                    raise AssertionError(f"Saved {part} feature array has an unexpected row count.")
    if set(split.train_sample_ids).intersection(split.test_sample_ids):
        raise AssertionError("The shared train and test IDs overlap.")
    if source_sha256 != EXPECTED_SHA256:
        raise AssertionError("The source CSV hash differs from the established project hash.")


def build_model_comparison(project_root: str | Path) -> ModelComparison:
    """Load existing models and evaluate each on the unchanged shared test set.

    This function never fits an estimator, chooses a threshold, or modifies the
    source data. Saved F1 thresholds must have been selected on OOF training
    probabilities and are treated as frozen metadata from the prior tasks.
    """

    root = Path(project_root).resolve()
    raw_path = root / "data" / "raw" / "ai4i2020.csv"
    raw = pd.read_csv(raw_path)
    source_sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    X, y = select_X_y(raw)
    split = split_dataset(X, y, raw["UDI"].copy(deep=True))
    _validate_saved_split(root, split, source_sha256)

    probabilities: dict[str, np.ndarray] = {
        "Majority baseline": np.zeros(len(split.y_test), dtype=np.float64)
    }
    pipelines: dict[str, Any] = {}
    default_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    baseline = _evaluate(split.y_test, probabilities["Majority baseline"], 0.5)
    default_rows.append({"Model": "Majority baseline", **baseline})
    selected_rows.append({"Model": "Majority baseline", **baseline, "threshold": np.nan})
    threshold_rows.append({
        "Model": "Majority baseline", "OOF threshold": np.nan,
        "Selection criterion": "Not selected; fixed always-normal baseline",
        "OOF F1": np.nan,
    })

    y_test = split.y_test.to_numpy(dtype=np.int64)
    for label, (family, name) in MODEL_ARTIFACTS.items():
        artifact_dir = root / "models" / family
        manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("target") != TARGET_COLUMN:
            raise AssertionError(f"{label} manifest target does not match the approved target.")
        if tuple(manifest.get("predictors", ())) != PREDICTOR_COLUMNS:
            raise AssertionError(f"{label} manifest predictor schema is inconsistent.")
        if manifest.get("source_sha256") != source_sha256:
            raise AssertionError(f"{label} manifest references a different source CSV.")
        if manifest.get("phase1_split") != {
            "test_size": 0.2, "random_state": 42, "train_rows": 8000, "test_rows": 2000
        }:
            raise AssertionError(f"{label} manifest split metadata is inconsistent.")
        pipeline = joblib.load(artifact_dir / f"{name}.joblib")
        if tuple(pipeline.feature_names_in_) != PREDICTOR_COLUMNS:
            raise AssertionError(f"{label} fitted pipeline has unexpected input features.")
        if tuple(pipeline.classes_) != (0, 1):
            raise AssertionError(f"{label} does not expose class 1 as the failure probability.")
        p = np.asarray(pipeline.predict_proba(split.X_test)[:, 1], dtype=np.float64)
        if p.shape != y_test.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise AssertionError(f"{label} produced invalid test probabilities.")
        estimator_predictions = np.asarray(pipeline.predict(split.X_test), dtype=np.int64)
        threshold_predictions = (p >= 0.5).astype(np.int64)
        disagreements = estimator_predictions != threshold_predictions
        # Tree classifiers resolve an exact 0.5 probability tie by argmax's
        # first-class rule (class 0); the shared evaluation utility defines
        # threshold >= 0.5 as positive. Permit only that documented tie case.
        if disagreements.any() and not (
            np.all(p[disagreements] == 0.5)
            and np.all(estimator_predictions[disagreements] == 0)
        ):
            raise AssertionError(f"{label} class predictions disagree with its 0.5 probabilities.")
        probabilities[label] = p
        pipelines[label] = pipeline

        saved = manifest["experiments"][name]
        default = _evaluate(y_test, p, threshold=0.5)
        _assert_metric_match(default, saved["test_at_0.5"], label)
        threshold = float(saved["selected_threshold_from_training_oof"])
        selected = _evaluate(y_test, p, threshold=threshold)
        _assert_metric_match(selected, saved["test_at_oof_threshold"], label)
        default_rows.append({"Model": label, **default})
        selected_rows.append({"Model": label, **selected})
        threshold_rows.append({
            "Model": label,
            "OOF threshold": threshold,
            "Selection criterion": "Maximum F1 on five-fold stratified OOF training probabilities; higher threshold breaks exact ties",
            "OOF F1": float(saved["oof_best_f1"]),
        })
        calibration_rows.append({
            "Model": label,
            "Brier score": float(brier_score_loss(y_test, p)),
            "Log loss": float(log_loss(y_test, p, labels=[0, 1])),
        })

        if family in ("random_forest", "xgboost"):
            folds = saved.get("fold_scores", [])
            if folds:
                fold_rows.append({
                    "Model": label,
                    "Mean train AP": float(np.mean([f["train_average_precision"] for f in folds])),
                    "Mean validation AP": float(np.mean([f["validation_average_precision"] for f in folds])),
                    "Mean train ROC-AUC": float(np.mean([f["train_roc_auc"] for f in folds])),
                    "Mean validation ROC-AUC": float(np.mean([f["validation_roc_auc"] for f in folds])),
                    "Validation source": "Existing five-fold training diagnostics",
                })

    default_metrics = pd.DataFrame(default_rows).set_index("Model").loc[MODEL_LABELS].reset_index()
    selected_metrics = pd.DataFrame(selected_rows).set_index("Model").loc[MODEL_LABELS].reset_index()
    threshold_audit = pd.DataFrame(threshold_rows).set_index("Model").loc[MODEL_LABELS].reset_index()
    calibration_metrics = pd.DataFrame(calibration_rows)
    fold_generalization = pd.DataFrame(fold_rows)
    return ModelComparison(
        X_test=split.X_test.copy(deep=True),
        y_test=split.y_test.copy(deep=True),
        probabilities=probabilities,
        default_metrics=default_metrics,
        selected_metrics=selected_metrics,
        threshold_audit=threshold_audit,
        calibration_metrics=calibration_metrics,
        fold_generalization=fold_generalization,
        pipelines=pipelines,
        source_sha256=source_sha256,
    )


def cross_family_importance(comparison: ModelComparison) -> pd.DataFrame:
    """Return within-model normalized ranks; raw scales are not comparable."""

    rows: list[dict[str, Any]] = []
    for label, pipeline in comparison.pipelines.items():
        family = MODEL_ARTIFACTS[label][0]
        if family == "logistic_regression":
            prep = pipeline.named_steps["preprocessing"]
            transformed = prep.get_feature_names_out().astype(str)
            values = np.abs(pipeline.named_steps["classifier"].coef_.reshape(-1))
            kind = "Absolute standardized coefficient"
        elif family == "random_forest":
            prep = pipeline.named_steps["preprocessing"]
            transformed = prep.get_feature_names_out().astype(str)
            values = pipeline.named_steps["classifier"].feature_importances_
            kind = "Impurity importance"
        else:
            prep = pipeline.named_steps["preprocessing"]
            transformed = prep.get_feature_names_out().astype(str)
            booster = pipeline.named_steps["classifier"].get_booster()
            gain = booster.get_score(importance_type="gain")
            values = np.asarray([gain.get(f"f{i}", 0.0) for i in range(len(transformed))])
            kind = "XGBoost gain"

        aggregate: dict[str, float] = {feature: 0.0 for feature in PREDICTOR_COLUMNS}
        for feature_name, value in zip(transformed, values):
            raw_name = feature_name.split("__", 1)[-1]
            if raw_name.startswith("Type_"):
                raw_name = "Type"
            if raw_name in aggregate:
                aggregate[raw_name] += float(value)
        total = sum(aggregate.values())
        if total > 0:
            aggregate = {key: value / total for key, value in aggregate.items()}
        ordered = sorted(aggregate.items(), key=lambda item: item[1], reverse=True)
        for rank, (feature, value) in enumerate(ordered, start=1):
            rows.append({"Model": label, "Family": family, "Importance type": kind,
                         "Feature": feature, "Within-model normalized value": value,
                         "Rank": rank})
    return pd.DataFrame(rows)


def create_comparison_figures(comparison: ModelComparison, output_dir: str | Path) -> dict[str, Path]:
    """Create the requested comparison and diagnostic charts from real scores."""

    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, roc_curve

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    default = comparison.default_metrics.set_index("Model").loc[MODEL_LABELS]
    selected = comparison.selected_metrics.set_index("Model").loc[MODEL_LABELS]
    model_names = MODEL_LABELS
    chart_labels = ["Baseline", "LR standard", "LR weighted", "RF standard", "RF balanced",
                    "RF bal. subsample", "XGB standard", "XGB weighted", "XGB regularized"]
    short_name = dict(zip(model_names, chart_labels))
    colors = ["#777777", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
              "#a65628", "#e41a1c", "#f781bf", "#dede00", "#17becf"]
    paths: dict[str, Path] = {}

    # Grouped metric overview. Average Precision is the primary ranking metric;
    # thresholded measures use the common default threshold of 0.5.
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Average Precision"]
    fig, ax = plt.subplots(figsize=(17, 7))
    x = np.arange(len(model_names)); width = 0.12
    for idx, (column, metric_label) in enumerate(zip(metric_cols, metric_labels)):
        ax.bar(x + (idx - 2.5) * width, default[column].to_numpy(), width,
               label=metric_label)
    ax.set_xticks(x, chart_labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title("Test-set model metrics at threshold 0.5")
    ax.grid(axis="y", alpha=.25); ax.legend(ncol=3, frameon=False, loc="upper center")
    fig.tight_layout(); paths["metric_comparison"] = out / "28_model_metric_comparison.png"
    fig.savefig(paths["metric_comparison"], dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(model_names)); width = .36
    ax.bar(x - width/2, default["precision"], width, label="Precision @ 0.5", color="#377eb8")
    ax.bar(x + width/2, default["recall"], width, label="Recall @ 0.5", color="#ff7f00")
    ax.set_xticks(x, chart_labels, rotation=25, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score"); ax.set_title("Precision and recall at the default threshold")
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); paths["precision_recall"] = out / "29_precision_recall_comparison.png"
    fig.savefig(paths["precision_recall"], dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(model_names, default["f1"], color=colors[:len(model_names)])
    ax.set_xticks(np.arange(len(model_names)), chart_labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.05); ax.set_ylabel("F1-score"); ax.set_title("Test F1 at threshold 0.5")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); paths["f1_comparison"] = out / "30_f1_comparison.png"
    fig.savefig(paths["f1_comparison"], dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 8))
    for label, color in zip(model_names[1:], colors[1:]):
        fpr, tpr, _ = roc_curve(comparison.y_test, comparison.probabilities[label], pos_label=1)
        auc_value = float(default.loc[label, "roc_auc"])
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc_value:.3f})", color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", label="Chance")
    ax.set_title("ROC curves — held-out test probabilities")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    fig.tight_layout(); paths["roc_curves"] = out / "31_all_roc_curves.png"
    fig.savefig(paths["roc_curves"], dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 8))
    for label, color in zip(model_names[1:], colors[1:]):
        precision, recall, _ = precision_recall_curve(
            comparison.y_test, comparison.probabilities[label], pos_label=1
        )
        ap_value = float(default.loc[label, "average_precision"])
        ax.plot(recall, precision, label=f"{label} (AP={ap_value:.3f})", color=color)
    ax.axhline(float(comparison.y_test.mean()), linestyle="--", color="#555555",
               label=f"Failure prevalence ({comparison.y_test.mean():.3f})")
    ax.set_title("Precision-recall curves — held-out test probabilities")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    fig.tight_layout(); paths["pr_curves"] = out / "32_all_precision_recall_curves.png"
    fig.savefig(paths["pr_curves"], dpi=180); plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for ax, label in zip(axes.flat, model_names):
        matrix = np.asarray(default.loc[label, "confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0)
        ax.set_title(short_name[label], fontsize=10); ax.set_xticks([0, 1], ["Normal", "Failure"])
        ax.set_yticks([0, 1], ["Normal", "Failure"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > matrix.max() * .55 else "black")
    fig.suptitle("Confusion matrices at threshold 0.5 (positive class: failure)")
    fig.tight_layout(); paths["confusion_default"] = out / "33_default_confusion_matrices.png"
    fig.savefig(paths["confusion_default"], dpi=180); plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for ax, label in zip(axes.flat, model_names):
        matrix = np.asarray(selected.loc[label, "confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0)
        threshold = selected.loc[label, "threshold"]
        subtitle = "fixed baseline" if pd.isna(threshold) else f"threshold={threshold:.3f}"
        ax.set_title(f"{short_name[label]}\n{subtitle}", fontsize=9)
        ax.set_xticks([0, 1], ["Normal", "Failure"]); ax.set_yticks([0, 1], ["Normal", "Failure"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > matrix.max() * .55 else "black")
    fig.suptitle("Confusion matrices at frozen OOF-selected thresholds")
    fig.tight_layout(); paths["confusion_selected"] = out / "34_oof_threshold_confusion_matrices.png"
    fig.savefig(paths["confusion_selected"], dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6)); x = np.arange(len(model_names)); width = .36
    ax.bar(x - width/2, default["false_positive"], width, label="False positives", color="#fdb863")
    ax.bar(x + width/2, default["false_negative"], width, label="False negatives", color="#b2182b")
    ax.set_xticks(x, chart_labels, rotation=25, ha="right"); ax.set_ylabel("Test observations")
    ax.set_title("False alarms and missed failures at threshold 0.5")
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); paths["fp_fn"] = out / "35_false_positives_vs_false_negatives.png"
    fig.savefig(paths["fp_fn"], dpi=180); plt.close(fig)

    family_specs = {
        "Logistic Regression": [MODEL_LABELS[1], MODEL_LABELS[2]],
        "Random Forest": MODEL_LABELS[3:6],
        "XGBoost": MODEL_LABELS[6:9],
    }
    rows = []
    for family, labels in family_specs.items():
        rows.append({"Family": family,
                     "Best AP (default scores)": max(default.loc[m, "average_precision"] for m in labels),
                     "Best selected-threshold F1": max(selected.loc[m, "f1"] for m in labels),
                     "Best selected-threshold recall": max(selected.loc[m, "recall"] for m in labels)})
    family_frame = pd.DataFrame(rows).set_index("Family")
    fig, ax = plt.subplots(figsize=(9, 6)); family_frame.plot.bar(ax=ax, width=.78)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Best result within each model family\n(AP uses probability ranking; selected metrics use OOF thresholds)")
    ax.set_xticklabels(family_frame.index, rotation=0); ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); paths["families"] = out / "36_model_family_comparison.png"
    fig.savefig(paths["families"], dpi=180); plt.close(fig)

    # Descriptive reliability check only: no recalibration or model selection.
    representative = ["Logistic Regression — standard", "Random Forest — standard", "XGBoost — standard"]
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, color in zip(representative, ["#377eb8", "#4daf4a", "#e41a1c"]):
        observed, predicted = calibration_curve(comparison.y_test,
                                                comparison.probabilities[label],
                                                n_bins=8, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=label, color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", label="Perfect calibration")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Mean predicted failure probability")
    ax.set_ylabel("Observed failure rate"); ax.set_title("Descriptive test-set calibration check")
    ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); paths["calibration"] = out / "37_test_calibration_check.png"
    fig.savefig(paths["calibration"], dpi=180); plt.close(fig)
    return paths
