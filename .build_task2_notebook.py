from pathlib import Path
import nbformat as nbf

cells = []
def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# PredictOps — Phase 2, Task 1: Logistic Regression Baseline

This notebook compares unweighted and class-weighted Logistic Regression using the exact Phase 1 split. It reports test metrics at the default 0.5 threshold, selects comparison thresholds only from stratified out-of-fold training predictions, interprets coefficients, and saves model pipelines. It does not start Task 2.

## Step A — Theory

Classification predicts discrete classes; regression predicts a continuous value. PredictOps is binary classification: Machine failure = 1 means failure and 0 means normal. Logistic Regression estimates P(y=1 given X).

It first forms z = beta_0 + beta_1*x_1 + ... + beta_n*x_n. beta_0 is the intercept; beta_j is a learned coefficient for transformed feature x_j. The sigmoid sigma(z)=1/(1+exp(-z)) maps any score to a probability. For z=0, p=0.5; for z=ln(4), p=0.8. Odds are p/(1-p), and log-odds are ln(p/(1-p))=z. A one-unit feature increase changes log-odds by beta_j, conditional on other inputs. The probability becomes a class only after applying a threshold.

Binary cross-entropy is -1/N times the sum of [y_i ln(p_i) + (1-y_i) ln(1-p_i)]. It strongly penalizes confident wrong probabilities. Minimizing it is equivalent to maximizing the likelihood of observed binary labels. The optimizer updates coefficients until convergence or max_iter. L2 regularization penalizes squared coefficients and shrinks them; L1 penalizes absolute values and can set some coefficients to zero. In scikit-learn, C is inverse regularization strength: lower C means stronger regularization. This baseline uses L2, C=1. Scaling matters because differing units otherwise affect the penalty. The approved training-fitted StandardScaler is reused; Type remains one-hot encoded.

At threshold 0.5, p>=0.5 predicts failure. Lowering it usually increases recall and false alarms; raising it usually increases precision but misses more failures. No maintenance cost matrix exists, so no operationally optimal threshold can be declared.

Phase 1 found 9,661 normal cases (96.61%) and 339 failures (3.39%), about 28.5:1. Always predicting normal yields 96.61% accuracy and zero failure recall. Precision=TP/(TP+FP), recall=TP/(TP+FN), F1 is their harmonic mean. ROC-AUC measures probability ranking by true-positive and false-positive rates; PR-AUC here is Average Precision and emphasizes minority-class retrieval. Class weighting adjusts training loss by class frequency; it may improve recall but can raise false alarms and is not guaranteed to help.

Historical holdout caveat: Phase 1 explored the whole CSV before splitting. The test rows are excluded from this task's fitting and threshold selection, but were not historically unseen to the project team.
""")

md("""
## Step B — Audit and restore the exact Phase 1 split

The saved Phase 1 transformed arrays are checked against a deterministic reconstruction of the same split. This recovers raw training rows for Logistic Regression and cross-validation; it does not create a replacement split.
""")
code("""
from pathlib import Path
import hashlib, json, os, sys, warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display, Markdown

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").is_dir():
    PROJECT_ROOT = PROJECT_ROOT.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_schema import EXCLUDED_COLUMNS, PREDICTOR_COLUMNS, TARGET_COLUMN, select_X_y
from src.models.evaluation import evaluate_probabilities, majority_class_baseline
from src.models.logistic_regression import run_logistic_experiments
from src.preprocessing.prepare import RAW_CSV_PATH, sha256_file
from src.preprocessing.split import RANDOM_STATE, TEST_SIZE, split_dataset

source_hash_before = sha256_file(RAW_CSV_PATH)
raw = pd.read_csv(RAW_CSV_PATH)
raw_before = raw.copy(deep=True)
X, y = select_X_y(raw)
split = split_dataset(X, y, raw["UDI"].copy(deep=True), test_size=TEST_SIZE, random_state=RANDOM_STATE)
manifest = json.loads(Path("data/processed/manifest.json").read_text(encoding="utf-8"))
with np.load("data/processed/train.npz", allow_pickle=False) as a:
    train_ids_saved, train_y_saved, train_X_saved = a["sample_ids"], a["y"], a["X"]
    saved_names = tuple(a["feature_names"].tolist())
with np.load("data/processed/test.npz", allow_pickle=False) as a:
    test_ids_saved, test_y_saved, test_X_saved = a["sample_ids"], a["y"], a["X"]
phase1_preprocessor = joblib.load("data/processed/preprocessor.joblib")

assert manifest["split"]["random_state"] == RANDOM_STATE == 42
assert manifest["split"]["test_size"] == TEST_SIZE == 0.20
assert tuple(X.columns) == PREDICTOR_COLUMNS and y.name == TARGET_COLUMN
assert not (set(EXCLUDED_COLUMNS) | {TARGET_COLUMN}).intersection(X.columns)
np.testing.assert_array_equal(train_ids_saved, split.train_sample_ids.to_numpy())
np.testing.assert_array_equal(test_ids_saved, split.test_sample_ids.to_numpy())
np.testing.assert_array_equal(train_y_saved, split.y_train.to_numpy())
np.testing.assert_array_equal(test_y_saved, split.y_test.to_numpy())
np.testing.assert_allclose(phase1_preprocessor.transform(split.X_train), train_X_saved)
np.testing.assert_allclose(phase1_preprocessor.transform(split.X_test), test_X_saved)
assert source_hash_before == manifest["source_sha256"]
assert set(split.train_sample_ids).isdisjoint(set(split.test_sample_ids))
assert set(split.train_positions).isdisjoint(set(split.test_positions))

print("Raw shape:", raw.shape, "target:", y.value_counts().sort_index().to_dict())
print("Approved predictors:", list(X.columns))
print("Train/test rows:", len(split.X_train), len(split.X_test))
print("Train classes:", split.y_train.value_counts().sort_index().to_dict())
print("Test classes:", split.y_test.value_counts().sort_index().to_dict())
print("Shared IDs:", len(set(split.train_sample_ids) & set(split.test_sample_ids)))
print("Phase 1 transformed feature names:", saved_names)
print("Raw SHA-256:", source_hash_before)
""")

md("""
## Step C — Two Logistic Regression experiments

Both use the same training rows, Phase 1 preprocessing pipeline, L2 penalty, C=1, lbfgs solver, max_iter=2000, and seed 42. The difference is class_weight=None versus balanced. Each model first generates five-fold stratified out-of-fold (OOF) probabilities on training rows. Preprocessing is inside each fold, so validation-fold rows do not contribute to that fold's scaler or encoder fit. The maximum-F1 comparison threshold is selected from OOF probabilities only; the test set is not passed into threshold selection.
""")
code("""
experiments = run_logistic_experiments(split)
config_rows = []
for name, result in experiments.items():
    config_rows.append({"experiment": name, **result.configuration,
                        "oof_best_f1": result.oof_best_f1,
                        "selected_oof_threshold": result.selected_threshold,
                        "convergence_warnings": len(result.convergence_warnings)})
display(pd.DataFrame(config_rows).set_index("experiment"))
for name, result in experiments.items():
    print(name, "OOF range", (float(result.oof_probabilities.min()), float(result.oof_probabilities.max())),
          "test range", (float(result.test_probabilities.min()), float(result.test_probabilities.max())),
          "warnings", result.convergence_warnings)
""")

md("""
## Step D — Test evaluation at threshold 0.5

Confusion matrices use [[TN, FP], [FN, TP]], with normal class 0 first and failure class 1 second. A false negative is an undetected failure; a false positive is an unnecessary alert. ROC-AUC and Average Precision use probabilities, not thresholded classes.
""")
code("""
majority_metrics = majority_class_baseline(split.y_test)
metric_rows = [{"experiment": "majority_always_normal", **majority_metrics}]
for name, result in experiments.items():
    metric_rows.append({"experiment": name, **result.test_metrics_at_05})
metrics_at_05 = pd.DataFrame(metric_rows).set_index("experiment")
display(metrics_at_05[["accuracy","precision","recall","f1","roc_auc","average_precision",
                       "true_negative","false_positive","false_negative","true_positive",
                       "predicted_failures"]].round(4))
""")

md("""
## Step E — Threshold trade-off from training OOF probabilities only

Threshold tables and plots below use only OOF predictions for the 8,000 training rows. The selected point maximizes OOF F1; the highest threshold breaks exact ties to favor fewer predicted alarms. This is a comparison candidate, not an operational threshold. After selection, each chosen threshold is evaluated on test once. The earlier 0.5 evaluation is the initial fixed baseline.
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, result in experiments.items():
    table = result.oof_threshold_table
    for metric in ("precision", "recall", "f1"):
        axes[0].plot(table.threshold, table[metric], marker="o", ms=3, label=f"{name} {metric}")
    axes[1].plot(table.threshold, table.predicted_failures, marker="o", ms=3, label=name)
    axes[0].axvline(result.selected_threshold, linestyle="--", alpha=.35)
    axes[1].axvline(result.selected_threshold, linestyle="--", alpha=.35)
axes[0].set(xlabel="Training OOF threshold", ylabel="Score", ylim=(0,1.02), title="OOF precision / recall / F1")
axes[1].set(xlabel="Training OOF threshold", ylabel="Predicted failures", title="OOF alert volume")
axes[0].legend(fontsize=8, ncol=2); axes[1].legend()
fig.tight_layout()
Path("reports/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("reports/figures/15_logistic_oof_threshold_tradeoff.png", dpi=160)
plt.show()
for name, result in experiments.items():
    n_alerts = int((result.oof_probabilities >= result.selected_threshold).sum())
    print(name, "OOF-selected threshold", result.selected_threshold,
          "OOF F1", result.oof_best_f1, "OOF predicted failures", n_alerts)
""")
code("""
selected_rows = []
for name, result in experiments.items():
    chosen = result.oof_threshold_table.loc[
        np.isclose(result.oof_threshold_table.threshold, result.selected_threshold)]
    display(Markdown(f"### {name}: OOF threshold {result.selected_threshold:.6f}"))
    display(chosen.round(4))
    selected_rows.append({"experiment": name, "threshold_selected_on_train_oof": result.selected_threshold,
                          "oof_best_f1": result.oof_best_f1, **result.test_metrics_at_selected})
selected_test_metrics = pd.DataFrame(selected_rows).set_index("experiment")
display(selected_test_metrics[["threshold","precision","recall","f1","roc_auc","average_precision",
                               "true_negative","false_positive","false_negative","true_positive",
                               "predicted_failures"]].round(4))
""")

md("""
## Step F — Coefficients and diagnostics

A positive coefficient increases log-odds, conditional on other transformed inputs; a negative one decreases them. For scaled sensors, one coefficient unit corresponds to a one-training-standard-deviation change. exp(coef) is an odds multiplier, not a probability increase or causal effect. With all three Type indicators plus an intercept, the indicator columns are redundant; L2 stabilizes the fit but individual Type coefficients depend on coding. Sensor correlations can also destabilize coefficients. Do not drop approved predictors solely because they correlate.
""")
code("""
for name, result in experiments.items():
    display(Markdown(f"### {name} coefficients"))
    display(result.coefficient_table.round(4))
print("Training-only sensor correlations:")
display(split.X_train.iloc[:,1:].corr().round(3))
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (name, result) in zip(axes, experiments.items()):
    frame = pd.DataFrame({"probability": result.test_probabilities, "actual": split.y_test.to_numpy()})
    sns.histplot(data=frame, x="probability", hue="actual", bins=30, stat="density",
                 common_norm=False, element="step", fill=False, ax=ax, legend=ax is axes[0])
    ax.set(title=f"{name}: test probabilities", xlabel="P(machine failure)", ylabel="Density")
fig.tight_layout()
fig.savefig("reports/figures/16_logistic_test_probability_diagnostics.png", dpi=160)
plt.show()
for name, result in experiments.items():
    print(name, "probability quantiles", np.quantile(result.test_probabilities,[0,.25,.5,.75,.95,.99,1]).round(5))
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
confusions = [("Majority", majority_metrics["confusion_matrix"]),
              ("Unweighted @ 0.5", experiments["unweighted"].test_metrics_at_05["confusion_matrix"]),
              ("Balanced @ 0.5", experiments["class_weighted"].test_metrics_at_05["confusion_matrix"])]
for ax, (title, matrix) in zip(axes, confusions):
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred normal","Pred failure"], yticklabels=["Actual normal","Actual failure"])
    ax.set(title=title, xlabel="Predicted label", ylabel="Actual label")
fig.tight_layout()
fig.savefig("reports/figures/17_logistic_confusion_matrices.png", dpi=160)
plt.show()
""")

md("""
## Step G — Final validation and reusable model artifacts

Both fitted pipelines are trained on the Phase 1 training rows only. The OOF threshold selection is training-side; test metrics are recorded only after that selection. The validation confirms the approved schema, no target/identifier/flag leakage, raw-file integrity, disjoint partitions, finite probabilities, and convergence status.
""")
code("""
output_dir = Path("models/logistic_regression")
output_dir.mkdir(parents=True, exist_ok=True)
for name, result in experiments.items():
    joblib.dump(result.pipeline, output_dir / f"{name}.joblib")
model_manifest = {
    "target": TARGET_COLUMN, "positive_class": 1, "predictors": list(PREDICTOR_COLUMNS),
    "excluded_columns": list(EXCLUDED_COLUMNS), "source_sha256": source_hash_before,
    "phase1_split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                     "train_rows": len(split.X_train), "test_rows": len(split.X_test)},
    "threshold_rule": "Maximum F1 from stratified training OOF probabilities; highest threshold breaks ties.",
    "test_threshold_selection": "Test predictions did not select thresholds.",
    "experiments": {name: {"configuration": result.configuration,
                           "selected_threshold_from_training_oof": result.selected_threshold,
                           "oof_best_f1": result.oof_best_f1,
                           "test_at_0.5": result.test_metrics_at_05,
                           "test_at_oof_threshold": result.test_metrics_at_selected,
                           "convergence_warnings": list(result.convergence_warnings)}
                    for name, result in experiments.items()},
    "holdout_limitation": "Phase 1 explored the full raw dataset before this split existed."
}
(output_dir / "manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\\n", encoding="utf-8")
assert tuple(split.X_train.columns) == PREDICTOR_COLUMNS
assert tuple(split.X_test.columns) == PREDICTOR_COLUMNS
assert not (set(EXCLUDED_COLUMNS) | {TARGET_COLUMN, "UDI", "Product ID"}).intersection(split.X_train.columns)
assert set(split.train_sample_ids).isdisjoint(set(split.test_sample_ids))
assert source_hash_before == sha256_file(RAW_CSV_PATH)
pd.testing.assert_frame_equal(raw, raw_before)
assert all(not result.convergence_warnings for result in experiments.values())
assert all(np.isfinite(result.test_probabilities).all() for result in experiments.values())
print("Saved:", sorted(path.name for path in output_dir.glob("*.joblib")))
print("Manifest:", output_dir / "manifest.json")
print("Leakage, source-integrity, partition, probability, and convergence checks: passed")
""")

md("""
## Conclusion and final assessment

The unweighted model, balanced model, and majority baseline must be compared using failure-class precision/recall/F1, ROC-AUC, Average Precision, and false-negative/false-positive counts. Class weights do not guarantee improvement. OOF-selected thresholds are research comparisons only; a cost matrix is needed for deployment decisions. This synthetic dataset and historically explored test partition do not establish real-world performance.

### Learning assessment — answers omitted

1. Why is Logistic Regression used for classification despite its name?
2. How do sigmoid, odds, and log-odds connect to the linear score?
3. What does binary cross-entropy penalize?
4. Compare L1 and L2; what does C control?
5. Why scale before regularized Logistic Regression?
6. How does lowering a classification threshold affect recall and precision?
7. Explain TP, TN, FP, FN for PredictOps and why accuracy is weak here.
8. How does class weighting differ from resampling?
9. Why select thresholds from training OOF probabilities rather than test probabilities?
10. What do scaled coefficients and exp(coef) mean, and why are they not causal?
11. What does the historical holdout caveat imply for trust in final metrics?
""")

notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.12.4"}},
)
nbf.write(notebook, Path("notebooks/07_logistic_regression_baseline.ipynb"))
print(f"Wrote {len(cells)} cells")
