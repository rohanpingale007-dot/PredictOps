# PredictOps — Phase 2, Task 4: Comprehensive Model Evaluation & Comparison

**Status:** Task 4 complete for review. Task 5 is pending; it has not started.  
**Notebook:** `notebooks/10_model_evaluation_comparison.ipynb`  
**Reusable evaluation:** `src/models/model_comparison.py`  
**Environment:** project `.venv`, Python 3.12.4, scikit-learn 1.9.1, XGBoost 3.4.1

## 1. Executive summary

The comparison includes the always-normal majority baseline and all eight successfully implemented Phase 2 classifiers: two Logistic Regression, three Random Forest, and three XGBoost configurations. Each model was evaluated on the same 2,000 Phase 1 test observations. Existing saved pipelines were loaded and their test probabilities were recomputed; no model was fitted or tuned in this task. Recomputed default and frozen-threshold metrics match their prior model manifests.

**Provisional overall candidate: standard XGBoost.** It has the highest Average Precision (0.8353) among the trained variants and the highest F1 at the shared 0.5 threshold (0.7934). At its already selected training OOF threshold of 0.270157 it has test F1 0.7518, recall 0.7794, 20 false positives, and 15 false negatives. This is a comparison candidate, not a deployment decision. Weighted XGBoost finds more failures at 0.5 (59/68, recall 0.8676) but raises 101 false alarms. Balanced-subsample Random Forest has the highest default precision (0.9333) and only two false alarms, but misses 40 failures.

There is no quantified cost for missed failures versus unnecessary inspections, no prospective industrial validation, and the dataset is synthetic. Those gaps prevent a definitive operational winner or financially optimal threshold. Standard Logistic Regression remains the simplest and most interpretable reference model.

## 2. Dataset and evaluation methodology

The raw AI4I 2020 data contains 10,000 rows with 339 failures (3.39%). The unchanged stratified split (seed 42) has 8,000 training rows and 2,000 test rows. The common test partition contains 1,932 normal rows and 68 failures. Positive class is always `Machine failure = 1`.

The approved predictors are `Type` and five sensor measurements. Each saved model pipeline's input names were checked against that schema. `UDI`, `Product ID`, target `Machine failure` as an input, and TWF/HDF/PWF/OSF/RNF are excluded. Split IDs and labels were checked against the saved Phase 1 artifacts. Each model manifest was checked for target, predictor list, source SHA-256, and split metadata. The raw file hash is `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`.

Test metrics were recomputed with the existing `evaluate_probabilities` definitions. All thresholded metrics use class 1 as positive and the rule `probability >= threshold`; confusion matrices are `[[TN, FP], [FN, TP]]`. Ranking metrics use probabilities. Exact probabilities of 0.5 are classified as positive by the common threshold utility; a Random Forest's `.predict()` argmax resolves two exact 0.5 ties as class 0. This affects only the class-label tie convention, not its probability ranking or listed shared-threshold results.

No model fit, feature preprocessing fit, threshold selection, or tuning used the test set. Test ROC/PR and calibration charts are descriptive evaluation only. The historical limitation remains: Phase 1 explored the complete dataset before the split was made, so the test subset was not previously unseen to the project team.

## 3. Model configurations audited

| Family | Implemented configuration | Main distinguishing settings |
|---|---|---|
| Baseline | Always predict normal | No fitted estimator; zero failure probability |
| Logistic Regression | Standard | L2, `C=1`, `lbfgs`, 2,000 max iterations, seed 42 |
| Logistic Regression | Class weighted | Same settings, `class_weight="balanced"` |
| Random Forest | Standard | 200 Gini trees, bootstrap, `max_features="sqrt"`, seed 42 |
| Random Forest | Balanced | Same forest, `class_weight="balanced"` |
| Random Forest | Balanced subsample | Same forest, `class_weight="balanced_subsample"` |
| XGBoost | Standard | 200 rounds, learning rate 0.1, depth 3, no class weighting |
| XGBoost | Class weighted | Standard settings, training-only negative/positive weight ratio 28.5203 |
| XGBoost | Regularized | 400 rounds, learning rate 0.05, depth 2, child weight 5, subsampling 0.8, column sampling 0.8, L1 0.1, L2 5 |

Numeric measurements are scaled in the Logistic Regression pipelines and passed through unscaled for the tree models. `Type` is encoded inside each fitted preprocessing pipeline. The baseline is a reference prediction rule, not a trained model. No expected configuration was missing.

## 4. Metrics and what they mean

- **Accuracy:** share of all rows classified correctly. With only 3.4% failures, an always-normal rule is 96.60% accurate while missing every failure, so accuracy alone is a poor selection criterion.
- **Precision:** TP/(TP+FP), the share of alerts that are actual failures. Higher precision can reduce unnecessary inspections.
- **Recall / sensitivity:** TP/(TP+FN), the share of actual failures detected. Higher recall reduces missed failures.
- **F1:** harmonic mean of precision and recall. It balances them equally and does not include business costs.
- **ROC-AUC:** ranking quality over true-positive and false-positive rates across cutoffs.
- **PR-AUC / Average Precision:** summary of the precision-recall curve, useful when failures are rare.
- **TP / TN / FP / FN:** detected failures, correctly cleared normal observations, false alarms, and missed failures.
- **Specificity:** TN/(TN+FP), the share of normal cases correctly identified.
- **Balanced accuracy:** mean of recall and specificity; it gives each class equal weight.

For maintenance, false negatives may correspond to missed intervention opportunities, while false positives can trigger unnecessary inspection. No real operational costs were available to put a monetary weight on either error.

## 5. Unified test comparison at threshold 0.5

This is the directly comparable common-threshold table. ROC-AUC and Average Precision are probability-ranking metrics and do not depend on the cutoff. Other rows use the same 0.5 decision rule.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC / AP | TP | TN | FP | FN | Specificity | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 | 0 | 1,932 | 0 | 68 | 1.0000 | 0.5000 |
| Logistic Regression — standard | 0.9675 | 0.6364 | 0.1029 | 0.1772 | 0.8994 | 0.4205 | 7 | 1,928 | 4 | 61 | 0.9979 | 0.5504 |
| Logistic Regression — weighted | 0.8245 | 0.1418 | 0.8235 | 0.2419 | 0.9070 | 0.3818 | 56 | 1,593 | 339 | 12 | 0.8245 | 0.8240 |
| Random Forest — standard | 0.9815 | 0.8974 | 0.5147 | 0.6542 | 0.9721 | 0.7858 | 35 | 1,928 | 4 | 33 | 0.9979 | 0.7563 |
| Random Forest — balanced | 0.9795 | 0.7143 | 0.6618 | 0.6870 | 0.9613 | 0.7570 | 45 | 1,914 | 18 | 23 | 0.9907 | 0.8262 |
| Random Forest — balanced subsample | 0.9790 | **0.9333** | 0.4118 | 0.5714 | 0.9671 | 0.7799 | 28 | 1,930 | 2 | 40 | 0.9990 | 0.7054 |
| XGBoost — standard | **0.9875** | 0.9057 | 0.7059 | **0.7934** | **0.9731** | **0.8353** | 48 | 1,927 | 5 | 20 | 0.9974 | 0.8516 |
| XGBoost — weighted | 0.9450 | 0.3688 | **0.8676** | 0.5175 | 0.9656 | 0.7443 | **59** | 1,831 | 101 | **9** | 0.9477 | **0.9077** |
| XGBoost — regularized | 0.9780 | 0.8000 | 0.4706 | 0.5926 | 0.9589 | 0.6870 | 32 | 1,924 | 8 | 36 | 0.9959 | 0.7332 |

At 0.5, weighted XGBoost detects the most failures and misses the fewest among fitted models, with a high false-alarm burden. Balanced-subsample Random Forest has best precision and fewest false positives but misses more failures. Standard XGBoost has the highest Average Precision and F1. Weighted Logistic Regression generates the most false positives; standard Logistic Regression misses the most failures among fitted models. The majority baseline misses all 68.

## 6. Threshold audit and frozen-threshold results

All eight fitted models selected thresholds by maximizing F1 from five-fold stratified out-of-fold probabilities on the training partition; exact ties preferred the higher, more conservative threshold. For class-weighted XGBoost, each fold's positive-class weight was calculated only from that fold's fitting labels, then the final fit used all training rows. The saved threshold was fixed before test scoring. The always-normal baseline has no learned or validation-selected threshold and is shown only as a reference.

| Model | Frozen OOF threshold | OOF F1 | Test precision | Test recall | Test F1 | Test FP | Test FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | N/A | N/A | 0.0000 | 0.0000 | 0.0000 | 0 | 68 |
| Logistic Regression — standard | 0.197551 | 0.5000 | 0.4384 | 0.4706 | 0.4539 | 41 | 36 |
| Logistic Regression — weighted | 0.878569 | 0.4601 | 0.3788 | 0.3676 | 0.3731 | 41 | 43 |
| Random Forest — standard | 0.305000 | 0.7463 | 0.7183 | 0.7500 | 0.7338 | 20 | 17 |
| Random Forest — balanced | 0.455000 | 0.6787 | 0.6438 | 0.6912 | 0.6667 | 26 | 21 |
| Random Forest — balanced subsample | 0.250000 | 0.6905 | 0.6538 | 0.7500 | 0.6986 | 27 | 17 |
| XGBoost — standard | 0.270157 | 0.7418 | 0.7260 | **0.7794** | **0.7518** | 20 | **15** |
| XGBoost — weighted | 0.847358 | 0.7052 | 0.7059 | 0.7059 | 0.7059 | 20 | 20 |
| XGBoost — regularized | 0.314745 | 0.6477 | 0.6533 | 0.7206 | 0.6853 | 26 | 19 |

Standard XGBoost yields the best frozen-threshold F1, recall, and false-negative count among the trained candidates in this comparison. Its threshold moves from 0.5 to 0.270157, exchanging 15 additional test false alarms (5 to 20) for 5 fewer missed failures (20 to 15). This is observed on the test set after training-side selection; the test results did not choose the threshold. The selection objective was F1, not a real maintenance cost function. No threshold was selected on test data, and there is no evidence of prior test-set threshold leakage in the inspected manifests and procedures.

## 7. Visual comparisons

Figures are saved under `reports/figures/` and embedded in the executed notebook:

1. `28_model_metric_comparison.png` — all key scores at 0.5.
2. `29_precision_recall_comparison.png` — precision and recall at 0.5.
3. `30_f1_comparison.png` — F1 at 0.5.
4. `31_all_roc_curves.png` — curves built from actual test probabilities.
5. `32_all_precision_recall_curves.png` — actual probability curves and test prevalence reference.
6. `33_default_confusion_matrices.png` — all models at 0.5.
7. `34_oof_threshold_confusion_matrices.png` — all models at frozen OOF thresholds.
8. `35_false_positives_vs_false_negatives.png` — error counts at 0.5.
9. `36_model_family_comparison.png` — best Average Precision, selected-threshold F1 and selected-threshold recall within each family.
10. `37_test_calibration_check.png` — descriptive reliability curves for standard models from each family.

The family chart shows XGBoost leading in best Average Precision and selected-threshold recall/F1 on this split. It summarizes the strongest configuration within each family, not family averages. The probability curves are not reconstructed from summary metrics.

## 8. Generalisation, reliability, and feature diagnostics

Existing Random Forest and XGBoost reports retain five-fold training/validation diagnostics. They were summarized here without running new cross-validation fits. Logistic Regression reports did not retain comparable fold train-versus-validation score summaries, so no missing values were fabricated.

| Model | Mean train AP | Mean fold validation AP | Mean train ROC-AUC | Mean fold validation ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest — standard | 1.0000 | 0.7720 | 1.0000 | 0.9678 |
| Random Forest — balanced | 1.0000 | 0.7382 | 1.0000 | 0.9696 |
| Random Forest — balanced subsample | 1.0000 | 0.7507 | 1.0000 | 0.9696 |
| XGBoost — standard | 0.9553 | 0.7677 | 0.9953 | 0.9733 |
| XGBoost — weighted | 0.9343 | 0.6999 | 0.9977 | 0.9693 |
| XGBoost — regularized | 0.7881 | 0.6786 | 0.9798 | 0.9680 |

The forest's nearly perfect training AP and ROC-AUC alongside lower validation values are a clear overfitting warning. Standard and weighted XGBoost also show training/validation gaps. The regularized XGBoost reduces the training scores and gap, but also has the lowest validation AP among the three XGBoost variants. Strong within-dataset rankings do not establish future or external performance.

Test Brier score and log loss were computed as descriptive probability-quality checks. Lower is better for these proper scoring rules, but the table is based on the same finite test set and does not establish calibration in production.

| Model | Test Brier score | Test log loss |
|---|---:|---:|
| Logistic Regression — standard | 0.02499 | 0.09773 |
| Logistic Regression — weighted | 0.12208 | 0.38424 |
| Random Forest — standard | 0.01467 | 0.07034 |
| Random Forest — balanced | 0.01662 | 0.09382 |
| Random Forest — balanced subsample | 0.01572 | 0.08737 |
| XGBoost — standard | **0.01179** | **0.04912** |
| XGBoost — weighted | 0.03683 | 0.12293 |
| XGBoost — regularized | 0.01669 | 0.06445 |

No post-hoc probability calibration was fitted. The reliability chart is an inspection only, with eight quantile bins and only 68 positive test examples.

Importance ranks broadly emphasize torque and rotational speed across model families; Random Forest and XGBoost also rank tool wear highly. The underlying methods are different: absolute standardized Logistic Regression coefficient, Random Forest impurity importance, and XGBoost gain. The normalized scores below are within-model and are not directly comparable across methods.

| Configuration | Top feature ranks (1–3) |
|---|---|
| Logistic Regression — standard | Torque, rotational speed, air temperature |
| Logistic Regression — weighted | Torque, air temperature, rotational speed |
| Random Forest — standard | Torque, rotational speed, tool wear |
| Random Forest — balanced | Rotational speed, torque, tool wear |
| Random Forest — balanced subsample | Rotational speed, torque, tool wear |
| XGBoost — standard | Torque, rotational speed, tool wear |
| XGBoost — weighted | Rotational speed, torque, tool wear |
| XGBoost — regularized | Torque, rotational speed, tool wear |

These importance values describe model behavior, not physical causation. Correlated sensors can redistribute importance.

## 9. Model selection

| Selection question | Evidence-based result |
|---|---|
| Most failure cases found at the common 0.5 threshold | XGBoost weighted: 59 of 68; recall 0.8676 |
| Highest precision at 0.5 | Random Forest balanced subsample: 0.9333; 2 false positives, 40 false negatives |
| Highest Average Precision | XGBoost standard: 0.8353 |
| Highest F1 at 0.5 | XGBoost standard: 0.7934 |
| Most false alarms at 0.5 | Logistic Regression weighted: 339 |
| Most missed failures among fitted models at 0.5 | Logistic Regression standard: 61 |
| Highest F1 at a frozen OOF threshold | XGBoost standard: 0.7518 |
| Strongest provisional overall candidate | XGBoost standard |
| Simplest interpretable reference | Logistic Regression standard |

The provisional overall choice is standard XGBoost because it combines the highest probability-ranking score with strong precision, recall, and F1, and the best F1 at its training-selected threshold. This choice is not based on accuracy. It is provisional because: (1) its unregularized configuration has a training-to-validation gap; (2) an operational decision requires a cost trade-off; (3) the test partition is small and historically explored; and (4) AI4I is synthetic. Weighted XGBoost is a candidate where missing failures is the dominant concern, but its 101 false alarms at 0.5 need operational review. A definitive deployment selection requires costs, prospective validation and representative real machinery data.

## 10. Limitations

- **Dataset size:** 10,000 rows overall and only 68 positive examples in the shared test set; metrics can move with a small number of observations.
- **Class imbalance:** 3.39% failures; accuracy obscures failure detection and model thresholds change the alert burden.
- **Synthetic source:** AI4I 2020 does not prove performance on physical production equipment.
- **External validity:** no evidence here measures generalization to other factories, machine types, or maintenance processes.
- **Distribution shift:** sensor calibration, operating ranges, machine age, and failure prevalence can change over time.
- **Historical holdout exposure:** Phase 1 explored the full data before the split, so the test set is not a pristine blind sample.
- **Costs and calibration:** no maintenance cost matrix, prospective utility study, or separate calibration set is available.
- **Model complexity:** trained models vary in complexity and the forest/XGBoost fold scores show overfitting risk.

## 11. Recommendations and next phase

1. Keep standard XGBoost as the provisional benchmark, not a deployment choice.
2. Obtain maintenance costs and operational alert-capacity constraints before selecting a threshold.
3. Use temporally or operationally separate real-world data for a prospective evaluation; monitor class prevalence and sensor drift.
4. If Task 5 includes tuning or calibration, confine those choices to training-side validation and preserve a genuinely untouched evaluation set.
5. Keep the Logistic Regression baseline for interpretability and the alternative tree models for distinct precision/recall trade-offs.

Task 4 is complete for review. Phase 2 Task 5 is next and has not started.

## Verification

- All nine comparison rows (baseline plus eight trained variants) were generated from the same saved test observations.
- Probabilities were predicted from existing saved pipelines, and default metrics matched the corresponding manifests to numeric tolerance `1e-12`.
- Frozen thresholds and their test metrics matched the saved manifests; the baseline has no selected threshold.
- Pipeline input schemas, classes, saved IDs/labels, and raw file hash were validated.
- Notebook executed successfully with the project `.venv`; all model comparison plots were saved.
- Complete project tests and dependency checks were run after implementation.
- No prior model implementation was modified; no model was refit; no commit or push was made.
