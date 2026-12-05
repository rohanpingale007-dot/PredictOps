# PredictOps — Phase 2, Task 2: Random Forest Classification

**Status:** Steps A–G complete for review; Task 3 has not started.  
**Notebook:** `notebooks/08_random_forest_classification.ipynb`  
**Reusable implementation:** `src/models/random_forest.py`  
**Environment:** project `.venv`, Python 3.12.4, scikit-learn 1.9.1

## Executive summary

Three reproducible Random Forest variants were trained with the Phase 1 split and compared with the saved Task 1 Logistic Regression results and majority baseline. The standard forest had the highest Average Precision (0.7858) and, at 0.5, combined 0.8974 precision with 0.5147 recall. The `balanced` forest had the best Random Forest recall at 0.5 (0.6618), at lower precision (0.7143). `balanced_subsample` had the highest precision (0.9333) and the lowest number of false alarms (2), while missing 40 of 68 failures.

Training-only OOF probabilities selected thresholds 0.305, 0.455, and 0.250 for standard, balanced, and balanced-subsample models. At those thresholds, the standard and balanced-subsample forests each found 51 of 68 test failures; the standard forest had fewer false alarms (20 vs. 27) and higher test F1 (0.7338 vs. 0.6986). These are F1-selected comparisons, not operational recommendations. No maintenance cost matrix exists.

The forests fit the fold training observations nearly perfectly (mean training AP and ROC-AUC approximately 1.0), while mean validation AP ranged from 0.7382 to 0.7720. This is a clear generalization gap and an overfitting warning. The dataset is synthetic, and the test partition was historically explored during Phase 1, so results are not a pristine blind estimate.

## Step A — Theory

A decision tree recursively asks feature-threshold questions. The root begins a tree; internal nodes contain later questions; branches encode outcomes; leaves contain the class distribution or prediction. Numerical inputs are split at cutoffs. Categorical inputs require encoding for scikit-learn trees. Each split creates a region in feature space, enabling nonlinear decision boundaries and feature interactions.

For class proportions (p_i), Gini impurity is (1-\sum_i p_i^2). A node that is 50% failure and 50% normal has Gini 0.5; a pure node has Gini 0. Entropy is \(-\sum_i p_i\log_2(p_i)\); a balanced binary node has entropy 1 bit and a pure node has entropy 0. A split's information gain is its parent impurity minus the sample-weighted impurity of its children. Gini and entropy are both measures of class mixing; the selected criterion can change which split is preferred.

A Random Forest is a bagged ensemble. Each tree receives a bootstrap sample of the training rows and considers a random subset of features at each split. Bootstrap variation and feature randomness make trees less correlated. Averaging tree probabilities reduces the variance of an individual tree. In scikit-learn, the forest probability is the mean of the tree probabilities; a separate threshold turns that probability into a class label. The documented forest implementation describes this averaging and bootstrap behavior in the [RandomForestClassifier API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) and [ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html).

Important controls include `n_estimators` (number of trees), `max_depth` (maximum tree height), `min_samples_split` / `min_samples_leaf` (minimum observations allowed at splits/leaves), `max_features` (random feature subset size), `criterion` (Gini or entropy), `class_weight` (class contribution to split decisions), `bootstrap` (sampling with replacement), and `random_state` (repeatable randomness). Deep trees with small leaves may overfit; shallow trees may underfit. More trees cost more training time but tend to stabilize the ensemble.

Tree splits depend on feature order, not measurement units, so numeric scaling is generally unnecessary. The categorical `Type` still needs one-hot encoding. Logistic Regression benefits from scaling because its regularization penalizes coefficient size; Random Forest can learn nonlinear patterns and interactions but is less directly interpretable and its probability estimates may be less calibrated. Neither model family is guaranteed to outperform the other.

## Step B — Dataset, schema, and split audit

The notebook reconstructs the Phase 1 `stratified 80:20` split with `random_state=42` and asserts the training/test sample IDs and labels exactly match `data/processed/train.npz` and `test.npz`. There are 8,000 training rows (7,729 normal, 271 failure) and 2,000 test rows (1,932 normal, 68 failure). IDs and source positions are disjoint.

The approved predictors are `Type`, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], and Tool wear [min]. `Machine failure` is the target. `UDI`, `Product ID`, and `TWF`/`HDF`/`PWF`/`OSF`/`RNF` are excluded. Task 4 engineered candidates remain outside the baseline. No target, identifier, or failure-mode column enters X.

The five numeric sensors pass through unscaled; only `Type` is one-hot encoded. The preprocessing is inside the Random Forest pipeline and is fitted separately inside every cross-validation fold. No resampling or scaler is used. The raw source SHA-256 stayed `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`.

## Step C — Model configurations

| Parameter | Standard | Balanced | Balanced subsample |
|---|---:|---:|---:|
| `n_estimators` | 200 | 200 | 200 |
| `class_weight` | `None` | `balanced` | `balanced_subsample` |
| `criterion` | Gini | Gini | Gini |
| `max_depth` | `None` | `None` | `None` |
| `min_samples_split` | 2 | 2 | 2 |
| `min_samples_leaf` | 1 | 1 | 1 |
| `max_features` | `sqrt` | `sqrt` | `sqrt` |
| `bootstrap` | `True` | `True` | `True` |
| `random_state` | 42 | 42 | 42 |
| `n_jobs` | 1 | 1 | 1 |

`balanced` uses inverse-frequency weights computed for each fit; `balanced_subsample` recomputes those weights for each tree's bootstrap sample. Weighting is not resampling and does not change the true test prevalence.

## Step D — Test results at threshold 0.5

Positive class is `Machine failure = 1`. The confusion matrices below are arranged `[[TN, FP], [FN, TP]]`; each uses the same 2,000 held-out test observations. Average Precision is reported as the PR-AUC summary.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. Precision | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 | 1932 | 0 | 68 | 0 |
| Logistic Regression, unweighted | 0.9675 | 0.6364 | 0.1029 | 0.1772 | 0.8994 | 0.4205 | 1928 | 4 | 61 | 7 |
| Logistic Regression, balanced | 0.8245 | 0.1418 | 0.8235 | 0.2419 | 0.9070 | 0.3818 | 1593 | 339 | 12 | 56 |
| Random Forest, standard | 0.9815 | 0.8974 | 0.5147 | 0.6542 | 0.9721 | **0.7858** | 1928 | 4 | 33 | 35 |
| Random Forest, balanced | 0.9795 | 0.7143 | **0.6618** | **0.6870** | 0.9613 | 0.7570 | 1914 | 18 | 23 | 45 |
| Random Forest, balanced subsample | 0.9790 | **0.9333** | 0.4118 | 0.5714 | 0.9671 | 0.7799 | 1930 | **2** | 40 | 28 |

The always-normal baseline is 96.60% accurate but misses all 68 failures. Accuracy alone is therefore unsuitable. At 0.5, the standard forest gives the strongest PR-AUC and only four false alarms while finding 35 failures. Balanced weighting raises Random Forest recall to 45 failures but adds false alarms. `balanced_subsample` is conservative at this threshold: it has the fewest false alarms and highest precision, but misses 40 failures. Compared with Logistic Regression, all three forests improve test Average Precision; the weighted Logistic Regression still has higher recall at 0.5, but at the cost of 339 false alarms.

Fit time for the final 8,000-row model was 0.973 seconds (standard), 0.876 seconds (balanced), and 1.021 seconds (balanced subsample). Prediction time over the 2,000-row test set was 0.037, 0.037, and 0.054 seconds, respectively, in this environment. These single-run timings are machine-dependent. Five-fold OOF fit/predict took 4.38–4.85 seconds per variant; fold permutation checks took about 5.0–5.95 seconds per variant.

## Step E — OOF threshold analysis

Threshold selection maximized F1 over the stratified OOF training probabilities, choosing the higher threshold on exact ties. The held-out test set did not choose a threshold. `cross_val_predict` assigns each training observation a prediction from a model whose fit excluded that observation; see the [cross-validation API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html).

| Model | OOF threshold | OOF F1 | OOF precision | OOF recall | OOF alerts | Test precision | Test recall | Test F1 | Test TN/FP/FN/TP | Test alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Random Forest, standard | 0.3050 | 0.7463 | 0.7547 | 0.7380 | 265 | 0.7183 | 0.7500 | **0.7338** | 1912/20/17/51 | 71 |
| Random Forest, balanced | 0.4550 | 0.6787 | 0.6643 | 0.6937 | 283 | 0.6438 | 0.6912 | 0.6667 | 1906/26/21/47 | 73 |
| Random Forest, balanced subsample | 0.2500 | 0.6905 | 0.6701 | 0.7122 | 288 | 0.6538 | 0.7500 | 0.6986 | 1905/27/17/51 | 78 |
| Logistic Regression, unweighted | 0.1976 | 0.5000 | 0.4693 | 0.5351 | 309 | 0.4384 | 0.4706 | 0.4539 | 1891/41/36/32 | 73 |
| Logistic Regression, balanced | 0.8786 | 0.4601 | 0.4627 | 0.4576 | 268 | 0.3788 | 0.3676 | 0.3731 | 1891/41/43/25 | 66 |

The standard forest's selected threshold improves test recall from 0.5147 to 0.7500 and reduces missed failures from 33 to 17, while false alarms rise from 4 to 20. The balanced-subsample candidate reaches the same test recall but produces 27 false alarms. These are test evaluations after training-only selection, not deployment thresholds. A lower threshold can create substantially more maintenance alerts; a real cost matrix and prospective validation are needed to choose an operating point.

The OOF threshold figure compares F1 and predicted alert volume for both Logistic Regression variants and all three forests. The held-out ROC and PR curves are descriptive evaluation only. Confusion-matrix and training-vs-validation figures are also saved under `reports/figures/`.

## Step F — Feature importance and model diagnostics

### Built-in impurity importance

The standard forest's largest transformed-feature importances were Torque 0.3160, Rotational speed 0.2361, Tool wear 0.1673, Air temperature 0.1323, and Process temperature 0.1238. The three Type one-hot indicators together contributed about 0.0245. For balanced and balanced-subsample, rotational speed and torque were the top two, each contributing about 0.30, followed by tool wear (~0.21). Each forest's transformed importance vector sums to one.

Impurity importance measures training-set reductions in weighted node impurity, averaged over trees and normalized. It is fast, but can favor features with many possible split points and may assign correlated features unevenly. The scikit-learn [ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html) cautions that impurity importance is training-derived and can favor high-cardinality inputs. Importance is not causal evidence.

### Permutation importance

Permutation importance was computed on each of five held-out training folds using Average Precision, with five shuffles per feature per fold. Reported means/stds aggregate the 25 fold-repeat decreases. For the standard forest: Torque 0.4927 ± 0.0468; Rotational speed 0.3783 ± 0.0471; Air temperature 0.3040 ± 0.0358; Tool wear 0.2498 ± 0.0600; Process temperature 0.1690 ± 0.0546; Type 0.0473 ± 0.0239. Balanced and balanced-subsample produce the same broad ranking: torque/speed first, followed by air temperature and tool wear. These values measure model reliance under permutation and AP scoring, not standalone or causal value. Correlated sensors can substitute for each other. See scikit-learn's [permutation importance documentation](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html).

No test observations were used for importance. No approved feature was removed.

### Overfitting and generalization

| Forest | Mean train AP | Mean validation AP | Mean train ROC-AUC | Mean validation ROC-AUC | Mean train F1 @ 0.5 | Mean validation F1 @ 0.5 | Mean full-fit tree depth | Mean leaves/tree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard | 1.0000 | 0.7720 | 1.0000 | 0.9678 | 1.0000 | 0.6308 | 17.78 | 193.74 |
| Balanced | 1.0000 | 0.7382 | 1.0000 | 0.9696 | 0.9968 | 0.6630 | 19.00 | 232.82 |
| Balanced subsample | 1.0000 | 0.7507 | 1.0000 | 0.9696 | 1.0000 | 0.5439 | 19.21 | 238.99 |

Perfect or near-perfect fold training scores alongside materially lower fold validation scores show overfitting. Validation AP is still relatively high, but should not obscure the gap. Weighting does not remove it and increases tree depth/leaf counts in these fitted forests. Full hyperparameter optimization was intentionally deferred; a later task can compare controlled depth/leaf restrictions using training CV only.

## Step G — Testing, artifacts, and validation

Created `src/models/random_forest.py`, `tests/test_random_forest.py`, `notebooks/08_random_forest_classification.ipynb`, three fitted local pipelines and `models/random_forest/manifest.json`. Figures 18–22 include OOF threshold comparison, importance, fold diagnostics, test ROC/PR curves, and six confusion matrices.

The module tests exact approved schema and alignment, excludes IDs/target/flags from X, and keeps categorical encoding inside each fold. It tests all three class-weight modes, unscaled numeric preprocessing, OOF/test probability validity, importance extraction, threshold reporting, and reproducibility on a fixed seed. The notebook compares saved split IDs/labels against Phase 1 artifacts and asserts source-file hash integrity.

## Limitations and conclusion

- AI4I 2020 is synthetic, so these results do not establish production-machine performance.
- Phase 1 explored the full CSV before the split existed; the test rows were not historically unseen to the project team.
- Fully grown forests fit training folds almost perfectly, indicating overfit risk; Task 5 should study limited depth/minimum leaf sizes without test-driven tuning.
- The dataset has no maintenance cost matrix. F1-selected thresholds are comparison candidates, not operating recommendations.
- Impurity/permutation importance can be affected by correlated sensors and does not prove causality.
- No SMOTE, new split, test-set fitting, test threshold selection, or extensive hyperparameter search was used. Task 3 has not started.

Random Forest improves Average Precision over Task 1 Logistic Regression on this split, but class weighting gives different recall/false-alarm trade-offs. The results support a useful nonlinear baseline and an explicit overfitting warning; they do not establish a deployment winner.

## Learning assessment — answers omitted

1. Identify the root, internal nodes, branches, and leaves in a tree.
2. Calculate Gini impurity for a node with 75% normal and 25% failure.
3. What does information gain compare?
4. How are bootstrap sampling and random feature selection different?
5. Why can averaging less-correlated trees reduce variance?
6. Compare `balanced` with `balanced_subsample`.
7. Why do trees not need numeric scaling here?
8. What does a forest's failure probability represent?
9. Why choose thresholds from OOF train predictions?
10. Compare impurity importance and permutation importance.
11. How can correlated features affect individual importance scores?
12. What train-validation pattern indicates overfitting?
13. Why can high accuracy hide poor failure detection?
14. Why are feature importance and predictive performance not causal evidence?
15. What cost information and real-world evidence are needed before deployment?
