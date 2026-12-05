# PredictOps — Phase 2, Task 1: Logistic Regression Baseline

**Status:** Steps A–G complete; submitted for review before Task 2.  
**Dataset:** AI4I 2020 Predictive Maintenance Dataset  
**Notebook:** notebooks/07_logistic_regression_baseline.ipynb  
**Model code:** src/models/  
**Environment:** project .venv, Python 3.12.4, scikit-learn 1.9.1

## Executive Summary

Two Logistic Regression pipelines were trained on the exact Phase 1 training partition (8,000 rows) and evaluated on the exact Phase 1 test partition (2,000 rows). Both use the approved six predictors, the same training-only scaling and encoding architecture, L2 regularization, and identical split and model seeds. The experiments differ only by class weighting: none versus balanced.

At the default 0.5 threshold, the unweighted model is conservative: it flags 11 rows, finds 7 of 68 failures, and misses 61. The balanced model catches 56 failures and misses 12, but creates 339 false alarms. Neither is universally preferable without operational cost information. The majority baseline is 96.60% accurate and catches no failures.

Five-fold stratified out-of-fold (OOF) probabilities from training rows selected a separate comparison threshold for each model by maximum F1. On the test partition, the unweighted model at its OOF-selected threshold flagged 73 rows and found 32 failures; the balanced model at its OOF-selected threshold flagged 66 and found 25. Those outcomes are evaluations of training-selected thresholds, not thresholds selected from the test set. They do not make either point an operational optimum.

The source CSV hash remained f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292. All 40 project tests passed, the notebook completed, and neither model emitted a convergence warning.

**Historical holdout limitation:** Phase 1 explored the entire CSV before making this split. The model training, OOF threshold selection, and current pipeline did not use test observations, but the team had previously seen the full dataset and target relationships. Treat these metrics as an initial baseline, not as a pristine blind estimate.

## Step A — Theory

Classification predicts discrete classes. Regression predicts a continuous quantity. This is binary classification because the target is either normal operation (0) or machine failure (1). The model estimates the conditional probability P(y=1 | X).

Logistic Regression computes a linear score:

    z = beta_0 + beta_1*x_1 + ... + beta_n*x_n
    sigma(z) = 1 / (1 + exp(-z))
    P(y=1 | X) = sigma(z)

Here beta_0 is the intercept, x_j is an input after preprocessing, and beta_j is its learned coefficient. The sigmoid maps a real-valued score to a probability in (0,1). For z=0, the predicted probability is 0.5; for z=ln(4), it is 0.8. Odds are p/(1-p) and log-odds are ln(p/(1-p))=z. Holding other transformed inputs fixed, a one-unit increase in x_j changes log-odds by beta_j. At threshold 0.5, the decision boundary is z=0, a hyperplane in transformed feature space. For threshold t, it moves to z=ln(t/(1-t)). A probability becomes a class only after a threshold is applied.

For N binary examples, binary cross-entropy is:

    -1/N * sum_i [ y_i*ln(p_i) + (1-y_i)*ln(1-p_i) ]

It penalizes confident wrong probabilities strongly. Minimizing this loss is equivalent to maximizing the likelihood of the observed labels. An optimizer iteratively updates coefficients until convergence or the iteration limit. L2 regularization adds a squared-coefficient penalty and shrinks coefficients; L1 adds an absolute-value penalty and may set coefficients to zero. In scikit-learn, C is inverse regularization strength: a smaller C gives stronger regularization. Scaling matters because the five sensors use different units and regularization penalizes coefficient sizes. The categorical Type input is one-hot encoded and is not standardized.

The default 0.5 threshold is a convention. Lower thresholds usually increase recall and false alarms; higher thresholds usually increase precision and missed failures. A missed failure may mean unplanned downtime or damage; a false alarm may trigger unnecessary maintenance. Because no cost matrix is available, no threshold is called operationally optimal.

With 3.39% failures, accuracy alone is misleading. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 is the harmonic mean of precision and recall. ROC-AUC summarizes probability ranking over true-positive and false-positive rates. Average Precision (reported as PR-AUC here) summarizes the precision-recall curve and focuses on the rare positive class. Neither metric replaces error counts or operating cost information.

## Step B — Data and Split Audit

The primary model inputs are the C4-approved columns:

1. Type
2. Air temperature [K]
3. Process temperature [K]
4. Rotational speed [rpm]
5. Torque [Nm]
6. Tool wear [min]

The target is Machine failure. UDI, Product ID, TWF, HDF, PWF, OSF, and RNF remain outside X. Task 4 engineered features remain optional ablation candidates and are not automatically added to this baseline because their redundancy was documented and their incremental model value has not been tested.

The notebook reconstructed the split with test_size=0.20 and random_state=42, then asserted the UDI arrays, labels, transformed arrays, and feature names match the saved Phase 1 artifacts.

| Partition | Rows | Normal | Failure | Failure share |
|---|---:|---:|---:|---:|
| Training | 8,000 | 7,729 | 271 | 3.3875% |
| Testing | 2,000 | 1,932 | 68 | 3.4000% |

There were zero overlapping sample IDs or row positions. The raw file hash matched Phase 1. No new split was created.

## Step C — Model Configuration and Training

Both experiments use a scikit-learn Pipeline containing the Phase 1 preprocessing pipeline followed by LogisticRegression:

| Parameter | Unweighted | Class-weighted |
|---|---|---|
| class_weight | None | balanced |
| penalty | L2 | L2 |
| solver | lbfgs | lbfgs |
| C | 1.0 | 1.0 |
| max_iter | 2,000 | 2,000 |
| random_state | 42 | 42 |
| preprocessing | StandardScaler on five numeric features; OneHotEncoder on Type | Same |

Each threshold was selected using five-fold StratifiedKFold with shuffle=True and random_state=42. OOF probabilities are predictions for training rows generated by fold models that did not train on those rows. Because preprocessing is nested inside each cross-validated estimator, each fold learns its scaler and encoder only from that fold's training subset. Then each final pipeline is fitted on all 8,000 Phase 1 training rows. Test data enters only after training-side threshold selection.

The class_weight=balanced option changes loss contributions according to the labels used in each fit. On the full training partition its inverse-frequency weights are approximately 0.5175 for normal and 14.7601 for failure; cross-validation fits calculate weights from each fold's training labels. Weighting does not resample rows and does not change the test prevalence.

## Step D — Initial Test Results at Threshold 0.5

Positive class: Machine failure = 1. Confusion matrices use [[TN, FP], [FN, TP]]. There are 68 actual failures and 1,932 actual normal observations in this test partition.

| Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision | TN | FP | FN | TP | Predicted failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-normal majority baseline | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 | 1,932 | 0 | 68 | 0 | 0 |
| Logistic Regression, unweighted | 0.9675 | 0.6364 | 0.1029 | 0.1772 | 0.8994 | 0.4205 | 1,928 | 4 | 61 | 7 | 11 |
| Logistic Regression, balanced | 0.8245 | 0.1418 | 0.8235 | 0.2419 | 0.9070 | 0.3818 | 1,593 | 339 | 12 | 56 | 395 |

The majority baseline's 96.60% accuracy is not useful failure detection: all 68 failures are false negatives. The unweighted model raises precision but misses 61 of 68 failures at 0.5. Class weighting catches 56 of 68 at 0.5, but generates 339 false alarms. It modestly raises ROC-AUC and lowers Average Precision relative to the unweighted model. The recall/false-alarm trade-off is the key comparison; neither test result chooses a universal winner.

## Step E — Threshold Analysis and Selection

For each experiment, the notebook swept thresholds from 0.05 to 0.95, plus 0.5 and the selected point, over training OOF probabilities. The threshold rule is maximum OOF F1; on an exact tie the larger threshold is chosen to predict fewer alarms. This rule is transparent and reproducible, but F1 weights precision and recall symmetrically and is not a maintenance cost function.

| Model | OOF-selected threshold | Best OOF F1 | OOF precision | OOF recall | OOF predicted failures |
|---|---:|---:|---:|---:|---:|
| Unweighted | 0.197551 | 0.5000 | 0.4693 | 0.5351 | 309 |
| Class-weighted | 0.878569 | 0.4601 | 0.4627 | 0.4576 | 268 |

At OOF threshold 0.5, the unweighted model predicted 74 failures (precision 0.7297, recall 0.1993, F1 0.3130); the weighted model predicted 1,585 (precision 0.1375, recall 0.8044, F1 0.2349). At a lower OOF threshold of 0.05, the weighted model predicted 6,292 failures, with 0.9926 recall but only 0.0428 precision. These counts show how quickly alert burden changes with threshold.

After selecting thresholds from training OOF outputs, they were each evaluated once on the held-out test partition:

| Model | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Predicted failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unweighted | 0.197551 | 0.9615 | 0.4384 | 0.4706 | 0.4539 | 1,891 | 41 | 36 | 32 | 73 |
| Class-weighted | 0.878569 | 0.9580 | 0.3788 | 0.3676 | 0.3731 | 1,891 | 41 | 43 | 25 | 66 |

Test thresholds were not swept or used to select these points. The held-out outcomes are a report of those training-selected thresholds only. The differences between OOF and test behavior, particularly for the class-weighted model, show why the selected value is not an operational optimum. Probability calibration and threshold stability would require further training-side validation; real alert costs are also needed.

Figure 15 plots OOF precision/recall/F1 and predicted alert counts across thresholds. It uses training OOF predictions, not test outcomes.

## Step F — Coefficients and Diagnostics

No convergence warnings were recorded for either model. Both output finite probabilities in [0,1]. The eight transformed inputs are five scaled numeric sensors and Type_H, Type_L, Type_M. The probability distributions and confusion matrices are saved as figures 16 and 17.

| Feature | Unweighted coefficient | Odds ratio per transformed unit | Balanced coefficient | Odds ratio per transformed unit |
|---|---:|---:|---:|---:|
| Torque [Nm] (scaled) | 2.7225 | 15.2184 | 2.4050 | 11.0790 |
| Rotational speed [rpm] (scaled) | 2.0213 | 7.5483 | 1.7306 | 5.6442 |
| Air temperature [K] (scaled) | 1.4276 | 4.1686 | 1.7808 | 5.9344 |
| Process temperature [K] (scaled) | -0.9604 | 0.3828 | -1.2309 | 0.2920 |
| Tool wear [min] (scaled) | 0.7882 | 2.1993 | 0.8605 | 2.3644 |
| Type_H | -0.2846 | 0.7523 | -0.5491 | 0.5775 |
| Type_L | 0.3761 | 1.4566 | -0.0824 | 0.9209 |
| Type_M | -0.1052 | 0.9001 | -0.5456 | 0.5795 |

For example, the unweighted Torque coefficient says that a one-standard-deviation increase in scaled torque multiplies the model's conditional odds by about 15.22, holding the other inputs fixed. This is not a 15-fold probability increase and does not establish that torque causes failure. The Type indicators are all retained to match Phase 1; with an intercept they are redundant because one is always active. L2 regularization gives a fitted solution, but individual category coefficients depend on this coding.

Training-only correlations show Air versus Process temperature r=0.876 and rotational speed versus torque r=-0.874. Multicollinearity can make conditional coefficient values and signs sensitive even if predictions remain useful. In this fit, positive conditional speed coefficients do not contradict its marginal negative correlation with torque. No feature was removed based on coefficient size or correlation.

## Step G — Testing, Validation, and Reusable Artifacts

The existing split and preprocessor were reconstructed and compared to Phase 1 files: sample IDs, target arrays, transformed train/test arrays, and names matched. The model module validates the exact six-column input schema, target name/alignment, disjoint IDs, and excludes target, IDs, and flags. The final fitted pipelines saw 8,000 training rows; the held-out test was only transformed and scored after threshold selection. The raw file hash and a DataFrame equality check passed.

All 40 tests passed using .venv (7 feature-schema, 12 feature-engineering, 11 Phase 1 preprocessing, and 10 Logistic Regression/evaluation tests). The Logistic Regression tests cover pipeline configuration, training, probability validity, known synthetic metrics/confusion matrix, threshold calculations, Phase 1 artifact reuse, leakage checks, convergence, and repeatability. The notebook executed all nine code cells successfully. The run emitted a standard Windows Jupyter selector-loop warning; no notebook cell or model convergence errors occurred.

Reusable modules:

- src/models/logistic_regression.py builds pipelines, creates OOF probabilities, selects training-side thresholds, fits the final models, records test metrics, and maps coefficients.
- src/models/evaluation.py calculates threshold and probability-ranking metrics and the majority baseline.
- src/models/thresholds.py builds threshold tables and applies the F1 rule.
- tests/test_logistic_regression.py covers the model and utilities.

Fitted pipelines and a manifest were written to models/logistic_regression/. The existing .gitignore excludes Joblib model binaries from Git; the training code and report are versionable. No commit was created.

## Limitations and Conclusion

- The AI4I dataset is synthetic and cannot establish performance on real production machines.
- The project lacks quantified costs for missed failures and false alarms; do not deploy a threshold based only on F1.
- Balanced class weighting raised recall at 0.5 but generated many more false alarms. It is not automatically preferable.
- The test split was made after the full dataset had been explored in Phase 1, limiting its independence as a final blind estimate.
- Logistic Regression coefficients are conditional associations; correlation and regularization affect their stability.
- No calibration analysis or external validation was conducted. Task 2 has not started.

This completes Phase 2, Task 1 for review. The model provides a reproducible baseline and actual trade-off measurements; it does not establish operational readiness. Do not start Task 2 until explicitly approved.

## Learning Assessment — Answers Omitted

1. Why is Logistic Regression a classifier despite its name?
2. How do the linear score, sigmoid, odds, and log-odds relate?
3. What does binary cross-entropy punish, and why?
4. Compare L1 and L2 regularization; what does C control?
5. Why scale inputs before regularized Logistic Regression?
6. What tends to happen to precision and recall as the threshold is lowered?
7. Explain TP, TN, FP, and FN in this failure task.
8. Why is the majority baseline's accuracy misleading?
9. How does class_weight=balanced differ from resampling?
10. Why select thresholds from training OOF predictions rather than test predictions?
11. What do scaled coefficients and odds ratios mean? Why are they not causal effects?
12. What does the historical holdout limitation mean for confidence in these metrics?

### Official API references

- https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html
