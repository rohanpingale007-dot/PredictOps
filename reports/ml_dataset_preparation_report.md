# PredictOps — Phase 1, Task 5: ML Dataset Preparation

**Status:** Steps A–F complete; prepared for review before Phase 2.  
**Dataset:** AI4I 2020 Predictive Maintenance Dataset (`data/raw/ai4i2020.csv`)  
**Notebook:** `notebooks/06_ml_dataset_preparation.ipynb`  
**Environment:** project `.venv`, Python 3.12.4, scikit-learn 1.9.1

## Executive Summary

Task 5 created a reproducible, stratified train/test split and a training-only preprocessing pipeline. The primary schema follows C4: `Type` and five numeric sensors predict `Machine failure`. The three Task 4 engineered terms are calculated and schema-checked as optional later ablation candidates, but are not automatically included in the baseline because Task 4 identified redundancy and did not establish incremental model value.

The split uses seed `42`: 8,000 training observations and 2,000 held-out test observations, with zero overlap in UDI audit IDs or source row positions. The preprocessor learns numeric scaling and categorical encoding from the training partition only. It transforms the test set once without refitting. No resampling, imputation, classifier fitting, tuning, or performance evaluation was performed.

**Holdout caveat:** Earlier C1–C5 and Task 4 work explored the complete CSV, including target relationships, before this split existed. This run did not use this split's test results for fitting or choices, but the project team has already seen the overall data and labels. Therefore, call this a reproducible held-out partition for development, not a pristine blind test. For a strong final performance claim, Phase 2 should also use a genuinely external or newly collected holdout.

The saved Phase 2 preparation artifacts are in `data/processed/`: `train.npz`, `test.npz`, `preprocessor.joblib`, and `manifest.json`. The raw CSV hash remained `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292` before and after preparation.

## Step A — Architecture, Generalization, and Leakage

An observation is one machine row. A feature is an input variable available at prediction time; `X` is the matrix of those predictors. `y` is the outcome, here the single `Machine failure` column. Training data fits model parameters and learned transformations. Validation data supports development choices. A test set remains isolated for later evaluation of choices made without consulting it.

Generalization is performance on new observations. Overfitting describes fitting training-specific details that do not carry over; underfitting describes a model too simple to capture useful structure. The held-out test set can estimate generalization only while it remains uninvolved in fitting and model selection.

Target leakage occurs when predictors contain outcome information that would not be legitimately available at the prediction deadline. The five failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) remain excluded because C3 did not establish their inference-time availability. Preprocessing leakage occurs when learned preprocessing statistics use test rows. The split therefore happens before the scaler or encoder is fit. The fitted preprocessor is reused on test/future rows through `transform`, never `fit` on those rows.

The six C4 approved predictors are the primary schema. Task 4 engineered candidates remain available through `src/features/engineering.py`, but are not automatically added: `temp_diff_K` is an exact linear combination of both temperature columns; `power_W` strongly re-expresses torque and speed; `overstrain_proxy` is highly correlated with wear and is not measured material stress. With no model comparison permitted here, the six raw predictors remain the defensible baseline for Phase 2.

## Step B — Train/Test Split and Stratification

`train_test_split` shuffles observations into partitions. Stratification allocates the binary target proportionally to each partition so the minority class is represented in both. `random_state=42` fixes the pseudo-random split sequence for repeatability with the same data and compatible library behavior. A split seed does not guarantee generalization to a different industrial population.

Configuration: `test_size=0.20`, `random_state=42`, `stratify=y`. UDI and zero-based source positions travel as audit metadata only; neither is a predictor.

| Partition | Rows | Normal (0) | Failure (1) | Failure share | Failure ratio |
|---|---:|---:|---:|---:|---:|
| Full data | 10,000 | 9,661 (96.61%) | 339 (3.39%) | 3.3900% | 28.50:1 |
| Training | 8,000 | 7,729 (96.6125%) | 271 (3.3875%) | 3.3875% | 28.52:1 |
| Testing | 2,000 | 1,932 (96.60%) | 68 (3.40%) | 3.4000% | 28.41:1 |

The two partitions have six raw predictors each. The count of shared sample IDs is zero; the row-position sets are disjoint and together cover all 10,000 positions. This preserves audit traceability without adding the identifier to `X`.

The class-distribution plot is `reports/figures/14_train_test_class_distribution.png`.

## Step C — Preprocessing Architecture

The reusable `Pipeline` contains a `ColumnTransformer` with separate branches:

| Input | Transformation | Reason |
|---|---|---|
| Five numeric sensors | `StandardScaler` | Supports scale-sensitive and regularized linear models by centering and putting numeric units on comparable scales. Tree splits generally do not require standardization; a future tree-specific pipeline may omit it. |
| `Type` | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | L/M/H are nominal categories without numeric ordering. Unknown categories at inference produce an all-zero Type indicator group instead of an exception. |

For numeric value `x`, standardization is `z = (x − μ_train) / σ_train`; `μ_train` is the arithmetic mean of the training rows and `σ_train` their population standard deviation (`ddof=0`). For example, torque `40` with training mean `50` and standard deviation `10` maps to `−1`. Min-max normalization instead maps a value to `[0, 1]` as `(x − x_min)/(x_max − x_min)`; it can be strongly affected by extreme min/max observations. StandardScaler is also sensitive to outliers. PredictOps retains physically valid extremes, so later model validation may compare robust scaling alternatives without deleting those rows. The five learned means, in sensor order, were approximately `[300.0054, 310.0061, 1539.3569, 40.0034, 107.6850]`. Each scaler saw exactly 8,000 rows. Tests verify those values equal the training-partition means and differ from the full-dataset means.

`fit` learns these statistics and categories. `transform` applies them. The code calls `fit_transform(X_train)` and then `transform(X_test)`; it never fits or refits on test data. No imputer is used: C5 reported no missing source values, and the reusable validator rejects missing or non-finite inference inputs rather than silently fabricating sensor readings.

Five scaled numeric columns plus three one-hot Type indicators produce eight stable transformed columns:

1. `numeric__Air temperature [K]`
2. `numeric__Process temperature [K]`
3. `numeric__Rotational speed [rpm]`
4. `numeric__Torque [Nm]`
5. `numeric__Tool wear [min]`
6. `categorical__Type_H`
7. `categorical__Type_L`
8. `categorical__Type_M`

Transformed shapes: training `(8,000, 8)`; testing `(2,000, 8)`. Both contain only finite values. A test input with an unseen Type transformed to eight values and three zero Type indicators.

## Step D — Class Imbalance Strategy

The positive class is failure (339/10,000, 3.39%), giving a normal-to-failure ratio of `9,661/339 = 28.50:1`. An always-normal rule has 96.61% accuracy but zero failure recall: TP=0, FN=339, TN=9,661, FP=0. This is an arithmetic baseline, not a trained model, and shows why accuracy alone is unsuitable.

For failure detection:

- **Precision** = `TP/(TP+FP)`: among alarms, fraction that are actual failures.
- **Recall/sensitivity** = `TP/(TP+FN)`: fraction of failures detected.
- **Specificity** = `TN/(TN+FP)`: fraction of normal observations correctly left unflagged.
- **F1** = `2 × precision × recall/(precision+recall)`: harmonic balance of precision and recall.
- **PR-AUC** summarizes precision-recall tradeoffs; it is informative when positive cases are rare.
- **ROC-AUC** summarizes ranking over true-positive and false-positive rates; with many negatives it can appear strong while positive-class precision remains low.

False negatives may delay maintenance and increase downtime or damage; false positives may cause unnecessary inspection and lost production time. The project does not yet have operational cost values, so it cannot select an alert threshold or declare one error type's cost numerically.

| Approach | Assessment for future experiments |
|---|---|
| No resampling | Chosen Task 5 baseline; preserves all training observations and natural test prevalence. |
| Class weights | First comparison candidate. Using training labels only, balanced formula `w_k = N_train/(K n_k_train)` gives normal `0.517531` and failure `14.760148`. Weights change training loss, not the test distribution; they can trade more recall for more false alarms. |
| Random oversampling | Duplicating minority rows may overfit. If tested, perform it only inside training folds. |
| Random undersampling | Discards majority information; only consider inside training folds. |
| SMOTE | Interpolates between minority neighbors, assuming local geometry is meaningful. Categorical inputs require an appropriate mixed-data approach. Use only inside training folds and never on test data. |

No strategy was applied or compared using a classifier. Any later resampling must occur after the split and inside each training cross-validation fold. The test set must stay at its natural distribution.

## Step E — Leakage, Reproducibility, and Testing

Checks confirmed:

- `Machine failure` is kept as `y`; it never enters `X` or the transformer.
- `UDI`, `Product ID`, and all five failure-mode flags are absent from predictive features.
- Both partitions use exactly the six approved predictor columns; duplicates and unexpected columns are rejected.
- Train/test sample IDs do not overlap; all source row positions appear in exactly one partition.
- The scaler's `n_samples_seen_` is 8,000, and its means match training rows only.
- Test rows pass through the already fitted encoder/scaler; the unknown-category test succeeds without changing output width.
- Repeating the fixed-seed split and transformations produces identical row IDs, feature names, and arrays.
- Historical note: C1–C5/Task 4 previously explored all rows, so these test examples were not historically unknown to the team. This does not create preprocessing leakage in the current pipeline, but it limits the independence of future claims based only on this split.
- Raw CSV hash stayed unchanged; feature selection returns copies.
- Serialized test arrays and a reloaded `preprocessor.joblib` reproduce the same transformed test output.

All **30 tests** passed with `.venv\Scripts\python.exe -m unittest discover -s tests -v` (7 schema, 12 feature-engineering, 11 Task 5 preprocessing/split tests). `.venv\Scripts\python.exe -m pip check` reported no broken requirements. The notebook ran all eight code cells with the project `.venv` kernel and no cell errors. The run generated a standard Windows/Jupyter selector-loop warning, but all notebook cells completed successfully.

The raw CSV SHA-256 before and after was `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`, matching the C5 record. No raw values or rows were changed.

## Step F — Reusable Artifacts and Readiness

`src/preprocessing/split.py` validates the approved input schema, target, row alignment, and audit IDs before a stratified split. `src/preprocessing/pipeline.py` validates inputs and builds/fits the reusable preprocessing pipeline. `src/preprocessing/prepare.py` runs the workflow, checks the source hash, and writes these artifacts:

| Artifact | Contents |
|---|---|
| `data/processed/train.npz` | Transformed `X`, `y`, UDI audit IDs, and transformed feature names for 8,000 training rows. |
| `data/processed/test.npz` | Transformed `X`, `y`, UDI audit IDs, and names for 2,000 held-out rows. Use its labels only for later evaluation. |
| `data/processed/preprocessor.joblib` | Training-fitted `Pipeline`; future raw approved `X` must be transformed by this saved object. |
| `data/processed/manifest.json` | Source hash, feature/exclusion schema, split seed/counts, distributions, transformer names/shapes, versions, and artifact list. |

These artifacts contain no predictive model. Phase 2 can use the saved train arrays for model fitting and reserve the test arrays/labels for final evaluation. Load Joblib artifacts only from trusted project sources and compatible environments; the manifest records scikit-learn, pandas, and NumPy versions. Regenerating via `create_prepared_artifacts()` provides a repeatable path from the unchanged raw CSV.

### Limitations

- The AI4I dataset is synthetic; it does not establish performance on actual industrial equipment.
- This split was created after whole-dataset exploratory analyses in earlier tasks. Do not present it as a completely blind final test; obtain an external or prospectively held-out sample for a stronger final estimate.
- The business costs of missed failures and false alarms are not quantified.
- No model, sampling strategy, decision threshold, or predictive performance was evaluated.
- Task 4 engineered features require later leakage-safe with/without comparisons before being selected for a model.
- The prepared baseline assumes the six C4 input columns are present and finite at inference time.

## Conclusion

The dataset is **ready for Phase 2 model development** as a reproducible baseline: the stratified split is fixed, fitted preprocessing is training-only, leakage checks pass, and transformed train/test arrays and the reusable preprocessor are saved. Because earlier project work examined the full dataset, this test partition is not a pristine blind evaluation; a later external/prospective holdout is recommended for final performance claims. No model accuracy or operational validity is established. Phase 2 has not started; wait for explicit user approval.

The prior Task 3/4 milestone commit `188e637` (`Complete Phase 1 Tasks 3 and 4 - Data Preprocessing and Feature Engineering`) remains preserved. No commit was created for Task 5. The current working tree contains the Task 5 changes and generated artifacts.

## Consolidated Knowledge Assessment — Answers Withheld

1. Distinguish `X`, `y`, training, validation, and test data.
2. Give one target-leakage and one preprocessing-leakage example from PredictOps.
3. Why use stratification, and what are the actual train/test failure counts?
4. Explain the standardization formula and identify where its fitted statistics came from.
5. Why encode `Type` as three indicators, and what happens to an unseen category?
6. Compare precision, recall, specificity, F1, PR-AUC, and ROC-AUC for an imbalanced target.
7. Why are Task 4 engineered terms optional candidates instead of baseline inputs?
8. Compare class weighting, oversampling, undersampling, and SMOTE; where must resampling occur?
9. What does the fixed random seed make reproducible, and what does it not promise about real-world performance?
10. Which saved files should Phase 2 load, and how must the held-out test labels be treated?

### Official API references

- [scikit-learn `train_test_split`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [scikit-learn Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn `StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [scikit-learn `OneHotEncoder`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
