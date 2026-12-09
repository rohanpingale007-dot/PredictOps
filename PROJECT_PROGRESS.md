# PredictOps — Project Progress Log

## Current State
- **Current Phase:** Phase 2 - Machine Learning Models
- **Current Task:** Phase 2, Task 4 - Comprehensive Model Evaluation & Comparison (complete for review)
- **Last Completed Task:** Phase 2, Task 4 - Comprehensive Model Evaluation & Comparison

---

## Completed Work
- **Task 1 (Dataset Acquisition & Inspection):**
  - Created and executed `notebooks/01_data_inspection.ipynb` (`nbformat v4`, 13 cells) against `data/raw/ai4i2020.csv` (`10,000 × 14`).
  - Saved `reports/data_inspection.md`.
- **Task 2 (Exploratory Data Analysis):**
  - Created and executed `notebooks/02_exploratory_data_analysis.ipynb` with zero warnings/errors.
  - Exported 5 static PNG figures and 3 interactive HTML figures to `reports/figures/`, and saved `reports/eda_report.md`.
- **Task 3 — Step A (Data Quality Audit):**
  - Audited missingness (`NaN`, `inf`, disguised strings), duplicates across 5 granularities, 12 physical/domain invariants, and dtypes (`0` violations across `10,000` rows).
  - Created `reports/data_quality_audit.md`.
- **Task 3 — Step B (Outlier Investigation):**
  - Quantified IQR fences and $|Z| > 3.0$ outliers for all 5 numerical sensors and compared failure rates inside vs. outside IQR fences.
  - Proved that `Torque [Nm]` IQR outliers have an **`89.86%` failure rate (`62/69`)** and `Rotational speed [rpm]` IQR outliers have an **`8.37%` failure rate (`35/418`)** vs. `3.17%` inside fences.
  - Decided to **retain 100% of observations without deletion or winsorization**.
  - Generated `reports/figures/09_outlier_failure_analysis.png` and updated `reports/data_quality_audit.md`.

---

## Files Created or Modified
- `reports/figures/09_outlier_failure_analysis.png` — Normal vs. failure density and IQR fences for `Rotational speed [rpm]` and `Torque [Nm]`.
- `reports/data_quality_audit.md` — Contains Task 3 Steps A, B, C1, and C2 findings and decisions.
- `notebooks/03_target_leakage_investigation.ipynb` — C3 raw-CSV analysis notebook; all code cells executed successfully.
- `reports/target_leakage_investigation.md` — C3 findings, inference-time assessment, feature decision, and knowledge check.
- `src/data/feature_schema.py` — Reusable approved schema and X/y selector with validation.
- `tests/test_feature_schema.py` — Seven C4 schema-selection and leakage-prevention tests.
- `reports/feature_schema.md` — C4 decisions, module behavior, validation results, and knowledge check.
- `notebooks/04_final_ml_dataset_validation.ipynb` — C5 validation executed with the project `.venv` kernel.
- `reports/final_ml_dataset_validation.md` — C5 schema, data-quality, target, integrity, environment, and readiness results.
- `reports/feature_engineering_report.md` — Task 4 Step A theory, candidate investigation, actual exploratory statistics, and decisions.
- `PROJECT_PROGRESS.md` — Updated through C5; Step C closeout awaits review.

---

## Concepts Learned
- Mathematical difference between IQR (`Q3 - Q1`, robust to skewness) and Z-score (`(x - mu)/sigma`, distorted by right skew and outliers).
- Empirical proof of why statistical outliers in industrial sensors are often failure-signal regimes (`PWF` / `OSF`) rather than measurement errors.
- Why winsorization/clipping can destroy predictive boundary separation (`Torque [Nm]` tails carry `89.86%` failure density).

---

## Outstanding Problems / Environment Notes
- Workspace access verified in `D:\Code\sorry\predictops` during this session.
- README.md roadmap, stack, and repository tree were refreshed for Task 5. Older historical reports retain the original workspace path noted at their creation.
- requirements.txt declares scikit-learn (>=1.5,<2.0); project .venv has scikit-learn 1.9.1 and pip check is clean.

---

## Tests Performed
- Executed Step B IQR & Z-score audit script against `data/raw/ai4i2020.csv` (`Command exited with code 0`) and visually inspected `reports/figures/09_outlier_failure_analysis.png`.
- Executed all code cells in `notebooks/03_target_leakage_investigation.ipynb` against the raw CSV. Flag counts, target relationships, co-occurrence patterns, and feature-schema/leakage assertions completed successfully.
- Ran `python -m unittest discover -s tests -v`: all seven feature-schema tests passed, including the actual raw CSV schema and leakage checks.
- Executed `notebooks/04_final_ml_dataset_validation.ipynb` with the project `.venv` Jupyter kernel. All schema, finiteness, missingness, dtypes, target, source-hash, and copy-isolation assertions passed.
- Ran `.venv\Scripts\python.exe -m unittest discover -s tests -v`: all seven tests passed. `.venv\Scripts\python.exe -m pip check` reported no broken requirements.

---

## Task 3 Step C Progress Notes

### Task 3 — Step C1: Column Roles & Approved Predictor Schema
- Classified all 14 raw columns as identifiers, approved predictors, target, or failure-mode leakage fields in `reports/data_quality_audit.md`.
- Approved `Type` and the five sensor measurements as the raw `X` schema; `Machine failure` is `y`.
- Excluded `UDI`, `Product ID`, and `TWF`/`HDF`/`PWF`/`OSF`/`RNF` from predictors.
- C1 is complete.

### Task 3 — Step C2: Identifier Investigation
- Verified `UDI` is unique and exactly sequential from `1` to `10,000`; checked quartile failure rates and found non-monotonic variation that does not justify an inference-time row-order feature.
- Verified `Product ID` uniqueness, `^[LMH][0-9]+$` structure, exact prefix match to `Type`, unique numeric suffixes, and disjoint suffix ranges by type.
- Decision: exclude both identifiers from predictors; retain only for identification/traceability. C2 findings are documented in `reports/data_quality_audit.md`.
- The prior predictor relevance/redundancy review is preserved as supplementary analysis, not C2.

### Task 3 — Step C3: Target Leakage Investigation (Complete for Review)
- Investigated counts and target associations for all five failure-mode flags, including explicit denominators and exclusivity exceptions.
- Counted flag combinations, multiple-flag rows, failures with no flags, and normal rows with flags.
- Explained leakage and the difference between retrospective associations and inference-time availability; the dataset does not establish availability for any flag.
- Provisional `X`: `Type` plus five sensors. Exclude `UDI`, `Product ID`, and all five flags. Keep `Machine failure` as `y`.
- Executed matrix assertions: `X` is `(10,000, 6)`, contains no identifiers, target, or failure-mode flags; all assertions passed. No model was trained.
- Created `reports/target_leakage_investigation.md` and executed `notebooks/03_target_leakage_investigation.ipynb`.
- C3 findings are preserved in the report. C4 and C5 had not started at the close of C3.

### Task 3 — Step C4: Approved Feature Schema (Implemented and Validated)
- Confirmed C1–C3 decisions against the project documentation and raw dataset schema.
- Defined the six provisional predictors, `Machine failure` target, and seven excluded columns with reasons in `src/data/feature_schema.py`.
- Added `select_X_y`, which accepts reordered complete raw schemas, rejects missing/duplicate/unexpected columns, returns deep copies, and prevents target or excluded columns entering `X`.
- Added seven unit tests; all passed, including a check against the 10,000-row raw CSV. No encoding, scaling, imputation, or model fitting was performed.
- C4 is the approved schema basis used for the user-requested C5 validation.

### Task 3 — Step C5: Final Preprocessing Validation and ML Dataset Preparation (Complete for Review)
- Applied `select_X_y` to the raw CSV. `X` is `(10,000, 6)` and `y` is the `Machine failure` Series with 10,000 aligned observations.
- Confirmed no duplicate columns, missing values, infinities, identifiers, failure-mode flags, target leakage, or unexpected model-input columns. `Type` remains categorical text; the five sensor dtypes remain numeric (`float64`/`int64`).
- Target counts: `9,661` normal (`96.61%`) and `339` failure (`3.39%`), a `28.50:1` imbalance. A normal-only baseline has `96.61%` accuracy but `0%` failure recall.
- Raw CSV SHA-256 matched before and after validation. Mutating returned copies did not change the source DataFrame or an independent selection.
- The notebook ran with the project `.venv` Jupyter kernel. All seven existing tests passed under `.venv`; `pip check` found no broken requirements.
- No encoding, scaling, imputation, feature engineering, split, or model fitting was performed. C5 is submitted for review; Task 4 and Phase 2 have not started.

## Phase 1 - Task 4: Feature Engineering (Complete for Review)
- Implemented `temp_diff_K = Process temperature [K] - Air temperature [K]`, `power_W = Torque [Nm] * (2*pi*RPM/60)`, and `overstrain_proxy = Torque [Nm] * Tool wear [min]` using only the approved six-column raw X.
- Created `notebooks/05_feature_engineering.ipynb`, `reports/feature_engineering_report.md`, `src/features/engineering.py`, `src/features/__init__.py`, `tests/test_feature_engineering.py`, and four Task 4 figures under `reports/figures/`.
- Preserved all original inputs and y. Helpers validate the approved schema and reject target, identifiers, failure flags, duplicate, missing, nonnumeric, nonfinite, or domain-invalid inputs. They return copies and fit no transformations.
- Documented descriptive target associations, redundancy, proxy limitations, deferred Type-by-wear interaction, and lack of justification for polynomial/ratio terms; no predictive uplift is claimed.
- Executed `notebooks/05_feature_engineering.ipynb` with `.venv` (10/10 code cells), four figures, 19 unit tests, raw CSV hash/source checks, and `pip check`; all passed.
- Task 4 A-F was completed and submitted for review. Task 5 A-F is now complete for review; Phase 2 has not started.
- `README.md` roadmap, stack, and repository tree were refreshed for Task 5. Older historical reports retain the original workspace path noted at their creation.

## Next Task
- Phase 2, Task 5 awaits explicit approval. Do not begin automatically.

## Phase 1 - Task 5 Progress
- **Step A complete:** Inspected project and verified C1-C5/Task 4 artifacts and the existing milestone commit. Selected the C4 six-predictor schema as the primary baseline; Task 4 derived features remain optional ablation candidates due documented redundancy and no validated predictive uplift. Earlier C1-C5/Task 4 explored the full CSV, so the new test partition is not historically blind; this limitation is documented and a fresh external holdout is recommended for final claims.
- Confirmed the target has 9,661 normal and 339 failure rows (3.39% failures; 28.50:1 majority/minority ratio). Chose stratified 80:20 splitting with a fixed seed; no resampling is planned for this preparation baseline.
- Project `.venv` initially lacked scikit-learn. Added it as a necessary dependency and installed scikit-learn 1.9.1 into `.venv`; no system Python was used.
- **Step B complete:** Seed `42`, 80:20 stratified split: 8,000 train (`7,729` normal / `271` failure) and 2,000 test (`1,932` normal / `68` failure). UDI values are audit metadata only; train/test IDs and source row positions are disjoint and complete.
- **Step C complete:** Reusable `Pipeline`/`ColumnTransformer` scales the five numeric sensors with training-fitted `StandardScaler` and one-hot encodes `Type` with unknown categories ignored. No imputer is used because the source has no missing values; invalid inputs are rejected. Train/test transformed shapes are `(8,000, 8)` and `(2,000, 8)`; feature names are stable.
- Added Task 5 unit/integration tests. All 30 project tests passed under `.venv`; `pip check` is clean. Artifact round-trip checks verify saved arrays and the fitted preprocessor.
- **Step D complete:** Retained natural class prevalence with no resampling. Documented metrics/cost tradeoffs and calculated candidate balanced weights (normal `0.517531`, failure `14.760148`) without applying them or training a model.
- **Step E complete:** Verified leakage exclusions, disjoint split IDs/positions, train-only scaler statistics, unseen-category behavior, deterministic split/transforms, raw CSV hash, and persisted artifact reload.
- **Step F complete:** Validated saved shapes, feature names, labels, target alignment, finite outputs, manifest, and pipeline reuse. Dataset is ready for Phase 2 baseline development; Task 5 is complete for review.
- Task 5 verification: all 30 tests passed under `.venv`; `pip check` found no broken requirements; all eight notebook code cells executed with no cell errors. No classifier, tuning, test-driven selection, or Phase 2 work was done.
- Created `src/preprocessing/{__init__.py,split.py,pipeline.py,prepare.py}`, `tests/test_preprocessing.py`, `notebooks/06_ml_dataset_preparation.ipynb`, `reports/ml_dataset_preparation_report.md`, four processed artifacts under `data/processed/`, and `reports/figures/14_train_test_class_distribution.png`.

## Phase 2 - Task 1: Logistic Regression Baseline (Complete for Review)
- Reused the exact Phase 1 stratified split (seed 42): 8,000 training rows and 2,000 test rows. The approved six predictors are Type and five sensors; identifiers, failure-mode flags, and target remain excluded from X. Task 4 engineered features remain optional and are not included in this baseline.
- Implemented reusable evaluation, threshold-selection, and Logistic Regression modules under `src/models/`. Both L2 pipelines use `C=1`, `lbfgs`, `max_iter=2000`, random state 42; experiments are unweighted and `class_weight=balanced`. Five-fold stratified OOF probabilities select maximum-F1 comparison thresholds using training data only.
- Test at 0.5: unweighted F1 0.1772, recall 0.1029, ROC-AUC 0.8994, Average Precision 0.4205 (TN/FP/FN/TP = 1928/4/61/7); balanced F1 0.2419, recall 0.8235, ROC-AUC 0.9070, Average Precision 0.3818 (1593/339/12/56). Always-normal baseline accuracy is 0.9660 with zero failure recall.
- OOF-selected thresholds were 0.197551 (unweighted) and 0.878569 (balanced). Evaluated once on test after selection: respective F1 0.4539 and 0.3731. No test-set threshold selection was performed.
- Created and executed `notebooks/07_logistic_regression_baseline.ipynb`; created `reports/logistic_regression_report.md`, figures, and local fitted model artifacts under `models/logistic_regression/`. Added `src/models/` and `tests/test_logistic_regression.py`.
- Validation uses `.venv`: all 40 project tests passed; `pip check` clean; notebook's nine code cells executed; no convergence warnings; source CSV SHA-256 unchanged. The L2 model uses current scikit-learn `l1_ratio=0.0` syntax.
- Limitation: Phase 1 explored the full dataset before splitting, so the test partition was not historically unseen to the project team. Results are an initial baseline, not a pristine blind estimate. No model was committed or pushed. Task 2 was later started with explicit approval and is now complete for review.

## Phase 2 - Task 2: Random Forest Classification (Complete for Review)
- Reused and asserted the exact Phase 1 split (80:20, seed 42; 8,000 train / 2,000 test) and C4 predictor schema. Numeric sensors pass through without scaling; Type is one-hot encoded inside each fold. IDs, target and failure-mode flags remain excluded.
- Added `src/models/random_forest.py` with standard, `balanced`, and `balanced_subsample` 200-tree Gini forests (`max_features=sqrt`, bootstrap, seed 42). Five-fold stratified OOF probabilities select maximum-F1 thresholds; each test set comparison is evaluated after selection. Permutation importance is computed only on training validation folds.
- At 0.5, the standard forest achieved AP 0.7858 / recall 0.5147 (TN/FP/FN/TP 1928/4/33/35); balanced achieved AP 0.7570 / recall 0.6618 (1914/18/23/45); balanced-subsample achieved AP 0.7799 / recall 0.4118 (1930/2/40/28). The standard model had best Random Forest AP; balanced had best forest recall; balanced-subsample had highest precision and fewest false alarms.
- Training OOF-selected thresholds: standard 0.305 (F1 0.7463), balanced 0.455 (0.6787), balanced-subsample 0.250 (0.6905). Test F1 at those thresholds: 0.7338, 0.6667, and 0.6986, respectively. No test threshold selection was used.
- Compared all models with Task 1 Logistic Regression and the majority baseline. Added training-fold scores, tree complexity, timing, transformed impurity importance, and validation-fold permutation importance. CV train AP/ROC-AUC were near 1.0 while validation AP was 0.7382–0.7720, showing an overfit gap.
- Created and executed `notebooks/08_random_forest_classification.ipynb`; created `reports/random_forest_report.md`, five figures (18–22), local model pipelines and `models/random_forest/manifest.json`; added `tests/test_random_forest.py`.
- Validation: all 44 project tests passed in `.venv`; `pip check` clean; all 11 notebook code cells executed without cell errors; source CSV SHA-256 unchanged. No resampling, new split, test fitting/selection, extensive tuning, commit, or push.
- Limitations remain: synthetic data, Phase 1 full-data exploration before the split, no maintenance cost matrix, and clear forest training/validation gap.

## Phase 2 - Task 3: XGBoost Classification (Steps A-G complete for review)
- Reused and asserted the exact Phase 1 stratified split (seed 42; 8,000 training / 2,000 test rows), approved six-predictor schema, and existing Task 1/2 model evaluations. Raw CSV SHA-256 remained `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`.
- Explained boosted-tree theory and added `xgboost>=3.0,<4.0`; installed XGBoost 3.4.1 in `.venv`. No system Python was used.
- Added `src/models/xgboost_classifier.py` with standard, class-weighted, and regularized CPU histogram classifiers, fold-contained Type encoding, five-fold training OOF probabilities, F1 threshold selection, fold diagnostics, validation-fold permutation importance, final pipelines, and one test evaluation. XGBoost is not scaled; numeric inputs pass through.
- Corrected the weighted OOF procedure so each fold computes `scale_pos_weight` from only its fitting labels. The final weighted pipeline uses the full training-only negative/positive ratio 28.5203. Test labels do not influence fold weights, thresholds, or fitting.
- At threshold 0.5, standard XGBoost achieved test Average Precision 0.8353, precision 0.9057, recall 0.7059, and F1 0.7934 (TN/FP/FN/TP 1927/5/20/48); this was the highest AP among the nine compared variants. Class-weighted XGBoost had recall 0.8676 with 101 false alarms; regularized XGBoost AP was 0.6870.
- Training OOF F1 thresholds: standard 0.270157 (OOF F1 0.7418), weighted 0.847358 (0.7052), regularized 0.314745 (0.6477). On the test set those yielded F1 0.7518, 0.7059, and 0.6853 respectively. These are comparative F1 points, not operational recommendations.
- Fold diagnostics show train-to-validation gaps: standard AP 0.9553 vs. 0.7677; weighted 0.9343 vs. 0.6999; regularized 0.7881 vs. 0.6786. Importance is model reliance evidence, not causal evidence.
- Created and executed `notebooks/09_xgboost_classification.ipynb` (12 code cells), `reports/xgboost_report.md`, five figures (23-27), local model pipelines, and `models/xgboost/manifest.json`; added six XGBoost tests.
- Validation with `.venv`: all 50 project tests passed, notebook cells completed without errors, `pip check` clean, source CSV SHA-256 unchanged, and `git diff --check` clean. Jupyter produced a Windows event-loop/TCP warning but execution succeeded.
- Task 3 is complete for review. No Task 4, commit, or push was started. Historical holdout exposure, synthetic data, and lack of maintenance cost information remain material.

## Phase 2 - Task 4: Comprehensive Model Evaluation & Comparison (Complete for Review)
- Audited Task 1-3 reports, implementations, evaluation/threshold utilities, model manifests, saved pipelines, preprocessing/split artifacts, and tests. Confirmed eight trained configurations (2 Logistic Regression, 3 Random Forest, 3 XGBoost) plus the majority baseline; no expected model was missing.
- Added `src/models/model_comparison.py` to load saved pipelines without fitting, reconstruct and verify the exact seed-42 Phase 1 split, validate each model manifest's schema/source/split, recompute probabilities and metrics, and compare recomputed metrics to existing manifests. Identifiers, target-as-input, and failure-mode indicators remain excluded.
- Evaluated all nine comparison rows on the same 2,000 test samples (1,932 normal / 68 failure). At threshold 0.5, standard XGBoost had the best Average Precision (0.8353) and F1 (0.7934); weighted XGBoost had the highest recall (0.8676; 59 detected failures, 101 false positives); balanced-subsample Random Forest had the highest precision (0.9333; 2 false positives, 40 missed failures). The majority baseline had 0.966 accuracy but detected no failures.
- Reused only the thresholds selected by five-fold stratified OOF training probabilities. Standard XGBoost at 0.270157 yielded test precision 0.7260, recall 0.7794, F1 0.7518, 20 false positives and 15 false negatives; this is an F1 comparison threshold, not an operational optimum. No test-based threshold selection occurred.
- Added 10 comparison charts (figures 28-37): multi-metric, precision/recall, F1, ROC, PR, default and selected-threshold confusion matrices, FP/FN, model-family winners, and descriptive calibration.
- Summarized existing Random Forest/XGBoost training-fold versus validation-fold diagnostics; no new CV fits or model changes were made. Calculated descriptive test Brier/log-loss scores without probability recalibration. Logistic Regression did not retain comparable fold score diagnostics, so none were invented.
- Created and executed `notebooks/10_model_evaluation_comparison.ipynb` (9 code cells) and `reports/model_evaluation_comparison.md`. Added four integration tests in `tests/test_model_comparison.py`.
- Final validation: all 54 project tests passed in `.venv`; `pip check` clean; all nine notebook code cells executed without errors; 10 figures were generated; report metrics match recomputed model outputs and prior manifests; raw CSV hash is unchanged; `git diff --check` clean.
- Provisional candidate is standard XGBoost based on AP and thresholded results; no definitive operational winner is declared because costs, prospective validation, and representative real-machine data are missing. Task 5 has not started.
