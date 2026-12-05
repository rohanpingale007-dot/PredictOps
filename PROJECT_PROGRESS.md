# PredictOps — Project Progress Log

## Current State
- **Current Phase:** Phase 1 — Data Understanding & EDA
- **Current Task:** Phase 1, Task 4 — Feature Engineering (**Steps A-F complete; awaiting user review/approval before Task 5**)
- **Last Completed Task:** Phase 1, Task 3 — Step C5 Final ML Dataset Validation; Task 4 authorized by the current user request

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
- Review and finalize the dependency list in `requirements.txt` before project setup is documented as complete.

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
- Task 4 A-F is submitted for review. No encoding, scaling, imputation, splitting, or model fitting was done. Task 5 and Phase 2 have not started.
- `README.md` still has older project path/status text; the current progress log is the active roadmap.

## Next Task
- **Phase 1, Task 5:** Await explicit user approval. Do not proceed until approved.
