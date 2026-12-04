# PredictOps — Project Progress Log

## Current State
- **Current Phase:** Phase 1 — Data Understanding & EDA
- **Current Task:** Task 3 — Data Quality, Cleaning & Preprocessing (**Step B Complete** — Awaiting Approval for Step C)
- **Last Completed Task:** Phase 1, Task 3 (Step B — Outlier Investigation)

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
- `reports/data_quality_audit.md` — Appended Section 5 (Step B Outlier Investigation & Decisions).
- `PROJECT_PROGRESS.md` — Updated with Task 3 Step B completion.

---

## Concepts Learned
- Mathematical difference between IQR (`Q3 - Q1`, robust to skewness) and Z-score (`(x - mu)/sigma`, distorted by right skew and outliers).
- Empirical proof of why statistical outliers in industrial sensors are often failure-signal regimes (`PWF` / `OSF`) rather than measurement errors.
- Why winsorization/clipping can destroy predictive boundary separation (`Torque [Nm]` tails carry `89.86%` failure density).

---

## Outstanding Problems / Environment Notes
- Session terminal workspace defaults to `d:\Code\sorry` while project files live in `d:\Game\predictops`.
- `requirements.txt` remains to be populated once Phase 1 dependencies are finalized.

---

## Tests Performed
- Executed Step B IQR & Z-score audit script against `data/raw/ai4i2020.csv` (`Command exited with code 0`) and visually inspected `reports/figures/09_outlier_failure_analysis.png`.

---

## Next Task
- **Phase 1 — Task 3, Step C: Feature and Column Investigation** (pending user approval of Step B):
  - Formally classify identifiers (`UDI`, `Product ID`), approved inputs (`Type` + 5 sensors), target (`Machine failure`), and leakage columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), and define the approved predictor schema.

---

## Decisions Pending User Approval
- Review Step B outlier findings in `reports/data_quality_audit.md` and `reports/figures/09_outlier_failure_analysis.png`, answer the conceptual questions, and approve moving to **Task 3 — Step C (Feature & Column Investigation)**.
