# PredictOps — Phase 1, Task 1: Data Inspection Report

**Dataset:** AI4I 2020 Predictive Maintenance Dataset (`data/raw/ai4i2020.csv`)  
**Source:** UCI Machine Learning Repository (ID: 601)  
**Notebook:** `notebooks/01_data_inspection.ipynb`

---

## 1. Workspace & Dataset Verification

- **Project Structure Verified:** `data/raw/`, `models/`, `notebooks/`, `src/`, `tests/`, `requirements.txt`, and `PROJECT_PROGRESS.md` are present under `d:\Game\predictops`.
- **Dataset File:** `data/raw/ai4i2020.csv` (`509.81 KB`)
- **Dimensions:** `10,000` observations × `14` columns (`1,963.02 KB` in-memory footprint in Pandas)

---

## 2. Schema & Data Quality Summary

- **Missing Values:** `0` missing values across all `14` columns (`10,000` non-null entries each).
- **Duplicate Records:**
  - Exact full-row duplicates: `0`
  - Duplicate operational sensor vectors (`Type` + 5 physical sensors): `0`
- **Identifier Integrity:**
  - `UDI`: `10,000 / 10,000` unique integers (`1` to `10,000`), strictly monotonically increasing.
  - `Product ID`: `10,000 / 10,000` unique strings. Its first character (`L`, `M`, or `H`) matches `Type` for `100%` of records (`numeric suffix` ranges from `14860` to `57174`).

### Column Inventory & Data Types

| # | Column | Dtype | Unique Values | Role | Modeling Action (Deferred to Task 3) |
|---|---|---|---:|---|---|
| 1 | `UDI` | `int64` | 10,000 | Sequential Identifier | Exclude from `X` (sequence/order leakage risk, non-physical) |
| 2 | `Product ID` | `object` | 10,000 | Unit Identifier | Exclude from `X` (high-cardinality ID; prefix duplicates `Type`) |
| 3 | `Type` | `object` | 3 | Categorical Feature (`L`, `M`, `H`) | Keep & encode (`L`: 6,000 / 60.00%, `M`: 2,997 / 29.97%, `H`: 1,003 / 10.03%) |
| 4 | `Air temperature [K]` | `float64` | 93 | Numerical Sensor Feature | Keep |
| 5 | `Process temperature [K]` | `float64` | 82 | Numerical Sensor Feature | Keep |
| 6 | `Rotational speed [rpm]` | `int64` | 941 | Numerical Sensor Feature | Keep |
| 7 | `Torque [Nm]` | `float64` | 577 | Numerical Sensor Feature | Keep |
| 8 | `Tool wear [min]` | `int64` | 246 | Numerical Sensor Feature | Keep |
| 9 | `Machine failure` | `int64` | 2 | **Binary Target (`y`)** | Prediction target (`0` or `1`) |
| 10 | `TWF` | `int64` | 2 | Failure-Mode Label | **Exclude from `X`** (post-hoc target leakage) |
| 11 | `HDF` | `int64` | 2 | Failure-Mode Label | **Exclude from `X`** (post-hoc target leakage) |
| 12 | `PWF` | `int64` | 2 | Failure-Mode Label | **Exclude from `X`** (post-hoc target leakage) |
| 13 | `OSF` | `int64` | 2 | Failure-Mode Label | **Exclude from `X`** (post-hoc target leakage) |
| 14 | `RNF` | `int64` | 2 | Failure-Mode Label | **Exclude from `X`** (post-hoc outcome label) |

---

## 3. Statistical Summary of Sensor Features

| Feature | Mean | Std | Min | 25% | Median (50%) | 75% | Max | IQR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Air temperature [K]` | 300.005 | 2.000 | 295.3 | 298.30 | 300.1 | 301.50 | 304.5 | 3.2 |
| `Process temperature [K]` | 310.006 | 1.484 | 305.7 | 308.80 | 310.1 | 311.10 | 313.8 | 2.3 |
| `Rotational speed [rpm]` | 1538.776 | 179.284 | 1168.0 | 1423.00 | 1503.0 | 1612.00 | 2886.0 | 189.0 |
| `Torque [Nm]` | 39.987 | 9.969 | 3.8 | 33.20 | 40.1 | 46.80 | 76.6 | 13.6 |
| `Tool wear [min]` | 107.951 | 63.654 | 0.0 | 53.00 | 108.0 | 162.00 | 253.0 | 109.0 |

**Initial Domain Observations:**
- All physical values lie in plausible ranges (ambient ~22.15–31.35 °C, process ~32.55–40.65 °C, positive RPM and torque, non-negative tool wear).
- `Rotational speed [rpm]` shows noticeable right-tail stretch (`75% = 1612`, `max = 2886`), and `Torque [Nm]` ranges down to `3.8 Nm` and up to `76.6 Nm` — worth examining against failure regimes in Task 2.
- `Tool wear [min]` exhibits `119` negative step resets (`diff < 0`) across `UDI`, confirming sequential tool-life cycles even though linear correlation with `UDI` is near zero (`-0.0107`).

---

## 4. Target Distribution & Class Imbalance

| `Machine failure` | Count | Proportion |
|---|---:|---:|
| `0` (Normal) | 9,661 | 96.61% |
| `1` (Failure) | 339 | 3.39% |

- **Imbalance Ratio:** `28.50 : 1` (non-failure : failure).
- **Modeling Consequence:** A naive majority-class classifier achieves `96.61%` accuracy with `0%` recall on failures. Downstream evaluation must prioritize **PR-AUC**, **Recall**, **Precision**, **F1-score**, **ROC-AUC**, and cost-optimized thresholding rather than accuracy.

---

## 5. Failure-Mode & Data Leakage Audit

| Failure Mode | Positive Count | % of Dataset | When `Machine failure == 1` | When `Machine failure == 0` |
|---|---:|---:|---:|---:|
| `TWF` (Tool Wear Failure) | 46 | 0.46% | 46 | 0 |
| `HDF` (Heat Dissipation Failure) | 115 | 1.15% | 115 | 0 |
| `PWF` (Power Failure) | 95 | 0.95% | 95 | 0 |
| `OSF` (Overstrain Failure) | 98 | 0.98% | 98 | 0 |
| `RNF` (Random Failure) | 19 | 0.19% | 1 | 18 |

**Critical Integrity & Leakage Findings:**
1. **Deterministic Target Leakage (`TWF`, `HDF`, `PWF`, `OSF`):** Whenever any of these four flags equals `1`, `Machine failure` is `1` (`0` exceptions). Moreover, these flags represent post-failure root causes that do not exist at inference time.
2. **Simultaneous Failure Modes:** `24` rows trigger more than one failure mode simultaneously (the sum of `TWF + HDF + PWF + OSF` positives is `354` across `330` unique failure rows).
3. **`RNF` Decoupling & Unexplained Failures:**
   - `18` of `19` rows with `RNF == 1` have `Machine failure == 0`.
   - `9` rows have `Machine failure == 1` with **all five** failure-mode flags equal to `0`.
   - Therefore, `Machine failure` cannot simply be discarded or re-derived from the flags, and all 5 flags must be excluded from `X` (and optionally preserved separately only for error analysis in EDA/Phase 2).
