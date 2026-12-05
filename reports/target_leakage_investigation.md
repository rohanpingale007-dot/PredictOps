# PredictOps — Phase 1, Task 3, Step C3: Target Leakage Investigation

**Dataset:** `data/raw/ai4i2020.csv`  
**Notebook:** `notebooks/03_target_leakage_investigation.ipynb`  
**Rows:** `10,000`  
**Target:** `Machine failure` (`9,661` normal; `339` failures)

## 1. Theory: Target Leakage and Prediction Time

Target leakage occurs when a model receives information that would not legitimately be available at the time its prediction is required, or that directly records the outcome. A leaked feature can make retrospective validation appear unusually strong: the model can read an outcome or consequence instead of learning patterns that precede failure. Those scores would not describe how well the model can predict an event in real use.

Retrospective analysis may examine failure causes after an event. A real-time prediction must use information available before the event or before the operational decision deadline. Association with the target is not proof of availability at prediction time. This dataset supplies failure-mode flags but no event timestamps, flag-generation sequence, or production data contract showing when those flags become available.

## 2. Per-Flag Counts and Target Association

The first percentage pair below uses the positive observations for that flag as its denominator. The final two columns instead use all rows in each target class as denominators. This distinguishes the share of flagged rows associated with each target from the prevalence of each flag within a target class.

| Flag | Positive | Negative | Flag positive with failure = 1 (n, % of flag positives) | Flag positive with failure = 0 (n, % of flag positives) | Flag prevalence among failures | Flag prevalence among normal rows | Exclusive to failure? |
|---|---:|---:|---:|---:|---:|---:|---|
| `TWF` | 46 | 9,954 | 46 (100.00%) | 0 (0.00%) | 46/339 (13.57%) | 0/9,661 (0.000%) | Yes |
| `HDF` | 115 | 9,885 | 115 (100.00%) | 0 (0.00%) | 115/339 (33.92%) | 0/9,661 (0.000%) | Yes |
| `PWF` | 95 | 9,905 | 95 (100.00%) | 0 (0.00%) | 95/339 (28.02%) | 0/9,661 (0.000%) | Yes |
| `OSF` | 98 | 9,902 | 98 (100.00%) | 0 (0.00%) | 98/339 (28.91%) | 0/9,661 (0.000%) | Yes |
| `RNF` | 19 | 9,981 | 1 (5.26%) | 18 (94.74%) | 1/339 (0.29%) | 18/9,661 (0.186%) | **No — 18 normal-row exceptions** |

For this file, each positive `TWF`, `HDF`, `PWF`, or `OSF` flag occurs only when `Machine failure = 1`. `RNF` is different: 18 of its 19 positive rows have `Machine failure = 0`; only one is a failure. These are empirical associations in this dataset, not evidence that any flag is known before a real-time prediction.

## 3. Flag Combinations and Exceptions

| Number of active flags on a row | Rows |
|---:|---:|
| 0 | 9,652 |
| 1 | 324 |
| 2 | 23 |
| 3 | 1 |

| Target class | Rows | No flags | One or more flags | Multiple flags |
|---|---:|---:|---:|---:|
| `Machine failure = 1` | 339 | **9** | 330 | **24** |
| `Machine failure = 0` | 9,661 | 9,643 | **18** | 0 |

Observed nonempty flag combinations (counts are rows):

| Active flags | Rows |
|---|---:|
| `TWF` only | 42 |
| `HDF` only | 106 |
| `PWF` only | 80 |
| `OSF` only | 78 |
| `RNF` only | 18 |
| `HDF` + `OSF` | 6 |
| `HDF` + `PWF` | 3 |
| `PWF` + `OSF` | 11 |
| `TWF` + `OSF` | 2 |
| `TWF` + `RNF` | 1 |
| `TWF` + `PWF` + `OSF` | 1 |

All 24 multiple-flag rows are failures (23 rows have two flags and one row has three). The 18 normal rows with flags are `RNF`-only. Nine failures have no positive failure-mode flag, so the flags do not fully account for the target either.

## 4. Inference-Time Availability Assessment

| Flag | Association observed in this dataset | Does the dataset establish availability before prediction? | C3 treatment |
|---|---|---|---|
| `TWF` | All 46 positives coincide with failure. | No. It is a failure-mode label; no timing or production emission contract is supplied. | Exclude from `X`. |
| `HDF` | All 115 positives coincide with failure. | No. It is a failure-mode label; no timing or production emission contract is supplied. | Exclude from `X`. |
| `PWF` | All 95 positives coincide with failure. | No. It is a failure-mode label; no timing or production emission contract is supplied. | Exclude from `X`. |
| `OSF` | All 98 positives coincide with failure. | No. It is a failure-mode label; no timing or production emission contract is supplied. | Exclude from `X`. |
| `RNF` | 1 positive coincides with failure; 18 coincide with normal rows. | No. The dataset does not document when this label is assigned or made available. | Exclude from `X`. |

The perfect retrospective association of four flags makes them especially risky: a model could appear to identify failures by reading the failure-mode label. Even if a flag is recorded somewhere in a production workflow, it is usable for prediction only if its value is genuinely available by the intended prediction deadline and is not generated from the outcome. This CSV alone does not establish that condition for any of the five flags.

## 5. Feature-Selection Decision

| Role | Columns | C3 decision |
|---|---|---|
| Provisional predictors (`X`) | `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` | Retain provisionally, per C1. |
| Identifiers | `UDI`, `Product ID` | Exclude from `X`; retain only for record identification/traceability. |
| Failure-mode indicators | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Exclude from `X` due to outcome association and unestablished inference-time availability. |
| Target (`y`) | `Machine failure` | Keep as the prediction target; do not include in `X`. |

No predictor transformations or model fitting were performed. This preserves the prior C1 and C2 decisions and completes only the C3 investigation.

## 6. Feature-Matrix Validation

The notebook constructed a raw `X` matrix directly from the six approved C1 inputs and `y` from `Machine failure`, then executed assertions against the raw CSV:

- `X` shape: `(10,000, 6)`; `y` length: `10,000`.
- `X` contains exactly `Type` and the five sensor measurements.
- Intersection of `X` columns with the five failure-mode flags: empty.
- `UDI` and `Product ID` are absent from `X`.
- `Machine failure` is absent from `X` and remains `y` (`9,661` zeros; `339` ones).
- All schema and leakage assertions passed.

## 7. Knowledge Check

1. Among positive `RNF` rows, what percentage has `Machine failure = 0`, and why does that matter for a claim of exclusivity?
2. If `TWF` perfectly identifies failures in this CSV, why is it still excluded from a pre-failure model?
3. What evidence would you require before treating a failure-mode flag as available at prediction time?
4. Which columns belong in the provisional `X`, and which column is `y`?

Answers are intentionally omitted for review.
