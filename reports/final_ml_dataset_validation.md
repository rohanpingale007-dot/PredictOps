# PredictOps — Phase 1, Task 3, Step C5: Final ML Dataset Validation

**Status:** C5 validation complete and submitted for review.  
**Notebook:** `notebooks/04_final_ml_dataset_validation.ipynb`  
**Schema module:** `src/data/feature_schema.py`  
**Source:** `data/raw/ai4i2020.csv`

## 1. Final Dataset Schema

The raw CSV was loaded and passed to the approved `select_X_y` function. The function selected the following predictors in canonical order:

| Predictor | dtype in `X` | Role |
|---|---|---|
| `Type` | `str` (pandas string dtype) | Categorical input, unencoded |
| `Air temperature [K]` | `float64` | Numeric sensor |
| `Process temperature [K]` | `float64` | Numeric sensor |
| `Rotational speed [rpm]` | `int64` | Numeric sensor |
| `Torque [Nm]` | `float64` | Numeric sensor |
| `Tool wear [min]` | `int64` | Numeric sensor |

`X` has shape `(10,000, 6)`. `y` is the `int64` Series named `Machine failure`, with 10,000 corresponding observations. `Type` remained a categorical string; no encoding or scaling was applied. The sensor columns retain their original numeric dtypes.

## 2. Validation Results

| Check | Result |
|---|---|
| Exact six approved predictors in `X` | Passed |
| `y` contains only `Machine failure` | Passed |
| 10,000 aligned observations in `X` and `y` | Passed |
| Duplicate columns in raw data or `X` | None |
| Missing values in `X` or `y` | 0 |
| Positive/negative infinity in numeric sensors or `y` | 0 |
| `UDI` or `Product ID` in `X` | No |
| `TWF`, `HDF`, `PWF`, `OSF`, or `RNF` in `X` | No |
| `Machine failure` in `X` | No |
| Unexpected columns in model input | None |
| `Type` remains categorical and sensor columns numeric | Passed |

The notebook executes assertions for these checks against the original CSV. It also verifies that selecting and mutating returned `X`/`y` copies leaves the source DataFrame and a separate selection unchanged.

## 3. Target Distribution and Class Imbalance

| `Machine failure` | Meaning | Count | Share |
|---:|---|---:|---:|
| 0 | Normal | 9,661 | 96.61% |
| 1 | Failure | 339 | 3.39% |

The normal-to-failure ratio is `9,661 / 339 = 28.50:1`. A majority-only rule that always predicts normal would achieve `96.61%` accuracy while having `0%` recall for failures. Accuracy alone therefore hides the model’s failure to identify the minority class. Later evaluation should include failure-sensitive measures such as recall, precision, F1, PR-AUC, and a threshold/cost review; evaluation design belongs to the later task.

## 4. Excluded Columns

| Excluded column | Reason |
|---|---|
| `UDI` | Sequential row identifier; not a stable machine-condition input at inference time. |
| `Product ID` | Unique high-cardinality identifier whose structure encodes `Type` and assignment order, without established transferable predictive meaning. |
| `TWF` | Outcome-associated failure-mode indicator; inference-time availability is unestablished. |
| `HDF` | Outcome-associated failure-mode indicator; inference-time availability is unestablished. |
| `PWF` | Outcome-associated failure-mode indicator; inference-time availability is unestablished. |
| `OSF` | Outcome-associated failure-mode indicator; inference-time availability is unestablished. |
| `RNF` | Failure-mode indicator with normal-row exceptions; inference-time availability is unestablished. |
| `Machine failure` from `X` | This is the target (`y`), not a predictor. Including it in `X` would directly reveal the label. |

These decisions match C1–C4: C1 classified the columns, C2 excluded identifiers, C3 investigated flag associations and availability, and C4 encoded the approved schema in a reusable selector. Earlier reports remain intact.

## 5. Source Integrity and Reproducibility

- Raw CSV SHA-256 before validation: `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`.
- Raw CSV SHA-256 after validation: identical.
- Mutating returned `X`/`y` copies did not change the original DataFrame or a separate selector result.
- The C5 notebook was executed with the project `.venv` Jupyter kernel; all validation assertions passed.
- The existing seven feature-schema unit tests were rerun with `.venv\Scripts\python.exe`; all seven passed.
- `.venv` contains the dependencies listed in `requirements.txt`; `pip check` reported no broken requirements. Tests use the standard-library `unittest` runner, so pytest is not required.

No raw file, row, or value was modified. No model was fit, and no split, encoding, scaling, imputation, or feature engineering was performed.

## 6. Ready for ML and Remaining Work

The project now has a validated raw `X`/`y` boundary, a reusable selector, the expected class distribution, and checks for leakage, schema drift, missingness, non-finite numeric values, and source integrity.

- **Task 4:** Decide and implement justified preprocessing and approved feature engineering. Encoding `Type` belongs here; any learned preprocessing should be fit only after the later data split.
- **Task 5:** Create a stratified train/test split and define evaluation for the imbalanced target, including metrics beyond accuracy.

This validation does not begin either task or Phase 2.

## 7. Knowledge Check

1. Why is a 96.61% majority-only accuracy weak evidence of a useful failure predictor?
2. What is the practical difference between the predictor matrix `X` and target `y`?
3. How did the validation demonstrate that selection did not mutate the source data?
4. Why was `Type` kept as text in C5, and when should it be encoded?

Answers are intentionally omitted for review.
