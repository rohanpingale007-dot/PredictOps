# PredictOps — Phase 1, Task 3, Step C4: Approved Feature Schema

**Status:** C4 implemented and validated; C5 remains pending.  
**Implementation:** `src/data/feature_schema.py`  
**Tests:** `tests/test_feature_schema.py`

## 1. Evidence Reviewed

The approved schema follows the existing work and was cross-checked against the raw CSV:

- **C1 column classification** in `reports/data_quality_audit.md` identifies `Type` and the five sensor readings as candidate inputs, `Machine failure` as the target, and IDs/failure-mode indicators as non-predictors.
- **C2 identifier investigation** in that report verifies unique sequential `UDI` values, unique `Product ID` values, and that the Product ID prefix matches `Type`. The ID suffix also follows assignment order within disjoint type ranges. Neither ID has an established, transferable inference-time role.
- **C3 target leakage investigation** in `reports/target_leakage_investigation.md` finds that TWF/HDF/PWF/OSF positives occur only on failure rows in this CSV, while RNF has exceptions. It also establishes that the dataset does not document inference-time availability for any of the five flags.
- `reports/data_inspection.md` and `reports/eda_report.md` support the column types and exploratory context. The EDA discussion of possible derived features is supplementary and does not alter the C4 raw input schema.
- The raw CSV has the expected 14 columns. C4 tests also apply the selector to the 10,000-row CSV.

## 2. Final C4 Schema

| Role | Columns | Decision and reason |
|---|---|---|
| Predictors (`X`) | `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` | Approved raw inputs. Keep the five measurements as recorded; no transformation is performed here. |
| Target (`y`) | `Machine failure` | The outcome to predict. It must never be included among model inputs. |
| Excluded identifiers | `UDI`, `Product ID` | `UDI` is a row-order identifier. `Product ID` is unique and encodes `Type` in its prefix and suffix ranges. Neither has a documented stable machine-condition meaning at prediction time. |
| Excluded failure-mode indicators | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | These are outcome-associated failure labels, and the dataset does not establish that they are available before the prediction deadline. |

### Why retain `Type` as categorical?

The dataset defines three product categories, `L`, `M`, and `H`. They are labels, not numerical measurements with known equal spacing. Retain the field as a categorical input; encoding is outside C4.

### Why exclude identifiers?

Unique IDs can help locate records, but uniqueness does not provide a repeatable relationship to machine condition. `UDI` follows dataset row order, and `Product ID` is unique with category/order structure. A model could learn ordering or identifier artifacts that do not generalize to newly observed machines. Keep these fields available for traceability, outside `X`.

### Why exclude failure-mode indicators?

Four flags (`TWF`, `HDF`, `PWF`, `OSF`) are perfectly associated with failure positives in this dataset; `RNF` has both normal and failure rows. These retrospective associations do not establish pre-failure availability. Including post-event or outcome-derived fields could let a model read the answer during validation, giving misleadingly strong performance.

### Why keep `Machine failure` only in `y`?

`X` contains the information supplied to a predictor. `y` contains the label used as the prediction objective. Including `Machine failure` in `X` would directly reveal the answer, so the module selects it separately and checks that it is absent from `X`.

## 3. Reusable Module Behavior

`src/data/feature_schema.py` defines `PREDICTOR_COLUMNS`, `TARGET_COLUMN`, `EXCLUDED_COLUMNS` with reasons, and the complete expected raw dataset schema. `select_X_y(df)`:

1. Rejects duplicate column names.
2. Rejects missing columns and unexpected columns; any column order is accepted.
3. Selects predictors in the approved canonical order and selects the target separately.
4. Returns deep copies, leaving the source DataFrame unchanged.
5. Checks that no excluded field or the target entered `X`.

The strict schema check expects the complete raw AI4I frame (all 14 columns). It protects this dataset-to-model boundary from unnoticed schema drift. The module performs no encoding, scaling, imputation, feature engineering, or model fitting.

## 4. Validation Results

Seven `unittest` cases cover canonical selection, reordered input columns, missing columns, unexpected columns, duplicate names, copy/no-mutation behavior, and the actual raw CSV. The raw data check confirmed:

- `X` has shape `(10,000, 6)` and contains exactly the approved predictor columns.
- `y` has `10,000` values: `9,661` zeros and `339` ones.
- `UDI`, `Product ID`, all five failure-mode indicators, and `Machine failure` are absent from `X`.
- The raw input DataFrame remains unchanged.
- All seven tests passed.

## 5. Knowledge Check

1. Why can `Type` be retained while `Product ID` is excluded, even though the Product ID prefix matches Type?
2. If the target is supplied separately as `y`, why must `Machine failure` still be forbidden in `X`?
3. What does the schema validator do when a new column appears in the raw DataFrame, and why is that useful?
4. Why does selecting deep copies matter for preserving the source DataFrame?

Answers are intentionally omitted for review.
