# PredictOps — Phase 1, Task 3 (Step A): Data Quality Audit Report

**Dataset Audited:** `data/raw/ai4i2020.csv` (`10,000` observations × `14` columns)  
**Prerequisite Check:** Verified Task 1 (`notebooks/01_data_inspection.ipynb`, `reports/data_inspection.md`), Task 2 (`notebooks/02_exploratory_data_analysis.ipynb`, `reports/eda_report.md`, `reports/figures/`), and confirmed no prior preprocessing modules existed in `src/` or `tests/`.

---

## 1. Missing Values Audit

| Check | Result |
|---|---|
| Standard `NaN` / null counts across all 14 columns | `0` (`0.00%`) |
| Infinite values (`+inf`, `-inf`) across all 12 numeric columns | `0` |
| Disguised missing strings (`""`, `"NA"`, `"N/A"`, `"null"`, `"None"`, `"nan"`, `"?"`) in `Product ID` and `Type` | `0` |

**Decision:** No training rows need to be dropped and no historical imputation is required on the raw dataset. However, because live production sensor streams (Phase 5 FastAPI / Phase 6 Streamlit) *can* send missing or null payloads, our reusable `sklearn` preprocessing pipeline (`src/preprocessing.py`, Step E/Pipeline step) will include defensive `SimpleImputer` safeguards (median for numerical sensors, most-frequent for `Type`) learned strictly on training data so unseen inference edge cases are handled safely without corrupting the clean historical data.

---

## 2. Duplicate Records Audit

| Check | Duplicate Count |
|---|---:|
| Exact full-row duplicates (all 14 columns) | `0` |
| Duplicate `UDI` identifiers | `0` (`10,000` unique) |
| Duplicate `Product ID` identifiers | `0` (`10,000` unique) |
| Duplicate `(Type + 5 sensor readings)` feature vectors | `0` |
| Duplicate `(5 sensor readings only)` vectors | `0` |

**Decision:** `0` duplicate records exist at any granularity; no deduplication row-removal is warranted.

---

## 3. Invalid Values & Physical Domain Invariants Audit

| Domain / Integrity Check | Violations Found | Observed Valid Range / Set |
|---|---:|---|
| `UDI <= 0` | `0` | `[1, 10000]` |
| `Air temperature [K] <= 0` or outside `[270, 340] K` | `0` | `[295.3, 304.5] K` (~22.15–31.35 °C) |
| `Process temperature [K] <= 0` or outside `[270, 360] K` | `0` | `[305.7, 313.8] K` (~32.55–40.65 °C) |
| `Process temperature [K] <= Air temperature [K]` ($\Delta T \le 0$) | `0` | $\Delta T \in [7.60, 12.10]\text{ K}$ |
| `Rotational speed [rpm] <= 0` | `0` | `[1168, 2886] rpm` |
| `Torque [Nm] <= 0` | `0` | `[3.8, 76.6] Nm` |
| `Tool wear [min] < 0` | `0` | `[0, 253] min` |
| `Type` outside `{'L', 'M', 'H'}` | `0` | `{'L', 'M', 'H'}` |
| `Product ID` regex mismatch (`^[LMH]\d+$`) | `0` | 100% compliant |
| `Product ID` prefix mismatch vs. `Type` | `0` | 100% consistent |
| `Machine failure` outside `{0, 1}` | `0` | `{0, 1}` |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` outside `{0, 1}` | `0` each | `{0, 1}` |

**Decision:** All `10,000` records satisfy physical and domain invariants; zero records should be deleted for invalid values. (Note: statistical tail points in `Rotational speed [rpm]` and `Torque [Nm]` will be investigated specifically in **Step B — Outlier Investigation**.)

---

## 4. Data Types Audit

| Semantic Group | Columns | Observed Dtype | Assessment |
|---|---|---|---|
| Identifiers | `UDI` | `int64` | Valid identifier (to exclude from `X` in Step C) |
| Identifiers | `Product ID` | `object` | Valid identifier (to exclude from `X` in Step C) |
| Categorical Input | `Type` | `object` | Valid nominal/ordinal quality grade (`L`, `M`, `H`; to encode in Step D) |
| Continuous Numerical Sensors | `Air temperature [K]`, `Process temperature [K]`, `Torque [Nm]` | `float64` | Appropriate floating-point precision |
| Discrete Numerical Sensors | `Rotational speed [rpm]`, `Tool wear [min]` | `int64` | Appropriate integer representation (cast to float during scaling if needed) |
| Target Variable | `Machine failure` | `int64` | Valid binary target `{0, 1}` |
| Failure-Mode Labels | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | `int64` | Valid binary indicators (to exclude from `X` due to target leakage in Step C) |

**Decision:** No dtype coercion errors exist in the raw CSV. `0` rows modified or dropped in Step A.

---

## 5. Outlier Investigation (Step B)

We evaluated every numerical sensor feature using both the **non-parametric IQR rule** ($\text{IQR} = Q_3 - Q_1$, fences $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$) and the **parametric Z-score rule** ($|z| = |(x - \mu)/\sigma| > 3.0$), then compared failure rates inside vs. outside the IQR fences (`reports/figures/09_outlier_failure_analysis.png`).

| Feature | Skew | IQR Bounds | IQR Outliers (`n`, `%`) | `\|Z\| > 3` (`n`, `%`) | Failure Rate Inside Fences | Failure Rate Outside Fences | Decision |
|---|---:|---|---|---:|---:|---:|---|
| `Air temperature [K]` | `0.114` | `[293.50, 306.30]` | `0` (`0.00%`) | `0` (`0.00%`) | `339 / 10,000` (`3.39%`) | N/A | **Retain all** |
| `Process temperature [K]` | `0.015` | `[305.35, 314.55]` | `0` (`0.00%`) | `0` (`0.00%`) | `339 / 10,000` (`3.39%`) | N/A | **Retain all** |
| `Rotational speed [rpm]` | `1.993` | `[1139.50, 1895.50]` | `418` (`4.18%`, all high) | `164` (`1.64%`) | `304 / 9,582` (`3.17%`) | **`35 / 418` (`8.37%`)** | **Retain all** (no clipping) |
| `Torque [Nm]` | `-0.010` | `[12.80, 67.20]` | `69` (`0.69%`: `28` low, `41` high) | `25` (`0.25%`) | `277 / 9,931` (`2.79%`) | **`62 / 69` (`89.86%`)** | **Retain all** (no clipping) |
| `Tool wear [min]` | `0.027` | `[-110.50, 325.50]` | `0` (`0.00%`) | `0` (`0.00%`) | `339 / 10,000` (`3.39%`) | N/A | **Retain all** |

### Per-Feature Findings & Reasoning
1. **`Air temperature [K]`, `Process temperature [K]`, `Tool wear [min]`:** Zero statistical outliers under both IQR and $|Z| > 3.0$.
2. **`Rotational speed [rpm]`:** Strongly right-skewed (`skew = 1.993`). IQR flags `418` upper-tail points (`> 1895.5 rpm`) while $|Z| > 3.0$ flags `164` because $\sigma = 179.28$ is inflated by the right tail. Crucially, the failure rate in this high-RPM tail is **`8.37%`** (`35/418`, including `31` `PWF` and `4` `TWF` failures) vs. `3.17%` inside the fences. These are legitimate overspeed operating regimes.
3. **`Torque [Nm]`:** Nearly symmetric (`skew = -0.010`), with `69` IQR outliers (`28` `< 12.8 Nm`, `41` `> 67.2 Nm`). Strikingly, **`62` of those `69` outlier rows (`89.86%`) are machine failures** (`25/28` = `89.29%` in the low tail, `37/41` = `90.24%` in the high tail; comprising `59` `PWF`, `9` `OSF`, and `3` `HDF` instances). Removing or winsorizing `Torque [Nm]` outliers would erase **`18.3%` (`62/339`)** of all failures in the dataset.
4. **Global Outlier Decision:** **Retain 100% of observations without removal or winsorization.** Preserve tail magnitudes for linear/tree models; handle scale differences via training-only standardization in the model-specific pipeline (Step E) rather than distorting physical sensor extremes.

---

## 6. Feature and Column Investigation — Step C1: Column Roles & Approved Predictor Schema

This step defines raw column roles for predicting `Machine failure` from machine type and sensor readings available at prediction time.

| Column(s) | Evidence | C1 disposition |
|---|---|---|
| `UDI` | Unique row identifier (`10,000` unique values), strictly increasing in file order. | Exclude from predictors; it identifies/orders records rather than measuring machine condition. |
| `Product ID` | Unique product identifier (`10,000` unique values); first character matches `Type` for all rows. | Exclude; it is high-cardinality and embeds the already represented product type. |
| `Type` | Three categories: `L`, `M`, `H`. | Approved categorical predictor. |
| `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` | Five operating-condition measurements. | Approved numerical predictors; retain valid statistical outliers per Step B. |
| `Machine failure` | Binary outcome (`9,661` zero; `339` one). | Target `y`; never include in `X`. |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Binary failure-mode indicators associated with failure outcomes. | Exclude from predictors because they describe failure outcomes and leak information into a pre-failure prediction task. |

**Approved raw predictor schema (`X`):** `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.

**Target (`y`):** `Machine failure`.

**Excluded columns:** `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.

This is a schema decision only. Encoding, transformations, data splitting, and modeling are outside C1.

---

## 7. Feature and Column Investigation — Step C2: Identifier Investigation

The identifier check was performed against all `10,000` rows in `data/raw/ai4i2020.csv`.

### `UDI`

- `10,000` distinct values, exactly the integer range `1`–`10,000`; every value appears once.
- Rows are already in strictly increasing `UDI` order. This establishes dataset row order, but the field has no documented timestamp or machine-condition meaning.
- As a descriptive check, failure rates across consecutive `UDI` quartiles (`2,500` rows each) were `2.56%`, `6.84%`, `1.96%`, and `2.20%`; Pearson correlation with `Machine failure` was `-0.0229`. The non-monotonic block variation is consistent with a possible ordering or generation artifact and does not establish a stable inference-time signal.
- **Inference decision:** Exclude `UDI` from predictors. A row number is not an operational sensor or stable property of a future machine observation; using it could let a model exploit dataset ordering that will not transfer to deployment.

### `Product ID`

- `10,000` distinct values across `10,000` rows.
- All values match the structure `^[LMH][0-9]+$`; the leading letter matches `Type` in all `10,000` rows.
- Numeric suffixes are unique and occupy separate ranges by type: `M` = `14860`–`24859` (`2,997` rows), `H` = `29424`–`39412` (`1,003` rows), and `L` = `47181`–`57174` (`6,000` rows). Within each type, suffixes increase with `UDI` order.
- The prefix directly duplicates `Type`; the disjoint suffix ranges also encode the type group and follow row assignment order. No independent operational meaning or stable future-ID-to-failure relationship is documented.
- **Inference decision:** Exclude `Product ID` from predictors. `Type` is already available explicitly; the remaining identifier sequence has no justified, transferable predictive role at inference time.

**C2 conclusion:** Neither identifier is approved as a predictor. Keep `UDI` and `Product ID` only for record identification, traceability, or analysis joins. The approved predictor schema from C1 remains unchanged.

---

## 8. Supplementary Analysis (Outside Steps C1–C5): Predictor Relevance & Redundancy Review

This useful supplementary review uses the completed EDA evidence in `reports/eda_report.md`; it does not repeat the underlying plots or statistical tests. It is recorded separately and is not part of Step C2 or a completion claim for Steps C1–C5.

| Approved predictor | Evidence from EDA | Supplementary recommendation |
|---|---|---|
| `Type` | Failure rate differs by category (`L`: `3.92%`, `M`: `2.77%`, `H`: `2.09%`). | Retain as categorical. The ordered labels do not establish equal numeric spacing, so do not treat the raw letters as numeric measurements. |
| `Air temperature [K]` | Failure and normal means differ (`300.886 K` vs. `299.974 K`); Pearson correlation with target is `0.0826`. | Retain; its signal is modest alone and participates in thermal relationships. |
| `Process temperature [K]` | Failure and normal means differ (`310.290 K` vs. `309.996 K`); Pearson correlation with target is `0.0359`. | Retain; its relationship to air temperature and the thermal gradient is informative. |
| `Rotational speed [rpm]` | Pearson target correlation is only `-0.0442`, while Spearman is `-0.1672`; failures occupy both high-speed/low-torque and other power-regime extremes. | Retain; a simple linear correlation understates its nonlinear and interaction-dependent signal. |
| `Torque [Nm]` | Highest raw-feature Pearson target correlation (`0.1913`); failure mean `50.168 Nm` vs. normal `39.630 Nm`; outlier investigation found strong failure concentration in both tails. | Retain; it carries direct signal and combines with speed and wear. |
| `Tool wear [min]` | Failure mean `143.782 min` vs. normal `106.694 min`; EDA found a marked increase in failure rate above `200 min`. | Retain; threshold behavior can be lost in a single linear association. |

### Supplementary Redundancy and Feature Engineering Notes

- `Air temperature [K]` and `Process temperature [K]` are strongly associated (Pearson `r = 0.8761`). Keep both raw measurements: their difference is also related to thermal failure behavior, so dropping either would discard information needed to represent the gradient.
- `Rotational speed [rpm]` and `Torque [Nm]` are strongly inversely associated (Pearson `r = -0.8750`; Spearman `rho = -0.9165`) but jointly describe distinct operating regimes. Keep both; their nonlinear envelope separates power-failure patterns and high-torque overstrain.
- This supplementary review recommends removing none of the C1-approved raw predictors; the six-column C1 schema remains the baseline input set.
- EDA suggested `temp_diff_K`, `power_W`, and `overstrain_proxy` as candidate derived features. Record these for the later feature-engineering step; do not add them to the raw C1 schema in this supplementary analysis.

**Supplementary recommendation:** retain all six approved raw predictors for downstream preprocessing. Treat `Type` as categorical, preserve the five sensor measurements, and revisit derived interactions during feature engineering. These associations are exploratory and do not establish causation or guarantee predictive value in later validation.

