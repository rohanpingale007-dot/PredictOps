# PredictOps — Phase 1, Task 4: Feature Engineering

**Status:** Steps A-F complete and submitted for review.
**Dataset:** `data/raw/ai4i2020.csv` (10,000 rows; 339 failures, 9,661 normal)  
**Approved inputs:** `Type` and five sensor measurements, per `src/data/feature_schema.py`.

## Executive Summary

Task 4 is investigating three domain-motivated candidate features: thermal difference, mechanical power, and a torque/wear overstrain proxy. Initial calculations on the raw CSV show distribution shifts between normal and failure rows, but these are descriptive associations and do not prove out-of-sample predictive improvement. The original measurements remain available and are not replaced. No model or train/test split is used in Task 4.

## Step A — Theory and Candidate Investigation

Feature engineering creates a new representation from existing input data. An original sensor reading measures one condition; a derived feature can express a physically meaningful difference or interaction. Examples include elapsed time (`finish − start`) and total purchase value (`quantity × unit price`). A nonlinear transform such as `x²` changes the shape of one variable, while an interaction such as `x₁ × x₂` represents a joint condition.

The mathematics alone does not justify a feature. Domain interpretation, valid units, stable inference-time inputs, numerical behavior, redundancy, and downstream validation all matter. Correlation describes a linear or monotonic association; it does not establish causal effect or incremental predictive value. Highly correlated predictors can make coefficient interpretation unstable, while a redundant feature may still be useful to some model families. Target-derived information is leakage and is excluded.

### Candidate Feature Investigation Table

The descriptive statistics below were recalculated from the raw CSV with the project `.venv`. Target associations are exploratory only.

| Candidate | Formula / inputs | Interpretation and observed signal | Advantages | Risks, redundancy, and decision | Inference-time availability |
|---|---|---|---|---|---|
| `temp_diff_K` | `Process temperature [K] − Air temperature [K]` | Thermal gradient. Mean was `10.022 K` for normal rows and `9.404 K` for failures; Pearson `r` with target was `−0.1117`. | Represents the temperature offset directly; the difference of two Kelvin readings has the same interval value in Celsius. | Correlates with Air temperature (`r = −0.6996`) and Process temperature (`r = −0.2684`). Keep both original temperatures because absolute operating level and gradient describe different information. **Investigate and implement in Step B.** | Yes, if both approved temperature sensors are present before the prediction deadline. |
| `power_W` | `Torque [Nm] × (2π × RPM / 60)` | Rotational mechanical power. Mean was `6,244.55 W` for normal rows and `7,282.82 W` for failures; Pearson `r` with target was `0.1760`. | Combines torque and speed in a domain-grounded quantity, with correct watts when RPM is converted to radians per second. | Highly redundant with Torque (`r = 0.9788`) and correlated with RPM (`r = −0.8056`). Its target correlation is below raw Torque’s reported `0.1913`; higher group means do not guarantee model improvement. **Investigate and implement in Step C.** | Yes, if the approved torque and RPM sensors are available. |
| `overstrain_proxy` | `Torque [Nm] × Tool wear [min]` | Load/wear interaction proxy. Mean was `4,213.84 Nm·min` for normal rows and `7,187.94 Nm·min` for failures; Pearson `r` with target was `0.1904`. | Makes a plausible joint high-load/high-wear regime explicit. | Correlates with Tool wear (`r = 0.8975`) and Torque (`r = 0.3770`). It is not measured stress, has composite units `N·m·min`, and may add little beyond thresholds/interactions a model can learn. **Investigate and implement in Step D as a proxy only.** | Yes, if the approved torque and tool-wear inputs are available. |
| `Type × Tool wear` interaction | Category-specific wear response | EDA reports that failure rates above 200 min differ by Type (`L`: `18.30%`, `M`: `10.58%`, `H`: `10.96%`). | Could represent category-dependent wear thresholds. | Requires categorical encoding or grouped interaction logic; manually encoding it now risks duplicating model handling and overfitting a small failure set. **Defer; investigate with leakage-safe models later.** | Inputs are present, but representation depends on later encoding. |
| Temperature ratio / polynomial terms | e.g. `Process / Air`, squared sensors | No independently justified physical meaning or evidence of added information beyond the gradient and measured sensors. | Could express scale/curvature in some settings. | Temperatures are tightly bounded and positive; a ratio or polynomial would add complexity without a clear decision rule. **Do not implement.** | Mathematically available, but not justified. |

For the three primary candidates, the observed distribution differences have very small Mann–Whitney p-values in this large dataset (`temp_diff_K`: `2.40×10⁻²⁴`; `power_W`: `1.66×10⁻⁵³`; `overstrain_proxy`: `1.34×10⁻³⁷`). These tests describe group separation; they do not measure generalization or prove value after conditioning on the original sensors.

### Step A Decision

Proceed to implement and validate `temp_diff_K`, `power_W`, and `overstrain_proxy` in separate steps. Preserve all original features. No other candidate is justified for implementation at this stage. Failure-mode indicators and the target are never inputs to feature engineering.

## Dataset and Scope Notes

The AI4I dataset is synthetic and has a `3.39%` failure rate. C1–C5 established the raw schema and excluded identifiers and failure-mode indicators. Engineered-feature associations will be reviewed without fitting a model or claiming validated predictive contribution. The raw CSV remains immutable.

## Step B–F Results

### Step B — Thermal Difference (`temp_diff_K`)

`src/features/engineering.py` implements `Process temperature [K] − Air temperature [K]`. The helper accepts the complete approved six-column raw `X`, checks its schema, missingness, numeric finiteness, and physical domains, then returns a copy with the derived column. It rejects the target, identifiers, failure flags, duplicate columns, and unexpected inputs. The input frame is not changed.

On all 10,000 observations, the feature ranged from `7.6 K` to `12.1 K` (mean `10.0006 K`, median `9.8 K`). Normal observations had mean/median `10.0216/9.8 K`; failure observations had `9.4038/9.3 K`. Pearson `r` with the binary target was `−0.11168` and Spearman `ρ` was `−0.10182`; the Mann–Whitney group comparison had `p = 2.40333 × 10⁻²⁴`. This is a modest distributional association, not a performance estimate. The difference is a deterministic linear combination of the two original temperatures, so including all three creates exact linear dependence. Keep the derived feature as a candidate for later model-specific comparison, not an automatic addition to every model.

### Step C — Mechanical Power (`power_W`)

Implemented as `Torque [Nm] × (2π × Rotational speed [rpm] / 60)`. Converting RPM to radians per second makes the result watts. Four selected observations were independently recomputed from `Torque × RPM × π / 30`; all checks matched. The helper returns a new frame and preserves the six raw predictors.

Power ranged from `1,148.44 W` to `10,469.92 W` (mean `6,279.75 W`, median `6,271.03 W`). Normal mean/median were `6,244.55/6,243.05 W`; failure mean/median were `7,282.82/7,611.43 W`. Pearson target `r = 0.17604`, Spearman `ρ = 0.15400`, and Mann–Whitney `p = 1.65540 × 10⁻⁵³`. It is highly correlated with torque (`r = 0.97883`) and correlated with rotational speed (`r = −0.80558`), so it substantially re-expresses existing inputs. Keep as a physically interpretable candidate for later comparison; current analysis does not establish incremental value.

### Step D — Overstrain Proxy (`overstrain_proxy`)

Implemented as `Torque [Nm] × Tool wear [min]`, with units `N·m·min`. The name is explicitly a proxy: it is not measured material stress or a validated physical failure threshold. It is calculated only from approved inference-time sensors.

The proxy ranged from `0` to `16,497` (mean `4,314.66`, median `4,012.95`). Normal mean/median were `4,213.84/3,952.8`; failure mean/median were `7,187.94/7,681.8`. Pearson target `r = 0.19043`, Spearman `ρ = 0.12817`, and Mann–Whitney `p = 1.33625 × 10⁻³⁷`. It correlates with tool wear (`r = 0.89752`) and torque (`r = 0.37704`). Keep it as an interaction candidate, with its proxy limitation and redundancy documented; no claim of predictive gain is made.

### Step E — Engineering Review and Candidate Decisions

The notebook compared feature distributions, target associations, and pairwise correlations, checked values and schema, and plotted distributions/relationships in `reports/figures/10_temp_diff_analysis.png`, `11_power_analysis.png`, `12_overstrain_proxy_analysis.png`, and `13_engineered_feature_correlations.png`. Pairwise Pearson correlations among the three derived features were: temperature difference vs. power `0.0067`, temperature difference vs. proxy `−0.0051`, and power vs. proxy `0.3688`.

| Feature | Decision for later model experiments | Reason / limitation |
|---|---|---|
| `Type` and five original sensors | Retain as the approved baseline inputs | C1–C5 schema; available, unchanged, and no target/flag leakage. |
| `temp_diff_K` | Candidate; compare with and without it | Physically interpretable, but exactly linearly dependent on the two raw temperature inputs. |
| `power_W` | Candidate; compare with and without it | Correct physical units and group shift, but strongly redundant with torque and speed. |
| `overstrain_proxy` | Candidate; compare with and without it | Expresses a torque/wear interaction, but is a proxy and highly correlated with wear. |
| `Type × Tool wear` | Defer | In the subset with wear above 200 minutes, failure rates were L `18.30%` (`88/481`), M `10.58%` (`22/208`), and H `10.96%` (`8/73`). This suggests heterogeneity worth investigating later, but manually encoding it is deferred until categorical preprocessing and leakage-safe validation. |
| Temperature ratios and polynomial terms | Do not add now | No physical decision rule or evidence was established to justify extra complexity. |

The three primary feature group comparisons all had small p-values, partly because the dataset contains 10,000 observations. P-values and univariate correlations do not show whether a feature improves prediction over the original inputs. That requires later, properly controlled model evaluation, which is outside this task.

### Step F — Validation and Readiness

The executed notebook loaded the raw CSV and selected `X, y` through the existing C4 selector. It used the reusable pure-Python helpers; no fitting or learned state is involved. Final engineered `X` has `10,000 × 9` shape: the six approved raw predictors followed by the three derived numeric features. `y` is `Machine failure`, with `9,661` zeroes and `339` ones. Assertions confirmed unique expected columns, no missing values, no non-finite values, no identifiers/target/failure flags in `X`, and unchanged source data. The raw CSV SHA-256 before and after was `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`, matching the C5 recorded hash.

Validation ran with `.venv\Scripts\python.exe`: all 19 unit tests passed (the seven existing C4 schema tests and 12 feature-engineering tests). `pip check` reported no broken requirements. All 10 notebook code cells executed using the project `.venv` kernel (`Python 3 (.venv)`). The tests cover formula calculations, an independent power calculation, schema/order, excluded-column rejection, invalid values and physical domains, no source mutation, and the raw CSV. No encoding, scaling, imputation, data split, feature selection by model performance, or model training was done. `requirements.txt` supports the used pandas, NumPy, SciPy, matplotlib, seaborn, and Jupyter stack in the existing environment.

**Task 4 deliverables:** `notebooks/05_feature_engineering.ipynb`, this report, `src/features/engineering.py`, `src/features/__init__.py`, four figures, and `tests/test_feature_engineering.py`. Task 5 is documented in `reports/ml_dataset_preparation_report.md`. The README roadmap was refreshed during Task 5 to reflect the prepared pipeline and current project structure.

### Knowledge Check — Answers Withheld

1. Why can `temp_diff_K` be useful even though it is determined exactly by two raw temperature columns, and what issue can that create for a linear model?
2. How does the RPM conversion factor make `power_W` have units of watts?
3. Why is `overstrain_proxy` not equivalent to measured stress?
4. What can a very small Mann–Whitney p-value establish here, and what can it not establish?
5. Why is a later with/without model comparison needed before calling any engineered feature beneficial?

The A–F workflow is complete and submitted for review. Stop here pending explicit approval before Task 5.
