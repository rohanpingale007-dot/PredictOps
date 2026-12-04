# PredictOps — Phase 1, Task 2: Exploratory Data Analysis Report

**Notebook:** `notebooks/02_exploratory_data_analysis.ipynb`  
**Figures Directory:** `reports/figures/`  
**Dataset:** `data/raw/ai4i2020.csv` (`10,000` observations, `339` failures / `3.39%`)

---

## 1. Univariate Analysis Findings

| Feature | Mean | Median | Std | Min | Q1 (25%) | Q3 (75%) | IQR | Max | Skewness | Kurtosis | IQR Outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Air temperature [K]` | 300.005 | 300.1 | 2.000 | 295.3 | 298.3 | 301.5 | 3.2 | 304.5 | 0.114 | -0.836 | 0 (0.00%) |
| `Process temperature [K]` | 310.006 | 310.1 | 1.484 | 305.7 | 308.8 | 311.1 | 2.3 | 313.8 | 0.015 | -0.500 | 0 (0.00%) |
| `Rotational speed [rpm]` | 1538.776 | 1503.0 | 179.284 | 1168.0 | 1423.0 | 1612.0 | 189.0 | 2886.0 | **1.993** | **7.393** | **418 (4.18%)** |
| `Torque [Nm]` | 39.987 | 40.1 | 9.969 | 3.8 | 33.2 | 46.8 | 13.6 | 76.6 | -0.010 | -0.013 | 69 (0.69%) |
| `Tool wear [min]` | 107.951 | 108.0 | 63.654 | 0.0 | 53.0 | 162.0 | 109.0 | 253.0 | 0.027 | -1.167 | 0 (0.00%) |

**What the distributions reveal (`01_univariate_distributions.png`):**
- **Temperatures (`Air`, `Process`):** Nearly symmetric (`skew = 0.114`, `0.015`) with negative excess kurtosis (`-0.836`, `-0.500`), reflecting a multi-peaked random-walk / bounded shop-floor ambient cycle with `0` IQR outliers.
- **`Rotational speed [rpm]`:** Strongly right-skewed (`skew = 1.993`, `kurtosis = 7.393`) with **`418` (`4.18%`) upper-tail IQR outliers** extending up to `2886 rpm` (mean `1538.78` vs. median `1503.0`). Crucially, these high-RPM tail points are **valid physical operating extremes**, not sensor errors — many directly correspond to Power Failures (`PWF`).
- **`Torque [Nm]`:** Nearly Gaussian (`skew = -0.010`, `kurtosis = -0.013`) with **`69` (`0.69%`) two-sided IQR outliers** (both very low torque `< 13 Nm` at high RPM and high torque `> 67 Nm` at low RPM).
- **`Tool wear [min]`:** Roughly uniform from `0` to `~200 min` (`kurtosis = -1.167`), then drops sharply above `200 min` because tools fail or get replaced around `200–253 min`.

---

## 2. Target Class Imbalance & Product Type Breakdown

From `02_categorical_and_target_imbalance.png`:
- **Overall Imbalance:** `9,661` Normal (`96.61%`) vs. `339` Failures (`3.39%`), an imbalance ratio of **`28.50 : 1`**.
- **Failure Rate by Product Quality (`Type`):**
  - `L` (Low): `235 / 6,000` -> **`3.92%`** (`3.917%`)
  - `M` (Medium): `83 / 2,997` -> **`2.77%`** (`2.769%`)
  - `H` (High): `21 / 1,003` -> **`2.09%`** (`2.094%`)
  - Low-grade products fail nearly **twice as often** as High-grade products (`3.92%` vs. `2.09%`), driven largely by tighter overstrain tolerances in `L` vs. `M`/`H` (and `L` accounting for 60% of production).
- **Failure Regime Counts:** `HDF` (`106` single-mode; `115` total), `PWF` (`80` single-mode; `95` total), `OSF` (`78` single-mode; `98` total), `TWF` (`43` single-mode; `46` total), `Multi-mode` (`23`), `Unflagged` (`9`).

---

## 3. Bivariate Relationships & Failure Shift (`03_bivariate_sensor_vs_failure.png`)

| Metric | Normal Mean | Failure Mean | Normal Median | Failure Median | Mann-Whitney $p$ |
|---|---:|---:|---:|---:|---:|
| `Air temperature [K]` | 299.974 | 300.886 | 300.00 | 301.60 | `< 0.0001` |
| `Process temperature [K]` | 309.996 | 310.290 | 310.00 | 310.40 | `0.0001` |
| `Rotational speed [rpm]` | 1540.260 | 1496.487 | 1507.00 | 1365.00 | `< 0.0001` |
| `Torque [Nm]` | 39.630 | 50.168 | 39.90 | 53.70 | `< 0.0001` |
| `Tool wear [min]` | 106.694 | 143.782 | 107.00 | 165.00 | `< 0.0001` |
| `temp_diff_K` (`Process - Air`) | 10.022 | 9.404 | 9.80 | 9.30 | `< 0.0001` |
| `power_W` ($\tau \cdot \omega$) | 6244.55 | 7282.82 | 6243.05 | 7611.43 | `< 0.0001` |
| `overstrain_proxy` ($\tau \cdot \text{wear}$) | 4213.84 | 7187.94 | 3952.80 | 7681.80 | `< 0.0001` |

**Key Bivariate Insights:**
1. **Temperature Coupling:** `Air temperature [K]` and `Process temperature [K]` are strongly correlated (**Pearson $r = 0.8761$**, **Spearman $\rho = 0.8642$**). Because Process temp tracks Air temp closely (`~10 K` offset), `temp_diff_K` shrinks as Air temp rises ($r = -0.6996$ between Air temp and `temp_diff_K`). Failures cluster at smaller thermal gradients (median `9.30 K` vs. `9.80 K`).
2. **Speed–Torque Hyperbolic Envelope:** `Rotational speed [rpm]` and `Torque [Nm]` follow a tight inverse curve (**Pearson $r = -0.8750$**, **Spearman $\rho = -0.9165$**) centered around `~6.2 kW` normal mechanical power. Failures occur at **both extremes** of this curve: high torque / low speed (`> 9.0 kW` or high overstrain) AND extreme high speed (`> 2,400 rpm`) / very low torque (`< 3.5 kW`).
3. **Tool Wear Threshold Effect:** Failure rate stays relatively stable from `0` to `200 min` (`2.17%`, `2.33%`, `2.18%`, `2.90%`), then spikes more than **5×** to **`15.49%`** in the `(200, 260]` min bin (`18.30%` for `Type L`, `10.58%` for `Type M`, `10.96%` for `Type H`).

---

## 4. Multivariate Correlations & Physical Failure Regimes

### Linear vs. Monotonic Correlations (`04_correlation_heatmaps.png`)
- Top raw-feature linear correlations with `Machine failure`: `Torque [Nm]` ($r = 0.1913$), `Tool wear [min]` ($r = 0.1054$), `Air temperature [K]` ($r = 0.0826$), `Rotational speed [rpm]` ($r = -0.0442$), `Process temperature [K]` ($r = 0.0359$).
- Notice **`Rotational speed [rpm]`** jumps nearly **4×** in magnitude from Pearson ($r = -0.0442$) to Spearman ($\rho = -0.1672$) because of its right-skewed distribution and non-linear failure boundary.
- Engineered physics proxies (`power_W`: $r = 0.1760$, `temp_diff_K`: $r = -0.1117$) carry stronger single-feature correlation than `Air`/`Process` temperatures individually.

### Distinct Failure Subspaces (`05_failure_mode_regimes.png` & Interactive Plotly `06–08`)
Each physical failure mechanism occupies a distinct region in sensor space:
- **`HDF` (Heat Dissipation Failure):** Mean `Air temp = 302.56 K`, mean `temp_diff_K = 8.24 K`, mean `RPM = 1340.71`. Tightly localized to the high-air-temp + collapsed-thermal-gradient + low-RPM corner.
- **`PWF` (Power Failure):** Two distinct branches — an upper high-power boundary (`> 9.0 kW`, high torque + moderate RPM) and a lower under-power tail (`< 3.5 kW`, extreme RPM up to `2886` with torque `< 15 Nm`), giving `PWF` the highest mean RPM (`1843.24`).
- **`OSF` (Overstrain Failure):** High `Torque` (`mean = 56.88 Nm`) × high `Tool wear` (`mean = 208.22 min`), yielding `overstrain_proxy = 11,794.24` vs. `4,213.84` normal.
- **`TWF` (Tool Wear Failure):** High `Tool wear` (`mean = 216.00 min`) across moderate torque (`mean = 36.23 Nm`).
- **`Multi-mode`:** Extreme stress combinations (`mean Torque = 64.64 Nm`, `mean Tool wear = 192.09 min`, `mean power_W = 9002.83 W`, `overstrain_proxy = 12,316.55`).
- **`Unflagged` (9 rows):** Scattered near normal ranges (`mean power_W = 6453.39 W`), representing rare/stochastic events (one of which overlaps `RNF == 1`).

---

## 5. Implications for Predictive Maintenance Modeling (Tasks 3–5 & Phase 2)

1. **Do NOT Clip/Remove IQR Outliers in Task 3:** The `418` high-RPM outliers and `69` Torque outliers are **physically valid operating extremes** that directly contain `PWF` and `OSF` failures. Removing or winsorizing them would blind the model to critical failure regimes.
2. **High-Value Physics Features to Engineer in Task 4:**
   - `temp_diff_K = Process temperature [K] - Air temperature [K]` (captures `HDF`)
   - `power_W = Torque [Nm] * (2 * pi * Rotational speed [rpm] / 60)` (captures `PWF` non-linear upper & lower bounds)
   - `overstrain_proxy = Torque [Nm] * Tool wear [min]` (captures `OSF` interaction)
3. **Why Non-Linear Models Should Outperform Raw Linear Logistic Regression:** Because `PWF` fails at *both* tails of the Speed–Torque/Power curve (a U-shaped / two-sided threshold) and `HDF`/`OSF` depend on interaction thresholds (`temp_diff_K`, `Torque * Tool wear`), a linear model on raw features alone cannot separate these boundaries without engineered physics features or tree-based splits (Random Forest, XGBoost).
4. **Evaluation & Sampling Strategy:** With `3.39%` positives and distinct failure-rate strata across `Type` (`L`: 3.92%, `M`: 2.77%, `H`: 2.09%), Task 5 must use **stratified splitting** and Phase 2 must evaluate **PR-AUC, Recall, Precision, F1, ROC-AUC**, and cost-based threshold optimization.

---

## 6. Saved Artifacts in `reports/figures/`
- `01_univariate_distributions.png` — Sensor histograms, KDEs, and boxplots
- `02_categorical_and_target_imbalance.png` — Class imbalance, failure rate by `Type`, and failure-mode counts
- `03_bivariate_sensor_vs_failure.png` — Temperature coupling, speed-torque envelope, wear-bin failure escalation, and failure boxplots
- `04_correlation_heatmaps.png` — Side-by-side Pearson and Spearman correlation matrices
- `05_failure_mode_regimes.png` — Failure-mode separation in physical subspaces and `Type × Tool wear` failure rate heatmap
- `06_interactive_speed_torque_wear_3d.html` — Interactive Plotly 3D operating envelope
- `07_interactive_thermal_vs_power.html` — Interactive Plotly Mechanical Power vs. Thermal Gradient scatter
- `08_interactive_failure_rate_by_type_wear.html` — Interactive Plotly failure rate by `Type` and `Tool wear` bin
