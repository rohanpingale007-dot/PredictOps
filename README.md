# PredictOps — Predictive Maintenance Intelligence System

**Predictive maintenance using machine learning and industrial sensor data.**

PredictOps is a machine learning project focused on identifying potential industrial machine failures using operational sensor measurements. The goal is to develop a predictive intelligence system that can help anticipate equipment failures, reduce unexpected downtime, and support data-driven maintenance decisions.

> **Project status:** Phase 2 — Machine Learning Models (Task 4 complete for review)

---

## 1. Problem Statement

Unexpected equipment failures can cause production interruptions, maintenance expenses, and operational losses.

Traditional maintenance approaches often rely on fixed maintenance schedules or responding after a machine has already failed.

PredictOps aims to explore a data-driven alternative: analysing machine operating conditions and using predictive models to estimate the likelihood of failure before it occurs.

---

## 2. Project Objectives

- Analyse industrial sensor data and identify operational patterns.
- Investigate relationships between sensor measurements and machine failures.
- Prepare a reliable dataset for machine learning.
- Develop and compare machine learning classification models.
- Detect unusual operating conditions using anomaly detection.
- Explain model predictions using explainable AI techniques.
- Build an API and interactive dashboard for presenting predictions.

---

## 3. Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

The dataset contains 10,000 observations and 14 columns describing machine operating conditions and failure information.

### Dataset characteristics

| Attribute | Value |
|---|---:|
| Observations | 10,000 |
| Columns | 14 |
| Normal observations | 9,661 |
| Failure observations | 339 |
| Failure rate | 3.39% |
| Missing values | 0 |
| Duplicate rows | 0 |

### Input features

- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]
- Product Type (L, M, H)

### Target variable

`Machine failure`

A binary target:

- `0` — No machine failure
- `1` — Machine failure

**Important:** Failure-mode indicators such as TWF, HDF, PWF, OSF and RNF are not intended to be used as ordinary prediction inputs. They describe failure outcomes and could introduce target leakage.

### Dataset limitation

The AI4I 2020 dataset is synthetic. Model performance on this dataset should not be interpreted as proof of performance in real industrial environments.

---

## 4. Exploratory Data Analysis — Key Findings

Initial analysis identified several relationships worth investigating further:

- The dataset has a significant class imbalance, with only 3.39% failure observations.
- Rotational speed and torque have a strong negative correlation.
- Failure observations show higher average torque and tool wear.
- Failure rates differ across product types.
- Certain extreme torque and rotational-speed observations are associated with higher failure rates.
- Different failure modes appear to have different operating-condition patterns.

These findings are exploratory observations, not proof of causation or guaranteed predictive performance.

---

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Jupyter Notebook | Exploration and experimentation |
| Matplotlib / Seaborn | Data visualization |
| Plotly | Interactive visualizations |
| Scikit-learn | Train/test preprocessing pipelines and planned machine learning |

The final technology stack may evolve as development progresses.

---

## 6. Project Roadmap

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Data Understanding, EDA and Preprocessing | Complete for review |
| Phase 2 | Machine Learning Models | In progress |
| Phase 3 | Anomaly Detection | Planned |
| Phase 4 | Explainable AI (SHAP) | Planned |
| Phase 5 | Backend Development with FastAPI | Planned |
| Phase 6 | Dashboard and Deployment | Planned |

### Phase 1 — Completed work

- Dataset acquisition and inspection.
- Dataset structure and statistical analysis.
- Exploratory data analysis.
- Sensor relationship analysis.
- Failure-pattern investigation.
- Missing-value and duplicate audit.
- Domain and data-type validation.
- Outlier analysis using IQR and Z-score methods.
- Decision to retain valid observations rather than blindly remove extreme values.
- C1-C5 schema, leakage, identifier, and final dataset validation.
- Task 4 feature-engineering candidates and reproducible Task 5 preprocessing.

**Current progress:** Phase 2, Task 4 (comprehensive model evaluation and comparison) is complete for review. Task 5 awaits explicit approval.

---

## 7. Repository Structure

```text
predictops/
|-- data/
|   |-- raw/ai4i2020.csv
|   `-- processed/
|       |-- train.npz
|       |-- test.npz
|       |-- preprocessor.joblib
|       `-- manifest.json
|-- notebooks/01_data_inspection.ipynb ... 06_ml_dataset_preparation.ipynb
|-- reports/ (inspection, EDA, data quality, schema, feature engineering, preparation)
|   `-- figures/
|-- src/
|   |-- data/feature_schema.py
|   |-- features/engineering.py
|   `-- preprocessing/ (split.py, pipeline.py, prepare.py)
|-- tests/ (schema, feature engineering, preprocessing)
|-- PROJECT_PROGRESS.md
|-- README.md
`-- requirements.txt
```

---

## 8. Running the Project

Clone the repository:

```bash
git clone https://github.com/rohanpingale007-dot/PredictOps.git
cd PredictOps
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory.

---

## 9. Evaluation Strategy

Because machine failures represent a small proportion of the observations, accuracy alone will not be sufficient to evaluate the predictive models.

Planned evaluation metrics include:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- Cost-based classification threshold analysis

The objective is to evaluate how effectively models identify actual failures while accounting for false alarms and missed failures.

---

## 10. Future Direction

The long-term objective is to turn PredictOps into an end-to-end predictive maintenance application that combines:

1. Industrial sensor data processing.
2. Machine learning-based failure prediction.
3. Anomaly detection.
4. Explainable model predictions.
5. REST API integration.
6. An interactive monitoring dashboard.

---

## 11. Disclaimer

This is an educational and portfolio-oriented machine learning project. The dataset is synthetic, and the system is not intended for deployment in safety-critical industrial environments without validation using representative real-world data.

---

**Project:** PredictOps  
**Domain:** Data Science / Machine Learning / Predictive Maintenance  
**Status:** Under Development
