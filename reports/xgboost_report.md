# PredictOps — Phase 2, Task 3: XGBoost Classification

**Status:** Steps A–G complete for review. Task 4 has not started.  
**Notebook:** `notebooks/09_xgboost_classification.ipynb`  
**Implementation:** `src/models/xgboost_classifier.py`  
**Environment:** project `.venv`, Python 3.12.4, scikit-learn 1.9.1, XGBoost 3.4.1

## Summary

Three XGBoost configurations were trained using the unchanged Phase 1 split: 8,000 training observations and 2,000 test observations. The standard model achieved the highest test Average Precision among the nine compared model variants (0.8353). At threshold 0.5 it had 0.9057 precision and 0.7059 recall. Its threshold selected by training-only five-fold out-of-fold (OOF) predictions was 0.270157; at that threshold, test F1 was 0.7518 and recall was 0.7794. These are comparison results, not an operating recommendation.

Class weighting substantially raised recall at 0.5 (0.8676) but generated 101 false alarms. The regularized configuration had lower test Average Precision (0.6870). Training-fold diagnostics show a gap between fit and validation scores, especially for the standard and weighted configurations. The dataset is synthetic, and Phase 1 had explored the full data before the split; results are not a pristine blind estimate for deployment.

## Step A — Theory

Random Forest trains many trees largely independently on bootstrap samples and averages their predictions. Gradient boosting builds trees sequentially: each new tree adds a correction to the current ensemble. XGBoost is a regularized gradient-boosting implementation designed to improve the objective efficiently.

For binary classification, the ensemble accumulates a raw score (z_i) for each row. A logistic transform converts it into a failure probability: (p_i=1/(1+e^{-z_i})). At boosting round (t), a new tree adds to the prior score, and `learning_rate` shrinks that addition. More rounds or deeper trees can represent more detailed patterns, but can also overfit.

For binary log loss, the gradient with respect to the raw score is (p_i-y_i), and the Hessian is (p_i(1-p_i)). XGBoost uses these first- and second-order quantities to evaluate candidate splits and leaf scores. Its objective combines prediction loss with a tree-complexity penalty. `gamma` controls the minimum split gain; `reg_alpha` and `reg_lambda` penalize leaf scores; `max_depth` and `min_child_weight` restrict tree growth. `subsample` and `colsample_bytree` add row and feature sampling. `scale_pos_weight` reweights positive-class contributions; it is not equivalent to changing the real-world class prevalence or a maintenance cost ratio.

The dataset has 3.39% failures. The full training partition has 7,729 normal and 271 failure observations, giving a negative-to-positive ratio of 28.5203. The weighted final model uses this training-only ratio. Numeric scaling is unnecessary for tree splits, while `Type` is one-hot encoded inside each fold. See the official [XGBoost model tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html), [parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html), and [scikit-learn API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).

## Steps B–C — Data, split, and configurations

The models use the approved six predictors: `Type` and five sensor measurements. `Machine failure` is the target. `UDI`, `Product ID`, the five failure-mode flags, and Task 4 engineered candidates are excluded. The notebook asserts that the saved Phase 1 IDs and labels match the reconstructed 80:20 stratified split (seed 42). The raw CSV SHA-256 remained `f602454c133d7b85f0b90f7ff4c8d2b9e450cd5583536ee4da93d7eda43f3292`.

All configurations use `binary:logistic`, logloss, histogram tree construction, one CPU worker, and seed 42.

| Configuration | Rounds | Learning rate | Depth | Min child weight | Row / column sampling | Gamma | L1 / L2 | Positive weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard | 200 | 0.10 | 3 | 1 | 1.0 / 1.0 | 0 | 0 / 1 | 1.0 |
| Class weighted | 200 | 0.10 | 3 | 1 | 1.0 / 1.0 | 0 | 0 / 1 | 28.5203 on full training data |
| Regularized | 400 | 0.05 | 2 | 5 | 0.8 / 0.8 | 0.1 | 0.1 / 5 | 1.0 |

Five-fold `StratifiedKFold` OOF probabilities were generated from the training partition. For the class-weighted fold runs, each `scale_pos_weight` was recomputed using that fold's fitting labels only; the fold's validation labels did not influence the weight. This avoids validation-label leakage. The final weighted pipeline uses the ratio from all 8,000 training rows. Preprocessing was separately fit within each fold. The final model was then fit on all training rows, and test data was scored once. No early stopping, resampling, extensive tuning, or test-driven threshold selection was used. `cross_val_predict` documentation describes the OOF prediction principle; this implementation explicitly fits folds to also collect diagnostics and fold-specific weights.

## Step D — Test results at threshold 0.5

Confusion matrices use `[[TN, FP], [FN, TP]]`. The shared test partition contains 1,932 normal and 68 failure rows. Average Precision summarizes the precision-recall ranking for the rare positive class.

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always-normal baseline | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 | 1932 | 0 | 68 | 0 |
| Logistic Regression, unweighted | 0.6364 | 0.1029 | 0.1772 | 0.8994 | 0.4205 | 1928 | 4 | 61 | 7 |
| Logistic Regression, balanced | 0.1418 | 0.8235 | 0.2419 | 0.9070 | 0.3818 | 1593 | 339 | 12 | 56 |
| Random Forest, standard | 0.8974 | 0.5147 | 0.6542 | 0.9721 | 0.7858 | 1928 | 4 | 33 | 35 |
| Random Forest, balanced | 0.7143 | 0.6618 | 0.6870 | 0.9613 | 0.7570 | 1914 | 18 | 23 | 45 |
| Random Forest, balanced subsample | 0.9333 | 0.4118 | 0.5714 | 0.9671 | 0.7799 | 1930 | 2 | 40 | 28 |
| XGBoost, standard | 0.9057 | 0.7059 | 0.7934 | 0.9731 | **0.8353** | 1927 | 5 | 20 | 48 |
| XGBoost, class weighted | 0.3688 | **0.8676** | 0.5175 | 0.9656 | 0.7443 | 1831 | 101 | 9 | 59 |
| XGBoost, regularized | 0.8000 | 0.4706 | 0.5926 | 0.9589 | 0.6870 | 1924 | 8 | 36 | 32 |

Accuracy is omitted because a model that always predicts normal would already score 0.966 while detecting none of the failures. The standard XGBoost had the highest Average Precision in this comparison and caught 48 failures with five false alarms at 0.5. Weighting found 59 failures but produced 101 false alarms. These trade-offs require maintenance-cost information before choosing a decision rule.

## Step E — Training-only threshold comparison

Each threshold maximizes F1 over the model's OOF training probabilities; the larger threshold breaks an exact tie. Threshold selection on held-out test labels would bias the evaluation, so test labels do not select these thresholds. OOF threshold selection follows the general cross-validation principle documented by [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html).

| Model | OOF threshold | OOF F1 | Test precision | Test recall | Test F1 | Test TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression, unweighted | 0.197551 | 0.5000 | 0.4384 | 0.4706 | 0.4539 | 1891/41/36/32 |
| Logistic Regression, balanced | 0.878569 | 0.4601 | 0.3788 | 0.3676 | 0.3731 | 1891/41/43/25 |
| Random Forest, standard | 0.305000 | 0.7463 | 0.7183 | 0.7500 | 0.7338 | 1912/20/17/51 |
| Random Forest, balanced | 0.455000 | 0.6787 | 0.6438 | 0.6912 | 0.6667 | 1906/26/21/47 |
| Random Forest, balanced subsample | 0.250000 | 0.6905 | 0.6538 | 0.7500 | 0.6986 | 1905/27/17/51 |
| XGBoost, standard | 0.270157 | 0.7418 | 0.7260 | 0.7794 | **0.7518** | 1912/20/15/53 |
| XGBoost, class weighted | 0.847358 | 0.7052 | 0.7059 | 0.7059 | 0.7059 | 1912/20/20/48 |
| XGBoost, regularized | 0.314745 | 0.6477 | 0.6533 | 0.7206 | 0.6853 | 1906/26/19/49 |

For standard XGBoost, the OOF-selected threshold catches 53 of 68 test failures (15 missed) with 20 false alarms. The threshold was selected by F1, which treats precision and recall symmetrically; it does not encode downtime, inspection, or maintenance costs. The F1 result is a comparison point only. F1 and alert counts over OOF thresholds are plotted in Figure 23.

## Step F — Feature importance and generalization

Built-in gain importance ranks split contributions within a fitted model; it is not a causal measure and is not directly comparable across models with different class weights. The standard model's leading gain features were torque (12.35), rotational speed (8.58), tool wear (8.52), and air temperature (6.87). Validation-fold permutation importance, measured as the reduction in Average Precision when a raw predictor is shuffled, ranked torque (0.5589 ± 0.0491), air temperature (0.4093 ± 0.0413), tool wear (0.2751 ± 0.0483), and rotational speed (0.2528 ± 0.0470). Type was lowest in this analysis (0.0284 ± 0.0207). Permutation importance represents model reliance under this data and metric; correlated predictors can share or mask importance. See the [scikit-learn permutation importance guide](https://scikit-learn.org/stable/modules/permutation_importance.html).

| Configuration | Mean train AP | Mean fold validation AP | Mean train ROC-AUC | Mean fold validation ROC-AUC | Mean train F1 @ 0.5 | Mean validation F1 @ 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 0.9553 | 0.7677 | 0.9953 | 0.9733 | 0.8902 | 0.7075 |
| Class weighted | 0.9343 | 0.6999 | 0.9977 | 0.9693 | 0.6553 | 0.5356 |
| Regularized | 0.7881 | 0.6786 | 0.9798 | 0.9680 | 0.6215 | 0.5139 |

Train scores exceed fold validation scores, most clearly for standard and weighted models. This suggests overfitting and motivates later controlled regularization work using training folds only. The regularized candidate narrows some train-versus-validation gaps but also has lower validation Average Precision; it is not automatically superior. Learning curves are in Figure 25. Figure 24 shows built-in importance, and Figures 26–27 compare test confusion matrices and ROC/precision-recall curves across all models.

## Step G — Reproducibility and validation

The implementation is reusable and validates the six approved predictors, target naming/alignment, and disjoint split metadata. Type is one-hot encoded within each fold; sensor values are passed through without scaling. It produces OOF predictions, fold metrics, log-loss curves, validation-only permutation importance, a final fitted pipeline, and one held-out test evaluation. The manifest stores configuration, versions, source hash, split, thresholds, and metrics. Model binaries are local ignored artifacts.

Validation completed with the project's `.venv` (not system Python):

- All 50 project tests passed, including six XGBoost tests for configuration, class-weight validation, schema leakage protection, prediction validity, and fixed-seed reproducibility.
- All 12 code cells in `notebooks/09_xgboost_classification.ipynb` executed without cell errors.
- `.venv\Scripts\python.exe -m pip check` reported no broken requirements.
- The raw CSV SHA-256 matches the recorded Phase 1 hash.
- `git diff --check` completed cleanly.
- `requirements.txt` now includes `xgboost>=3.0,<4.0`; the installed version is 3.4.1.

Jupyter emitted a standard Windows selector-loop and TCP transport warning during notebook execution; all cells completed. A first sandboxed attempt was blocked while Jupyter set secure permissions on its temporary kernel connection file; rerunning with the approved execution permission succeeded.

## Limitations and conclusion

- AI4I 2020 is synthetic; these results do not establish performance on production machines.
- Phase 1 explored the whole dataset before the train/test split, so the held-out rows were not historically unseen to the project team.
- There is no maintenance cost matrix or prospective deployment validation. F1-selected thresholds are not operating recommendations.
- The standard and weighted model show train-to-validation gaps. Further controlled regularization and calibration work would need to use training validation only.
- Permutation and gain importance are not causal evidence. Correlated sensors can redistribute importance.
- No Task 4 work was started. No commit or push was created.

Task 3 is complete for review. Task 4 has not started and awaits explicit approval.

## Knowledge check — answers omitted

1. How does boosting differ from bagging in the order that trees are trained?
2. What do the raw score (z), sigmoid, and probability (p) represent in binary XGBoost?
3. What information do the gradient and Hessian provide to the split and leaf search?
4. How do `learning_rate` and `n_estimators` interact?
5. What aspects of tree complexity do `max_depth`, `min_child_weight`, and `gamma` control?
6. How do `reg_alpha` and `reg_lambda` differ conceptually?
7. Why was the numeric sensor data not scaled?
8. How was `Type` represented for XGBoost?
9. Why must fold-specific `scale_pos_weight` use only the fold fitting labels?
10. What does the 28.5203 class ratio mean, and what does it not mean?
11. Why can accuracy be high while a model fails to identify failures?
12. What does Average Precision tell us in this imbalanced problem?
13. How were the comparison thresholds selected, and why not use test labels?
14. Interpret the standard XGBoost confusion matrix at its selected threshold.
15. What does the train-versus-validation score gap suggest?
16. How can correlated sensors affect permutation importance?
17. Why is a higher recall model not automatically operationally better?
18. What further evidence would be needed before selecting a maintenance threshold?

### Official references

- [XGBoost model tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- [XGBoost parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html)
- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html)
- [scikit-learn cross-validation predictions](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html)
- [scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
