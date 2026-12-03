# Role C — Modelling and Evaluation

**Project:** Diabetes 30-day readmission prediction
**Role C scope:** patient-grouped split, preprocessing, model training and
comparison, evaluation, calibration, capacity analysis, explainability, error
analysis, figures.
**Status:** model **frozen**. Test set opened three times in total; the count is
recorded in `results/final_metrics.json`.

---

## 1. Data and split

- Source: UCI *Diabetes 130-US Hospitals (1999–2008)*, one row per admission.
- Cohort v2: **99,340 admissions**, **69,987 patients**, **11,314 positives
  (11.39%)**.
- Label: `target = 1` if `readmitted = "<30"`.
- Split: `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`,
  grouped by `patient_nbr`, stratified on each patient's first-encounter label,
  so **no patient appears in more than one split**.

| Split | Patients | Admissions | Positives | Prevalence |
|---|---:|---:|---:|---:|
| Train | 48,991 | 69,548 | 7,948 | 11.43% |
| Validation | 10,497 | 14,898 | 1,669 | 11.20% |
| Test | 10,499 | 14,894 | 1,697 | 11.39% |

Folds 0–2 are test, 3–5 validation, 6–19 train.

### Preprocessing

Identical for every model, fitted **inside** the training fold only:

- numeric attributes → median imputation (no scaling for trees; scaling for
  logistic regression)
- categorical attributes → most-frequent imputation, then one-hot encoding
  (`handle_unknown="ignore"`)
- 15 attributes total, fixed before looking at the outcome

The training fold is **undersampled** (1.857 negatives per positive,
`r = 0.2396`). Predicted probabilities are corrected back to the natural scale
with the standard intercept shift `+log(r)` before any metric is computed, so
all reported probabilities are on the real 11.39% prevalence.

---

## 2. Models

| ID | Model | Purpose |
|---|---|---|
| — | Dummy (always "no readmission") | proves the models add value |
| M1 | Logistic regression, L2, tuned over `C` on validation | interpretable baseline |
| M2 | `HistGradientBoostingClassifier(max_iter=300, early_stopping=True, random_state=42)` | headline model |

Model choice was fixed **before** test: M2 replaces M1 as the headline only if it
beats M1 on **validation PR-AUC** by more than 0.005.

| Model | Validation PR-AUC |
|---|---:|
| M1 logistic | 0.1963 |
| M2 gradient boosting | 0.2040 |
| Gap | **+0.0076** |

→ **M2 is the headline model.** M2 was not tuned on test.

---

## 3. Results

### Test set (14,894 admissions, 1,697 positives)

| Model | PR-AUC | ROC-AUC | Brier | Calib. slope | Calib. intercept |
|---|---:|---:|---:|---:|---:|
| Dummy (always "no") | 0.1139 | 0.5000 | 0.1010 | — | — |
| M1 logistic | 0.1990 | 0.6561 | 0.0982 | 0.835 | −0.330 |
| **M2 gradient boosting** | **0.2105** | **0.6624** | **0.0970** | **0.981** | **−0.033** |

Reference values: prevalence / PR-AUC baseline = **0.1139**, Brier baseline =
**0.1010**.

M2 beats the dummy by **+0.0966 PR-AUC** and M1 by **+0.0115 PR-AUC** on test.
The validation-to-test movement is small (+0.0065 for M2), which is consistent
with an honest, untouched evaluation.

### Overfitting check

M2 PR-AUC on the natural-prevalence training rows: **0.2716**.
Validation: **0.2040**.
Train − validation gap = **0.0676**, well below the 0.15 memorisation gate.

---

## 4. Calibration

![Calibration curve](figures/fig02_calibration.png)

M2 is close to the diagonal: slope **0.981** (ideal 1.0) and intercept
**−0.033** (ideal 0). M1 is systematically overconfident at higher risk
(slope **0.835**, intercept **−0.330**), so its probabilities should not be read
as absolute risk. M2's can be, within the observed range.

---

## 5. Capacity and operating policy

![Precision–recall curve](figures/fig01_pr_curve.png)

![Capacity and lift](figures/fig03_capacity_lift.png)

A fixed probability threshold is the wrong control for a screening tool, because
the number of staff available is what actually limits capacity. The table below
reports a **top-k% policy** instead.

### M2 on test

| Top % flagged | Admissions | True positives | Precision | Recall | Lift |
|---:|---:|---:|---:|---:|---:|
| 2% | 298 | 106 | 0.3557 | 0.0625 | 3.12× |
| 5% | 745 | 223 | 0.2993 | 0.1314 | 2.63× |
| **10%** | **1,489** | **370** | **0.2485** | **0.2180** | **2.18×** |
| 20% | 2,979 | 642 | 0.2155 | 0.3783 | 1.89× |

At the top 10%, **one in four flagged patients is genuinely readmitted within 30
days**, versus 1 in 9 at random — a **2.18×** improvement in precision.

The opposite policy also exists: to reach **70% recall** with the logistic model
requires a threshold of **0.0944**, which flags **49.8%** of all test admissions
and drops precision to **15.9%**. That is the real cost of high recall here: the
model cannot identify most readmissions without flagging half the hospital.

---

## 6. Explainability

![SHAP summary](figures/fig04_shap_summary.png)

Top M2 drivers on a 2,000-row test sample:

1. `number_inpatient` — prior inpatient visits
2. `discharge_disposition_id` — discharge destination
3. `number_diagnoses`
4. `diag_1_group = Circulatory`
5. `number_emergency`
6. `insulin`

This is medically plausible: prior utilisation and discharge context are the
strongest signals. The logistic coefficients agree, but they also expose a data
problem — rare discharge codes carry the largest weights
(`discharge_disposition_id = 15`, n=63, coef **+1.25**; `23`, n=412, **−1.08**;
`28`, n=139, **+0.95**). Those estimates are unstable and should be collapsed
into a "rare" category in a sensitivity model.

---

## 7. Error analysis — what the model misses

![Error analysis](figures/fig05_error_analysis.png)

Under the top-10% policy on test: 1,489 flagged, **370 of 1,697 readmissions
caught (21.8%)**, **1,327 missed (78.2% false-negative rate)**.

| Group | Mean value, caught | Mean value, missed |
|---|---:|---:|
| Prior inpatient visits | 2.86 | 0.60 |
| Prior emergency visits | 1.19 | 0.17 |
| Time in hospital (days) | 5.38 | 4.80 |
| Number of medications | 18.5 | 16.9 |
| Age | 67.1 | 66.6 |

Recall by prior inpatient visits:

| Prior inpatient visits | Positives | Recall |
|---|---:|---:|
| 0 | 864 | **8.2%** |
| 1 | 395 | **13.2%** |
| 2 | 201 | **29.9%** |
| 3+ | 237 | **78.9%** |

Recall by age is flat (16.9%–26.8%), so the model is not age-targeted. The
failure is concentrated by **utilisation history**: patients with no prior
inpatient visits are 51% of positives and the model catches fewer than 1 in 12
of them. Essentially, the model detects repeat high-utilisers, not first-time
readmissions.

---

## 8. Limitations

1. **Weak discrimination overall.** Test ROC-AUC 0.662 and PR-AUC 0.211 are
   modest. The model is a triage aid, not a decision-maker.
2. **High false-negative rate** at any operationally feasible capacity (78.2% at
   top 10%).
3. **Utilisation-driven.** It under-serves the largest positive group
   (no prior inpatient visits).
4. **Rare-code instability.** Sparse discharge codes dominate coefficients;
   collapsing them is an open sensitivity check.
5. **No calibration holdout.** Calibration was assessed on the same test set
   used for reporting; a separate calibration split would be cleaner.
6. **No external validation.** 1999–2008, US-only, single dataset.
7. **Test-set reuse.** Test has been evaluated three times (logistic,
   threshold analysis, gradient boosting). The final numbers are frozen and
   should not be re-tuned against.
8. **No causal claim.** Coefficients and SHAP values describe association, not
   the effect of an intervention.

---

## 9. Artifacts

| Artifact | Path |
|---|---|
| Final metrics (all models, both splits) | `results/final_metrics.json` |
| Model comparison table | `results/model_comparison.csv` |
| Dummy baseline | `results/dummy_baseline_metrics.json` |
| M1 logistic | `results/logistic_regression_metrics.json` |
| M2 gradient boosting | `results/hist_gradient_boosting_metrics.json` |
| Error analysis | `results/error_analysis.json` |
| Split summary | `results/split_summary.json` |
| Undersampling record | `results/undersample.json` |
| Figures | `reports/figures/fig01…fig05` |

### Reproduce

```bash
python src/split.py
python src/make_datasets.py
python src/train_logistic.py --evaluate-test
python src/train_gbm.py --evaluate-test
python src/dummy_baseline.py
python src/make_figures.py
python src/error_analysis.py
```

Test evaluation is **not** repeatable without changing the reported numbers.
Re-running the `--evaluate-test` commands reproduces the frozen results exactly
(seeds are fixed).
