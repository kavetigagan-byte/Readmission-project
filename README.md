# Diabetes 30-day Readmission Prediction

Predicting whether a diabetic inpatient will be readmitted within 30 days of
discharge, using the UCI *Diabetes 130-US Hospitals (1999–2008)* dataset.

The project is deliberately evaluated like a **screening tool**, not a
diagnostic one: the model ranks admissions by risk so a care team can review the
highest-risk patients. Accuracy is not a useful metric here — 88.6% accuracy is
achievable by always predicting "no readmission", while catching zero cases.

**Cohort:** 99,340 admissions · 69,987 patients · 11,314 positives (11.39%)

---

## Task

| | |
|---|---|
| Unit | One hospital admission |
| Label | `target = 1` if readmitted within 30 days (`readmitted = "<30"`) |
| Features | 15 attributes, chosen before looking at the outcome |
| Split | Patient-disjoint, grouped by `patient_nbr` |
| Headline metric | PR-AUC (average precision) on validation, then test |
| Secondary | ROC-AUC, Brier score, calibration, capacity/lift |

The 15 attributes are defined in `src/config.py` and mirror
`docs/experiment-matrix-v2.md`:

`age, gender, race, time_in_hospital, number_inpatient, number_emergency,
number_outpatient, num_lab_procedures, num_medications, number_diagnoses,
admission_type_id, discharge_disposition_id, diag_1_group, A1Cresult, insulin`

`encounter_id`, `patient_nbr`, `is_first_encounter` and `n_stays_total` are never
features. `n_stays_total` counts future admissions and would leak the outcome.

---

## Repository layout

```
data/raw/                 UCI source files (not committed)
data/processed/cohort/    cohort_v2.parquet / .csv (Role A)
data/processed/split/     split_assignment.csv — patient → fold
data/processed/train/     train.csv, train_undersampled.csv
data/processed/val/       val.csv
data/processed/test/      test.csv
src/                      cohort, split, dataset, model and figure scripts
results/                  metrics JSON, fitted models, coefficient table
reports/figures/          final figures
docs/                     experiment matrix and method notes
tests/                    pytest suite
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Versions are pinned in `requirements.txt` (scikit-learn 1.9.1, pandas 3.1.1,
shap 0.54.1, statsmodels 0.15.0).

---

## Reproduce

### 1. Data pipeline (Role A)

Cohort construction lives in Role A's pipeline on branch `role-a` and produces
`data/processed/cohort/cohort_v2.parquet`. The committed `src/build_cohort.py`
on `main` is the older v1 pipeline and is **not** the source of the current
numbers.

Once the cohort file exists:

```bash
python src/split.py          # patient-grouped folds -> results/split_summary.json
python src/make_datasets.py  # train / val / test + undersampled train
```

### 2. Models (Role C)

```bash
python src/train_logistic.py --evaluate-test   # M1
python src/train_gbm.py --evaluate-test        # M2 (headline)
python src/dummy_baseline.py                   # always-negative reference
```

> `--evaluate-test` opens the test set. Run it **once** when the model is frozen.
> The test set in this repository has already been evaluated three times
> (logistic, threshold analysis, gradient boosting); this is recorded in
> `results/final_metrics.json` under `test_evaluation_count_observed`.

### 3. Figures and analysis

```bash
python src/make_figures.py    # PR, calibration, capacity, SHAP
python src/error_analysis.py  # false-negative analysis + fig05
```

---

## Results (test set, 14,894 admissions, 1,697 positives)

| Model | PR-AUC | ROC-AUC | Brier | Calib. slope | Calib. intercept |
|---|---:|---:|---:|---:|---:|
| Dummy (always "no") | 0.1139 | 0.5000 | 0.1010 | — | — |
| Logistic regression | 0.1990 | 0.6561 | 0.0982 | 0.835 | −0.330 |
| **Hist gradient boosting** | **0.2105** | **0.6624** | **0.0970** | **0.981** | **−0.033** |

Baselines: prevalence = 0.1139, Brier baseline = 0.1010.

**Selection rule** (fixed before test): gradient boosting becomes the headline
if it beats logistic regression on *validation* PR-AUC by more than 0.005.

| Model | Validation PR-AUC |
|---|---:|
| Logistic regression | 0.1963 |
| Hist gradient boosting | 0.2040 |
| Gap | **+0.0076** → gradient boosting is the headline |

Test metrics agree with validation (+0.0115 PR-AUC), so the choice was not a
validation fluke.

### Capacity — top 10% of test admissions flagged

| Model | Precision | Recall | Lift |
|---|---:|---:|---:|
| Logistic regression | 0.2391 | 0.2098 | 2.10× |
| **Gradient boosting** | **0.2485** | **0.2180** | **2.18×** |

At the top 2%, gradient boosting reaches **35.6% precision** and **3.12× lift**.

---

## Figures

| Figure | File |
|---|---|
| Precision–recall curve | `reports/figures/fig01_pr_curve.png` |
| Calibration / reliability | `reports/figures/fig02_calibration.png` |
| Capacity and lift | `reports/figures/fig03_capacity_lift.png` |
| SHAP summary | `reports/figures/fig04_shap_summary.png` |
| Error analysis | `reports/figures/fig05_error_analysis.png` |

Full write-up: `reports/role-c-report.md`.

---

## What the model actually learns

SHAP puts prior utilisation and discharge context at the top:

1. `number_inpatient` — prior inpatient visits
2. `discharge_disposition_id` — where the patient went after discharge
3. `number_diagnoses`
4. `diag_1_group` (circulatory)
5. `number_emergency`
6. `insulin`

That is medically plausible, but it means the model is mostly a **utilisation
model**. It recognises patients who already consume care, and it is weak on
first-time readmissions.

### Error analysis — the honest limitation

Flagging the top 10% (1,489 admissions) catches **370 of 1,697** readmissions:

- recall **21.8%**, false-negative rate **78.2%**
- mean predicted risk: caught **27.6%** vs missed **11.4%**

Recall by prior inpatient visits:

| Prior inpatient visits | Positives | Recall |
|---|---:|---:|
| 0 | 864 | **8.2%** |
| 1 | 395 | **13.2%** |
| 2 | 201 | **29.9%** |
| 3+ | 237 | **78.9%** |

About half of all readmissions occur in patients with **no** prior inpatient
visits, and the model misses most of them. Any deployment must state this.

---

## Known issues / open work

1. `tests/test_cohort.py` still targets the retired `cohort_v1.parquet` and fails
   on the v2 cohort. It must be updated to `data/processed/cohort/cohort_v2.parquet`
   with 99,340 rows and 11,314 positives (Role A).
2. Path mismatch: Role A's builder writes `data/processed/cohort_v2.parquet`,
   while `src/config.py` reads `data/processed/cohort/cohort_v2.parquet`.
   The committed data uses the latter; the builder needs aligning.
3. Rare discharge codes dominate the logistic coefficients
   (`discharge_disposition_id = 15, n=63`, `23, n=412`, `28, n=139`). A
   collapsed-code sensitivity model is worth reporting.
4. Role B's statistical association analysis is not yet committed to `role-b`.
5. External validation is absent. The cohort is 1999–2008, US-only, and the
   30-day label is derived from `readmitted`.

---

## Team

| Role | Owner | Scope |
|---|---|---|
| A | Data owner | Cohort construction, cleaning, EDA, data dictionary |
| B | Statistics | Descriptive table, clustered regression, sensitivity analysis |
| C | Modelling | Split, preprocessing, models, evaluation, figures, report |

---

## Data source

Strack, B. et al. *Impact of HbA1c Measurement on Hospital Readmission Rates:
Analysis of 70,000 Clinical Database Patient Records.* BioMed Research
International, 2014. UCI Machine Learning Repository, dataset 296.
