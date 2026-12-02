# Role B to Role C Handoff: 30-Day Readmission

## 1. Purpose

Role B performed statistical association analysis. Role C owns
prediction and model interpretation. Odds ratios from Role B are
association estimates, not predictive feature-importance scores,
prediction probabilities, or causal effects.

## 2. Outcome definitions

**B5 main cohort** - 99,340 admissions; 69,987 unique patients. - 11,314
positives; prevalence 11.389%. - Target `1` = original `readmitted`
label `<30`; target `0` = `NO` or `>30`. - 16,341 patients had repeated
admissions.

**B6 sensitivity cohort** - Excludes `>30`; compares `<30` with `NO`. -
63,838 admissions; 57,134 unique patients. - `NO`: 52,524; `<30`:
11,314. - Positive prevalence 17.723%.

B5 and B6 use different comparison groups. Do not combine their
estimates as though the target definition were unchanged.

## 3. Approved predictor list

Numerical: `time_in_hospital`, `number_inpatient`, `number_emergency`,
`number_outpatient`, `num_lab_procedures`, `num_medications`,
`number_diagnoses`.

Categorical: `age`, `gender`, `race`, `admission_type_id`,
`discharge_disposition_id`, `diag_1_group`, `A1Cresult`, `insulin`.

Excluded as predictors: `encounter_id`, `is_first_encounter`,
`n_stays_total`. `patient_nbr` was used only as the patient-cluster
identifier for Role B's robust standard errors.

Role C must independently verify that each feature is available at the
intended prediction time and exclude post-outcome or target-derived
information.

## 4. Selected B5 adjusted associations

  Predictor/category                         Adjusted OR         95% CI
  ---------------------------------------- ------------- --------------
  `number_inpatient` (per unit)                    1.306   1.289--1.324
  `number_emergency` (per unit)                    1.037   1.011--1.063
  `number_diagnoses` (per unit)                    1.038   1.025--1.051
  `discharge_disposition_id = 22` vs `1`           3.732   3.335--4.176
  `discharge_disposition_id = 5` vs `1`            2.686   2.314--3.117
  `insulin = Down` vs `No`                         1.266   1.185--1.352

These are conditional associations, not causal effects or a predictive
ranking.

## 5. Sensitivity comparison

  Predictor                B5 adjusted OR   B6 sensitivity OR
  ---------------------- ---------------- -------------------
  `time_in_hospital`                1.004               1.009
  `number_inpatient`                1.306               1.577
  `number_emergency`                1.037               1.209
  `number_outpatient`               0.998               1.045
  `num_lab_procedures`              1.001               1.001
  `num_medications`                 1.003               1.002
  `number_diagnoses`                1.038               1.066

Differences reflect the changed comparison group and analysis
population, among other possible factors.

## 6. Diagnostics and cautions

-   Numerical VIF ranged from 1.026 to 1.365.
-   Largest numerical Spearman correlation was 0.463 (`time_in_hospital`
    with `num_medications`).
-   No numerical predictor pair had absolute Spearman correlation ≥0.70.
-   VIF covered numerical predictors only, not the complete
    categorical-dummy design matrix.
-   `admission_type_id = Other` had only 28 admissions in the main
    cohort; its estimate is uncertain.
-   B5 had 24 estimates with confidence intervals crossing OR=1; B6 had
    15.
-   Patient-clustered robust standard errors account for within-patient
    dependence in inference but do not eliminate confounding or leakage.

## 7. Prediction-specific reminders

1.  Define the prediction timestamp and use only features available at
    that time.
2.  Audit for target leakage and post-outcome information.
3.  Do not use `patient_nbr`, `encounter_id`, or other identifiers as
    ordinary predictive features.
4.  Account for repeated admissions by the same patient in
    train/validation/test splitting. Patient-level separation is
    appropriate when the intended evaluation is on unseen patients;
    document the chosen deployment scenario.
5.  Address class imbalance and report metrics beyond accuracy.
6.  Select thresholds using training/validation data only, not the final
    test set.
7.  Keep predictive feature importance separate from adjusted odds
    ratios.
8.  SHAP describes the fitted model's contribution patterns; it does not
    establish causal effects.

## 8. Role B files

Primary consolidated table:
`results/statistical_analysis/association_table.csv`.

Other outputs include `crude_associations.csv`,
`univariate_predictor_tests.csv`, `adjusted_associations.csv`,
`multivariable_model_summary.txt`,
`sensitivity_adjusted_associations.csv`,
`sensitivity_model_summary.txt`, `sensitivity_comparison.csv`,
`vif_results.csv`, `numeric_correlation_matrix.csv`,
`categorical_stability.csv`, `b5_ci_diagnostics.csv`, and
`b6_ci_diagnostics.csv`.
