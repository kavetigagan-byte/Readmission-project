# Statistical Association Analysis of 30-Day Hospital Readmission

## 1. Objective

Role B identifies factors associated with 30-day hospital readmission
and estimates crude and adjusted associations. This is an observational
association analysis, not a prediction model or causal analysis.

## 2. Cohort and outcome

### Main cohort (B5)

-   99,340 admissions; 69,987 unique patients.
-   11,314 positive `<30` admissions; prevalence 11.389%.
-   16,341 patients had repeated admissions.
-   Target: `1` for original `readmitted == "<30"`; `0` for `NO` or
    `>30`.

Patient-clustered robust standard errors use `patient_nbr` to account
for repeated admissions within patients.

### Sensitivity cohort (B6)

The sensitivity analysis excludes `>30` and compares `<30` with `NO`: -
63,838 admissions; 57,134 unique patients. - `NO`: 52,524; `<30`:
11,314. - Positive prevalence: 17.723%.

B5 and B6 have different comparison groups and analysis populations.
Their estimates are not identical estimands.

## 3. Predictors

Numerical (7): `time_in_hospital`, `number_inpatient`,
`number_emergency`, `number_outpatient`, `num_lab_procedures`,
`num_medications`, `number_diagnoses`.

Categorical (8): `age`, `gender`, `race`, `admission_type_id`,
`discharge_disposition_id`, `diag_1_group`, `A1Cresult`, `insulin`.

`encounter_id`, `is_first_encounter`, and `n_stays_total` are excluded
as predictors. `patient_nbr` is used only as the cluster identifier.

Reference categories: \| Predictor \| Reference \| \|---\|---\| \| age
\| `75` \| \| gender \| `Female` \| \| race \| `Caucasian` \| \|
admission_type_id \| `1` \| \| discharge_disposition_id \| `1` \| \|
diag_1_group \| `Circulatory` \| \| A1Cresult \| `Not_measured` \| \|
insulin \| `No` \|

Preparation groups admission type codes 4 and 7 as `Other`; discharge
disposition codes 8, 9, 10, 12, 15, 16, 17, 23, 24, 27, and 28 as
`Other`; missing `diag_1_group` as `Other`; and `A1Cresult` None as
`Not_measured` in the regression copy.

## 4. Statistical methods

### Descriptive analysis (B3)

Outputs: `categorical_descriptive.csv` and `numeric_descriptive.csv`.

### Univariate analysis (B4)

Each predictor was examined individually using logistic regression.
Crude ORs, confidence intervals, p-values and overall predictor tests
were produced. Patient-clustered robust standard errors were used.
Benjamini--Hochberg FDR adjustment was applied across 15 predictor-level
tests. The recorded result was 14 of 15 predictors significant after FDR
adjustment; gender was the exception. This is a predictor-level result,
not a claim that every category is significant.

Outputs: `crude_associations.csv` and `univariate_predictor_tests.csv`.
P-values displayed as zero due to floating-point underflow should be
reported as extremely small (e.g. `<1e-300`), not literally zero.

### Multivariable analysis (B5)

A binomial GLM/logistic regression included all 15 approved predictors,
with patient-clustered robust standard errors. It converged on 99,340
admissions and 69,987 patient clusters.

Outputs: `adjusted_associations.csv` and
`multivariable_model_summary.txt`.

### Sensitivity analysis (B6)

The same preparation and modelling procedure was applied to the
restricted `<30` versus `NO` cohort. The model converged on 63,838
admissions and 57,134 patient clusters.

Outputs: `sensitivity_adjusted_associations.csv`,
`sensitivity_model_summary.txt`, `sensitivity_cohort_summary.txt`, and
`sensitivity_comparison.csv`.

### Diagnostics (B7)

Numerical VIF: \| Predictor \| VIF \| \|---\|---:\| \|
`time_in_hospital` \| 1.364636 \| \| `num_medications` \| 1.342692 \| \|
`num_lab_procedures` \| 1.140797 \| \| `number_diagnoses` \| 1.108955 \|
\| `number_inpatient` \| 1.098237 \| \| `number_emergency` \| 1.083862
\| \| `number_outpatient` \| 1.026184 \|

These values do not indicate concerning multicollinearity among the
seven numerical predictors. The VIF analysis does not cover the complete
categorical-dummy design matrix.

The largest Spearman correlation was 0.463 between `time_in_hospital`
and `num_medications`; no numerical pair had absolute correlation ≥0.70.

The grouped `admission_type_id = Other` category had 28 admissions
(0.028%), so its estimate requires caution. B5 had 24 estimates whose
confidence intervals crossed OR=1; B6 had 15. Wide intervals indicate
greater uncertainty.

Diagnostic files include `vif_results.csv`,
`numeric_correlation_matrix.csv`, `strong_correlation_pairs.csv`,
`categorical_stability.csv`, `b5_ci_diagnostics.csv`, and
`b6_ci_diagnostics.csv`.

## 5. Numerical-predictor findings

  Predictor                Crude OR   B5 adjusted OR   B6 sensitivity OR
  ---------------------- ---------- ---------------- -------------------
  `time_in_hospital`       1.048022         1.004164            1.009120
  `number_inpatient`       1.337089         1.306354            1.576888
  `number_emergency`       1.163671         1.036740            1.208863
  `number_outpatient`      1.040887         0.998422            1.044705
  `num_lab_procedures`     1.003897         1.000800            1.001430
  `num_medications`        1.015164         1.002767            1.002075
  `number_diagnoses`       1.097117         1.037852            1.065715

For numerical predictors, ORs represent a one-unit increase. In B5,
selected estimates were: - `number_inpatient`: OR 1.306 (95% CI
1.289--1.324). - `number_emergency`: OR 1.037 (95% CI 1.011--1.063). -
`number_diagnoses`: OR 1.038 (95% CI 1.025--1.051). -
`time_in_hospital`: OR 1.004 (95% CI 0.996--1.012), not statistically
clear at 5%. - `number_outpatient`: OR 0.998 (95% CI 0.984--1.013), not
statistically clear at 5%. - `num_lab_procedures`: OR 1.001 (95% CI
1.000--1.002), not statistically clear at 5%. - `num_medications`: OR
1.003 (95% CI 1.000--1.006), p=0.077.

Use `association_table.csv` for complete category-level crude, adjusted
and sensitivity estimates.

## 6. Sensitivity interpretation

The comparison changes from `<30` versus `NO + >30` in B5 to `<30`
versus `NO` in B6. Examples of changed numerical estimates include
`number_inpatient` (1.306 to 1.577), `number_emergency` (1.037 to
1.209), and `number_outpatient` (0.998 to 1.045). These differences
demonstrate dependence on outcome definition and comparison group; they
do not establish that one definition is superior.

## 7. Limitations

1.  Observational associations do not establish causality.
2.  Residual confounding may remain because adjustment is limited to
    included predictors.
3.  Clustered standard errors account for within-patient dependence in
    inference but do not remove confounding.
4.  Sparse categories can produce imprecise estimates.
5.  B5 and B6 use different comparison groups and cohort sizes.
6.  VIF was assessed for numerical predictors only.
7.  Findings are specific to this cohort and its coding and inclusion
    rules.

## 8. Conclusion

Role B quantified crude and adjusted associations for 15 approved
predictors. Patient-clustered robust standard errors accounted for
repeated admissions in inference. The sensitivity analysis changed the
comparison group and some estimates changed in magnitude. Numerical
diagnostics did not indicate concerning multicollinearity among
numerical predictors, while sparse categories and wide confidence
intervals warrant caution. Results must be described as associations,
not causal effects.

## 9. Reproducibility

All paths are relative to `results/statistical_analysis/`. Key outputs
are `categorical_descriptive.csv`, `numeric_descriptive.csv`,
`crude_associations.csv`, `univariate_predictor_tests.csv`,
`adjusted_associations.csv`, `multivariable_model_summary.txt`,
`sensitivity_adjusted_associations.csv`,
`sensitivity_model_summary.txt`, `sensitivity_cohort_summary.txt`,
`sensitivity_comparison.csv`, and `association_table.csv`.
