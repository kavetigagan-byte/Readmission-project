# Role C — 3-slide script

Target: **2 min 30 s** at a normal pace (~145 words per minute).
The same text is in the speaker notes of each slide.

| Slide | Topic | Time | Cumulative |
|---|---|---|---|
| 1 | Methodology | 0:00 – 0:50 | 0:50 |
| 2 | Results: discrimination & calibration | 0:50 – 1:40 | 1:40 |
| 3 | Results: capacity, drivers, limits | 1:40 – 2:30 | 2:30 |

---

## Slide 1 — Methodology (0:00 – 0:50)

We predict 30-day readmission for diabetic inpatients. The cohort is 99,340 admissions from 69,987 patients, and 11.4 percent are positive.

The critical design choice is the split. We group by patient, so no patient appears in both training and test. That stops the model from memorising a patient and calling it generalisation.

Fifteen attributes were fixed before looking at the outcome, and all preprocessing is fitted inside the training fold only. Training rows are undersampled, then probabilities are corrected back to the real 11.4 percent prevalence.

We compare three models: dummy, logistic regression, and histogram gradient boosting. The headline is chosen on validation PR-AUC before test is opened.

> **Point at the pipeline.** “Patient-grouped split” and “models” are the two
> choices that decide whether the results are trustworthy.

---

## Slide 2 — Results: discrimination & calibration (0:50 – 1:40)

On validation, gradient boosting scores 0.204 PR-AUC against 0.196 for logistic. That is a 0.0076 gap, above our pre-set 0.005 threshold, so boosting becomes the headline model.

On test it holds: 0.211 PR-AUC versus 0.199, ROC-AUC 0.662, and a Brier score of 0.097 against the 0.101 baseline. The dummy gets 0.114, so the model is clearly better than chance, but the gain over logistic is modest: about one point of PR-AUC.

Calibration is the stronger result. Boosting has a slope of 0.98 and intercept of minus 0.03, essentially perfect, while logistic is overconfident at 0.84. So the boosted probabilities can be read as absolute risk.

> **Point at the PR curve.** The orange line stays above the dashed baseline.
> **Point at the calibration plot.** Orange sits on the diagonal; blue bends
> below it at high risk.

---

## Slide 3 — Results: capacity, drivers, limits (1:40 – 2:30)

Operationally we flag the top 10 percent by risk. That is 1,489 admissions and it catches 370 of 1,697 readmissions: 21.8 percent recall at 24.8 percent precision, 2.18 times better than random.

The honest figure is the failure: 78 percent of readmissions are missed, and the misses are not random. Among patients with no prior inpatient visits, which is half of all positives, recall is only 8 percent. For three or more prior visits it is 79 percent.

SHAP agrees: prior inpatient visits, discharge destination and diagnosis count dominate. So the contribution is a calibrated, leakage-safe risk ranking with an explicit statement of who it fails. It is a triage aid, not a decision-maker.

> **Point at the bar chart.** The 8% bar is the headline limitation.
> **Close on the takeaway card.**

---

## Delivery notes

- Do **not** read the tables aloud. Say the one number that matters per table.
- If you are running long, cut the ROC-AUC sentence on slide 2.
- If asked “is 0.21 good?”, answer: “It is weak in absolute terms, but it is
  2.2× the base rate at the top 10%, and it is calibrated — which is what a
  triage tool needs.”
- Never claim the model predicts readmission causally. It ranks risk.
