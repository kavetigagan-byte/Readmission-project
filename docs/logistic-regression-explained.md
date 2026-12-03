# Logistic regression, from the first equation to the final report

This note explains every part of the model used in `src/train_logistic.py`.
The short NumPy implementation in `src/logistic_regression_from_scratch.py`
mirrors the same mathematics without hiding it behind a library.

## 1. The task

Each admission is one row. The label is binary:

- `y = 1`: readmitted within 30 days
- `y = 0`: not readmitted within 30 days

We want a model that outputs a probability `P(y = 1 | x)`, not a continuous
number. The classifier is the probability plus a threshold. That is why
logistic regression is a **classification** method even though its name ends in
"regression".

## 2. Linear score and sigmoid

For a row with features `x = (x_1, ..., x_d)`:

```
z = b + w_1 x_1 + ... + w_d x_d = b + w^T x
p = sigmoid(z) = 1 / (1 + exp(-z))
```

The sigmoid maps any real number to `(0, 1)`:

- `z = 0` gives `p = 0.5`
- `z -> +infinity` gives `p -> 1`
- `z -> -infinity` gives `p -> 0`

At the default threshold `p >= 0.5`, the model predicts class 1 exactly when
`z >= 0`. The boundary is a straight line (a hyperplane) in feature space.

## 3. Odds and log-odds: where the name comes from

Probability and odds are related by:

```
odds = p / (1 - p)
log-odds = log(p / (1 - p)) = z = b + w^T x
```

So logistic regression is a **linear model for the log-odds**. This is the
"regression" part. If a coefficient is `w_j = 0.4`, then increasing `x_j` by
one unit adds `0.4` to the log-odds; the odds multiply by `exp(0.4) ≈ 1.49`,
holding the other features fixed. This interpretation is only exact for the
unscaled feature and only when using the L2 penalty does not shrink it.

## 4. Why not ordinary linear regression?

A linear regression would fit `p = b + w^T x`. That can produce values below 0
or above 1, and its errors have the wrong variance structure for a 0/1 target.
Squashing the linear score fixes both problems. The price is that the model is
no longer solved by a closed-form equation; we optimise it numerically.

## 5. Likelihood and cross-entropy

Assume labels are Bernoulli with probability `p_i`. The likelihood of the
observed training labels is:

```
L(w, b) = product_i p_i^y_i (1 - p_i)^(1 - y_i)
```

Maximising the likelihood is the same as minimising the negative log-likelihood
(the **log loss** or **binary cross-entropy**):

```
J(w, b) = -(1/n) sum_i [ y_i log(p_i) + (1 - y_i) log(1 - p_i) ]
```

Two sanity checks:

- If `y = 1` and `p = 1`, that row contributes `0`.
- If `y = 1` and `p -> 0`, that row contributes a very large positive cost.

We usually add L2 regularisation to stop coefficients from becoming huge,
especially when features are correlated or separate the classes perfectly:

```
J_reg(w, b) = J(w, b) + (lambda / (2n)) ||w||_2^2
```

Only weights are penalised; the intercept is not. Larger `lambda` means more
shrinkage. scikit-learn parameterises this with `C`, where `C = 1 / lambda`
approximately, so **smaller `C` means stronger regularisation**.

## 6. Gradient descent

The gradient of the regularised objective is:

```
dJ/dw = (1/n) X^T (p - y) + (lambda/n) w
dJ/db = (1/n) sum_i (p_i - y_i)
```

The update rule is:

```
w <- w - alpha * dJ/dw
b <- b - alpha * dJ/db
```

where `alpha` is the learning rate. The term `(p - y)` is the prediction error;
the gradient is a weighted average of feature values, so features on larger
scales produce larger gradients. That is why we standardise numeric features
before fitting a linear model.

The log-loss with L2 regularisation is convex, so gradient descent converges to
the global minimum for a fixed learning rate (assuming the rate is small
enough). In practice, scikit-learn uses more efficient solvers such as LBFGS.

## 7. The complete pipeline

A production pipeline is not just the logistic-regression equation:

1. **Split first.** Group by patient so one patient's admissions cannot appear
   in both train and test.
2. **Impute missing values.** Use median for numeric columns and most-frequent
   for categorical columns. Fit the imputer on training data only.
3. **Encode categories.** One-hot encode nominal columns. Keep
   `handle_unknown="ignore"` so an unseen category at prediction time does not
   crash the model.
4. **Scale numeric features.** Use training means and standard deviations only.
5. **Fit logistic regression** on the encoded training matrix.
6. **Correct undersampled probabilities** (see below) before reporting them.
7. **Evaluate on validation**, choose `C`, then evaluate test once.

Doing steps 2-4 inside a scikit-learn `Pipeline` prevents data leakage: the
validation and test sets never influence the imputer, encoder or scaler.

## 8. Undersampling and the intercept correction

The original training data is about 11.4% positive. The project undersamples
negative training rows to make the training set 35% positive. This changes the
base rate that the intercept learns.

Let `r` be the fraction of available negative rows kept:

```
r = negatives_kept / negatives_available
```

Then the model's odds are too large by a factor of `1/r`. Correct every
predicted probability with:

```
p_true = sigmoid( logit(p_model) + log(r) )
```

Equivalently:

```
odds_true = odds_model * r
p_true = odds_true / (1 + odds_true)
```

Rank-based metrics such as ROC-AUC and PR-AUC are unchanged by this monotone
transform. Brier score, calibration curves and every quoted probability are
wrong without it. Store `r` with the fitted model.

Do not also use `class_weight="balanced"`: the undersampling already changes the
intercept. Doing both applies an imbalance correction twice.

## 9. Evaluation

- **PR-AUC (average precision)** is the primary metric. It focuses on the
  positive class and is more informative than accuracy when positives are rare.
- **ROC-AUC** measures ranking across all thresholds. It can look optimistic
  when the positive class is rare.
- **Accuracy** is misleading here: predicting "no" for everyone gets about
  88.6% accuracy while finding no positive patients.
- **Capacity table** asks: if we flag the top 10% highest-risk admissions, how
  many true readmissions do we catch? It needs no threshold and is
  operationally useful.
- **Brier score** is mean squared error of probabilities. Lower is better.
- **Calibration** checks whether predicted probabilities match observed rates.
  A calibration slope near 1 and intercept near 0 is good.
- **Threshold** is a decision choice, not something logistic regression picks
  for you. Choose it using validation data and the costs of false positives and
  false negatives.

For this project, evaluate validation first. Test is touched once, at the end,
and is never used to choose `C` or a threshold.

## 10. What to inspect after fitting

- Coefficient signs and magnitudes, after accounting for scaling and reference
  categories.
- Validation PR-AUC versus the dummy baseline (`positive prevalence`).
- Corrected Brier score versus the base-rate Brier score.
- Calibration slope/intercept and reliability curve.
- Train-versus-validation gap, to catch memorisation.
- Capacity at 2%, 5%, 10%, and 20% of admissions.

One-hot encoding means each coefficient is relative to the dropped reference
category. A positive coefficient for a category means it is associated with
higher readmission odds than the reference, holding the other encoded features
constant. Correlation and omitted variables still prevent causal conclusions.
