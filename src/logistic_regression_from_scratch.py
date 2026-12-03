"""A small, readable logistic-regression implementation for learning.

This module is intentionally dependency-light: NumPy only.  It is *not* the
production model used by the project -- scikit-learn is faster, more stable and
better tested.  It exists so every quantity in the production model can be
traced back to a formula.

Model
-----
For one row x with d features:

    z = b + w_1 x_1 + ... + w_d x_d
    p = sigmoid(z) = 1 / (1 + exp(-z))
    y_hat = 1 if p >= threshold else 0

Training minimises mean binary cross-entropy plus L2 regularisation:

    L(w, b) = -(1/n) sum_i [y_i log(p_i) + (1-y_i) log(1-p_i)]
              + (lambda / (2n)) ||w||_2^2

The gradients are:

    dL/dw = (1/n) X^T (p - y) + (lambda/n) w
    dL/db = (1/n) sum_i (p_i - y_i)

Run the test suite with:

    pytest tests/test_logistic_regression.py
"""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    """Numerically stable logistic function.

    The naive expression ``1 / (1 + exp(-z))`` overflows for very negative z.
    We use the equivalent branch written in terms of ``exp(-abs(z))``.
    """
    z = np.asarray(z, dtype=np.float64)
    exp_neg_abs = np.exp(-np.abs(z))
    return np.where(
        z >= 0.0,
        1.0 / (1.0 + exp_neg_abs),
        exp_neg_abs / (1.0 + exp_neg_abs),
    )


def binary_cross_entropy(y_true, y_prob, eps: float = 1e-15) -> float:
    """Mean binary cross-entropy for labels in {0, 1}."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(
        -np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob))
    )


def log_loss_and_gradients(X, y, weights, intercept, l2=0.0):
    """Return (loss, grad_weights, grad_intercept) for the training objective.

    The loss is computed with ``logaddexp(0, z) - y*z`` instead of
    ``log(sigmoid(z))`` to avoid taking the logarithm of a rounded probability.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n, d = X.shape

    z = X @ weights + intercept
    # -[y log p + (1-y) log(1-p)] = log(1 + exp(z)) - y*z
    data_loss = np.mean(np.logaddexp(0.0, z) - y * z)
    reg_loss = (l2 / (2.0 * n)) * float(weights @ weights)
    loss = float(data_loss + reg_loss)

    p = sigmoid(z)
    residual = p - y
    grad_weights = (X.T @ residual) / n + (l2 / n) * weights
    grad_intercept = float(np.mean(residual))
    return loss, grad_weights, grad_intercept


class ScratchLogisticRegression:
    """Logistic regression trained with full-batch gradient descent.

    Parameters
    ----------
    learning_rate:
        Step size for gradient descent. Standardise features first; otherwise
        the same learning rate means different things for different columns.
    n_iters:
        Maximum number of gradient steps.
    l2:
        Strength of L2 regularisation. ``0`` means no penalty.
    fit_intercept:
        Whether to learn the intercept ``b``.
    tol:
        Stop early when the maximum absolute gradient component is below this.
    verbose:
        Print the loss periodically.

    Attributes
    ----------
    coef_:
        Learned weight vector, shape ``(n_features,)``.
    intercept_:
        Learned scalar bias (or 0.0 when ``fit_intercept=False``).
    loss_history_:
        Objective value at each optimisation step.
    n_iter_:
        Number of gradient steps actually run.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_iters: int = 5_000,
        l2: float = 0.0,
        fit_intercept: bool = True,
        tol: float = 1e-8,
        verbose: bool = False,
    ):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.l2 = l2
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.verbose = verbose

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array")
        if len(X) != len(y):
            raise ValueError("X and y have different numbers of rows")
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("y must contain only 0 and 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        n, d = X.shape
        self.coef_ = np.zeros(d, dtype=np.float64)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for iteration in range(self.n_iters):
            loss, grad_w, grad_b = log_loss_and_gradients(
                X, y, self.coef_, self.intercept_, l2=self.l2
            )
            self.loss_history_.append(loss)

            if self.verbose and (iteration == 0 or (iteration + 1) % 500 == 0):
                print(f"iter {iteration + 1:5d}  loss={loss:.6f}")

            max_grad = max(
                float(np.max(np.abs(grad_w))) if d else 0.0,
                abs(grad_b) if self.fit_intercept else 0.0,
            )
            if max_grad < self.tol:
                self.n_iter_ = iteration + 1
                return self

            self.coef_ -= self.learning_rate * grad_w
            if self.fit_intercept:
                self.intercept_ -= self.learning_rate * grad_b

        self.n_iter_ = self.n_iters
        return self

    def decision_function(self, X):
        """Return the linear score z = Xw + b."""
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        """Return an ``(n, 2)`` array: [P(class 0), P(class 1)]."""
        p = sigmoid(self.decision_function(X))
        return np.column_stack((1.0 - p, p))

    def predict(self, X, threshold: float = 0.5):
        """Turn probabilities into hard labels at the chosen threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
