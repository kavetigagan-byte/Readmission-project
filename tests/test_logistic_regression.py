"""Tests for the educational from-scratch logistic-regression implementation."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from logistic_regression_from_scratch import (
    ScratchLogisticRegression,
    binary_cross_entropy,
    log_loss_and_gradients,
    sigmoid,
)


def test_sigmoid_is_stable_and_has_expected_values():
    z = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    p = sigmoid(z)
    assert np.all(np.isfinite(p))
    assert p[0] == 0.0
    assert p[-1] == 1.0
    assert p[2] == 0.5
    assert np.allclose(p[1:4], [0.26894142, 0.5, 0.73105858])


def test_binary_cross_entropy_is_zero_for_confident_correct_predictions():
    assert binary_cross_entropy([1, 0], [1.0, 0.0]) < 1e-12
    assert binary_cross_entropy([1], [0.5]) == np.log(2.0)


def test_analytic_gradient_matches_finite_differences():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(25, 4))
    y = rng.integers(0, 2, size=25).astype(float)
    w = rng.normal(size=4)
    b = 0.3
    l2 = 0.7

    _, grad_w, grad_b = log_loss_and_gradients(X, y, w, b, l2=l2)

    eps = 1e-6
    numeric_w = np.empty_like(w)
    for j in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        loss_plus, _, _ = log_loss_and_gradients(X, y, w_plus, b, l2=l2)
        loss_minus, _, _ = log_loss_and_gradients(X, y, w_minus, b, l2=l2)
        numeric_w[j] = (loss_plus - loss_minus) / (2 * eps)

    loss_plus, _, _ = log_loss_and_gradients(X, y, w, b + eps, l2=l2)
    loss_minus, _, _ = log_loss_and_gradients(X, y, w, b - eps, l2=l2)
    numeric_b = (loss_plus - loss_minus) / (2 * eps)

    assert np.allclose(grad_w, numeric_w, atol=1e-7)
    assert np.isclose(grad_b, numeric_b, atol=1e-7)


def test_learning_reduces_loss_and_separates_a_simple_problem():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 2))
    y = (2.5 * X[:, 0] - 1.5 * X[:, 1] > 0).astype(int)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = ScratchLogisticRegression(learning_rate=0.5, n_iters=5_000, tol=1e-9)
    model.fit(Xs, y)

    assert model.loss_history_[-1] < model.loss_history_[0]
    assert np.mean(model.predict(Xs) == y) > 0.95


def test_matches_sklearn_at_the_optimum_without_regularisation():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(500, 3))
    true_w = np.array([1.2, -0.8, 0.4])
    z = X @ true_w - 0.3
    p = sigmoid(z)
    y = rng.binomial(1, p)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    ours = ScratchLogisticRegression(learning_rate=0.5, n_iters=20_000, tol=1e-10)
    ours.fit(Xs, y)
    ref = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=10_000, tol=1e-12)
    ref.fit(Xs, y)

    assert np.allclose(ours.coef_, ref.coef_[0], atol=2e-3)
    assert np.isclose(ours.intercept_, ref.intercept_[0], atol=2e-3)
    assert np.allclose(ours.predict_proba(Xs)[:, 1], ref.predict_proba(Xs)[:, 1], atol=2e-3)
