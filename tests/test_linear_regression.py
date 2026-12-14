"""Tests for backburner.linear_models.LinearRegression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge as SkRidge

from backburner import NotFittedError
from backburner.linear_models import LinearRegression


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X @ np.array([1.5, -2.0, 0.0, 0.7]) + 3.0 + rng.normal(scale=0.3, size=200)
    return X, y


def test_recovers_exact_line_by_hand() -> None:
    # y = 2x + 1 passes through all three points, so OLS must return it.
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1.0, 3.0, 5.0])
    model = LinearRegression().fit(X, y)
    assert model.coef_ == pytest.approx([2.0])
    assert model.intercept_ == pytest.approx(1.0)
    assert model.predict(np.array([[10.0]])) == pytest.approx([21.0])
    assert model.score(X, y) == pytest.approx(1.0)


def test_hand_computed_noisy_fit() -> None:
    # x = (0, 1, 2), y = (0, 1, 1): slope = Sxy/Sxx = 1/2, intercept = 1/6.
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 1.0])
    model = LinearRegression().fit(X, y)
    assert model.coef_ == pytest.approx([0.5])
    assert model.intercept_ == pytest.approx(1.0 / 6.0)


def test_ridge_hand_computed_single_feature() -> None:
    # One centered feature: w = Sxy / (Sxx + n*alpha).
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([-2.0, 0.0, 2.0])
    alpha = 0.5
    model = LinearRegression(alpha=alpha).fit(X, y)
    assert model.coef_ == pytest.approx([4.0 / (2.0 + 3 * alpha)])
    assert model.intercept_ == pytest.approx(0.0)


def test_matches_sklearn_ols(regression_data) -> None:
    X, y = regression_data
    ours = LinearRegression().fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-10)
    assert ours.intercept_ == pytest.approx(ref.intercept_)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-10)


def test_matches_sklearn_ridge(regression_data) -> None:
    X, y = regression_data
    alpha = 0.3
    ours = LinearRegression(alpha=alpha).fit(X, y)
    # sklearn minimizes ||y - Xw||^2 + a||w||^2, i.e. a = n * alpha here.
    ref = SkRidge(alpha=alpha * X.shape[0]).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-8)
    assert ours.intercept_ == pytest.approx(ref.intercept_)


@pytest.mark.parametrize("alpha", [0.0, 0.2])
def test_gradient_descent_agrees_with_direct_solver(regression_data, alpha) -> None:
    X, y = regression_data
    direct = LinearRegression(alpha=alpha).fit(X, y)
    gd = LinearRegression(
        alpha=alpha, solver="gd", learning_rate=0.1, max_iter=5000, tol=1e-14
    ).fit(X, y)
    np.testing.assert_allclose(gd.coef_, direct.coef_, atol=1e-5)
    assert gd.intercept_ == pytest.approx(direct.intercept_, abs=1e-5)
    # The objective must never increase for a small enough step.
    assert np.all(np.diff(gd.loss_history_) <= 1e-12)
    assert gd.loss_history_.shape == (gd.n_iter_ + 1,)


def test_no_intercept(regression_data) -> None:
    X, y = regression_data
    ours = LinearRegression(fit_intercept=False).fit(X, y)
    ref = SkLinearRegression(fit_intercept=False).fit(X, y)
    assert ours.intercept_ == 0.0
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-10)


def test_collinear_features_give_minimum_norm_solution() -> None:
    # Two identical columns: infinitely many OLS solutions; lstsq must return
    # the minimum-norm one (weight shared equally) instead of failing.
    x = np.arange(6, dtype=float)
    X = np.column_stack([x, x])
    y = 4.0 * x + 1.0
    model = LinearRegression().fit(X, y)
    assert model.coef_ == pytest.approx([2.0, 2.0])
    np.testing.assert_allclose(model.predict(X), y, atol=1e-9)


def test_constant_target() -> None:
    X = np.random.default_rng(1).normal(size=(10, 2))
    model = LinearRegression().fit(X, np.full(10, 7.0))
    np.testing.assert_allclose(model.coef_, 0.0, atol=1e-12)
    assert model.intercept_ == pytest.approx(7.0)


def test_output_contract(regression_data) -> None:
    X, y = regression_data
    model = LinearRegression()
    assert model.fit(X, y) is model
    assert model.coef_.shape == (4,)
    assert isinstance(model.intercept_, float)
    assert model.n_features_in_ == 4
    assert model.predict(X[:7]).shape == (7,)
    assert model.n_iter_ == 0 and model.converged_


def test_fit_does_not_mutate_inputs_or_config(regression_data) -> None:
    X, y = regression_data
    X_copy, y_copy = X.copy(), y.copy()
    model = LinearRegression(alpha=0.1)
    before = model.get_params()
    model.fit(X, y)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    assert model.get_params() == before


def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        LinearRegression().predict(np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("X", "y", "match"),
    [
        (np.zeros(5), np.zeros(5), "2-dimensional"),
        (np.zeros((5, 2)), np.zeros((5, 1)), "1-dimensional"),
        (np.zeros((5, 2)), np.zeros(4), "inconsistent"),
        (np.array([[1.0, np.nan]]), np.array([1.0]), "NaN"),
        (np.array([[1.0, np.inf]]), np.array([1.0]), "NaN or infinity"),
        (np.zeros((0, 2)), np.zeros(0), "at least 1"),
        ([["a", "b"]], [1.0], "numeric"),
    ],
)
def test_invalid_data_raises(X, y, match) -> None:
    with pytest.raises(ValueError, match=match):
        LinearRegression().fit(X, y)


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"alpha": -1.0}, ValueError),
        ({"alpha": "big"}, TypeError),
        ({"solver": "newton"}, ValueError),
        ({"learning_rate": 0.0}, ValueError),
        ({"max_iter": 0}, ValueError),
        ({"max_iter": 2.5}, TypeError),
        ({"fit_intercept": 1}, TypeError),
    ],
)
def test_invalid_hyperparameters_raise(params, error) -> None:
    with pytest.raises(error):
        LinearRegression(**params).fit(np.zeros((3, 1)), np.zeros(3))


def test_predict_rejects_wrong_feature_count(regression_data) -> None:
    X, y = regression_data
    model = LinearRegression().fit(X, y)
    with pytest.raises(ValueError, match="4 features"):
        model.predict(X[:, :3])


def test_gradient_descent_divergence_is_reported() -> None:
    X = np.array([[1000.0], [2000.0], [3000.0]])
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises(FloatingPointError, match="diverged"):
        LinearRegression(solver="gd", learning_rate=1.0, max_iter=500).fit(X, y)


def test_params_roundtrip_and_clone() -> None:
    model = LinearRegression(alpha=0.5, solver="gd")
    assert model.get_params()["alpha"] == 0.5
    model.set_params(alpha=0.1)
    assert model.alpha == 0.1
    with pytest.raises(ValueError, match="Invalid parameter"):
        model.set_params(nope=1)
    twin = model.clone()
    assert twin is not model and twin.get_params() == model.get_params()
    assert "LinearRegression(alpha=0.1" in repr(model)
