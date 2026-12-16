"""Tests for backburner.linear_models.LogisticRegression."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

from backburner import NotFittedError
from backburner._numerics import log_softmax, logsumexp, sigmoid, softmax
from backburner.linear_models import LogisticRegression
from backburner.linear_models._logistic_regression import _loss_and_gradient


def _make_data(
    n_classes: int, n_samples: int = 300, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Gaussian classes with standardized features."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=1.5, size=(n_classes, 4))
    y = rng.integers(0, n_classes, size=n_samples)
    X = centers[y] + rng.normal(size=(n_samples, 4))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


@pytest.fixture
def binary_data() -> tuple[np.ndarray, np.ndarray]:
    return _make_data(2)


@pytest.fixture
def multiclass_data() -> tuple[np.ndarray, np.ndarray]:
    return _make_data(3)


# --------------------------------------------------------------------------
# Numerically stable primitives
# --------------------------------------------------------------------------


def test_sigmoid_matches_definition_and_is_stable() -> None:
    z = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    np.testing.assert_allclose(sigmoid(z), 1.0 / (1.0 + np.exp(-z)), rtol=1e-15)
    # Underflow of exp(-|z|) to 0 is the correct limit, so only overflow,
    # invalid operations and division by zero count as failures.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        extreme = sigmoid(np.array([-1e4, -745.0, 745.0, 1e4]))
    assert np.all(np.isfinite(extreme))
    assert extreme[0] == 0.0 and extreme[-1] == 1.0


def test_logsumexp_and_softmax_are_stable() -> None:
    Z = np.array([[1000.0, 1000.0], [-1000.0, -1001.0], [0.0, np.log(3.0)]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        lse = logsumexp(Z)
        probs = softmax(Z)
        logp = log_softmax(Z)
    np.testing.assert_allclose(
        lse, [1000.0 + np.log(2.0), -1000.0 + np.log1p(np.exp(-1.0)), np.log(4.0)]
    )
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    np.testing.assert_allclose(probs[2], [0.25, 0.75])
    np.testing.assert_allclose(np.exp(logp), probs)


# --------------------------------------------------------------------------
# Gradient
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_classes", [2, 3, 4])
@pytest.mark.parametrize("weighted", [False, True])
def test_gradient_matches_finite_differences(n_classes, weighted) -> None:
    rng = np.random.default_rng(n_classes)
    X, y = _make_data(n_classes, n_samples=40, seed=n_classes)
    n_out = 1 if n_classes == 2 else n_classes
    coef = rng.normal(size=(n_out, X.shape[1]))
    intercept = rng.normal(size=n_out)
    weight = rng.uniform(0.5, 2.0, size=X.shape[0]) if weighted else np.ones(len(y))
    weight = weight / weight.sum()
    alpha = 0.3

    _, grad_coef, grad_intercept = _loss_and_gradient(
        X, y, weight, coef, intercept, alpha
    )

    def loss_at(theta: np.ndarray) -> float:
        c = theta[: coef.size].reshape(coef.shape)
        b = theta[coef.size :]
        return _loss_and_gradient(X, y, weight, c, b, alpha)[0]

    theta = np.concatenate([coef.ravel(), intercept])
    numeric = np.empty_like(theta)
    step = 1e-6
    for j in range(theta.size):
        up, down = theta.copy(), theta.copy()
        up[j] += step
        down[j] -= step
        numeric[j] = (loss_at(up) - loss_at(down)) / (2 * step)
    analytic = np.concatenate([grad_coef.ravel(), grad_intercept])
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-8)


# --------------------------------------------------------------------------
# Hand-checkable cases
# --------------------------------------------------------------------------


def test_first_gradient_step_by_hand() -> None:
    # From w = b = 0 every probability is 1/2, so the gradient is
    # mean((1/2 - y) x) = ((0.5)(-2) + (0.5)(-1) + (-0.5)(1) + (-0.5)(3)) / 4
    # = -0.875 for w and mean(1/2 - y) = 0 for b. One step of size 0.4 gives
    # w = 0.35, b = 0.
    X = np.array([[-2.0], [-1.0], [1.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression(learning_rate=0.4, max_iter=1).fit(X, y)
    assert model.coef_ == pytest.approx(np.array([[0.35]]))
    assert model.intercept_ == pytest.approx([0.0])
    assert model.loss_history_[0] == pytest.approx(np.log(2.0))
    assert model.n_iter_ == 1


def test_closed_form_optimum_by_hand() -> None:
    # x = (-1, +1), y = (0, 1). By symmetry b = 0 and the objective reduces to
    # log(1 + e^{-w}) + alpha/2 w^2, whose stationarity condition is
    # alpha * w = sigma(-w). Choosing alpha = sigma(-1) = 1/(1+e) makes the
    # exact minimizer w = 1.
    X = np.array([[-1.0], [1.0]])
    y = np.array([0, 1])
    alpha = 1.0 / (1.0 + np.e)
    model = LogisticRegression(
        alpha=alpha, learning_rate=0.5, max_iter=5000, tol=1e-16
    ).fit(X, y)
    assert model.coef_[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert model.intercept_[0] == pytest.approx(0.0, abs=1e-9)
    proba = model.predict_proba(np.array([[1.0]]))
    assert proba[0, 1] == pytest.approx(np.e / (1.0 + np.e), abs=1e-6)


# --------------------------------------------------------------------------
# Agreement with scikit-learn
# --------------------------------------------------------------------------


# Newer scikit-learn releases deprecate ``C`` in favor of ``alpha``; ``C`` is
# used here because it works across every version the project supports.
@pytest.mark.filterwarnings("ignore:'C' was deprecated:FutureWarning")
@pytest.mark.parametrize("class_weight", [None, "balanced"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_matches_sklearn_coefficients(n_classes, class_weight) -> None:
    X, y = _make_data(n_classes, seed=10 + n_classes)
    # Make the classes imbalanced so class_weight actually matters.
    keep = (y != 0) | (np.arange(len(y)) % 3 == 0)
    X, y = X[keep], y[keep]
    alpha = 0.05
    ours = LogisticRegression(
        alpha=alpha,
        class_weight=class_weight,
        learning_rate=0.5,
        max_iter=50_000,
        tol=1e-15,
    ).fit(X, y)
    # sklearn minimizes sum_i s_i * loss_i + ||W||^2 / (2C). Ours divides the
    # data term by sum_i s_i = n (true for both weightings), so the two agree
    # when 1 / C = n * alpha.
    ref = SkLogisticRegression(
        C=1.0 / (len(y) * alpha), class_weight=class_weight, tol=1e-12, max_iter=10_000
    ).fit(X, y)
    assert ours.converged_
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-5)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-5)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-5)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))


def test_loss_decreases_monotonically(multiclass_data) -> None:
    X, y = multiclass_data
    model = LogisticRegression(alpha=0.01, learning_rate=0.2, max_iter=300).fit(X, y)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)
    assert model.loss_history_[0] == pytest.approx(np.log(3.0))
    assert model.loss_history_.shape == (model.n_iter_ + 1,)


# --------------------------------------------------------------------------
# Output contract
# --------------------------------------------------------------------------


def test_binary_output_contract(binary_data) -> None:
    X, y = binary_data
    model = LogisticRegression(alpha=0.1)
    assert model.fit(X, y) is model
    assert model.coef_.shape == (1, 4)
    assert model.intercept_.shape == (1,)
    assert model.classes_.tolist() == [0, 1]
    assert model.n_features_in_ == 4
    assert model.decision_function(X[:7]).shape == (7,)
    proba = model.predict_proba(X[:7])
    assert proba.shape == (7, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    assert model.predict(X[:7]).shape == (7,)
    np.testing.assert_array_equal(
        model.predict(X), model.classes_[np.argmax(model.predict_proba(X), axis=1)]
    )
    assert model.score(X, y) > 0.8


def test_multiclass_output_contract(multiclass_data) -> None:
    X, y = multiclass_data
    model = LogisticRegression(alpha=0.1).fit(X, y)
    assert model.coef_.shape == (3, 4)
    assert model.intercept_.shape == (3,)
    assert model.decision_function(X[:5]).shape == (5, 3)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 3)
    assert np.all((proba >= 0) & (proba <= 1))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(
        model.predict(X), model.classes_[np.argmax(proba, axis=1)]
    )


def test_string_and_bool_labels(binary_data, multiclass_data) -> None:
    X, y = multiclass_data
    names = np.array(["late", "early", "on_time"])
    model = LogisticRegression(alpha=0.1).fit(X, names[y])
    assert model.classes_.tolist() == ["early", "late", "on_time"]
    assert set(model.predict(X)) <= set(names)
    reference = LogisticRegression(alpha=0.1).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), names[reference.predict(X)])

    Xb, yb = binary_data
    bool_model = LogisticRegression(alpha=0.1).fit(Xb, yb.astype(bool))
    assert bool_model.classes_.tolist() == [False, True]
    assert bool_model.predict(Xb).dtype == np.bool_


def test_no_intercept(binary_data) -> None:
    X, y = binary_data
    model = LogisticRegression(alpha=0.1, fit_intercept=False).fit(X, y)
    np.testing.assert_array_equal(model.intercept_, [0.0])


def test_balanced_weights_raise_minority_recall() -> None:
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(0.0, 1.0, (450, 2)), rng.normal(1.5, 1.0, (50, 2))])
    y = np.repeat([0, 1], [450, 50])
    plain = LogisticRegression(max_iter=3000).fit(X, y)
    balanced = LogisticRegression(class_weight="balanced", max_iter=3000).fit(X, y)
    minority = y == 1
    assert np.mean(balanced.predict(X)[minority] == 1) > np.mean(
        plain.predict(X)[minority] == 1
    )


def test_extreme_logits_stay_finite() -> None:
    # Unscaled, perfectly separable data drives |z| into the thousands.
    X = np.array([[-5000.0], [-4000.0], [4000.0], [5000.0]])
    y = np.array([0, 0, 1, 1])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        model = LogisticRegression(learning_rate=1.0, max_iter=50).fit(X, y)
        proba = model.predict_proba(np.array([[-1e6], [1e6]]))
    assert np.all(np.isfinite(model.loss_history_))
    assert np.all(np.isfinite(model.coef_))
    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba, [[1.0, 0.0], [0.0, 1.0]])

    X3 = np.array([[-5000.0], [0.0], [5000.0]] * 2)
    y3 = np.array([0, 1, 2] * 2)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        multi = LogisticRegression(learning_rate=1.0, max_iter=50).fit(X3, y3)
        proba3 = multi.predict_proba(np.array([[-1e6], [1e6]]))
    assert np.all(np.isfinite(multi.loss_history_))
    np.testing.assert_allclose(proba3.sum(axis=1), 1.0)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_divergence_with_finite_loss_is_reported(n_classes) -> None:
    # With learning_rate * alpha = 2 every step multiplies the weights by
    # about (1 - 2) = -1 and adds the data gradient, so the weights grow
    # without bound while the loss stays finite for a long time. This used to
    # return a useless model silently; it must raise instead.
    X, y = _make_data(n_classes)
    with pytest.raises(FloatingPointError, match="diverged"):
        LogisticRegression(alpha=1.0, learning_rate=2.0, max_iter=600).fit(X, y)
    # The same penalty with a stable step converges and stays monotone.
    stable = LogisticRegression(alpha=1.0, learning_rate=0.5, max_iter=600).fit(X, y)
    assert stable.converged_
    assert np.all(np.diff(stable.loss_history_) <= 1e-12)


def test_fit_does_not_mutate_inputs_or_config(binary_data) -> None:
    X, y = binary_data
    X_copy, y_copy = X.copy(), y.copy()
    model = LogisticRegression(alpha=0.1, class_weight="balanced")
    before = model.get_params()
    model.fit(X, y)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    assert model.get_params() == before


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


def test_single_class_raises() -> None:
    with pytest.raises(ValueError, match="at least 2 classes"):
        LogisticRegression().fit(np.zeros((4, 2)), np.ones(4, dtype=int))


def test_continuous_target_raises() -> None:
    with pytest.raises(ValueError, match="discrete"):
        LogisticRegression().fit(np.zeros((3, 1)), np.array([0.1, 0.7, 1.3]))


@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_use_before_fit_raises(method) -> None:
    with pytest.raises(NotFittedError):
        getattr(LogisticRegression(), method)(np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("X", "y", "match"),
    [
        (np.zeros(4), np.array([0, 1, 0, 1]), "2-dimensional"),
        (np.zeros((4, 2)), np.array([[0], [1], [0], [1]]), "1-dimensional"),
        (np.zeros((4, 2)), np.array([0, 1, 0]), "inconsistent"),
        (np.array([[np.nan], [1.0]]), np.array([0, 1]), "NaN"),
    ],
)
def test_invalid_data_raises(X, y, match) -> None:
    with pytest.raises(ValueError, match=match):
        LogisticRegression().fit(X, y)


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"alpha": -0.1}, ValueError),
        ({"alpha": "big"}, TypeError),
        ({"class_weight": "auto"}, ValueError),
        ({"learning_rate": 0.0}, ValueError),
        ({"max_iter": 0}, ValueError),
        ({"max_iter": 1.5}, TypeError),
        ({"tol": -1.0}, ValueError),
        ({"fit_intercept": 1}, TypeError),
    ],
)
def test_invalid_hyperparameters_raise(params, error) -> None:
    with pytest.raises(error):
        LogisticRegression(**params).fit(np.zeros((4, 1)), np.array([0, 1, 0, 1]))


def test_predict_rejects_wrong_feature_count(binary_data) -> None:
    X, y = binary_data
    model = LogisticRegression(max_iter=10).fit(X, y)
    with pytest.raises(ValueError, match="4 features"):
        model.predict(X[:, :3])


def test_large_common_logit_does_not_erase_multiclass_loss() -> None:
    Z = np.full((2, 3), 1e18)
    np.testing.assert_allclose(log_softmax(Z), -np.log(3))
    loss, _, _ = _loss_and_gradient(
        np.zeros((2, 1)),
        np.array([0, 1]),
        np.array([0.5, 0.5]),
        np.zeros((3, 1)),
        Z[0],
        0.0,
    )
    assert loss == pytest.approx(np.log(3))


@pytest.mark.parametrize("bad", [[1.0, np.nan], [1, 0.3], ["yes", None], [1, "yes"]])
def test_object_columns_cannot_hide_invalid_labels(bad) -> None:
    with pytest.raises(ValueError, match="y must contain"):
        LogisticRegression().fit([[1], [2]], np.array(bad, dtype=object))


def test_complex_features_cannot_silently_lose_the_imaginary_part() -> None:
    with pytest.raises(ValueError, match="Complex"):
        LogisticRegression().fit(np.array([[1j], [2j]]), [0, 1])
