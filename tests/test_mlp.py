"""Tests for backburner.neural_networks (multilayer perceptrons)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier as SkMLPClassifier
from sklearn.neural_network import MLPRegressor as SkMLPRegressor

from backburner import NotFittedError
from backburner.neural_networks import (
    MLPClassifier,
    MLPRegressor,
    init_mlp_weights,
    mlp_loss_and_gradients,
)
from backburner.neural_networks._mlp import (
    _activate,
    _activation_derivative,
    _forward,
)

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([0, 1, 1, 0])


def _moons(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half circles: a standard nonlinear benchmark."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n_samples)
    angle = rng.uniform(0.0, np.pi, size=n_samples)
    X = np.column_stack(
        [
            np.where(y == 0, np.cos(angle), 1.0 - np.cos(angle)),
            np.where(y == 0, np.sin(angle), 0.5 - np.sin(angle)),
        ]
    )
    X += rng.normal(scale=0.15, size=X.shape)
    return (X - X.mean(axis=0)) / X.std(axis=0), y


def _smooth_regression(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, size=(n_samples, 2))
    y = np.sin(2.0 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(scale=0.05, size=n_samples)
    return X, (y - y.mean()) / y.std()


# --------------------------------------------------------------------------
# Backpropagation
# --------------------------------------------------------------------------


def test_backprop_by_hand_on_one_unit_network() -> None:
    # x = 2, hidden a = relu(2 * 0.5 + 0.1) = 1.1, output o = 1.1 * (-2) + 0.3
    # = -1.9, target 1. Loss = (o - y)^2 / 2 = 2.9^2 / 2 = 4.205.
    # delta_2 = o - y = -2.9  ->  dW2 = a * delta_2 = -3.19, db2 = -2.9.
    # delta_1 = delta_2 * W2 * relu'(a) = 5.8  ->  dW1 = x * 5.8 = 11.6, db1 = 5.8.
    coefs = [np.array([[0.5]]), np.array([[-2.0]])]
    intercepts = [np.array([0.1]), np.array([0.3])]
    loss, coef_grads, intercept_grads = mlp_loss_and_gradients(
        np.array([[2.0]]), np.array([[1.0]]), coefs, intercepts, "relu", "squared", 0.0
    )
    assert loss == pytest.approx(4.205)
    assert coef_grads[1] == pytest.approx(np.array([[-3.19]]))
    assert intercept_grads[1] == pytest.approx([-2.9])
    assert coef_grads[0] == pytest.approx(np.array([[11.6]]))
    assert intercept_grads[0] == pytest.approx([5.8])


@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic"])
@pytest.mark.parametrize("loss", ["squared", "cross_entropy"])
@pytest.mark.parametrize("hidden", [(), (5,), (6, 4)])
def test_backprop_matches_finite_differences(activation, loss, hidden) -> None:
    rng = np.random.default_rng(42)
    n_samples, n_features, n_outputs = 12, 3, 3
    X = rng.normal(size=(n_samples, n_features))
    if loss == "squared":
        Y = rng.normal(size=(n_samples, n_outputs))
    else:
        Y = np.eye(n_outputs)[rng.integers(0, n_outputs, size=n_samples)]
    sizes = [n_features, *hidden, n_outputs]
    # Random (not freshly initialized) weights and non-zero biases, so no
    # term of the gradient vanishes by accident.
    coefs = [
        rng.normal(scale=0.7, size=s) for s in zip(sizes[:-1], sizes[1:], strict=True)
    ]
    intercepts = [rng.normal(scale=0.5, size=s) for s in sizes[1:]]
    alpha = 0.1

    _, coef_grads, intercept_grads = mlp_loss_and_gradients(
        X, Y, coefs, intercepts, activation, loss, alpha
    )

    def objective() -> float:
        return mlp_loss_and_gradients(X, Y, coefs, intercepts, activation, loss, alpha)[
            0
        ]

    step = 1e-6
    for params, grads in ((coefs, coef_grads), (intercepts, intercept_grads)):
        for array, grad in zip(params, grads, strict=True):
            numeric = np.empty_like(array)
            for index in np.ndindex(array.shape):
                original = array[index]
                array[index] = original + step
                up = objective()
                array[index] = original - step
                down = objective()
                array[index] = original
                numeric[index] = (up - down) / (2 * step)
            np.testing.assert_allclose(grad, numeric, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic"])
def test_activation_derivative_matches_finite_differences(activation) -> None:
    z = np.array([-2.0, -0.3, 0.4, 1.7])
    step = 1e-6
    numeric = (_activate(z + step, activation) - _activate(z - step, activation)) / (
        2 * step
    )
    analytic = _activation_derivative(_activate(z, activation), activation)
    np.testing.assert_allclose(analytic, numeric, atol=1e-8)


def test_forward_pass_shapes_and_linear_output() -> None:
    rng = np.random.default_rng(0)
    coefs, intercepts = init_mlp_weights([4, 7, 3, 2], "tanh", rng)
    activations = _forward(rng.normal(size=(5, 4)), coefs, intercepts, "tanh")
    assert [a.shape for a in activations] == [(5, 4), (5, 7), (5, 3), (5, 2)]
    # Hidden layers are squashed; the output layer is linear.
    np.testing.assert_allclose(
        activations[-1], activations[-2] @ coefs[-1] + intercepts[-1]
    )
    assert np.all(np.abs(activations[1]) <= 1.0)


def test_initialization_scales() -> None:
    rng = np.random.default_rng(0)
    coefs, intercepts = init_mlp_weights([400, 300, 10], "relu", rng)
    # He: std = sqrt(2 / fan_in) for the layer feeding a ReLU.
    assert coefs[0].std() == pytest.approx(np.sqrt(2.0 / 400), rel=0.02)
    # Glorot uniform for the linear output layer: |w| <= sqrt(6 / (in + out)).
    bound = np.sqrt(6.0 / 310)
    assert np.abs(coefs[1]).max() <= bound
    assert coefs[1].std() == pytest.approx(bound / np.sqrt(3.0), rel=0.05)
    assert all(np.all(b == 0.0) for b in intercepts)
    tanh_coefs, _ = init_mlp_weights([400, 300, 10], "tanh", rng)
    assert np.abs(tanh_coefs[0]).max() <= np.sqrt(6.0 / 700)


# --------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------


@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic"])
@pytest.mark.parametrize("solver", ["adam", "sgd"])
def test_learns_xor(activation, solver) -> None:
    # XOR is not linearly separable, so this only passes if the hidden layer
    # and its gradients work.
    model = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation=activation,
        solver=solver,
        learning_rate=0.05 if solver == "adam" else 0.5,
        alpha=0.0,
        batch_size=4,
        max_epochs=3000,
        tol=0.0,
        n_iter_no_change=3000,
        random_state=0,
    ).fit(XOR_X, XOR_Y)
    np.testing.assert_array_equal(model.predict(XOR_X), XOR_Y)
    assert model.loss_curve_[-1] < 0.1 < model.loss_curve_[0]


def test_linear_network_cannot_learn_xor() -> None:
    # Control for the test above: without a hidden layer the best possible
    # accuracy on XOR is 3/4.
    model = MLPClassifier(
        hidden_layer_sizes=(), learning_rate=0.05, max_epochs=500, random_state=0
    ).fit(XOR_X, XOR_Y)
    assert model.score(XOR_X, XOR_Y) <= 0.75


def test_no_hidden_layer_regressor_recovers_linear_function() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.7
    model = MLPRegressor(
        hidden_layer_sizes=(),
        alpha=0.0,
        learning_rate=0.02,
        max_epochs=400,
        tol=0.0,
        n_iter_no_change=400,
        random_state=0,
    ).fit(X, y)
    np.testing.assert_allclose(model.coefs_[0][:, 0], [1.0, -2.0, 0.5], atol=1e-3)
    assert model.intercepts_[0][0] == pytest.approx(0.7, abs=1e-3)


def test_classifier_comparable_to_sklearn() -> None:
    X_train, y_train = _moons(600, seed=0)
    X_test, y_test = _moons(400, seed=1)
    ours = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        learning_rate=0.01,
        alpha=1e-4,
        max_epochs=200,
        random_state=0,
    ).fit(X_train, y_train)
    ref = SkMLPClassifier(
        hidden_layer_sizes=(32, 16),
        learning_rate_init=0.01,
        batch_size=32,
        max_iter=200,
        random_state=0,
    ).fit(X_train, y_train)
    # Different initial weights and shuffles mean the two networks are not
    # identical; they should both solve the problem about equally well.
    ours_acc = ours.score(X_test, y_test)
    ref_acc = ref.score(X_test, y_test)
    assert ours_acc > 0.93
    assert abs(ours_acc - ref_acc) < 0.04
    agreement = np.mean(ours.predict(X_test) == ref.predict(X_test))
    assert agreement > 0.93


def test_regressor_comparable_to_sklearn() -> None:
    X_train, y_train = _smooth_regression(800, seed=0)
    X_test, y_test = _smooth_regression(400, seed=1)
    ours = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="tanh",
        learning_rate=0.01,
        max_epochs=300,
        tol=1e-5,
        random_state=0,
    ).fit(X_train, y_train)
    ref = SkMLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="tanh",
        learning_rate_init=0.01,
        batch_size=32,
        max_iter=300,
        tol=1e-5,
        random_state=0,
    ).fit(X_train, y_train)
    ours_r2 = ours.score(X_test, y_test)
    ref_r2 = ref.score(X_test, y_test)
    assert ours_r2 > 0.95
    assert abs(ours_r2 - ref_r2) < 0.04


def test_multiclass_with_string_labels() -> None:
    rng = np.random.default_rng(2)
    centers = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
    y_idx = rng.integers(0, 3, size=300)
    X = centers[y_idx] + rng.normal(size=(300, 2))
    names = np.array(["late", "early", "on_time"])
    model = MLPClassifier(
        hidden_layer_sizes=(16,), learning_rate=0.01, max_epochs=100, random_state=0
    ).fit(X, names[y_idx])
    assert model.classes_.tolist() == ["early", "late", "on_time"]
    proba = model.predict_proba(X)
    assert proba.shape == (300, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(
        model.predict(X), model.classes_[np.argmax(proba, axis=1)]
    )
    assert model.score(X, names[y_idx]) > 0.9


def test_l2_penalty_shrinks_weights() -> None:
    X, y = _smooth_regression(300, seed=3)
    common = dict(hidden_layer_sizes=(16,), max_epochs=60, tol=0.0, random_state=0)
    light = MLPRegressor(alpha=0.0, **common).fit(X, y)
    heavy = MLPRegressor(alpha=0.5, **common).fit(X, y)

    def norm(model: MLPRegressor) -> float:
        return sum(float(np.sum(W**2)) for W in model.coefs_)

    assert norm(heavy) < 0.5 * norm(light)


# --------------------------------------------------------------------------
# Determinism, stopping rules
# --------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["adam", "sgd"])
def test_same_seed_gives_identical_models(solver) -> None:
    X, y = _moons(200, seed=0)
    kwargs = dict(
        hidden_layer_sizes=(8, 4), solver=solver, max_epochs=15, early_stopping=True
    )
    first = MLPClassifier(random_state=7, **kwargs).fit(X, y)
    second = MLPClassifier(random_state=7, **kwargs).fit(X, y)
    other = MLPClassifier(random_state=8, **kwargs).fit(X, y)
    for a, b in zip(
        first.coefs_ + first.intercepts_,
        second.coefs_ + second.intercepts_,
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(first.loss_curve_, second.loss_curve_)
    np.testing.assert_array_equal(first.validation_scores_, second.validation_scores_)
    assert not np.array_equal(first.coefs_[0], other.coefs_[0])
    # A Generator is accepted too and is consumed, so a fresh one with the
    # same seed reproduces the int-seeded run.
    from_generator = MLPClassifier(random_state=np.random.default_rng(7), **kwargs)
    np.testing.assert_array_equal(from_generator.fit(X, y).coefs_[0], first.coefs_[0])


def test_training_loss_stopping_rule() -> None:
    X, y = _moons(200, seed=0)
    model = MLPClassifier(
        hidden_layer_sizes=(8,),
        learning_rate=0.01,
        max_epochs=1000,
        tol=1e-3,
        n_iter_no_change=5,
        random_state=0,
    ).fit(X, y)
    assert model.n_epochs_ < 1000
    assert model.loss_curve_.shape == (model.n_epochs_,)
    assert model.validation_scores_.shape == (0,)
    assert model.best_validation_score_ is None
    # Replay the documented rule on the recorded curve: an epoch is "stale"
    # unless it beats the best loss so far by more than tol, and training
    # stops at the first run of 5 stale epochs. That must happen exactly at
    # the last recorded epoch and never earlier.
    best, stale, stopped_at = np.inf, 0, None
    for epoch, loss in enumerate(model.loss_curve_, start=1):
        stale = 0 if loss < best - 1e-3 else stale + 1
        best = min(best, loss)
        if stale >= 5:
            stopped_at = epoch
            break
    assert stopped_at == model.n_epochs_


def test_early_stopping_keeps_best_weights() -> None:
    X, y = _moons(300, seed=0)
    # Noisy labels so the validation score plateaus quickly.
    y = np.where(np.random.default_rng(1).random(300) < 0.2, 1 - y, y)
    seed, fraction, patience = 3, 0.2, 5
    model = MLPClassifier(
        hidden_layer_sizes=(32,),
        learning_rate=0.01,
        max_epochs=500,
        tol=0.0,
        early_stopping=True,
        validation_fraction=fraction,
        n_iter_no_change=patience,
        random_state=seed,
    ).fit(X, y)
    scores = model.validation_scores_
    assert model.n_epochs_ < 500
    assert scores.shape == model.loss_curve_.shape == (model.n_epochs_,)
    assert model.best_validation_score_ == scores.max()
    # With tol=0 the best epoch is followed by exactly `patience` epochs
    # that did not beat it.
    assert int(np.argmax(scores)) == model.n_epochs_ - 1 - patience
    # The validation rows are the first 20% of the first permutation drawn
    # from the seeded generator. Scoring them with the final model must give
    # the best score, which proves the best-epoch weights were restored.
    held_out = np.random.default_rng(seed).permutation(300)[: int(300 * fraction)]
    assert model.score(X[held_out], y[held_out]) == pytest.approx(scores.max())


def test_regressor_early_stopping_uses_negative_mse() -> None:
    X, y = _smooth_regression(300, seed=0)
    model = MLPRegressor(
        hidden_layer_sizes=(16,),
        learning_rate=0.01,
        max_epochs=40,
        early_stopping=True,
        random_state=0,
    ).fit(X, y)
    assert np.all(model.validation_scores_ <= 0.0)
    assert model.best_validation_score_ == model.validation_scores_.max()
    assert model.validation_scores_[-1] > model.validation_scores_[0]


def test_divergence_is_reported() -> None:
    X, y = _smooth_regression(100, seed=0)
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(FloatingPointError, match="diverged"),
    ):
        MLPRegressor(
            hidden_layer_sizes=(8,),
            solver="sgd",
            learning_rate=1e6,
            max_epochs=50,
            random_state=0,
        ).fit(X * 1e3, y)


# --------------------------------------------------------------------------
# Output contract and errors
# --------------------------------------------------------------------------


def test_output_contract() -> None:
    X, y = _moons(120, seed=0)
    clf = MLPClassifier(hidden_layer_sizes=(6, 5), max_epochs=5, random_state=0)
    assert clf.fit(X, y) is clf
    assert [W.shape for W in clf.coefs_] == [(2, 6), (6, 5), (5, 2)]
    assert [b.shape for b in clf.intercepts_] == [(6,), (5,), (2,)]
    assert clf.n_layers_ == 4 and clf.n_features_in_ == 2
    assert clf.classes_.tolist() == [0, 1]
    assert clf.n_epochs_ == 5 and clf.loss_curve_.shape == (5,)
    assert clf.predict(X[:9]).shape == (9,)
    assert clf.predict_proba(X[:9]).shape == (9, 2)

    Xr, yr = _smooth_regression(120, seed=0)
    reg = MLPRegressor(hidden_layer_sizes=[7], max_epochs=5, random_state=0)
    assert reg.fit(Xr, yr) is reg
    assert [W.shape for W in reg.coefs_] == [(2, 7), (7, 1)]
    prediction = reg.predict(Xr[:9])
    assert prediction.shape == (9,) and prediction.dtype == np.float64


def test_batch_size_larger_than_data_is_full_batch() -> None:
    X, y = _smooth_regression(50, seed=0)
    kwargs = dict(hidden_layer_sizes=(4,), max_epochs=10, tol=0.0, random_state=0)
    huge = MLPRegressor(batch_size=10_000, **kwargs).fit(X, y)
    exact = MLPRegressor(batch_size=50, **kwargs).fit(X, y)
    np.testing.assert_array_equal(huge.coefs_[0], exact.coefs_[0])


def test_fit_does_not_mutate_inputs_or_config() -> None:
    X, y = _moons(80, seed=0)
    X_copy, y_copy = X.copy(), y.copy()
    model = MLPClassifier(hidden_layer_sizes=(4,), max_epochs=5, random_state=0)
    before = model.get_params()
    model.fit(X, y)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    assert model.get_params() == before
    assert model.clone().get_params() == before


@pytest.mark.parametrize("estimator", [MLPClassifier, MLPRegressor])
def test_use_before_fit_raises(estimator) -> None:
    with pytest.raises(NotFittedError):
        estimator().predict(np.zeros((2, 2)))


def test_predict_proba_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        MLPClassifier().predict_proba(np.zeros((2, 2)))


@pytest.mark.parametrize("estimator", [MLPClassifier, MLPRegressor])
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"hidden_layer_sizes": 10}, TypeError),
        ({"hidden_layer_sizes": (10, 0)}, ValueError),
        ({"hidden_layer_sizes": (2.5,)}, TypeError),
        ({"activation": "swish"}, ValueError),
        ({"solver": "lbfgs"}, ValueError),
        ({"alpha": -1.0}, ValueError),
        ({"batch_size": 0}, ValueError),
        ({"learning_rate": 0.0}, ValueError),
        ({"momentum": 1.0}, ValueError),
        ({"max_epochs": 0}, ValueError),
        ({"tol": -1e-3}, ValueError),
        ({"early_stopping": "yes"}, TypeError),
        ({"validation_fraction": 1.0}, ValueError),
        ({"n_iter_no_change": 0}, ValueError),
        ({"random_state": -1}, ValueError),
        ({"random_state": "seed"}, ValueError),
    ],
)
def test_invalid_hyperparameters_raise(estimator, params, error) -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)
    with pytest.raises(error):
        estimator(**params).fit(X, np.array([0, 1, 0, 1, 0, 1]))


def test_invalid_data_raises() -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="2-dimensional"):
        MLPClassifier().fit(X[:, 0], y)
    with pytest.raises(ValueError, match="inconsistent"):
        MLPRegressor().fit(X, y[:5])
    with pytest.raises(ValueError, match="at least 2 classes"):
        MLPClassifier().fit(X, np.zeros(6, dtype=int))
    with pytest.raises(ValueError, match="discrete"):
        MLPClassifier().fit(X, np.linspace(0.1, 0.9, 6))
    with pytest.raises(ValueError, match="early_stopping needs"):
        MLPRegressor(early_stopping=True).fit(X[:1], np.array([1.0]))
    model = MLPRegressor(hidden_layer_sizes=(3,), max_epochs=2, random_state=0)
    model.fit(X, y.astype(float))
    with pytest.raises(ValueError, match="2 features"):
        model.predict(np.zeros((3, 4)))


@pytest.mark.parametrize("sizes", [[1], [1, -2, 1], [1, 0]])
def test_weight_initialization_requires_valid_widths(sizes) -> None:
    with pytest.raises(ValueError, match="layer_sizes"):
        init_mlp_weights(sizes, "relu", np.random.default_rng(1))


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"activation": "typo"}, "activation"),
        ({"loss": "typo"}, "loss"),
        ({"alpha": -1.0}, "alpha"),
        ({"coefs": []}, "weight matrix"),
        ({"intercepts": [np.zeros(3)]}, "Layer 0"),
        ({"Y": np.ones((1, 2))}, "Y must have shape"),
        ({"Y": np.ones((4, 1))}, "Y must have shape"),
        ({"Y": np.ones((4, 2))}, "probability distribution"),
    ],
)
def test_public_gradient_helper_rejects_invalid_inputs(patch, message) -> None:
    # In particular, a single target row must never broadcast over the batch.
    weights, biases = init_mlp_weights([2, 2], "relu", np.random.default_rng(0))
    kwargs = dict(
        X=XOR_X,
        Y=np.eye(2)[XOR_Y],
        coefs=weights,
        intercepts=biases,
        activation="relu",
        loss="cross_entropy",
        alpha=0.0,
    )
    with pytest.raises(ValueError, match=message):
        mlp_loss_and_gradients(**(kwargs | patch))
