"""Tests for backburner.ensembles gradient boosting."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier as SkGBClassifier
from sklearn.ensemble import GradientBoostingRegressor as SkGBRegressor

from backburner import NotFittedError
from backburner.ensembles import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4)).astype(np.float32).astype(np.float64)
    y = 2.0 * X[:, 0] + np.sin(3.0 * X[:, 1]) + X[:, 2] * X[:, 3]
    return X, y + rng.normal(scale=0.3, size=500)


@pytest.fixture
def classification_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 4)).astype(np.float32).astype(np.float64)
    logit = 2.0 * X[:, 0] - X[:, 1] ** 2 + 1.0
    y = (rng.uniform(size=500) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return X, y


# --------------------------------------------------------------------------
# Hand-computed stages
# --------------------------------------------------------------------------


def test_regressor_first_stages_by_hand() -> None:
    # F0 = mean = 4. Residuals (-3, -2, 2, 3): the stump splits at 2.5 with
    # leaf means -2.5 and +2.5. With learning rate 0.5:
    #   F1 = 4 -/+ 1.25 = (2.75, 2.75, 5.25, 5.25),  MSE = 1.8125.
    # New residuals (-1.75, -0.75, 0.75, 1.75): same split, leaves -/+ 1.25:
    #   F2 = (2.125, 2.125, 5.875, 5.875),  MSE = 0.640625.
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([1.0, 2.0, 6.0, 7.0])
    model = GradientBoostingRegressor(
        n_estimators=2, learning_rate=0.5, max_depth=1
    ).fit(X, y)
    assert model.init_ == pytest.approx(4.0)
    assert model.estimators_[0].threshold_[0] == pytest.approx(2.5)
    assert model.estimators_[0].value_[1:].tolist() == pytest.approx([-2.5, 2.5])
    assert model.estimators_[1].value_[1:].tolist() == pytest.approx([-1.25, 1.25])
    stages = list(model.staged_predict(X))
    assert stages[0].tolist() == pytest.approx([2.75, 2.75, 5.25, 5.25])
    assert stages[1].tolist() == pytest.approx([2.125, 2.125, 5.875, 5.875])
    assert model.predict(X).tolist() == pytest.approx(stages[1].tolist())
    assert model.train_score_.tolist() == pytest.approx([1.8125, 0.640625])


def test_classifier_first_stage_by_hand() -> None:
    # Balanced labels: F0 = log(1) = 0, p = 1/2, residuals -/+ 1/2. The stump
    # splits at 1.5. Newton leaf value = sum(r) / sum(p(1-p)) = -/+ 1 / 0.5
    # = -/+ 2, so with learning rate 1 the log-odds are -/+ 2 and
    #   P(y=1) = sigmoid(2),  log-loss = log(1 + exp(-2)).
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array(["no", "no", "yes", "yes"])
    model = GradientBoostingClassifier(
        n_estimators=1, learning_rate=1.0, max_depth=1
    ).fit(X, y)
    assert model.init_ == pytest.approx(0.0)
    assert model.estimators_[0].threshold_[0] == pytest.approx(1.5)
    assert model.decision_function(X).tolist() == pytest.approx([-2.0, -2.0, 2.0, 2.0])
    sig = 1.0 / (1.0 + np.exp(-2.0))
    np.testing.assert_allclose(
        model.predict_proba(X), [[sig, 1 - sig]] * 2 + [[1 - sig, sig]] * 2
    )
    assert model.predict(X).tolist() == ["no", "no", "yes", "yes"]
    assert model.train_score_.tolist() == pytest.approx([np.log1p(np.exp(-2.0))])


def test_classifier_initial_score_is_the_prior_log_odds() -> None:
    X = np.arange(8.0).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    model = GradientBoostingClassifier(n_estimators=1).fit(X, y)
    assert model.init_ == pytest.approx(np.log(0.25 / 0.75))


# --------------------------------------------------------------------------
# Boosting behavior
# --------------------------------------------------------------------------


def test_regressor_training_loss_decreases(regression_data) -> None:
    X, y = regression_data
    model = GradientBoostingRegressor(n_estimators=60).fit(X, y)
    assert model.train_score_.shape == (60,)
    # With the full sample, each stage is a least-squares step on the
    # residuals with step size <= 1, which cannot increase squared error.
    assert np.all(np.diff(model.train_score_) < 0)
    assert model.train_score_[-1] < 0.2 * np.var(y)
    assert model.train_score_[-1] == pytest.approx(np.mean((y - model.predict(X)) ** 2))


def test_classifier_training_loss_decreases(classification_data) -> None:
    X, y = classification_data
    model = GradientBoostingClassifier(n_estimators=60).fit(X, y)
    assert np.all(np.diff(model.train_score_) < 0)
    proba = model.predict_proba(X)[:, 1]
    log_loss = -np.mean(y * np.log(proba) + (1 - y) * np.log(1 - proba))
    assert model.train_score_[-1] == pytest.approx(log_loss)
    assert model.score(X, y) > 0.85


def test_generalizes_better_than_its_first_stage(regression_data) -> None:
    X, y = regression_data
    model = GradientBoostingRegressor(n_estimators=150, random_state=0).fit(
        X[:350], y[:350]
    )
    errors = [np.mean((y[350:] - p) ** 2) for p in model.staged_predict(X[350:])]
    assert errors[-1] < 0.25 * errors[0]
    assert model.score(X[350:], y[350:]) > 0.85


def test_staged_predict_ends_at_predict(classification_data) -> None:
    X, y = classification_data
    model = GradientBoostingClassifier(n_estimators=10).fit(X, y)
    stages = list(model.staged_predict(X))
    assert len(stages) == 10
    np.testing.assert_array_equal(stages[-1], model.predict(X))


def test_staged_probabilities_match_each_fitted_prefix(classification_data) -> None:
    X, y = classification_data
    model = GradientBoostingClassifier(n_estimators=4, random_state=7).fit(X, y)
    stages = list(model.staged_predict_proba(X))
    assert len(stages) == 4
    for count, proba in enumerate(stages, start=1):
        prefix = GradientBoostingClassifier(n_estimators=count, random_state=7).fit(
            X, y
        )
        assert proba.shape == (len(X), 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        np.testing.assert_allclose(proba, prefix.predict_proba(X))
    with pytest.raises(NotFittedError):
        next(GradientBoostingClassifier().staged_predict_proba(X))
    with pytest.raises(ValueError):
        next(model.staged_predict_proba(X[:, :-1]))


def test_subsample_is_reproducible_and_stochastic(regression_data) -> None:
    X, y = regression_data
    kwargs = {"n_estimators": 20, "subsample": 0.5}
    a = GradientBoostingRegressor(random_state=0, **kwargs).fit(X, y)
    b = GradientBoostingRegressor(random_state=0, **kwargs).fit(X, y)
    c = GradientBoostingRegressor(random_state=1, **kwargs).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert not np.array_equal(a.predict(X), c.predict(X))
    # Each tree saw half of the rows.
    assert a.estimators_[0].n_node_samples_[0] == 250
    # Fitting each tree on half the rows costs little training accuracy.
    full = GradientBoostingRegressor(n_estimators=20).fit(X, y)
    assert abs(a.score(X, y) - full.score(X, y)) < 0.05


def test_feature_importances(regression_data) -> None:
    X, y = regression_data
    model = GradientBoostingRegressor(n_estimators=30).fit(X, y)
    assert model.feature_importances_.shape == (4,)
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(model.feature_importances_) == 0


# --------------------------------------------------------------------------
# scikit-learn parity (same loss and init). scikit-learn scores splits with
# Friedman's improvement w_L w_R (mean_L - mean_R)^2 / (w_L + w_R), which for
# unit weights equals the squared-error reduction used here.
# --------------------------------------------------------------------------


def test_matches_sklearn_regressor(regression_data) -> None:
    # min_samples_leaf keeps leaves large enough that no two candidate
    # splits tie exactly; see test_decision_tree.py for why ties matter.
    X, y = regression_data
    kwargs = {
        "n_estimators": 30,
        "learning_rate": 0.2,
        "max_depth": 3,
        "min_samples_leaf": 10,
    }
    ours = GradientBoostingRegressor(**kwargs).fit(X, y)
    ref = SkGBRegressor(random_state=0, **kwargs).fit(X, y)
    X_new = np.random.default_rng(3).normal(size=(300, 4))
    np.testing.assert_allclose(ours.predict(X_new), ref.predict(X_new), atol=1e-8)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-8)


def test_matches_sklearn_classifier(classification_data) -> None:
    X, y = classification_data
    kwargs = {
        "n_estimators": 30,
        "learning_rate": 0.2,
        "max_depth": 3,
        "min_samples_leaf": 10,
    }
    ours = GradientBoostingClassifier(**kwargs).fit(X, y)
    ref = SkGBClassifier(random_state=0, **kwargs).fit(X, y)
    X_new = np.random.default_rng(3).normal(size=(300, 4))
    np.testing.assert_allclose(
        ours.decision_function(X_new), ref.decision_function(X_new), atol=1e-8
    )
    np.testing.assert_allclose(
        ours.predict_proba(X_new), ref.predict_proba(X_new), atol=1e-8
    )
    np.testing.assert_array_equal(ours.predict(X_new), ref.predict(X_new))


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


def test_classifier_output_contract(classification_data) -> None:
    X, y = classification_data
    model = GradientBoostingClassifier(n_estimators=5)
    assert model.fit(X, y) is model
    assert model.classes_.tolist() == [0, 1]
    assert len(model.estimators_) == 5 and model.n_features_in_ == 4
    assert model.decision_function(X[:6]).shape == (6,)
    proba = model.predict_proba(X[:6])
    assert proba.shape == (6, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.predict(X[:6]).shape == (6,)


def test_separable_classes_stay_finite() -> None:
    # Perfectly separable data drives p to 0/1; the Newton step's curvature
    # p(1-p) then vanishes and must not produce NaN or infinity.
    X = np.arange(20.0).reshape(-1, 1)
    y = (X[:, 0] >= 10).astype(int)
    model = GradientBoostingClassifier(n_estimators=300, learning_rate=1.0).fit(X, y)
    assert np.all(np.isfinite(model.decision_function(X)))
    assert np.all(np.isfinite(model.train_score_))
    assert model.score(X, y) == 1.0


def test_fit_does_not_mutate_inputs_or_config(regression_data) -> None:
    X, y = regression_data
    X_copy, y_copy = X.copy(), y.copy()
    model = GradientBoostingRegressor(n_estimators=5, subsample=0.7, random_state=0)
    before = model.get_params()
    model.fit(X, y)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    assert model.get_params() == before


@pytest.mark.parametrize("cls", [GradientBoostingRegressor, GradientBoostingClassifier])
def test_use_before_fit_raises(cls) -> None:
    model = cls()
    with pytest.raises(NotFittedError):
        model.predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        next(model.staged_predict(np.zeros((2, 2))))


@pytest.mark.parametrize("cls", [GradientBoostingRegressor, GradientBoostingClassifier])
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"n_estimators": 0}, ValueError),
        ({"learning_rate": 0.0}, ValueError),
        ({"learning_rate": "slow"}, TypeError),
        ({"subsample": 0.0}, ValueError),
        ({"subsample": 1.5}, ValueError),
        ({"max_depth": 0}, ValueError),
        ({"min_samples_leaf": 0}, ValueError),
        ({"max_features": 7}, ValueError),
        ({"random_state": -1}, ValueError),
    ],
)
def test_invalid_hyperparameters_raise(cls, params, error) -> None:
    X = np.arange(12.0).reshape(4, 3)
    with pytest.raises(error):
        cls(**params).fit(X, [0, 1, 0, 1])


def test_classifier_requires_two_classes() -> None:
    X = np.arange(6.0).reshape(-1, 1)
    with pytest.raises(ValueError, match="binary"):
        GradientBoostingClassifier().fit(X, [0, 1, 2, 0, 1, 2])
    with pytest.raises(ValueError, match="binary"):
        GradientBoostingClassifier().fit(X, [1, 1, 1, 1, 1, 1])


def test_predict_rejects_wrong_feature_count(regression_data) -> None:
    X, y = regression_data
    model = GradientBoostingRegressor(n_estimators=3).fit(X, y)
    with pytest.raises(ValueError, match="4 features"):
        model.predict(X[:, :2])
