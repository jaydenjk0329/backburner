"""Tests for backburner.ensembles.AdaBoostClassifier (SAMME)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import AdaBoostClassifier as SkAdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from backburner import NotFittedError
from backburner.ensembles import AdaBoostClassifier


@pytest.fixture
def circle_data() -> tuple[np.ndarray, np.ndarray]:
    # Inside vs outside a circle: no single axis-aligned stump separates it.
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.5, 1.5, size=(500, 2)).astype(np.float32).astype(np.float64)
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 1.0).astype(int)
    return X, y


@pytest.fixture
def three_class_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(450, 4)).astype(np.float32).astype(np.float64)
    y = np.digitize(
        X[:, 0] + 0.7 * X[:, 1] + rng.normal(scale=0.3, size=450), [-0.6, 0.6]
    )
    return X, y


# --------------------------------------------------------------------------
# Hand-computed rounds
# --------------------------------------------------------------------------


def test_first_two_rounds_by_hand() -> None:
    # Labels along x = 0..5: 1 1 0 0 1 1, uniform weights 1/6.
    #
    # Round 1. The stump at 1.5 (left pure class 1, right two of each) ties
    # with the one at 3.5; the lower threshold wins. The right leaf is a 2-2
    # tie and predicts class 0, so rows 4 and 5 are wrong:
    #   error = 2/6 = 1/3,  alpha = log((1 - 1/3) / (1/3)) = log 2.
    # Wrong rows are multiplied by exp(alpha) = 2: weights (1,1,1,1,2,2)/8.
    #
    # Round 2. With those weights the best stump is at 3.5 (right leaf pure
    # class 1, weight 1/2; left leaf a 1/4-1/4 tie predicting class 0), so
    # rows 0 and 1 are wrong:
    #   error = 2/8 = 1/4,  alpha = log(3).
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([1, 1, 0, 0, 1, 1])
    model = AdaBoostClassifier(n_estimators=2).fit(X, y)

    first, second = model.estimators_
    assert first.threshold_[0] == pytest.approx(1.5)
    assert second.threshold_[0] == pytest.approx(3.5)
    assert model.estimator_errors_ == pytest.approx([1.0 / 3.0, 0.25])
    assert model.estimator_weights_ == pytest.approx([np.log(2.0), np.log(3.0)])
    # The second stump saw the updated weights.
    np.testing.assert_allclose(second.weighted_n_node_samples_, [1.0, 0.5, 0.5])
    np.testing.assert_allclose(second.value_[1], [0.5, 0.5])

    # Votes for class 1: rows 0-1 get log 2 (round 1 only), rows 2-3 get
    # nothing, rows 4-5 get log 3 (round 2 only). Class 0 gets the rest, so
    # the class-1 margin V1 - V0 is log 2 - log 3, -(log 2 + log 3) and
    # log 3 - log 2. Round 2 outvotes round 1: rows 0-1 are predicted 0.
    assert model.predict(X).tolist() == [0, 0, 0, 0, 1, 1]
    total = np.log(2.0) + np.log(3.0)
    margin = np.log(3.0) - np.log(2.0)
    score_one = np.array([-margin] * 2 + [-total] * 2 + [margin] * 2)
    np.testing.assert_allclose(
        model.decision_function(X), np.column_stack([-score_one, score_one]) / total
    )


def test_learning_rate_scales_the_vote() -> None:
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([1, 1, 0, 0, 1, 1])
    model = AdaBoostClassifier(n_estimators=1, learning_rate=0.5).fit(X, y)
    assert model.estimator_weights_ == pytest.approx([0.5 * np.log(2.0)])


def test_multiclass_alpha_includes_log_k_minus_one() -> None:
    # Three classes on a line; a stump can isolate only one of them, so it
    # misclassifies one third of the rows: error 1/3, which is below the
    # chance level 2/3. alpha = log(2) + log(K - 1) = 2 log 2.
    X = np.arange(9.0).reshape(-1, 1)
    y = np.repeat(["a", "b", "c"], 3)
    model = AdaBoostClassifier(n_estimators=1).fit(X, y)
    assert model.estimator_errors_ == pytest.approx([1.0 / 3.0])
    assert model.estimator_weights_ == pytest.approx([2.0 * np.log(2.0)])


def test_initial_sample_weight_is_used() -> None:
    # Doubling the weight of rows 4-5 reproduces round 2 of the hand example.
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([1, 1, 0, 0, 1, 1])
    model = AdaBoostClassifier(n_estimators=1).fit(
        X, y, sample_weight=[1, 1, 1, 1, 2, 2]
    )
    assert model.estimators_[0].threshold_[0] == pytest.approx(3.5)
    assert model.estimator_errors_ == pytest.approx([0.25])


# --------------------------------------------------------------------------
# Boosting behavior
# --------------------------------------------------------------------------


def test_training_error_falls_across_rounds(circle_data) -> None:
    X, y = circle_data
    model = AdaBoostClassifier(n_estimators=80).fit(X, y)
    errors = np.array([np.mean(pred != y) for pred in model.staged_predict(X)])
    assert errors.shape == (len(model.estimators_),)
    # One stump cannot carve out a disc ...
    assert errors[0] > 0.25
    # ... but the weighted vote of many stumps can approximate it.
    assert errors[-1] < 0.06
    assert errors[-1] < errors[0] - 0.2
    assert errors[40:].mean() < errors[:10].mean()
    # Every weak learner beat chance and earned a positive vote.
    assert np.all(model.estimator_errors_ < 0.5)
    assert np.all(model.estimator_weights_ > 0)


def test_staged_predict_ends_at_predict(circle_data) -> None:
    X, y = circle_data
    model = AdaBoostClassifier(n_estimators=15).fit(X, y)
    stages = list(model.staged_predict(X))
    assert len(stages) == 15
    np.testing.assert_array_equal(stages[-1], model.predict(X))
    np.testing.assert_array_equal(stages[0], model.estimators_[0].predict(X))
    # Yielded arrays are independent snapshots.
    assert stages[0] is not stages[-1]


def test_perfect_learner_stops_early() -> None:
    X = np.arange(8.0).reshape(-1, 1)
    y = (X[:, 0] >= 4).astype(int)
    model = AdaBoostClassifier(n_estimators=20).fit(X, y)
    assert len(model.estimators_) == 1
    assert model.estimator_errors_.tolist() == [0.0]
    assert model.estimator_weights_.tolist() == [1.0]
    assert model.score(X, y) == 1.0


def test_learner_no_better_than_chance_in_first_round_raises() -> None:
    # XOR: every stump has weighted error exactly 1/2.
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    with pytest.raises(ValueError, match="random guessing"):
        AdaBoostClassifier().fit(X, y)
    # Depth-2 trees solve XOR outright.
    deep = AdaBoostClassifier(max_depth=2).fit(X, y)
    assert len(deep.estimators_) == 1 and deep.score(X, y) == 1.0


def test_learner_no_better_than_chance_later_is_discarded() -> None:
    # Identical rows with conflicting labels cannot be separated. Round 1
    # predicts the majority (error 1/3); the reweighting then balances the
    # two labels exactly, the next stump is at chance and boosting stops.
    # In floating point exp(log 2) is not exactly 2, so the second error is
    # 1/2 only up to rounding; the chance test allows for that.
    X = np.zeros((3, 1))
    y = np.array([0, 0, 1])
    model = AdaBoostClassifier(n_estimators=10).fit(X, y)
    assert len(model.estimators_) == 1
    assert model.estimator_errors_ == pytest.approx([1.0 / 3.0])
    assert model.predict(X).tolist() == [0, 0, 0]


# --------------------------------------------------------------------------
# scikit-learn parity (its AdaBoostClassifier also implements SAMME)
# --------------------------------------------------------------------------


def test_matches_sklearn_binary(circle_data) -> None:
    X, y = circle_data
    ours = AdaBoostClassifier(n_estimators=25).fit(X, y)
    ref = SkAdaBoostClassifier(
        estimator=SkDecisionTreeClassifier(max_depth=1), n_estimators=25
    ).fit(X, y)
    n = len(ours.estimators_)
    assert n == len(ref.estimators_) == 25
    np.testing.assert_allclose(ours.estimator_errors_, ref.estimator_errors_[:n])
    np.testing.assert_allclose(ours.estimator_weights_, ref.estimator_weights_[:n])
    X_new = np.random.default_rng(9).uniform(-1.5, 1.5, size=(400, 2))
    np.testing.assert_array_equal(ours.predict(X_new), ref.predict(X_new))
    np.testing.assert_allclose(ours.predict_proba(X_new), ref.predict_proba(X_new))
    # sklearn returns one column for binary problems: the class-1 score
    # minus the class-0 score.
    ours_decision = ours.decision_function(X_new)
    np.testing.assert_allclose(
        ours_decision[:, 1] - ours_decision[:, 0], ref.decision_function(X_new)
    )


def test_matches_sklearn_multiclass(three_class_data) -> None:
    X, y = three_class_data
    ours = AdaBoostClassifier(n_estimators=20, learning_rate=0.5, max_depth=2).fit(X, y)
    ref = SkAdaBoostClassifier(
        estimator=SkDecisionTreeClassifier(max_depth=2, random_state=0),
        n_estimators=20,
        learning_rate=0.5,
    ).fit(X, y)
    n = len(ours.estimators_)
    np.testing.assert_allclose(ours.estimator_errors_, ref.estimator_errors_[:n])
    np.testing.assert_allclose(ours.estimator_weights_, ref.estimator_weights_[:n])
    X_new = np.random.default_rng(9).normal(size=(400, 4))
    np.testing.assert_array_equal(ours.predict(X_new), ref.predict(X_new))
    np.testing.assert_allclose(
        ours.decision_function(X_new), ref.decision_function(X_new)
    )
    np.testing.assert_allclose(ours.predict_proba(X_new), ref.predict_proba(X_new))


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


def test_output_contract(three_class_data) -> None:
    X, y = three_class_data
    labels = np.array(["later", "soon", "now"])[y]
    model = AdaBoostClassifier(n_estimators=12, max_depth=2)
    assert model.fit(X, labels) is model
    assert model.classes_.tolist() == ["later", "now", "soon"]
    assert model.n_features_in_ == 4
    n = len(model.estimators_)
    assert model.estimator_weights_.shape == model.estimator_errors_.shape == (n,)
    decision = model.decision_function(X[:8])
    assert decision.shape == (8, 3)
    np.testing.assert_allclose(decision.sum(axis=1), 0.0, atol=1e-12)
    proba = model.predict_proba(X[:8])
    assert proba.shape == (8, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    pred = model.predict(X[:8])
    np.testing.assert_array_equal(pred, model.classes_[np.argmax(proba, axis=1)])
    assert model.score(X, labels) > 0.8


def test_fit_is_deterministic(circle_data) -> None:
    X, y = circle_data
    a = AdaBoostClassifier(n_estimators=10, random_state=0).fit(X, y)
    b = AdaBoostClassifier(n_estimators=10, random_state=1).fit(X, y)
    np.testing.assert_array_equal(a.estimator_weights_, b.estimator_weights_)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_fit_does_not_mutate_inputs_or_config(circle_data) -> None:
    X, y = circle_data
    w = np.ones(X.shape[0])
    X_copy, y_copy = X.copy(), y.copy()
    model = AdaBoostClassifier(n_estimators=5)
    before = model.get_params()
    model.fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    np.testing.assert_array_equal(w, 1.0)
    assert model.get_params() == before


def test_use_before_fit_raises() -> None:
    model = AdaBoostClassifier()
    X = np.zeros((2, 2))
    for method in (model.predict, model.predict_proba, model.decision_function):
        with pytest.raises(NotFittedError):
            method(X)
    with pytest.raises(NotFittedError):
        next(model.staged_predict(X))


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"n_estimators": 0}, ValueError),
        ({"n_estimators": 1.5}, TypeError),
        ({"learning_rate": 0.0}, ValueError),
        ({"learning_rate": "fast"}, TypeError),
        ({"max_depth": 0}, ValueError),
        ({"max_depth": None}, TypeError),
        ({"random_state": -1}, ValueError),
    ],
)
def test_invalid_hyperparameters_raise(params, error) -> None:
    X = np.arange(4.0).reshape(-1, 1)
    with pytest.raises(error):
        AdaBoostClassifier(**params).fit(X, [0, 0, 1, 1])


def test_invalid_data_raises() -> None:
    X = np.arange(4.0).reshape(-1, 1)
    with pytest.raises(ValueError, match="at least 2 classes"):
        AdaBoostClassifier().fit(X, [1, 1, 1, 1])
    with pytest.raises(ValueError, match="2-dimensional"):
        AdaBoostClassifier().fit(np.arange(4.0), [0, 0, 1, 1])
    with pytest.raises(ValueError, match="discrete"):
        AdaBoostClassifier().fit(X, [0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="non-negative"):
        AdaBoostClassifier().fit(X, [0, 0, 1, 1], sample_weight=[1, 1, -1, 1])


def test_predict_rejects_wrong_feature_count(circle_data) -> None:
    X, y = circle_data
    model = AdaBoostClassifier(n_estimators=3).fit(X, y)
    with pytest.raises(ValueError, match="2 features"):
        model.predict(np.zeros((3, 5)))
