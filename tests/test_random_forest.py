"""Tests for backburner.ensembles random forests."""

from __future__ import annotations

import numpy as np
import pytest

from backburner import NotFittedError
from backburner.ensembles import RandomForestClassifier, RandomForestRegressor
from backburner.trees import DecisionTreeClassifier, DecisionTreeRegressor


def _noisy_classification(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10))
    signal = X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * X[:, 3]
    y = (signal + rng.normal(scale=1.0, size=n) > 0).astype(int)
    return X, y


def _noisy_regression(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 9))
    y = 2.0 * X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(scale=1.0, size=n)
    return X, y


@pytest.fixture(scope="module")
def clf_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = _noisy_classification(0, 3000)
    return X[:1500], y[:1500], X[1500:], y[1500:]


@pytest.fixture(scope="module")
def reg_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = _noisy_regression(1, 3000)
    return X[:1500], y[:1500], X[1500:], y[1500:]


@pytest.fixture(scope="module")
def fitted_clf(clf_data) -> RandomForestClassifier:
    X, y, _, _ = clf_data
    return RandomForestClassifier(n_estimators=60, oob_score=True, random_state=0).fit(
        X, y
    )


@pytest.fixture(scope="module")
def fitted_reg(reg_data) -> RandomForestRegressor:
    X, y, _, _ = reg_data
    return RandomForestRegressor(n_estimators=60, oob_score=True, random_state=0).fit(
        X, y
    )


# --------------------------------------------------------------------------
# Reduction to a single tree
# --------------------------------------------------------------------------


def test_one_tree_without_bootstrap_is_the_plain_classifier_tree(clf_data) -> None:
    X, y, X_test, _ = clf_data
    forest = RandomForestClassifier(
        n_estimators=1, bootstrap=False, max_features=None, max_depth=6
    ).fit(X, y)
    tree = DecisionTreeClassifier(max_depth=6).fit(X, y)
    member = forest.estimators_[0]
    np.testing.assert_array_equal(member.feature_, tree.feature_)
    np.testing.assert_array_equal(member.threshold_, tree.threshold_)
    np.testing.assert_array_equal(
        forest.predict_proba(X_test), tree.predict_proba(X_test)
    )
    np.testing.assert_array_equal(forest.predict(X_test), tree.predict(X_test))
    np.testing.assert_allclose(forest.feature_importances_, tree.feature_importances_)


def test_one_tree_without_bootstrap_is_the_plain_regressor_tree(reg_data) -> None:
    X, y, X_test, _ = reg_data
    forest = RandomForestRegressor(
        n_estimators=1, bootstrap=False, max_features=None, max_depth=6
    ).fit(X, y)
    tree = DecisionTreeRegressor(max_depth=6).fit(X, y)
    np.testing.assert_array_equal(forest.estimators_[0].threshold_, tree.threshold_)
    np.testing.assert_array_equal(forest.predict(X_test), tree.predict(X_test))


def test_forest_prediction_is_the_average_of_its_trees(fitted_clf, clf_data) -> None:
    _, _, X_test, _ = clf_data
    X_new = X_test[:50]
    mean = np.mean([t.predict_proba(X_new) for t in fitted_clf.estimators_], axis=0)
    np.testing.assert_allclose(fitted_clf.predict_proba(X_new), mean)
    np.testing.assert_array_equal(
        fitted_clf.predict(X_new), fitted_clf.classes_[np.argmax(mean, axis=1)]
    )


def test_regressor_prediction_is_the_mean_of_its_trees(fitted_reg, reg_data) -> None:
    _, _, X_test, _ = reg_data
    mean = np.mean([t.predict(X_test[:50]) for t in fitted_reg.estimators_], axis=0)
    np.testing.assert_allclose(fitted_reg.predict(X_test[:50]), mean)


def test_soft_vote_by_hand() -> None:
    # Three depth-1 trees on the full data are identical stumps, so the
    # averaged probability equals the stump's leaf proportions.
    X = np.arange(1.0, 7.0).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1])
    forest = RandomForestClassifier(
        n_estimators=3, bootstrap=False, max_features=None, max_depth=1
    ).fit(X, y)
    np.testing.assert_allclose(
        forest.predict_proba([[1.0], [5.0]]), [[1, 0], [0.25, 0.75]]
    )


# --------------------------------------------------------------------------
# Randomness
# --------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [RandomForestClassifier, RandomForestRegressor])
def test_same_seed_gives_identical_forests(cls, clf_data) -> None:
    X, y, X_test, _ = clf_data
    a = cls(n_estimators=8, max_depth=5, random_state=3).fit(X[:400], y[:400])
    b = cls(n_estimators=8, max_depth=5, random_state=3).fit(X[:400], y[:400])
    c = cls(n_estimators=8, max_depth=5, random_state=4).fit(X[:400], y[:400])
    out = "predict_proba" if cls is RandomForestClassifier else "predict"
    np.testing.assert_array_equal(getattr(a, out)(X_test), getattr(b, out)(X_test))
    assert not np.array_equal(getattr(a, out)(X_test), getattr(c, out)(X_test))
    for tree_a, tree_b in zip(a.estimators_, b.estimators_, strict=True):
        np.testing.assert_array_equal(tree_a.threshold_, tree_b.threshold_)


def test_trees_use_independent_streams(clf_data) -> None:
    X, y, _, _ = clf_data
    small = RandomForestClassifier(n_estimators=3, max_depth=4, random_state=7).fit(
        X[:300], y[:300]
    )
    large = RandomForestClassifier(n_estimators=6, max_depth=4, random_state=7).fit(
        X[:300], y[:300]
    )
    # Tree i depends only on the seed and i, not on how many trees follow.
    for tree_s, tree_l in zip(small.estimators_, large.estimators_[:3], strict=True):
        np.testing.assert_array_equal(tree_s.threshold_, tree_l.threshold_)
    # And the trees differ from one another.
    first, second = large.estimators_[0], large.estimators_[1]
    assert first.threshold_.shape != second.threshold_.shape or np.any(
        first.threshold_ != second.threshold_
    )


def test_bootstrap_false_with_all_features_gives_identical_trees(clf_data) -> None:
    X, y, _, _ = clf_data
    forest = RandomForestClassifier(
        n_estimators=3, bootstrap=False, max_features=None, max_depth=4, random_state=0
    ).fit(X[:300], y[:300])
    for tree in forest.estimators_[1:]:
        np.testing.assert_array_equal(tree.threshold_, forest.estimators_[0].threshold_)


# --------------------------------------------------------------------------
# Statistical behavior
# --------------------------------------------------------------------------


def test_oob_accuracy_is_close_to_held_out_accuracy(fitted_clf, clf_data) -> None:
    X, y, X_test, y_test = clf_data
    held_out = fitted_clf.score(X_test, y_test)
    assert abs(fitted_clf.oob_score_ - held_out) < 0.04
    # The in-sample accuracy is optimistic; OOB is not.
    assert fitted_clf.score(X, y) > fitted_clf.oob_score_ + 0.1
    decision = fitted_clf.oob_decision_function_
    assert decision.shape == (X.shape[0], 2)
    np.testing.assert_allclose(decision.sum(axis=1), 1.0)
    assert fitted_clf.oob_score_ == pytest.approx(
        np.mean(fitted_clf.classes_[np.argmax(decision, axis=1)] == y)
    )


def test_oob_r2_is_close_to_held_out_r2(fitted_reg, reg_data) -> None:
    X, y, X_test, y_test = reg_data
    held_out = fitted_reg.score(X_test, y_test)
    assert abs(fitted_reg.oob_score_ - held_out) < 0.05
    assert fitted_reg.score(X, y) > fitted_reg.oob_score_ + 0.1
    assert fitted_reg.oob_prediction_.shape == (X.shape[0],)


def test_classifier_beats_a_single_deep_tree(fitted_clf, clf_data) -> None:
    X, y, X_test, y_test = clf_data
    tree = DecisionTreeClassifier().fit(X, y)
    assert fitted_clf.score(X_test, y_test) > tree.score(X_test, y_test) + 0.03


def test_regressor_beats_a_single_deep_tree(fitted_reg, reg_data) -> None:
    X, y, X_test, y_test = reg_data
    tree = DecisionTreeRegressor().fit(X, y)
    assert fitted_reg.score(X_test, y_test) > tree.score(X_test, y_test) + 0.1


def test_feature_importances(fitted_clf, fitted_reg) -> None:
    assert fitted_clf.feature_importances_.shape == (10,)
    assert fitted_clf.feature_importances_.sum() == pytest.approx(1.0)
    # Features 0..3 carry the signal; 4..9 are noise.
    assert fitted_clf.feature_importances_[:4].min() > (
        fitted_clf.feature_importances_[4:].max()
    )
    assert fitted_reg.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(fitted_reg.feature_importances_) == 0


def test_default_max_features() -> None:
    assert RandomForestClassifier().max_features == "sqrt"
    assert RandomForestRegressor().max_features == pytest.approx(1.0 / 3.0)


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


def test_classifier_output_contract(clf_data) -> None:
    X, y, X_test, _ = clf_data
    labels = np.array(["wait", "act"])[y[:300]]
    forest = RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0)
    assert forest.fit(X[:300], labels) is forest
    assert forest.classes_.tolist() == ["act", "wait"]
    assert len(forest.estimators_) == 5
    assert forest.n_features_in_ == 10
    proba = forest.predict_proba(X_test[:11])
    assert proba.shape == (11, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(forest.predict(X_test[:11])) <= {"act", "wait"}
    assert not hasattr(forest, "oob_score_")


def test_rare_class_missing_from_a_bootstrap_sample_keeps_its_column() -> None:
    # One row of class 2: most bootstrap samples miss it, yet every tree must
    # report probabilities over all three classes.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    y[0] = 2
    forest = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    assert all(tree.value_.shape[1] == 3 for tree in forest.estimators_)
    proba = forest.predict_proba(X)
    assert proba.shape == (40, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_too_few_trees_for_oob_warns() -> None:
    X, y = _noisy_classification(2, 60)
    with pytest.warns(UserWarning, match="out-of-bag"):
        forest = RandomForestClassifier(
            n_estimators=1, oob_score=True, random_state=0
        ).fit(X, y)
    assert np.isnan(forest.oob_decision_function_).any()
    assert 0.0 <= forest.oob_score_ <= 1.0


def test_fit_does_not_mutate_inputs_or_config(clf_data) -> None:
    X, y, _, _ = clf_data
    X_small, y_small = X[:200].copy(), y[:200].copy()
    forest = RandomForestClassifier(n_estimators=3, random_state=0)
    before = forest.get_params()
    forest.fit(X_small, y_small)
    np.testing.assert_array_equal(X_small, X[:200])
    np.testing.assert_array_equal(y_small, y[:200])
    assert forest.get_params() == before


@pytest.mark.parametrize("cls", [RandomForestClassifier, RandomForestRegressor])
def test_predict_before_fit_raises(cls) -> None:
    with pytest.raises(NotFittedError):
        cls().predict(np.zeros((2, 2)))


def test_predict_proba_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        RandomForestClassifier().predict_proba(np.zeros((2, 2)))


@pytest.mark.parametrize("cls", [RandomForestClassifier, RandomForestRegressor])
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"n_estimators": 0}, ValueError),
        ({"n_estimators": 2.5}, TypeError),
        ({"max_depth": 0}, ValueError),
        ({"min_samples_leaf": 0}, ValueError),
        ({"max_features": 9}, ValueError),
        ({"max_features": "half"}, ValueError),
        ({"bootstrap": 1}, TypeError),
        ({"oob_score": "yes"}, TypeError),
        ({"bootstrap": False, "oob_score": True}, ValueError),
        ({"random_state": -3}, ValueError),
    ],
)
def test_invalid_hyperparameters_raise(cls, params, error) -> None:
    X = np.arange(12.0).reshape(4, 3)
    with pytest.raises(error):
        cls(**params).fit(X, [0, 1, 0, 1])


def test_invalid_criterion_raises() -> None:
    with pytest.raises(ValueError, match="criterion"):
        RandomForestClassifier(criterion="variance").fit(np.zeros((2, 1)), [0, 1])


@pytest.mark.parametrize("cls", [RandomForestClassifier, RandomForestRegressor])
def test_invalid_data_raises(cls) -> None:
    with pytest.raises(ValueError, match="2-dimensional"):
        cls(n_estimators=2).fit(np.zeros(5), np.zeros(5))
    with pytest.raises(ValueError, match="NaN"):
        cls(n_estimators=2).fit(np.array([[np.nan], [1.0]]), [0, 1])


def test_predict_rejects_wrong_feature_count(fitted_clf, clf_data) -> None:
    _, _, X_test, _ = clf_data
    with pytest.raises(ValueError, match="10 features"):
        fitted_clf.predict(X_test[:, :4])
