"""Tests for backburner.trees (CART classifier and regressor)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SkDecisionTreeRegressor

from backburner import NotFittedError
from backburner.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    _cart,
    entropy_impurity,
    gini_impurity,
    variance_impurity,
)


def _float32_grid(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    # scikit-learn's trees cast X to float32 before searching for splits. Data
    # that is already exactly representable in float32 is seen identically by
    # both implementations, so thresholds can be compared directly.
    return rng.normal(size=shape).astype(np.float32).astype(np.float64)


@pytest.fixture
def classification_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = _float32_grid(rng, (600, 5))
    signal = X[:, 0] + X[:, 1] ** 2 - 0.5 * X[:, 2]
    y = np.digitize(signal + rng.normal(scale=0.4, size=600), [0.0, 1.5])
    return X, y


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = _float32_grid(rng, (600, 5))
    y = 2.0 * X[:, 0] + np.sin(3.0 * X[:, 1]) + rng.normal(scale=0.3, size=600)
    return X, y


# --------------------------------------------------------------------------
# Impurity measures, by hand
# --------------------------------------------------------------------------


def test_gini_by_hand() -> None:
    # Counts (3, 1): p = (3/4, 1/4), 1 - (9/16 + 1/16) = 3/8.
    assert gini_impurity([3, 1]) == pytest.approx(0.375)
    assert gini_impurity([5, 0]) == 0.0
    # Uniform over K classes gives the maximum 1 - 1/K.
    assert gini_impurity([2, 2, 2]) == pytest.approx(2.0 / 3.0)
    # Only proportions matter, so weighted counts scale freely.
    assert gini_impurity([0.3, 0.1]) == pytest.approx(0.375)


def test_entropy_by_hand() -> None:
    assert entropy_impurity([2, 2]) == pytest.approx(1.0)
    assert entropy_impurity([4, 0]) == 0.0
    # -(3/4) log2(3/4) - (1/4) log2(1/4) = 2 - (3/4) log2(3).
    assert entropy_impurity([3, 1]) == pytest.approx(2.0 - 0.75 * np.log2(3.0))
    assert entropy_impurity([1, 1, 1, 1]) == pytest.approx(2.0)


def test_variance_by_hand() -> None:
    # Mean 3; squared deviations 4, 1, 0, 9 -> 14 / 4.
    assert variance_impurity([1.0, 2.0, 3.0, 6.0]) == pytest.approx(3.5)
    assert variance_impurity([7.0, 7.0, 7.0]) == 0.0
    # Weights (3, 1) on (0, 4): mean 1, variance (3*1 + 1*9) / 4 = 3.
    assert variance_impurity([0.0, 4.0], sample_weight=[3.0, 1.0]) == pytest.approx(3.0)


# --------------------------------------------------------------------------
# Hand-checkable splits
# --------------------------------------------------------------------------


def test_best_split_picks_the_separating_feature() -> None:
    # Feature 0 separates the classes at 2.5; feature 1 interleaves them.
    X = np.array([[1.0, 1.0], [2.0, 3.0], [3.0, 2.0], [4.0, 4.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.feature_.tolist() == [0, -2, -2]
    assert tree.threshold_[0] == pytest.approx(2.5)
    assert tree.children_left_.tolist() == [1, -1, -1]
    assert tree.children_right_.tolist() == [2, -1, -1]
    assert tree.impurity_.tolist() == pytest.approx([0.5, 0.0, 0.0])
    assert tree.n_node_samples_.tolist() == [4, 2, 2]
    np.testing.assert_allclose(tree.value_, [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
    assert tree.feature_importances_.tolist() == pytest.approx([1.0, 0.0])
    assert tree.get_depth() == 1 and tree.get_n_leaves() == 2


def test_classification_stump_by_hand() -> None:
    # y sorted by x: 0 0 1 0 1 1. Summed child cost n_L*gini_L + n_R*gini_R
    # for a split after position 1..5: 2.4, 1.5, 2.667, 1.5, 2.4. The minimum
    # 1.5 is reached twice; the lower threshold (2.5) wins.
    X = np.arange(1.0, 7.0).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1])
    stump = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert stump.threshold_[0] == pytest.approx(2.5)
    np.testing.assert_allclose(stump.value_[1], [1.0, 0.0])
    np.testing.assert_allclose(stump.value_[2], [0.25, 0.75])
    assert stump.impurity_.tolist() == pytest.approx([0.5, 0.0, 0.375])
    assert stump.predict(X).tolist() == [0, 0, 1, 1, 1, 1]
    np.testing.assert_allclose(
        stump.predict_proba([[2.0], [3.0]]), [[1, 0], [0.25, 0.75]]
    )


def test_entropy_stump_by_hand() -> None:
    # Same data. Child cost n_L*H_L + n_R*H_R after position 2 is
    # 0 + 4*H(1/4) = 3.245 and after position 4 the mirror image, both below
    # the other candidates (after 3: 6*H(1/3) = 5.51), so 2.5 wins again.
    X = np.arange(1.0, 7.0).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1])
    stump = DecisionTreeClassifier(criterion="entropy", max_depth=1).fit(X, y)
    assert stump.threshold_[0] == pytest.approx(2.5)
    h_quarter = 2.0 - 0.75 * np.log2(3.0)
    assert stump.impurity_.tolist() == pytest.approx([1.0, 0.0, h_quarter])


def test_regression_stump_by_hand() -> None:
    # Residual sum of squares after a split at 1.5, 2.5, 3.5: 14, 1, 14.
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([1.0, 2.0, 6.0, 7.0])
    stump = DecisionTreeRegressor(max_depth=1).fit(X, y)
    assert stump.threshold_[0] == pytest.approx(2.5)
    assert stump.value_.tolist() == pytest.approx([4.0, 1.5, 6.5])
    assert stump.impurity_.tolist() == pytest.approx([6.5, 0.25, 0.25])
    assert stump.predict([[0.0], [2.4], [2.6], [9.0]]).tolist() == pytest.approx(
        [1.5, 1.5, 6.5, 6.5]
    )
    assert stump.score(X, y) == pytest.approx(1.0 - 1.0 / 26.0)


def test_pure_node_is_not_split() -> None:
    X = np.random.default_rng(0).normal(size=(20, 3))
    clf = DecisionTreeClassifier().fit(X, np.full(20, "only"))
    assert clf.get_depth() == 0 and clf.get_n_leaves() == 1
    assert clf.children_left_.tolist() == [-1]
    assert clf.predict(X[:3]).tolist() == ["only"] * 3
    assert clf.feature_importances_.tolist() == [0.0, 0.0, 0.0]

    reg = DecisionTreeRegressor().fit(X, np.full(20, 3.25))
    assert reg.get_n_leaves() == 1
    assert reg.predict(X[:2]).tolist() == pytest.approx([3.25, 3.25])


def test_pure_children_stop_while_impure_ones_continue() -> None:
    # Left of 2.5 is pure after the first split; only the right side goes on.
    X = np.arange(1.0, 7.0).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.children_left_[1] == -1
    assert tree.children_left_[2] != -1
    assert tree.predict(X).tolist() == y.tolist()
    assert np.all(tree.impurity_[tree.children_left_ == -1] == 0.0)


def test_constant_features_give_a_single_leaf() -> None:
    # No threshold separates identical rows, so the leaf keeps the mixture.
    tree = DecisionTreeClassifier().fit(np.ones((4, 2)), [0, 0, 0, 1])
    assert tree.get_n_leaves() == 1
    np.testing.assert_allclose(tree.predict_proba([[1.0, 1.0]]), [[0.75, 0.25]])


def test_xor_needs_a_zero_gain_first_split() -> None:
    # Every first split of XOR has zero impurity decrease; CART still takes
    # it (the default min_impurity_decrease is 0) and solves XOR at depth 2.
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.get_depth() == 2
    assert tree.predict(X).tolist() == y.tolist()
    blocked = DecisionTreeClassifier(min_impurity_decrease=1e-6).fit(X, y)
    assert blocked.get_n_leaves() == 1


def test_ties_in_feature_values_never_split_equal_rows() -> None:
    X = np.array([[1.0], [1.0], [1.0], [2.0], [2.0]])
    y = np.array([0, 1, 0, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.threshold_[0] == pytest.approx(1.5)
    assert tree.get_n_leaves() == 2
    np.testing.assert_allclose(tree.predict_proba([[1.0]]), [[2 / 3, 1 / 3]])


# --------------------------------------------------------------------------
# scikit-learn parity
# --------------------------------------------------------------------------


def _split_set(feature: np.ndarray, threshold: np.ndarray) -> list[tuple[int, float]]:
    internal = feature >= 0
    pairs = zip(feature[internal].tolist(), threshold[internal].tolist(), strict=True)
    return sorted(pairs)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_matches_sklearn_classifier_at_limited_depth(
    classification_data, criterion
) -> None:
    # Node numbering differs (breadth-first here, depth-first in sklearn), so
    # compare the set of (feature, threshold) splits and the predictions.
    #
    # min_samples_leaf keeps the nodes large. In small nodes two features
    # often give children with identical class counts, hence exactly equal
    # impurity (seen on this data at depth 4: both (0, 0, 37 | 0, 1, 4)).
    # scikit-learn breaks such ties by its random feature order and this
    # package by the lowest feature index, so the trees are only comparable
    # split by split where no exact tie occurs.
    X, y = classification_data
    ours = DecisionTreeClassifier(
        criterion=criterion, max_depth=4, min_samples_leaf=25
    ).fit(X, y)
    ref = SkDecisionTreeClassifier(
        criterion=criterion, max_depth=4, min_samples_leaf=25, random_state=0
    ).fit(X, y)
    ours_splits = _split_set(ours.feature_, ours.threshold_)
    ref_splits = _split_set(ref.tree_.feature, ref.tree_.threshold)
    assert [f for f, _ in ours_splits] == [f for f, _ in ref_splits]
    np.testing.assert_allclose(
        [t for _, t in ours_splits], [t for _, t in ref_splits], rtol=1e-12
    )
    X_new = np.random.default_rng(5).normal(size=(500, 5))
    np.testing.assert_allclose(ours.predict_proba(X_new), ref.predict_proba(X_new))
    np.testing.assert_array_equal(ours.predict(X_new), ref.predict(X_new))
    np.testing.assert_allclose(
        ours.feature_importances_, ref.feature_importances_, atol=1e-12
    )


def test_matches_sklearn_regressor_at_limited_depth(regression_data) -> None:
    X, y = regression_data
    ours = DecisionTreeRegressor(max_depth=4, min_samples_leaf=3).fit(X, y)
    ref = SkDecisionTreeRegressor(max_depth=4, min_samples_leaf=3, random_state=0).fit(
        X, y
    )
    ours_splits = _split_set(ours.feature_, ours.threshold_)
    ref_splits = _split_set(ref.tree_.feature, ref.tree_.threshold)
    assert [f for f, _ in ours_splits] == [f for f, _ in ref_splits]
    np.testing.assert_allclose(
        [t for _, t in ours_splits], [t for _, t in ref_splits], rtol=1e-12
    )
    X_new = np.random.default_rng(5).normal(size=(500, 5))
    np.testing.assert_allclose(ours.predict(X_new), ref.predict(X_new), atol=1e-10)
    np.testing.assert_allclose(
        ours.feature_importances_, ref.feature_importances_, atol=1e-10
    )


def test_fully_grown_classifier_matches_sklearn(classification_data) -> None:
    # Continuous features without ties: a fully grown tree isolates every
    # training label, in both implementations.
    X, y = classification_data
    ours = DecisionTreeClassifier().fit(X, y)
    ref = SkDecisionTreeClassifier(random_state=0).fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), y)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))
    assert np.all(ours.impurity_[ours.children_left_ == -1] == 0.0)
    # Away from the training points the two trees are NOT required to agree
    # exactly. Near the leaves, nodes hold two or three samples and several
    # features separate them equally well; scikit-learn breaks such ties with
    # its random feature order, this implementation with the lowest feature
    # index. Both are valid CART trees, so only require that they agree on
    # most new points and generalize equally well.
    rng = np.random.default_rng(7)
    X_new = _float32_grid(rng, (2000, 5))
    signal = X_new[:, 0] + X_new[:, 1] ** 2 - 0.5 * X_new[:, 2]
    y_new = np.digitize(signal + rng.normal(scale=0.4, size=2000), [0.0, 1.5])
    assert np.mean(ours.predict(X_new) == ref.predict(X_new)) > 0.85
    assert abs(ours.score(X_new, y_new) - ref.score(X_new, y_new)) < 0.04


def test_fully_grown_regressor_matches_sklearn(regression_data) -> None:
    X, y = regression_data
    ours = DecisionTreeRegressor().fit(X, y)
    ref = SkDecisionTreeRegressor(random_state=0).fit(X, y)
    # Distinct targets: one leaf per training row, reproducing y exactly.
    assert ours.get_n_leaves() == ref.get_n_leaves() == X.shape[0]
    np.testing.assert_allclose(ours.predict(X), y, atol=1e-12)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-12)


# --------------------------------------------------------------------------
# The two split searches (sorted scan and value table) are interchangeable
# --------------------------------------------------------------------------


def _mixed_cardinality_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Columns: continuous, 0/1 indicator, small integer, constant, continuous.
    rng = np.random.default_rng(11)
    n = 800
    X = (
        np.column_stack(
            [
                rng.normal(size=n),
                rng.integers(0, 2, size=n),
                rng.integers(0, 7, size=n),
                np.full(n, 3.0),
                rng.normal(size=n),
            ]
        )
        .astype(np.float32)
        .astype(np.float64)
    )
    signal = X[:, 0] + 1.5 * X[:, 1] + 0.4 * (X[:, 2] - 3.0) ** 2
    y_reg = signal + rng.normal(scale=0.5, size=n)
    y_clf = np.digitize(y_reg, np.quantile(y_reg, [0.33, 0.66]))
    return X, y_clf, y_reg


@pytest.mark.parametrize("max_features", [None, 2])
@pytest.mark.parametrize("kind", ["classifier", "regressor"])
def test_table_and_sorted_searches_build_the_same_tree(
    monkeypatch, kind, max_features
) -> None:
    X, y_clf, y_reg = _mixed_cardinality_data()
    weights = np.random.default_rng(0).uniform(0.5, 2.0, size=X.shape[0])
    trees = []
    for cells_per_sample in (0.0, np.inf):  # sorted scan only, table only
        monkeypatch.setattr(_cart, "_TABLE_CELLS_PER_SAMPLE", cells_per_sample)
        kwargs = {
            "min_samples_leaf": 3,
            "max_features": max_features,
            "random_state": 0,
        }
        if kind == "classifier":
            tree = DecisionTreeClassifier(**kwargs).fit(X, y_clf, sample_weight=weights)
        else:
            tree = DecisionTreeRegressor(**kwargs).fit(X, y_reg, sample_weight=weights)
        trees.append(tree)
    by_sort, by_table = trees
    assert by_sort.get_n_leaves() > 50
    np.testing.assert_array_equal(by_sort.feature_, by_table.feature_)
    np.testing.assert_array_equal(by_sort.threshold_, by_table.threshold_)
    np.testing.assert_array_equal(by_sort.n_node_samples_, by_table.n_node_samples_)
    np.testing.assert_allclose(by_sort.value_, by_table.value_, atol=1e-12)
    np.testing.assert_allclose(by_sort.impurity_, by_table.impurity_, atol=1e-12)


def test_low_cardinality_features_match_sklearn() -> None:
    # Indicators and small integers go through the value-table search.
    X, y_clf, y_reg = _mixed_cardinality_data()
    kwargs = {"max_depth": 5, "min_samples_leaf": 20}
    X_new = _mixed_cardinality_data()[0][::-1] + 0.0
    ours = DecisionTreeClassifier(**kwargs).fit(X, y_clf)
    ref = SkDecisionTreeClassifier(random_state=0, **kwargs).fit(X, y_clf)
    assert _split_set(ours.feature_, ours.threshold_) == _split_set(
        ref.tree_.feature, ref.tree_.threshold
    )
    np.testing.assert_allclose(ours.predict_proba(X_new), ref.predict_proba(X_new))
    ours_reg = DecisionTreeRegressor(**kwargs).fit(X, y_reg)
    ref_reg = SkDecisionTreeRegressor(random_state=0, **kwargs).fit(X, y_reg)
    assert _split_set(ours_reg.feature_, ours_reg.threshold_) == _split_set(
        ref_reg.tree_.feature, ref_reg.tree_.threshold
    )
    np.testing.assert_allclose(ours_reg.predict(X_new), ref_reg.predict(X_new))


def test_threshold_is_between_values_present_in_the_node() -> None:
    # Feature values 0..4, but the node being split after the first cut holds
    # only {2, 4}: its threshold must be 3.0 (their midpoint), not 2.5.
    X = np.array([[0.0], [0.0], [2.0], [2.0], [4.0], [4.0]])
    X = np.vstack([X, [[1.0]], [[3.0]]])[:6]  # keep six rows; values 1, 3 unused
    y = np.array([0, 0, 1, 1, 2, 2])
    tree = DecisionTreeClassifier().fit(X, y)
    assert sorted(tree.threshold_[tree.feature_ >= 0].tolist()) == [1.0, 3.0]


def test_encode_features_preserves_order() -> None:
    X = np.array([[3.5, 1.0], [-1.0, 1.0], [3.5, 0.0], [0.0, 1.0]])
    encoded = _cart.encode_features(X)
    assert encoded.codes.tolist() == [[2, 1], [0, 1], [2, 0], [1, 1]]
    assert [u.tolist() for u in encoded.uniques] == [[-1.0, 0.0, 3.5], [0.0, 1.0]]
    subset = encoded.take(np.array([2, 2, 0]))
    assert subset.codes.tolist() == [[2, 0], [2, 0], [2, 1]]


def test_bootstrap_rows_with_missing_values_of_a_feature() -> None:
    # A tree given a row subset still sees the full list of distinct values;
    # values absent from the subset must not create thresholds.
    X = np.arange(10.0).reshape(-1, 1)
    y = (X[:, 0] >= 5).astype(float)
    rows = np.array([0, 0, 2, 7, 9, 9])
    full = _cart.encode_features(X)
    tree = DecisionTreeRegressor()._fit_validated(
        full.take(rows), y[rows], np.ones(rows.size), np.random.default_rng(0)
    )
    direct = DecisionTreeRegressor().fit(X[rows], y[rows])
    assert tree.threshold_[0] == direct.threshold_[0] == pytest.approx(4.5)
    np.testing.assert_array_equal(tree.predict(X), direct.predict(X))


# --------------------------------------------------------------------------
# Sample weights
# --------------------------------------------------------------------------


def test_integer_weights_equal_row_duplication_classifier(
    classification_data,
) -> None:
    X, y = classification_data
    X, y = X[:150], y[:150]
    counts = np.random.default_rng(3).integers(1, 4, size=150)
    weighted = DecisionTreeClassifier(max_depth=5).fit(X, y, sample_weight=counts)
    repeated = DecisionTreeClassifier(max_depth=5).fit(
        np.repeat(X, counts, axis=0), np.repeat(y, counts)
    )
    np.testing.assert_array_equal(weighted.feature_, repeated.feature_)
    np.testing.assert_allclose(weighted.threshold_, repeated.threshold_)
    np.testing.assert_allclose(weighted.value_, repeated.value_)
    np.testing.assert_allclose(weighted.impurity_, repeated.impurity_, atol=1e-12)
    np.testing.assert_allclose(
        weighted.weighted_n_node_samples_, repeated.n_node_samples_
    )


def test_integer_weights_equal_row_duplication_regressor(regression_data) -> None:
    X, y = regression_data
    X, y = X[:150], y[:150]
    counts = np.random.default_rng(3).integers(1, 4, size=150)
    weighted = DecisionTreeRegressor(max_depth=4).fit(X, y, sample_weight=counts)
    repeated = DecisionTreeRegressor(max_depth=4).fit(
        np.repeat(X, counts, axis=0), np.repeat(y, counts)
    )
    np.testing.assert_array_equal(weighted.feature_, repeated.feature_)
    np.testing.assert_allclose(weighted.threshold_, repeated.threshold_)
    np.testing.assert_allclose(weighted.value_, repeated.value_, atol=1e-12)


def test_weights_change_the_chosen_split() -> None:
    # Unweighted the best threshold is 2.5 (see the stump test). Putting
    # nearly all weight on the last two rows makes isolating them optimal.
    X = np.arange(1.0, 7.0).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1])
    stump = DecisionTreeClassifier(max_depth=1).fit(
        X, y, sample_weight=[1, 1, 1, 100, 1, 1]
    )
    assert stump.threshold_[0] == pytest.approx(4.5)
    np.testing.assert_allclose(stump.value_[1], [102 / 103, 1 / 103])


def test_scaling_all_weights_changes_nothing(classification_data) -> None:
    X, y = classification_data
    w = np.random.default_rng(2).uniform(0.5, 2.0, size=X.shape[0])
    a = DecisionTreeClassifier(max_depth=4).fit(X, y, sample_weight=w)
    b = DecisionTreeClassifier(max_depth=4).fit(X, y, sample_weight=10.0 * w)
    np.testing.assert_array_equal(a.feature_, b.feature_)
    np.testing.assert_allclose(a.threshold_, b.threshold_)
    np.testing.assert_allclose(a.value_, b.value_)


# --------------------------------------------------------------------------
# Hyperparameters
# --------------------------------------------------------------------------


def test_max_depth_and_leaf_size_are_respected(classification_data) -> None:
    X, y = classification_data
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=7).fit(X, y)
    assert tree.get_depth() <= 3
    leaves = tree.children_left_ == -1
    assert tree.n_node_samples_[leaves].min() >= 7
    assert tree.n_node_samples_[leaves].sum() == X.shape[0]
    # Children partition their parent.
    internal = ~leaves
    np.testing.assert_array_equal(
        tree.n_node_samples_[internal],
        tree.n_node_samples_[tree.children_left_[internal]]
        + tree.n_node_samples_[tree.children_right_[internal]],
    )


def test_min_samples_split_blocks_small_nodes(classification_data) -> None:
    X, y = classification_data
    tree = DecisionTreeClassifier(min_samples_split=50).fit(X, y)
    internal = tree.children_left_ != -1
    assert tree.n_node_samples_[internal].min() >= 50


def test_min_impurity_decrease_prunes(regression_data) -> None:
    X, y = regression_data
    full = DecisionTreeRegressor(max_depth=6).fit(X, y)
    pruned = DecisionTreeRegressor(max_depth=6, min_impurity_decrease=0.05).fit(X, y)
    assert 1 < pruned.get_n_leaves() < full.get_n_leaves()
    assert (
        DecisionTreeRegressor(min_impurity_decrease=1e9).fit(X, y).get_n_leaves() == 1
    )


@pytest.mark.parametrize("max_features", [1, 0.4, "sqrt", "log2"])
def test_max_features_is_reproducible(classification_data, max_features) -> None:
    X, y = classification_data
    a = DecisionTreeClassifier(max_features=max_features, random_state=4).fit(X, y)
    b = DecisionTreeClassifier(max_features=max_features, random_state=4).fit(X, y)
    np.testing.assert_array_equal(a.feature_, b.feature_)
    np.testing.assert_array_equal(a.threshold_, b.threshold_)
    # A random feature subset still fits the training data when fully grown.
    np.testing.assert_array_equal(a.predict(X), y)


def test_max_features_changes_with_the_seed(classification_data) -> None:
    X, y = classification_data
    a = DecisionTreeClassifier(max_features=1, random_state=0).fit(X, y)
    b = DecisionTreeClassifier(max_features=1, random_state=1).fit(X, y)
    assert a.feature_.shape != b.feature_.shape or np.any(a.feature_ != b.feature_)


def test_max_features_falls_back_when_sampled_feature_is_constant() -> None:
    # Only feature 2 varies. With one feature per node the draw usually hits
    # a constant column; the search must then try the others.
    X = np.zeros((40, 3))
    X[:, 2] = np.arange(40)
    y = (X[:, 2] >= 20).astype(int)
    for seed in range(5):
        tree = DecisionTreeClassifier(max_features=1, random_state=seed).fit(X, y)
        assert tree.feature_[0] == 2
        assert tree.score(X, y) == 1.0


def test_feature_importances_identify_the_signal() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    y = 3.0 * X[:, 2] + rng.normal(scale=0.1, size=500)
    tree = DecisionTreeRegressor(max_depth=4).fit(X, y)
    assert tree.feature_importances_.sum() == pytest.approx(1.0)
    assert np.argmax(tree.feature_importances_) == 2
    assert tree.feature_importances_[2] > 0.95


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------


def test_output_contract(classification_data) -> None:
    X, y = classification_data
    labels = np.array(["low", "mid", "high"])[y]
    tree = DecisionTreeClassifier(max_depth=4)
    assert tree.fit(X, labels) is tree
    assert tree.classes_.tolist() == ["high", "low", "mid"]
    assert tree.n_features_in_ == 5
    n_nodes = tree.children_left_.shape[0]
    for name in ("children_right_", "feature_", "threshold_", "n_node_samples_"):
        assert getattr(tree, name).shape == (n_nodes,)
    assert tree.value_.shape == (n_nodes, 3)
    proba = tree.predict_proba(X[:9])
    assert proba.shape == (9, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    pred = tree.predict(X[:9])
    assert pred.shape == (9,) and set(pred) <= set(labels)
    leaves = tree.apply(X)
    assert leaves.shape == (X.shape[0],)
    assert np.all(tree.children_left_[leaves] == -1)
    np.testing.assert_array_equal(
        np.bincount(leaves, minlength=n_nodes)[tree.children_left_ == -1],
        tree.n_node_samples_[tree.children_left_ == -1],
    )
    assert tree.get_n_leaves() == np.unique(leaves).size


def test_regressor_output_contract(regression_data) -> None:
    X, y = regression_data
    tree = DecisionTreeRegressor(max_depth=3).fit(X, y)
    assert tree.value_.shape == tree.children_left_.shape
    pred = tree.predict(X[:7])
    assert pred.shape == (7,) and pred.dtype == np.float64
    # A leaf predicts the mean of its training targets.
    leaves = tree.apply(X)
    for leaf in np.unique(leaves):
        assert tree.value_[leaf] == pytest.approx(y[leaves == leaf].mean())


def test_regressor_is_stable_under_a_large_target_offset(regression_data) -> None:
    # Centering the targets keeps sum(y^2) - sum(y)^2/n from cancelling.
    X, y = regression_data
    base = DecisionTreeRegressor(max_depth=5).fit(X, y)
    shifted = DecisionTreeRegressor(max_depth=5).fit(X, y + 1e9)
    np.testing.assert_array_equal(base.feature_, shifted.feature_)
    np.testing.assert_allclose(base.threshold_, shifted.threshold_)
    np.testing.assert_allclose(shifted.predict(X) - 1e9, base.predict(X), atol=1e-5)


def test_fit_does_not_mutate_inputs_or_config(classification_data) -> None:
    X, y = classification_data
    w = np.ones(X.shape[0])
    X_copy, y_copy, w_copy = X.copy(), y.copy(), w.copy()
    tree = DecisionTreeClassifier(max_depth=3, max_features="sqrt", random_state=0)
    before = tree.get_params()
    tree.fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    np.testing.assert_array_equal(w, w_copy)
    assert tree.get_params() == before


@pytest.mark.parametrize("cls", [DecisionTreeClassifier, DecisionTreeRegressor])
def test_use_before_fit_raises(cls) -> None:
    model = cls()
    for method in (model.predict, model.apply):
        with pytest.raises(NotFittedError):
            method(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        model.get_depth()
    with pytest.raises(NotFittedError):
        model.get_n_leaves()
    if cls is DecisionTreeClassifier:
        with pytest.raises(NotFittedError):
            model.predict_proba(np.zeros((2, 2)))


@pytest.mark.parametrize("cls", [DecisionTreeClassifier, DecisionTreeRegressor])
@pytest.mark.parametrize(
    ("X", "y", "match"),
    [
        (np.zeros(5), np.zeros(5), "2-dimensional"),
        (np.zeros((5, 2)), np.zeros((5, 1)), "1-dimensional"),
        (np.zeros((5, 2)), np.zeros(4), "inconsistent"),
        (np.array([[1.0, np.nan]]), np.array([1.0]), "NaN"),
        (np.zeros((0, 2)), np.zeros(0), "at least 1"),
    ],
)
def test_invalid_data_raises(cls, X, y, match) -> None:
    with pytest.raises(ValueError, match=match):
        cls().fit(X, y)


def test_classifier_rejects_continuous_targets() -> None:
    with pytest.raises(ValueError, match="discrete"):
        DecisionTreeClassifier().fit(np.zeros((3, 1)), [0.5, 1.2, 3.3])


@pytest.mark.parametrize("cls", [DecisionTreeClassifier, DecisionTreeRegressor])
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"max_depth": 0}, ValueError),
        ({"max_depth": 2.5}, TypeError),
        ({"min_samples_split": 1}, ValueError),
        ({"min_samples_leaf": 0}, ValueError),
        ({"min_samples_leaf": 1.5}, TypeError),
        ({"min_impurity_decrease": -0.1}, ValueError),
        ({"max_features": 0}, ValueError),
        ({"max_features": 4}, ValueError),
        ({"max_features": 1.5}, ValueError),
        ({"max_features": 0.0}, ValueError),
        ({"max_features": "all"}, ValueError),
        ({"max_features": True}, TypeError),
        ({"random_state": -1}, ValueError),
    ],
)
def test_invalid_hyperparameters_raise(cls, params, error) -> None:
    X = np.arange(12.0).reshape(4, 3)
    with pytest.raises(error):
        cls(**params).fit(X, [0, 1, 0, 1])


def test_invalid_criterion_raises() -> None:
    with pytest.raises(ValueError, match="criterion"):
        DecisionTreeClassifier(criterion="mse").fit(np.zeros((2, 1)), [0, 1])


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ([1.0, 1.0], "entries"),
        ([1.0, -1.0, 1.0, 1.0], "non-negative"),
        ([0.0, 0.0, 0.0, 0.0], "positive sum"),
        ([1.0, np.nan, 1.0, 1.0], "NaN"),
    ],
)
def test_invalid_sample_weight_raises(weights, match) -> None:
    X = np.arange(4.0).reshape(-1, 1)
    with pytest.raises(ValueError, match=match):
        DecisionTreeClassifier().fit(X, [0, 0, 1, 1], sample_weight=weights)


def test_predict_rejects_wrong_feature_count(classification_data) -> None:
    X, y = classification_data
    tree = DecisionTreeClassifier(max_depth=2).fit(X, y)
    with pytest.raises(ValueError, match="5 features"):
        tree.predict(X[:, :3])
    with pytest.raises(ValueError, match="5 features"):
        tree.apply(X[:, :3])


def test_params_roundtrip_and_clone() -> None:
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=3)
    assert tree.get_params()["criterion"] == "entropy"
    twin = tree.clone()
    assert twin is not tree and twin.get_params() == tree.get_params()
    assert "DecisionTreeClassifier(criterion='entropy'" in repr(tree)


@pytest.mark.parametrize("impurity", [gini_impurity, entropy_impurity])
@pytest.mark.parametrize("counts", [[], [0, 0], [-1, 2], [np.nan, 1], [[1, 2]]])
def test_class_impurities_reject_invalid_counts(impurity, counts) -> None:
    with pytest.raises(ValueError, match="class_weights"):
        impurity(counts)


def test_variance_impurity_checks_weights_and_is_translation_invariant() -> None:
    assert variance_impurity([1e12, 1e12 + 4], [3, 1]) == pytest.approx(3.0)
    for weights in ([-1, 2], [0, 0], [1], [1, np.inf]):
        with pytest.raises(ValueError, match="sample_weight"):
            variance_impurity([0, 4], weights)
