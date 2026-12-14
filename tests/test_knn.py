"""Tests for backburner.neighbors (k-nearest neighbors)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as SkKNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor as SkKNeighborsRegressor

from backburner import NotFittedError
from backburner.neighbors import KNeighborsClassifier, KNeighborsRegressor
from backburner.neighbors import _knn as knn_module


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y_class = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)
    y_reg = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(scale=0.1, size=400)
    queries = rng.normal(size=(150, 5))
    return X, y_class, y_reg, queries


def _reference_neighbors(
    X: np.ndarray, queries: np.ndarray, k: int, metric: str
) -> tuple[np.ndarray, np.ndarray]:
    """O(n_queries * n_train * n_features) search, ties to the lower index."""
    diff = queries[:, None, :] - X[None, :, :]
    if metric == "euclidean":
        dist = np.sqrt((diff**2).sum(axis=2))
    else:
        dist = np.abs(diff).sum(axis=2)
    # A stable sort keeps equal distances in increasing index order.
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(dist, order, axis=1), order


# --------------------------------------------------------------------------
# Hand-checkable cases
# --------------------------------------------------------------------------


def test_kneighbors_by_hand() -> None:
    # Query (0, 0): Euclidean distances are 1, 2, 5 and sqrt(2) ~ 1.414.
    X = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0], [-1.0, -1.0]])
    y = np.array([0, 1, 1, 0])
    model = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    dist, idx = model.kneighbors(np.array([[0.0, 0.0]]))
    assert idx.tolist() == [[0, 3, 1]]
    assert dist[0] == pytest.approx([1.0, np.sqrt(2.0), 2.0])
    # Manhattan distances are 1, 2, 7, 2: the tie between rows 1 and 3 goes
    # to the lower index.
    manhattan = KNeighborsClassifier(n_neighbors=3, metric="manhattan").fit(X, y)
    dist, idx = manhattan.kneighbors(np.array([[0.0, 0.0]]))
    assert idx.tolist() == [[0, 1, 3]]
    assert dist[0].tolist() == [1.0, 2.0, 2.0]


def test_classifier_votes_by_hand() -> None:
    X = np.array([[0.0], [1.0], [2.0], [4.0], [5.0]])
    y = np.array(["a", "a", "b", "b", "b"])
    # Query 1.5: neighbors are x=1 (a, d=0.5), x=2 (b, d=0.5), x=0 (a, d=1.5).
    uniform = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    assert uniform.predict_proba([[1.5]])[0] == pytest.approx([2 / 3, 1 / 3])
    assert uniform.predict([[1.5]]).tolist() == ["a"]
    # Query 1.8 with 1/d weights: x=2 (b, d=0.2 -> 5), x=1 (a, d=0.8 -> 1.25),
    # x=0 (a, d=1.8 -> 0.5556). b wins 5 to 1.8056.
    weighted = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X, y)
    votes_a = 1 / 0.8 + 1 / 1.8
    votes_b = 1 / 0.2
    total = votes_a + votes_b
    assert weighted.predict_proba([[1.8]])[0] == pytest.approx(
        [votes_a / total, votes_b / total]
    )
    assert weighted.predict([[1.8]]).tolist() == ["b"]
    assert uniform.predict([[1.8]]).tolist() == ["a"]


def test_regressor_means_by_hand() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 10.0, 20.0, 30.0])
    uniform = KNeighborsRegressor(n_neighbors=2).fit(X, y)
    assert uniform.predict([[1.4]]) == pytest.approx([15.0])
    # Weights 1/0.4 and 1/0.6: (10/0.4 + 20/0.6) / (1/0.4 + 1/0.6) = 14.
    weighted = KNeighborsRegressor(n_neighbors=2, weights="distance").fit(X, y)
    assert weighted.predict([[1.4]]) == pytest.approx([14.0])


# --------------------------------------------------------------------------
# Zero distances and ties
# --------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_training_points_are_their_own_neighbor_at_exactly_zero(data, metric) -> None:
    X, y_class, _, _ = data
    # A large offset makes the dot-product expansion lose many digits; the
    # reported distance must still be exactly 0.
    shifted = X + 1e6
    model = KNeighborsClassifier(n_neighbors=3, metric=metric).fit(shifted, y_class)
    dist, idx = model.kneighbors(shifted)
    np.testing.assert_array_equal(idx[:, 0], np.arange(len(X)))
    np.testing.assert_array_equal(dist[:, 0], 0.0)
    assert np.all(dist[:, 1] > 0.0)


def test_distance_weights_with_zero_distance() -> None:
    X = np.array([[0.0], [0.0], [1.0], [5.0]])
    y_reg = np.array([2.0, 4.0, 100.0, 200.0])
    reg = KNeighborsRegressor(n_neighbors=3, weights="distance").fit(X, y_reg)
    # The query coincides with rows 0 and 1, so only they count.
    prediction = reg.predict([[0.0], [0.5]])
    assert prediction[0] == 3.0
    # Row 1: neighbors 0, 1, 2 all at distance 0.5, an ordinary mean.
    assert prediction[1] == pytest.approx((2.0 + 4.0 + 100.0) / 3)
    assert np.all(np.isfinite(prediction))

    clf = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(
        X, np.array([1, 1, 0, 0])
    )
    np.testing.assert_array_equal(clf.predict_proba([[0.0]]), [[0.0, 1.0]])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_ties_break_towards_lower_index(metric) -> None:
    # Integer grid coordinates and duplicated rows create many exact ties,
    # including ties that straddle the k-th neighbor.
    rng = np.random.default_rng(4)
    X = rng.integers(-3, 4, size=(300, 3)).astype(float)
    queries = rng.integers(-3, 4, size=(80, 3)).astype(float)
    y = rng.integers(0, 3, size=300)
    for k in (1, 4, 17):
        model = KNeighborsClassifier(n_neighbors=k, metric=metric).fit(X, y)
        dist, idx = model.kneighbors(queries)
        ref_dist, ref_idx = _reference_neighbors(X, queries, k, metric)
        np.testing.assert_array_equal(idx, ref_idx)
        np.testing.assert_allclose(dist, ref_dist, rtol=0, atol=1e-12)
        # Shuffling the query order must not change any row's answer.
        perm = rng.permutation(len(queries))
        _, idx_perm = model.kneighbors(queries[perm])
        np.testing.assert_array_equal(idx_perm, idx[perm])


def test_vote_tie_goes_to_first_class() -> None:
    X = np.array([[-1.0], [1.0]])
    model = KNeighborsClassifier(n_neighbors=2).fit(X, np.array(["z", "b"]))
    assert model.predict_proba([[0.0]])[0].tolist() == [0.5, 0.5]
    assert model.predict([[0.0]]).tolist() == ["b"]


# --------------------------------------------------------------------------
# Agreement with scikit-learn and with a direct search
# --------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("k", [1, 7, 400])
def test_kneighbors_matches_direct_search(data, metric, k) -> None:
    X, y_class, _, queries = data
    model = KNeighborsClassifier(n_neighbors=k, metric=metric).fit(X, y_class)
    dist, idx = model.kneighbors(queries)
    ref_dist, ref_idx = _reference_neighbors(X, queries, k, metric)
    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(dist, ref_dist, rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(dist, axis=1) >= 0)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_matches_sklearn(data, metric, weights) -> None:
    X, y_class, _, queries = data
    ours = KNeighborsClassifier(n_neighbors=7, weights=weights, metric=metric)
    ref = SkKNeighborsClassifier(
        n_neighbors=7, weights=weights, metric=metric, algorithm="brute"
    )
    ours.fit(X, y_class)
    ref.fit(X, y_class)
    ref_dist, ref_idx = ref.kneighbors(queries)
    dist, idx = ours.kneighbors(queries)
    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(dist, ref_dist, atol=1e-10)
    np.testing.assert_allclose(
        ours.predict_proba(queries), ref.predict_proba(queries), atol=1e-10
    )
    np.testing.assert_array_equal(ours.predict(queries), ref.predict(queries))


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_regressor_matches_sklearn(data, metric, weights) -> None:
    X, _, y_reg, queries = data
    ours = KNeighborsRegressor(n_neighbors=6, weights=weights, metric=metric)
    ref = SkKNeighborsRegressor(
        n_neighbors=6, weights=weights, metric=metric, algorithm="brute"
    )
    np.testing.assert_allclose(
        ours.fit(X, y_reg).predict(queries),
        ref.fit(X, y_reg).predict(queries),
        atol=1e-10,
    )
    assert ours.score(X, y_reg) == pytest.approx(ref.score(X, y_reg))


# --------------------------------------------------------------------------
# Chunking and speed
# --------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_chunking_does_not_change_results(data, metric, monkeypatch) -> None:
    X, y_class, _, queries = data
    model = KNeighborsClassifier(n_neighbors=5, metric=metric).fit(X, y_class)
    dist_one, idx_one = model.kneighbors(queries)
    # 8 bytes * 400 training rows * 7 query rows per chunk -> 22 chunks.
    monkeypatch.setattr(knn_module, "_CHUNK_BYTES", 8 * 400 * 7)
    dist_many, idx_many = model.kneighbors(queries)
    np.testing.assert_array_equal(idx_many, idx_one)
    np.testing.assert_allclose(dist_many, dist_one, rtol=0, atol=1e-12)
    # Even a budget smaller than one row falls back to one query at a time.
    monkeypatch.setattr(knn_module, "_CHUNK_BYTES", 1)
    _, idx_single = model.kneighbors(queries[:10])
    np.testing.assert_array_equal(idx_single, idx_one[:10])


def test_prediction_speed_on_large_training_set() -> None:
    # A tenth of the project's target workload (20k queries against
    # 50k x 20); the full-size timing is recorded in the task notes. The
    # bound is loose so that a slow CI machine does not fail spuriously, yet
    # an accidental O(n log n) sort or Python-level loop over rows would.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50_000, 20))
    y = rng.integers(0, 3, size=50_000)
    queries = rng.normal(size=(2_000, 20))
    model = KNeighborsClassifier(n_neighbors=10).fit(X, y)
    start = time.perf_counter()
    predictions = model.predict(queries)
    elapsed = time.perf_counter() - start
    assert predictions.shape == (2_000,)
    assert elapsed < 20.0


# --------------------------------------------------------------------------
# Output contract and errors
# --------------------------------------------------------------------------


def test_output_contract(data) -> None:
    X, y_class, y_reg, queries = data
    clf = KNeighborsClassifier(n_neighbors=4)
    assert clf.fit(X, y_class) is clf
    assert clf.classes_.tolist() == [0, 1, 2]
    assert clf.n_features_in_ == 5 and clf.n_samples_fit_ == 400
    dist, idx = clf.kneighbors(queries)
    assert dist.shape == idx.shape == (150, 4)
    assert dist.dtype == np.float64 and idx.dtype == np.intp
    assert clf.kneighbors(queries, n_neighbors=2)[1].shape == (150, 2)
    proba = clf.predict_proba(queries)
    assert proba.shape == (150, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert clf.predict(queries).shape == (150,)
    assert clf.score(X, y_class) > 0.8

    reg = KNeighborsRegressor(n_neighbors=4)
    assert reg.fit(X, y_reg) is reg
    prediction = reg.predict(queries)
    assert prediction.shape == (150,) and prediction.dtype == np.float64


def test_model_keeps_its_own_copy_of_the_data(data) -> None:
    X, y_class, _, queries = data
    X_train = X.copy()
    model = KNeighborsClassifier().fit(X_train, y_class)
    before = model.predict(queries)
    X_train[:] = 0.0
    np.testing.assert_array_equal(model.predict(queries), before)
    np.testing.assert_array_equal(model.X_fit_, X)


def test_string_labels(data) -> None:
    X, y_class, _, queries = data
    names = np.array(["late", "early", "on_time"])
    # Distance weights make exact vote ties (which are resolved by position
    # in classes_, and the string labels sort differently from the ints)
    # impossible on continuous data, so the two encodings must agree.
    model = KNeighborsClassifier(weights="distance").fit(X, names[y_class])
    reference = KNeighborsClassifier(weights="distance").fit(X, y_class)
    assert model.classes_.tolist() == ["early", "late", "on_time"]
    np.testing.assert_array_equal(
        model.predict(queries), names[reference.predict(queries)]
    )


@pytest.mark.parametrize("estimator", [KNeighborsClassifier, KNeighborsRegressor])
def test_use_before_fit_raises(estimator) -> None:
    with pytest.raises(NotFittedError):
        estimator().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        estimator().kneighbors(np.zeros((2, 2)))


@pytest.mark.parametrize("estimator", [KNeighborsClassifier, KNeighborsRegressor])
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"n_neighbors": 0}, ValueError),
        ({"n_neighbors": 2.0}, TypeError),
        ({"n_neighbors": 7}, ValueError),
        ({"weights": "gaussian"}, ValueError),
        ({"metric": "cosine"}, ValueError),
    ],
)
def test_invalid_hyperparameters_raise(estimator, params, error) -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)
    with pytest.raises(error):
        estimator(**params).fit(X, np.array([0, 1, 0, 1, 0, 1]))


@pytest.mark.parametrize("estimator", [KNeighborsClassifier, KNeighborsRegressor])
def test_invalid_data_raises(estimator) -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="2-dimensional"):
        estimator(n_neighbors=1).fit(X[:, 0], y)
    with pytest.raises(ValueError, match="inconsistent"):
        estimator(n_neighbors=1).fit(X, y[:4])
    model = estimator(n_neighbors=2).fit(X, y)
    with pytest.raises(ValueError, match="2 features"):
        model.predict(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="NaN"):
        model.predict(np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError, match="larger than"):
        model.kneighbors(X, n_neighbors=7)


def test_classifier_rejects_continuous_target() -> None:
    with pytest.raises(ValueError, match="discrete"):
        KNeighborsClassifier(n_neighbors=1).fit(
            np.zeros((3, 1)), np.array([0.5, 1.5, 2.5])
        )
