"""Tests for backburner.clustering.KMeans."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.metrics import adjusted_rand_score as sk_adjusted_rand_score

from backburner import NotFittedError
from backburner.clustering import KMeans
from backburner.clustering._kmeans import _assign, _squared_distances


def make_blobs(
    centers: np.ndarray, n_per: int, scale: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.vstack([c + rng.normal(scale=scale, size=(n_per, len(c))) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    order = rng.permutation(len(X))
    return X[order], y[order]


@pytest.fixture
def blobs() -> tuple[np.ndarray, np.ndarray]:
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    return make_blobs(centers, n_per=60, scale=0.6, seed=0)


@pytest.fixture
def overlapping() -> np.ndarray:
    return np.random.default_rng(5).normal(size=(300, 3))


def test_two_blobs_by_hand() -> None:
    # Two pairs of points: centers are the pair midpoints (0, 1) and (10, 1);
    # every point is at distance 1 from its center, so inertia = 4.
    X = np.array([[0.0, 0.0], [0.0, 2.0], [10.0, 0.0], [10.0, 2.0]])
    for init in ("k-means++", "random"):
        model = KMeans(n_clusters=2, init=init, random_state=0).fit(X)
        centers = model.cluster_centers_[np.argsort(model.cluster_centers_[:, 0])]
        np.testing.assert_allclose(centers, [[0.0, 1.0], [10.0, 1.0]], atol=1e-12)
        assert model.inertia_ == pytest.approx(4.0)
        assert model.labels_[0] == model.labels_[1]
        assert model.labels_[2] == model.labels_[3]
        assert model.labels_[0] != model.labels_[2]


def test_single_cluster_is_the_mean(overlapping) -> None:
    model = KMeans(n_clusters=1, n_init=1, random_state=0).fit(overlapping)
    np.testing.assert_allclose(model.cluster_centers_[0], overlapping.mean(axis=0))
    total = np.sum((overlapping - overlapping.mean(axis=0)) ** 2)
    assert model.inertia_ == pytest.approx(total)


def test_squared_distances_match_direct_computation(overlapping) -> None:
    centers = overlapping[:4]
    direct = ((overlapping[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_allclose(
        _squared_distances(overlapping, centers), direct, atol=1e-10
    )
    labels, nearest = _assign(overlapping, centers)
    np.testing.assert_array_equal(labels, direct.argmin(axis=1))
    np.testing.assert_allclose(nearest, direct.min(axis=1), atol=1e-10)


@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_inertia_never_increases(overlapping, init, seed) -> None:
    # Overlapping data needs many iterations, which exercises the claim.
    model = KMeans(n_clusters=6, init=init, n_init=1, tol=0.0, random_state=seed).fit(
        overlapping
    )
    history = model.inertia_history_
    assert model.n_iter_ >= 3
    assert history.shape == (model.n_iter_ + 1,)
    assert np.all(np.diff(history) <= 1e-9 * history[0])
    assert history[-1] == model.inertia_


def test_fitted_state_is_self_consistent(overlapping) -> None:
    model = KMeans(n_clusters=5, random_state=0).fit(overlapping)
    # Labels are the nearest centers, and inertia is what they imply.
    np.testing.assert_array_equal(model.predict(overlapping), model.labels_)
    residual = overlapping - model.cluster_centers_[model.labels_]
    assert model.inertia_ == pytest.approx(np.sum(residual**2))
    # At a tol=0 fixed point every center is the mean of its cluster.
    fixed = KMeans(n_clusters=5, tol=0.0, max_iter=1000, random_state=0).fit(
        overlapping
    )
    for j in range(5):
        np.testing.assert_allclose(
            fixed.cluster_centers_[j],
            overlapping[fixed.labels_ == j].mean(axis=0),
            atol=1e-10,
        )


def test_more_restarts_never_hurt(overlapping) -> None:
    # The first restart of n_init=8 is the n_init=1 run (same seed), so the
    # best of 8 cannot be worse.
    one = KMeans(n_clusters=8, n_init=1, random_state=3).fit(overlapping)
    many = KMeans(n_clusters=8, n_init=8, random_state=3).fit(overlapping)
    assert many.inertia_ <= one.inertia_ + 1e-9


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_deterministic_with_seed(overlapping, init) -> None:
    first = KMeans(n_clusters=4, init=init, random_state=11).fit(overlapping)
    second = KMeans(n_clusters=4, init=init, random_state=11).fit(overlapping)
    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    assert first.inertia_ == second.inertia_


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_matches_sklearn_on_separated_blobs(blobs, init) -> None:
    X, y = blobs
    ours = KMeans(n_clusters=4, init=init, random_state=0).fit(X)
    ref = SkKMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    # Same partition up to a renaming of the labels, and it is the true one.
    assert sk_adjusted_rand_score(ours.labels_, ref.labels_) == 1.0
    assert sk_adjusted_rand_score(ours.labels_, y) == 1.0
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-8)
    # Match centers by nearest neighbor.
    order = np.argmin(
        _squared_distances(ref.cluster_centers_, ours.cluster_centers_), axis=1
    )
    assert sorted(order.tolist()) == [0, 1, 2, 3]
    np.testing.assert_allclose(
        ours.cluster_centers_[order], ref.cluster_centers_, atol=1e-6
    )


def test_inertia_close_to_sklearn_on_overlapping_data(overlapping) -> None:
    # Different initial draws give different local minima; with restarts the
    # two implementations should land within a few percent of each other.
    ours = KMeans(n_clusters=5, n_init=10, random_state=0).fit(overlapping)
    ref = SkKMeans(n_clusters=5, n_init=10, random_state=0).fit(overlapping)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=0.03)


def test_transform_is_distance_to_centers(blobs) -> None:
    X, _ = blobs
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    D = model.transform(X[:9])
    expected = np.linalg.norm(
        X[:9, None, :] - model.cluster_centers_[None, :, :], axis=2
    )
    assert D.shape == (9, 4)
    np.testing.assert_allclose(D, expected, atol=1e-8)
    np.testing.assert_array_equal(D.argmin(axis=1), model.predict(X[:9]))


def test_empty_cluster_is_refilled() -> None:
    # Duplicated rows make a random init likely to pick identical centers,
    # which leaves a cluster empty after the first assignment.
    X = np.array([[0.0]] * 20 + [[5.0]] * 20 + [[9.0]])
    for seed in range(20):
        model = KMeans(n_clusters=3, init="random", n_init=1, random_state=seed).fit(X)
        assert np.unique(model.labels_).size == 3
        assert np.all(np.isfinite(model.cluster_centers_))
        assert model.inertia_ == pytest.approx(0.0, abs=1e-12)
        assert np.all(np.diff(model.inertia_history_) <= 1e-9)


def test_k_equal_to_number_of_distinct_points() -> None:
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    assert model.inertia_ == pytest.approx(0.0, abs=1e-12)
    assert model.labels_[1] == model.labels_[3]


def test_more_clusters_than_distinct_points_raises() -> None:
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="distinct points"):
        KMeans(n_clusters=3).fit(X)
    with pytest.raises(ValueError, match="distinct points"):
        KMeans(n_clusters=5).fit(np.arange(8.0).reshape(4, 2))


def test_output_contract(blobs) -> None:
    X, _ = blobs
    X_copy = X.copy()
    model = KMeans(n_clusters=4, random_state=0)
    before = model.get_params()
    assert model.fit(X) is model
    assert model.cluster_centers_.shape == (4, 2)
    assert model.labels_.shape == (240,) and model.labels_.dtype == np.intp
    assert isinstance(model.inertia_, float) and isinstance(model.n_iter_, int)
    assert model.n_features_in_ == 2
    assert model.predict(X[:5]).dtype == np.intp
    np.testing.assert_array_equal(X, X_copy)
    assert model.get_params() == before
    labels = KMeans(n_clusters=4, random_state=0).fit_predict(X)
    np.testing.assert_array_equal(labels, model.labels_)
    D = KMeans(n_clusters=4, random_state=0).fit_transform(X)
    np.testing.assert_allclose(D, model.transform(X))


def test_use_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        KMeans().predict(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        KMeans().transform(np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"n_clusters": 0}, ValueError),
        ({"n_clusters": 2.0}, TypeError),
        ({"init": "farthest"}, ValueError),
        ({"n_init": 0}, ValueError),
        ({"max_iter": 0}, ValueError),
        ({"tol": -1.0}, ValueError),
        ({"random_state": -3}, ValueError),
        ({"random_state": "seed"}, ValueError),
    ],
)
def test_invalid_hyperparameters(params, error) -> None:
    with pytest.raises(error):
        KMeans(**{"n_clusters": 2, **params}).fit(np.arange(12.0).reshape(6, 2))


def test_invalid_data_and_feature_mismatch(blobs) -> None:
    X, _ = blobs
    with pytest.raises(ValueError, match="2-dimensional"):
        KMeans(n_clusters=2).fit(np.arange(5.0))
    with pytest.raises(ValueError, match="NaN"):
        KMeans(n_clusters=1).fit(np.array([[np.nan, 1.0]]))
    model = KMeans(n_clusters=4, random_state=0).fit(X)
    with pytest.raises(ValueError, match="2 features"):
        model.predict(np.zeros((3, 3)))


def test_kmeans_resolves_close_points_with_a_large_common_offset() -> None:
    X = np.array([[0.0], [1.0], [9.0], [10.0]]) + 1e10
    model = KMeans(n_clusters=2, random_state=4).fit(X)
    assert model.inertia_ == pytest.approx(1.0)
    np.testing.assert_allclose(
        np.sort(model.cluster_centers_.ravel() - 1e10), [0.5, 9.5]
    )
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    np.testing.assert_allclose(model.transform(X).min(axis=1), 0.5)
