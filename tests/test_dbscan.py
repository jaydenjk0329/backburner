"""Tests for backburner.clustering.DBSCAN and k_distance."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as SkDBSCAN
from sklearn.metrics import adjusted_rand_score as sk_adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from backburner.clustering import DBSCAN, k_distance
from backburner.metrics import _clustering


@pytest.fixture
def moons_and_noise() -> np.ndarray:
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, np.pi, size=150)
    upper = np.column_stack([np.cos(theta), np.sin(theta)])
    lower = np.column_stack([1 - np.cos(theta), 0.5 - np.sin(theta)])
    moons = np.vstack([upper, lower]) + rng.normal(scale=0.05, size=(300, 2))
    noise = rng.uniform(-1.5, 2.5, size=(40, 2))
    return np.vstack([moons, noise])[rng.permutation(340)]


def test_line_with_outlier_by_hand() -> None:
    # Spacing 1 with eps 1.5: interior points see 3 points (themselves and
    # both sides), the two ends see 2. With min_samples=3 the ends are border
    # points, and 10 is alone, so it is noise.
    X = np.array([[0.0], [1.0], [2.0], [3.0], [10.0]])
    model = DBSCAN(eps=1.5, min_samples=3).fit(X)
    assert model.labels_.tolist() == [0, 0, 0, 0, -1]
    assert model.core_sample_indices_.tolist() == [1, 2]
    np.testing.assert_array_equal(model.components_, [[1.0], [2.0]])
    assert model.n_clusters_ == 1


def test_min_samples_counts_the_point_itself() -> None:
    X = np.array([[0.0], [1.0], [5.0]])
    # A pair within eps: each point has 2 neighbors including itself.
    assert DBSCAN(eps=1.5, min_samples=2).fit(X).labels_.tolist() == [0, 0, -1]
    assert DBSCAN(eps=1.5, min_samples=3).fit(X).labels_.tolist() == [-1, -1, -1]
    # min_samples=1 makes every point a core point of its own cluster.
    assert DBSCAN(eps=1.5, min_samples=1).fit(X).labels_.tolist() == [0, 0, 1]


def test_border_point_joins_but_does_not_extend_cluster() -> None:
    # Neighborhood sizes for eps=1.1 (self included):
    #   0 -> {0, .5, 1} = 3      .5 -> {0, .5, 1} = 3
    #   1 -> {0, .5, 1, 2} = 4   2 -> {1, 2, 3} = 3      3 -> {2, 3} = 2
    # Only x=1 is core for min_samples=4. x=2 is a border point: it joins
    # the cluster, but because it is not core the cluster must stop there,
    # leaving x=3 (reachable only through x=2) as noise.
    X = np.array([[0.0], [0.5], [1.0], [2.0], [3.0]])
    model = DBSCAN(eps=1.1, min_samples=4).fit(X)
    assert model.labels_.tolist() == [0, 0, 0, 0, -1]
    assert model.core_sample_indices_.tolist() == [2]


def test_shared_border_point_goes_to_first_cluster() -> None:
    # For eps=1.1 and min_samples=4 only x=1 (neighbors 0, .5, 1, 2) and x=3
    # (neighbors 2, 3, 3.5, 4) are core. x=2 has 3 neighbors, so it is a
    # border point within eps of a core point of each cluster. It must not
    # merge them, and it joins the cluster found first (lowest core index).
    X = np.array([[0.0], [0.5], [1.0], [2.0], [3.0], [3.5], [4.0]])
    model = DBSCAN(eps=1.1, min_samples=4).fit(X)
    assert model.core_sample_indices_.tolist() == [2, 4]
    assert model.labels_.tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert model.n_clusters_ == 2
    ref = SkDBSCAN(eps=1.1, min_samples=4).fit(X)
    assert model.labels_.tolist() == ref.labels_.tolist()


def test_all_noise() -> None:
    X = np.arange(6.0).reshape(-1, 1) * 10
    model = DBSCAN(eps=1.0, min_samples=2).fit(X)
    assert model.labels_.tolist() == [-1] * 6
    assert model.n_clusters_ == 0
    assert model.core_sample_indices_.shape == (0,)
    assert model.components_.shape == (0, 1)


def test_single_cluster_and_single_point() -> None:
    X = np.random.default_rng(1).normal(scale=0.1, size=(50, 2))
    model = DBSCAN(eps=1.0, min_samples=5).fit(X)
    assert model.labels_.tolist() == [0] * 50
    assert model.n_clusters_ == 1
    assert model.core_sample_indices_.tolist() == list(range(50))
    assert DBSCAN(min_samples=1).fit([[3.0, 4.0]]).labels_.tolist() == [0]
    assert DBSCAN(min_samples=2).fit([[3.0, 4.0]]).labels_.tolist() == [-1]


def test_duplicate_points_count_as_neighbors() -> None:
    X = np.array([[1.0, 1.0]] * 4 + [[9.0, 9.0]])
    model = DBSCAN(eps=0.1, min_samples=4).fit(X)
    assert model.labels_.tolist() == [0, 0, 0, 0, -1]


@pytest.mark.parametrize(("eps", "min_samples"), [(0.15, 5), (0.2, 4), (0.1, 3)])
def test_matches_sklearn_euclidean(moons_and_noise, eps, min_samples) -> None:
    ours = DBSCAN(eps=eps, min_samples=min_samples).fit(moons_and_noise)
    ref = SkDBSCAN(eps=eps, min_samples=min_samples).fit(moons_and_noise)
    np.testing.assert_array_equal(ours.core_sample_indices_, ref.core_sample_indices_)
    np.testing.assert_array_equal(ours.labels_ == -1, ref.labels_ == -1)
    assert ours.n_clusters_ == len(set(ref.labels_.tolist()) - {-1})
    assert ours.n_clusters_ >= 2
    # Core points and noise are order-independent, so they must agree
    # exactly up to a renaming of the clusters.
    core = ours.core_sample_indices_
    assert sk_adjusted_rand_score(ours.labels_[core], ref.labels_[core]) == 1.0
    np.testing.assert_array_equal(ours.components_, ref.components_)


def test_matches_sklearn_cosine() -> None:
    rng = np.random.default_rng(2)
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    X = np.vstack([d + rng.normal(scale=0.08, size=(40, 3)) for d in directions])
    X *= rng.uniform(0.5, 20.0, size=(120, 1))  # cosine ignores length
    ours = DBSCAN(eps=0.02, min_samples=5, metric="cosine").fit(X)
    ref = SkDBSCAN(eps=0.02, min_samples=5, metric="cosine").fit(X)
    np.testing.assert_array_equal(ours.core_sample_indices_, ref.core_sample_indices_)
    np.testing.assert_array_equal(ours.labels_ == -1, ref.labels_ == -1)
    core = ours.core_sample_indices_
    assert sk_adjusted_rand_score(ours.labels_[core], ref.labels_[core]) == 1.0
    assert ours.n_clusters_ == 3


def test_cosine_rejects_zero_rows() -> None:
    with pytest.raises(ValueError, match="all-zero row"):
        DBSCAN(metric="cosine").fit(np.array([[0.0, 0.0], [1.0, 0.0]]))


def test_result_independent_of_chunk_size(moons_and_noise, monkeypatch) -> None:
    whole = DBSCAN(eps=0.15, min_samples=5).fit(moons_and_noise)
    # Force blocks of 3 rows so every code path crosses block boundaries.
    monkeypatch.setattr(_clustering, "_CHUNK_ENTRIES", 3 * len(moons_and_noise))
    chunked = DBSCAN(eps=0.15, min_samples=5).fit(moons_and_noise)
    np.testing.assert_array_equal(whole.labels_, chunked.labels_)
    np.testing.assert_array_equal(
        whole.core_sample_indices_, chunked.core_sample_indices_
    )
    np.testing.assert_allclose(
        k_distance(moons_and_noise, 4),
        np.sort(
            NearestNeighbors(n_neighbors=5)
            .fit(moons_and_noise)
            .kneighbors(moons_and_noise)[0][:, 4]
        ),
        atol=1e-7,
    )


def test_output_contract(moons_and_noise) -> None:
    X_copy = moons_and_noise.copy()
    model = DBSCAN(eps=0.15, min_samples=5)
    before = model.get_params()
    assert model.fit(moons_and_noise) is model
    assert model.labels_.shape == (340,) and model.labels_.dtype == np.intp
    assert model.components_.shape == (model.core_sample_indices_.size, 2)
    assert isinstance(model.n_clusters_, int) and model.n_features_in_ == 2
    # Cluster ids are 0..n_clusters_-1 with no gaps.
    found = sorted(set(model.labels_.tolist()) - {-1})
    assert found == list(range(model.n_clusters_))
    np.testing.assert_array_equal(
        DBSCAN(eps=0.15, min_samples=5).fit_predict(moons_and_noise), model.labels_
    )
    np.testing.assert_array_equal(moons_and_noise, X_copy)
    assert model.get_params() == before
    assert not hasattr(DBSCAN(), "labels_")


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"eps": 0.0}, ValueError),
        ({"eps": -1.0}, ValueError),
        ({"eps": "wide"}, TypeError),
        ({"min_samples": 0}, ValueError),
        ({"min_samples": 2.5}, TypeError),
        ({"metric": "manhattan"}, ValueError),
    ],
)
def test_invalid_hyperparameters(params, error) -> None:
    with pytest.raises(error):
        DBSCAN(**params).fit(np.zeros((3, 2)))


def test_invalid_data() -> None:
    with pytest.raises(ValueError, match="2-dimensional"):
        DBSCAN().fit(np.arange(4.0))
    with pytest.raises(ValueError, match="NaN"):
        DBSCAN().fit(np.array([[np.inf, 1.0]]))


# -------------------------------------------------------------------- k_distance


def test_k_distance_by_hand() -> None:
    # Points 0, 1, 3, 7: nearest-neighbor distances are 1, 1, 2, 4; second
    # nearest are 3, 2, 3, 6.
    X = np.array([[0.0], [1.0], [3.0], [7.0]])
    np.testing.assert_allclose(k_distance(X, 1), [1.0, 1.0, 2.0, 4.0])
    np.testing.assert_allclose(k_distance(X, 2), [2.0, 3.0, 3.0, 6.0])


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_k_distance_matches_sklearn(moons_and_noise, metric) -> None:
    X = moons_and_noise + 3.0  # keep away from the origin for cosine
    reference = (
        NearestNeighbors(n_neighbors=6, metric=metric, algorithm="brute")
        .fit(X)
        .kneighbors(X)[0][:, 5]
    )
    ours = k_distance(X, 5, metric=metric)
    assert np.all(np.diff(ours) >= 0)
    np.testing.assert_allclose(ours, np.sort(reference), atol=1e-7)


def test_k_distance_is_consistent_with_dbscan_core_points(moons_and_noise) -> None:
    # A point is core for (eps, min_samples) exactly when its
    # (min_samples - 1)-th other neighbor is within eps.
    eps, min_samples = 0.15, 5
    n_core = (
        DBSCAN(eps=eps, min_samples=min_samples)
        .fit(moons_and_noise)
        .core_sample_indices_.size
    )
    assert n_core == np.count_nonzero(
        k_distance(moons_and_noise, min_samples - 1) <= eps
    )


@pytest.mark.parametrize(
    ("k", "error"), [(0, ValueError), (4, ValueError), (1.5, TypeError)]
)
def test_k_distance_invalid_k(k, error) -> None:
    with pytest.raises(error):
        k_distance(np.arange(8.0).reshape(4, 2), k)


def test_large_common_offset_does_not_join_separate_neighborhoods() -> None:
    X = np.array([[0.0], [1.0], [9.0], [10.0]]) + 1e10
    labels = DBSCAN(eps=1.5, min_samples=2).fit_predict(X)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_allclose(k_distance(X, k=1), 1.0)
