"""Tests for backburner.metrics clustering metrics and pairwise distances."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as sk_metrics

from backburner.metrics import (
    _clustering,
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    pairwise_distances,
    silhouette_samples,
    silhouette_score,
)


@pytest.fixture
def clustered() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 1.0], [0.0, 5.0, 2.0]])
    sizes = [50, 30, 20]
    X = np.vstack(
        [c + rng.normal(size=(n, 3)) for c, n in zip(centers, sizes, strict=True)]
    )
    labels = np.repeat([0, 1, 2], sizes)
    order = rng.permutation(100)
    return X[order] + 2.0, labels[order]


@pytest.fixture
def label_pairs() -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(1)
    truth = rng.integers(0, 4, size=200)
    noisy = np.where(rng.random(200) < 0.3, rng.integers(0, 4, size=200), truth)
    return [
        (truth, noisy),
        (truth, rng.integers(0, 6, size=200)),
        (truth, truth),
        (truth, (truth + 1) % 4),
        (truth, np.zeros(200, dtype=int)),
        (truth, np.arange(200)),
        (truth // 2, truth),
        (np.where(truth > 1, "x", "y"), noisy),
    ]


# ---------------------------------------------------------- pairwise_distances


def test_pairwise_euclidean_by_hand() -> None:
    X = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    np.testing.assert_allclose(
        pairwise_distances(X), [[0, 5, 10], [5, 0, 5], [10, 5, 0]], atol=1e-12
    )
    np.testing.assert_allclose(
        pairwise_distances(X, np.array([[3.0, 0.0]])), [[3.0], [4.0], [np.sqrt(73)]]
    )


def test_pairwise_cosine_by_hand() -> None:
    X = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0], [-5.0, 0.0]])
    D = pairwise_distances(X, metric="cosine")
    # Orthogonal -> 1, 45 degrees -> 1 - 1/sqrt(2), opposite -> 2.
    assert D[0, 1] == pytest.approx(1.0)
    assert D[0, 2] == pytest.approx(1.0 - 1.0 / np.sqrt(2.0))
    assert D[0, 3] == pytest.approx(2.0)
    np.testing.assert_array_equal(np.diag(D), 0.0)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_pairwise_matches_sklearn(clustered, metric) -> None:
    X, _ = clustered
    Y = X[:17] * 1.5 + 0.25
    np.testing.assert_allclose(
        pairwise_distances(X, metric=metric),
        sk_metrics.pairwise_distances(X, metric=metric),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        pairwise_distances(X, Y, metric=metric),
        sk_metrics.pairwise_distances(X, Y, metric=metric),
        atol=1e-7,
    )
    D = pairwise_distances(X, metric=metric)
    np.testing.assert_allclose(D, D.T, atol=1e-12)
    assert np.all(D >= 0)


def test_pairwise_invalid() -> None:
    X = np.ones((3, 2))
    with pytest.raises(ValueError, match="metric"):
        pairwise_distances(X, metric="manhattan")
    with pytest.raises(ValueError, match="features"):
        pairwise_distances(X, np.ones((2, 3)))
    with pytest.raises(ValueError, match="all-zero row"):
        pairwise_distances(np.zeros((2, 2)), metric="cosine")
    with pytest.raises(ValueError, match="2-dimensional"):
        pairwise_distances(np.ones(3))


# ------------------------------------------------------------------ silhouette


def test_silhouette_by_hand() -> None:
    # Clusters {0, 1} and {10, 11} on a line.
    # For x=0: a = 1, b = (10 + 11) / 2 = 10.5, s = 9.5 / 10.5.
    # For x=1: a = 1, b = (9 + 10) / 2 = 9.5,  s = 8.5 / 9.5.
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = np.array([0, 0, 1, 1])
    expected = np.array([9.5 / 10.5, 8.5 / 9.5, 8.5 / 9.5, 9.5 / 10.5])
    np.testing.assert_allclose(silhouette_samples(X, labels), expected)
    assert silhouette_score(X, labels) == pytest.approx(expected.mean())


def test_silhouette_singleton_cluster_scores_zero() -> None:
    X = np.array([[0.0], [1.0], [10.0]])
    s = silhouette_samples(X, np.array([0, 0, 1]))
    assert s[2] == 0.0
    # x=0: a = 1, b = 10 -> 0.9; x=1: a = 1, b = 9 -> 8/9.
    np.testing.assert_allclose(s[:2], [0.9, 8.0 / 9.0])


def test_silhouette_wrong_assignment_is_negative() -> None:
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1]])
    s = silhouette_samples(X, np.array([0, 0, 1, 1, 1]))
    assert s[2] < 0
    assert np.all((s >= -1) & (s <= 1))


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_silhouette_matches_sklearn(clustered, metric) -> None:
    X, labels = clustered
    np.testing.assert_allclose(
        silhouette_samples(X, labels, metric=metric),
        sk_metrics.silhouette_samples(X, labels, metric=metric),
        atol=1e-7,
    )
    assert silhouette_score(X, labels, metric=metric) == pytest.approx(
        sk_metrics.silhouette_score(X, labels, metric=metric), abs=1e-7
    )


def test_silhouette_matches_sklearn_with_bad_and_string_labels(clustered) -> None:
    X, labels = clustered
    rng = np.random.default_rng(3)
    random_labels = rng.integers(0, 5, size=100)
    np.testing.assert_allclose(
        silhouette_samples(X, random_labels),
        sk_metrics.silhouette_samples(X, random_labels),
        atol=1e-7,
    )
    names = np.array(["red", "green", "blue"])[labels]
    np.testing.assert_allclose(
        silhouette_samples(X, names), silhouette_samples(X, labels), atol=1e-12
    )
    # Noise label -1 is treated like any other label, as in scikit-learn.
    with_noise = np.where(labels == 2, -1, labels)
    np.testing.assert_allclose(
        silhouette_samples(X, with_noise),
        sk_metrics.silhouette_samples(X, with_noise),
        atol=1e-7,
    )


def test_silhouette_independent_of_chunk_size(clustered, monkeypatch) -> None:
    X, labels = clustered
    whole = silhouette_samples(X, labels)
    monkeypatch.setattr(_clustering, "_CHUNK_ENTRIES", 7 * 100)  # 7-row blocks
    np.testing.assert_allclose(silhouette_samples(X, labels), whole, atol=1e-12)


def test_silhouette_score_sampling(clustered) -> None:
    X, labels = clustered
    full = silhouette_score(X, labels)
    first = silhouette_score(X, labels, sample_size=60, random_state=0)
    second = silhouette_score(X, labels, sample_size=60, random_state=0)
    other = silhouette_score(X, labels, sample_size=60, random_state=1)
    assert first == second
    assert first != other
    assert first != full
    assert first == pytest.approx(full, abs=0.1)
    # Sampling everything is the full score (order does not matter).
    assert silhouette_score(
        X, labels, sample_size=100, random_state=0
    ) == pytest.approx(full)


def test_silhouette_invalid(clustered) -> None:
    X, labels = clustered
    with pytest.raises(ValueError, match="distinct labels"):
        silhouette_samples(X, np.zeros(100))
    with pytest.raises(ValueError, match="distinct labels"):
        silhouette_samples(X, np.arange(100))
    with pytest.raises(ValueError, match="inconsistent"):
        silhouette_samples(X, labels[:50])
    with pytest.raises(ValueError, match="inconsistent"):
        silhouette_score(X, labels[:50])
    with pytest.raises(ValueError, match="metric"):
        silhouette_samples(X, labels, metric="manhattan")
    with pytest.raises(ValueError, match="sample_size"):
        silhouette_score(X, labels, sample_size=101)
    with pytest.raises(TypeError, match="sample_size"):
        silhouette_score(X, labels, sample_size=0.5)


# -------------------------------------------------------- adjusted_rand_score


def test_ari_by_hand() -> None:
    # 6 pairs. Truth joins (0,1) and (2,3); prediction joins (0,1) only.
    # TP = 1, FN = 1, FP = 0, TN = 4.
    # ARI = 2 (TP*TN - FN*FP) / ((TP+FN)(FN+TN) + (TP+FP)(FP+TN))
    #     = 2 * 4 / (2 * 5 + 1 * 4) = 8 / 14.
    assert adjusted_rand_score([0, 0, 1, 1], [0, 0, 1, 2]) == pytest.approx(8 / 14)


def test_ari_special_cases() -> None:
    assert adjusted_rand_score([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0
    assert adjusted_rand_score(["a", "a", "b"], [5, 5, 9]) == 1.0
    assert adjusted_rand_score([0, 0, 0], [0, 0, 0]) == 1.0
    assert adjusted_rand_score([0, 1, 2], [0, 1, 2]) == 1.0
    assert adjusted_rand_score([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(-0.5)
    assert adjusted_rand_score([0, 0, 1, 1], [0, 0, 0, 0]) == 0.0


def test_ari_matches_sklearn_and_is_symmetric(label_pairs) -> None:
    for truth, predicted in label_pairs:
        ours = adjusted_rand_score(truth, predicted)
        assert ours == pytest.approx(
            sk_metrics.adjusted_rand_score(truth, predicted), abs=1e-12
        )
        assert adjusted_rand_score(predicted, truth) == pytest.approx(ours)


def test_ari_does_not_overflow_on_large_samples() -> None:
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 3, size=200_000)
    predicted = np.where(rng.random(200_000) < 0.1, (truth + 1) % 3, truth)
    assert adjusted_rand_score(truth, predicted) == pytest.approx(
        sk_metrics.adjusted_rand_score(truth, predicted), abs=1e-10
    )


# ------------------------------------------- homogeneity / completeness / V


def test_hcv_by_hand() -> None:
    # Splitting each class into its own clusters is perfectly homogeneous
    # but incomplete: H(K) = ln 4, I = H(C) = ln 2, so c = 1/2 and
    # v = 2 * 1 * 0.5 / 1.5 = 2/3.
    h, c, v = homogeneity_completeness_v_measure([0, 0, 1, 1], [0, 1, 2, 3])
    assert (h, c) == pytest.approx((1.0, 0.5))
    assert v == pytest.approx(2.0 / 3.0)
    # Swapping the roles swaps homogeneity and completeness.
    h, c, v = homogeneity_completeness_v_measure([0, 1, 2, 3], [0, 0, 1, 1])
    assert (h, c) == pytest.approx((0.5, 1.0))
    # Independent labelings share no information.
    assert homogeneity_completeness_v_measure([0, 0, 1, 1], [0, 1, 0, 1]) == (
        pytest.approx((0.0, 0.0, 0.0))
    )


def test_hcv_degenerate_entropies() -> None:
    # One cluster: complete by definition, zero homogeneity.
    assert homogeneity_completeness_v_measure([0, 0, 1, 1], [7, 7, 7, 7]) == (
        pytest.approx((0.0, 1.0, 0.0))
    )
    assert homogeneity_completeness_v_measure([3, 3], [1, 1]) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("beta", [1.0, 0.5, 2.0])
def test_hcv_matches_sklearn(label_pairs, beta) -> None:
    for truth, predicted in label_pairs:
        ours = homogeneity_completeness_v_measure(truth, predicted, beta=beta)
        ref = sk_metrics.homogeneity_completeness_v_measure(truth, predicted, beta=beta)
        assert ours == pytest.approx(ref, abs=1e-10)
        assert all(0.0 <= value <= 1.0 for value in ours)


def test_label_metrics_invalid() -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        adjusted_rand_score([0, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="inconsistent"):
        homogeneity_completeness_v_measure([0, 1], [0])
    with pytest.raises(ValueError, match="1-dimensional"):
        adjusted_rand_score([[0, 1]], [[0, 1]])
    with pytest.raises(ValueError, match="beta"):
        homogeneity_completeness_v_measure([0, 1], [0, 1], beta=-1.0)
