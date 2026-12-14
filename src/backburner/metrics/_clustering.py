"""Pairwise distances and clustering quality metrics."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.validation import (
    check_array,
    check_in_options,
    check_random_state,
    check_scalar,
)

__all__ = [
    "adjusted_rand_score",
    "homogeneity_completeness_v_measure",
    "pairwise_distances",
    "silhouette_samples",
    "silhouette_score",
]

_METRICS = ("euclidean", "cosine")
# Upper bound on the size of one temporary distance block (in float64
# entries): 2**23 entries = 64 MB.
_CHUNK_ENTRIES = 2**23


def _prepare(X: NDArray[np.float64], metric: str, name: str = "X") -> NDArray:
    """Return the representation whose inner products give the distances.

    For the cosine metric the rows are scaled to unit length, so that the
    cosine distance is ``1 - x . y``.
    """
    if metric == "euclidean":
        return X
    norms = np.sqrt(np.einsum("ij,ij->i", X, X))
    if np.any(norms == 0):
        raise ValueError(
            f"{name} contains an all-zero row; the cosine distance is undefined "
            "for zero vectors."
        )
    return X / norms[:, None]


def _distance_block(
    A: NDArray, B: NDArray, metric: str, B_sq: NDArray | None = None
) -> NDArray[np.float64]:
    """Distances between the rows of prepared blocks ``A`` and ``B``."""
    if metric == "cosine":
        D = 1.0 - A @ B.T
        np.clip(D, 0.0, 2.0, out=D)
        return D
    if B_sq is None:
        B_sq = np.einsum("ij,ij->i", B, B)
    D = np.einsum("ij,ij->i", A, A)[:, None] - 2.0 * (A @ B.T) + B_sq[None, :]
    np.maximum(D, 0.0, out=D)
    np.sqrt(D, out=D)
    return D


def _chunk_rows(n_columns: int) -> int:
    return max(1, _CHUNK_ENTRIES // max(1, n_columns))


def _distance_chunks(
    A: NDArray, B: NDArray, metric: str
) -> Iterator[tuple[int, NDArray[np.float64]]]:
    """Yield ``(start_row, distances)`` blocks of the ``A``-to-``B`` matrix.

    Each block has at most ``_CHUNK_ENTRIES`` entries, so memory stays
    bounded however many rows ``A`` has.
    """
    B_sq = np.einsum("ij,ij->i", B, B) if metric == "euclidean" else None
    step = _chunk_rows(B.shape[0])
    for start in range(0, A.shape[0], step):
        yield start, _distance_block(A[start : start + step], B, metric, B_sq)


def pairwise_distances(
    X: ArrayLike, Y: ArrayLike | None = None, metric: str = "euclidean"
) -> NDArray[np.float64]:
    r"""Compute the full distance matrix between the rows of ``X`` and ``Y``.

    ``"euclidean"`` uses the expansion
    :math:`\lVert x - y \rVert^2 = \lVert x \rVert^2 - 2 x^\top y
    + \lVert y \rVert^2` (clipped at zero before the square root), which is
    fast but can lose a few digits for nearly identical points.
    ``"cosine"`` is :math:`1 - x^\top y / (\lVert x \rVert \lVert y \rVert)`.

    Parameters
    ----------
    X : array-like of shape (n_samples_X, n_features)
        First set of points.
    Y : array-like of shape (n_samples_Y, n_features), optional
        Second set of points; defaults to ``X``.
    metric : {"euclidean", "cosine"}, default="euclidean"
        Distance function.

    Returns
    -------
    ndarray of shape (n_samples_X, n_samples_Y)
        ``D[i, j]`` is the distance from ``X[i]`` to ``Y[j]``. When ``Y`` is
        omitted the diagonal is set to exactly zero.

    Raises
    ------
    ValueError
        If the inputs are invalid, the feature counts differ, the metric is
        unknown, or a zero row is used with the cosine metric.
    """
    check_in_options(metric, "metric", _METRICS)
    X_arr = check_array(X)
    A = _prepare(X_arr, metric)
    if Y is None:
        D = _distance_block(A, A, metric)
        np.fill_diagonal(D, 0.0)
        return D
    Y_arr = check_array(Y, name="Y")
    if Y_arr.shape[1] != X_arr.shape[1]:
        raise ValueError(f"X has {X_arr.shape[1]} features but Y has {Y_arr.shape[1]}.")
    return _distance_block(A, _prepare(Y_arr, metric, "Y"), metric)


def _encode_labels(labels: ArrayLike, name: str) -> tuple[NDArray, NDArray[np.intp]]:
    array = check_array(labels, name=name, ensure_2d=False, dtype=None)
    uniques, encoded = np.unique(array, return_inverse=True)
    return uniques, encoded.astype(np.intp)


def silhouette_samples(
    X: ArrayLike, labels: ArrayLike, metric: str = "euclidean"
) -> NDArray[np.float64]:
    r"""Compute the silhouette coefficient of every sample.

    For sample :math:`i` in cluster :math:`C`, let :math:`a_i` be its mean
    distance to the other members of :math:`C` and :math:`b_i` the smallest
    mean distance to the members of any other cluster. Then

    .. math::

        s_i = \frac{b_i - a_i}{\max(a_i, b_i)} \in [-1, 1],

    with :math:`s_i = 0` for a sample that is alone in its cluster. Distances
    are computed in blocks, so memory is ``O(n_samples)`` per block row
    rather than ``O(n_samples^2)`` overall; time is still quadratic.

    Every distinct label is treated as a cluster, including ``-1``. Remove
    DBSCAN noise points first if they should not count as a cluster.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Data.
    labels : array-like of shape (n_samples,)
        Cluster label of each sample.
    metric : {"euclidean", "cosine"}, default="euclidean"
        Distance function.

    Returns
    -------
    ndarray of shape (n_samples,)
        Silhouette coefficient of each sample.

    Raises
    ------
    ValueError
        If the inputs are invalid or the number of distinct labels is not in
        ``[2, n_samples - 1]``.
    """
    check_in_options(metric, "metric", _METRICS)
    X_arr = check_array(X)
    uniques, encoded = _encode_labels(labels, "labels")
    n_samples = X_arr.shape[0]
    if encoded.shape[0] != n_samples:
        raise ValueError(
            f"X and labels have inconsistent numbers of samples: {n_samples} "
            f"and {encoded.shape[0]}."
        )
    n_clusters = uniques.shape[0]
    if not 2 <= n_clusters <= n_samples - 1:
        raise ValueError(
            f"The number of distinct labels is {n_clusters}; it must be between "
            f"2 and n_samples - 1 = {n_samples - 1}."
        )

    # Sorting the columns by cluster lets one reduceat call sum each row's
    # distances cluster by cluster.
    order = np.argsort(encoded, kind="stable")
    counts = np.bincount(encoded, minlength=n_clusters)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    A = _prepare(X_arr, metric)
    B = A[order]
    # Column of B that holds each sample itself.
    self_columns = np.empty(n_samples, dtype=np.intp)
    self_columns[order] = np.arange(n_samples)

    scores = np.empty(n_samples, dtype=np.float64)
    for start, D in _distance_chunks(A, B, metric):
        stop = start + D.shape[0]
        rows = np.arange(D.shape[0])
        own = encoded[start:stop]
        # A sample's distance to itself is zero by definition; the expanded
        # formula can leave ~1e-8 there, so zero it explicitly.
        D[rows, self_columns[start:stop]] = 0.0
        sums = np.add.reduceat(D, starts, axis=1)
        own_count = counts[own]
        intra = sums[rows, own] / np.maximum(own_count - 1, 1)
        means = sums / counts[None, :]
        means[rows, own] = np.inf
        inter = means.min(axis=1)
        denominator = np.maximum(intra, inter)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(denominator > 0, (inter - intra) / denominator, 0.0)
        s[own_count == 1] = 0.0
        scores[start:stop] = s
    return scores


def silhouette_score(
    X: ArrayLike,
    labels: ArrayLike,
    metric: str = "euclidean",
    sample_size: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> float:
    """Compute the mean silhouette coefficient over all samples.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Data.
    labels : array-like of shape (n_samples,)
        Cluster label of each sample.
    metric : {"euclidean", "cosine"}, default="euclidean"
        Distance function.
    sample_size : int, optional
        If given, the score is computed on a random subset of this many rows
        drawn without replacement (the cost is quadratic in the number of
        rows used). The subset must still contain at least two clusters.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the subset; only used when ``sample_size`` is given.

    Returns
    -------
    float
        Mean of :func:`silhouette_samples`, in ``[-1, 1]``; higher means
        tighter, better separated clusters.

    Raises
    ------
    TypeError, ValueError
        If the inputs are invalid or ``sample_size`` is not in
        ``[2, n_samples]``.
    """
    X_arr = check_array(X)
    labels_arr = check_array(labels, name="labels", ensure_2d=False, dtype=None)
    if labels_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"X and labels have inconsistent numbers of samples: "
            f"{X_arr.shape[0]} and {labels_arr.shape[0]}."
        )
    if sample_size is not None:
        check_scalar(
            sample_size,
            "sample_size",
            target_type=int,
            min_val=2,
            max_val=X_arr.shape[0],
        )
        rng = check_random_state(random_state)
        subset = rng.choice(X_arr.shape[0], size=int(sample_size), replace=False)
        X_arr, labels_arr = X_arr[subset], labels_arr[subset]
    return float(np.mean(silhouette_samples(X_arr, labels_arr, metric=metric)))


def _contingency(labels_true: ArrayLike, labels_pred: ArrayLike) -> NDArray[np.int64]:
    """Count matrix ``n[i, j]`` = samples in true class i and cluster j."""
    classes, true_idx = _encode_labels(labels_true, "labels_true")
    clusters, pred_idx = _encode_labels(labels_pred, "labels_pred")
    if true_idx.shape[0] != pred_idx.shape[0]:
        raise ValueError(
            "labels_true and labels_pred have inconsistent numbers of samples: "
            f"{true_idx.shape[0]} and {pred_idx.shape[0]}."
        )
    n_classes, n_clusters = classes.shape[0], clusters.shape[0]
    flat = np.bincount(
        true_idx * n_clusters + pred_idx, minlength=n_classes * n_clusters
    )
    return flat.reshape(n_classes, n_clusters).astype(np.int64)


def adjusted_rand_score(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    r"""Compute the Rand index adjusted for chance.

    Every pair of samples is either placed together or apart by each
    labeling. With :math:`n_{ij}` the contingency counts, :math:`a_i` and
    :math:`b_j` its row and column sums, and :math:`\binom{n}{2}` pairs,

    .. math::

        \text{ARI} = \frac{\sum_{ij} \binom{n_{ij}}{2}
                     - \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} / \binom{n}{2}}
                     {\tfrac12 \left[\sum_i \binom{a_i}{2}
                     + \sum_j \binom{b_j}{2}\right]
                     - \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} / \binom{n}{2}} .

    The code evaluates the algebraically equivalent pair-confusion form
    :math:`2 (TP \cdot TN - FN \cdot FP) /
    [(TP + FN)(FN + TN) + (TP + FP)(FP + TN)]` with exact Python integers, so
    large samples cannot overflow.

    Parameters
    ----------
    labels_true : array-like of shape (n_samples,)
        Reference labels.
    labels_pred : array-like of shape (n_samples,)
        Cluster labels to evaluate. The score is symmetric and invariant to
        renaming the labels.

    Returns
    -------
    float
        ``1.0`` for identical partitions, about ``0.0`` for independent
        ones, negative for worse-than-chance agreement.

    Raises
    ------
    ValueError
        If the inputs are invalid or have different lengths.
    """
    table = _contingency(labels_true, labels_pred)
    n = int(table.sum())
    same_both = sum(int(v) * (int(v) - 1) for v in table.ravel()) // 2
    same_true = sum(int(v) * (int(v) - 1) for v in table.sum(axis=1)) // 2
    same_pred = sum(int(v) * (int(v) - 1) for v in table.sum(axis=0)) // 2
    total = n * (n - 1) // 2
    tp = same_both
    fn = same_true - same_both
    fp = same_pred - same_both
    tn = total - tp - fn - fp
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def _entropy(counts: NDArray[np.int64]) -> float:
    counts = counts[counts > 0].astype(np.float64)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p)))


def homogeneity_completeness_v_measure(
    labels_true: ArrayLike, labels_pred: ArrayLike, beta: float = 1.0
) -> tuple[float, float, float]:
    r"""Compute homogeneity, completeness, and their weighted harmonic mean.

    With classes :math:`C` (truth), clusters :math:`K` (prediction), entropy
    :math:`H` and mutual information :math:`I(C; K) = H(C) - H(C \mid K)`:

    .. math::

        h = \frac{I(C; K)}{H(C)}, \qquad
        c = \frac{I(C; K)}{H(K)}, \qquad
        v = \frac{(1 + \beta)\, h\, c}{\beta\, h + c} .

    Homogeneity is 1 when every cluster contains a single class;
    completeness is 1 when every class sits in a single cluster. Each is
    defined as 1 when its denominator entropy is zero.

    Parameters
    ----------
    labels_true : array-like of shape (n_samples,)
        Reference class labels.
    labels_pred : array-like of shape (n_samples,)
        Cluster labels to evaluate.
    beta : float, default=1.0
        Weight of homogeneity relative to completeness in ``v``; values
        above 1 weight completeness more.

    Returns
    -------
    homogeneity : float
    completeness : float
    v_measure : float
        Each in ``[0, 1]``.

    Raises
    ------
    TypeError, ValueError
        If the inputs are invalid, have different lengths, or ``beta`` is
        negative.
    """
    check_scalar(beta, "beta", target_type=float, min_val=0.0)
    table = _contingency(labels_true, labels_pred)
    n = table.sum()
    class_counts = table.sum(axis=1)
    cluster_counts = table.sum(axis=0)
    h_classes = _entropy(class_counts)
    h_clusters = _entropy(cluster_counts)

    rows, cols = np.nonzero(table)
    joint = table[rows, cols] / n
    expected = (class_counts[rows] / n) * (cluster_counts[cols] / n)
    mutual_information = max(float(np.sum(joint * np.log(joint / expected))), 0.0)

    homogeneity = mutual_information / h_classes if h_classes > 0 else 1.0
    completeness = mutual_information / h_clusters if h_clusters > 0 else 1.0
    homogeneity, completeness = min(homogeneity, 1.0), min(completeness, 1.0)
    if beta * homogeneity + completeness == 0.0:
        v_measure = 0.0
    else:
        v_measure = (
            (1.0 + beta)
            * homogeneity
            * completeness
            / (beta * homogeneity + completeness)
        )
    return homogeneity, completeness, v_measure
