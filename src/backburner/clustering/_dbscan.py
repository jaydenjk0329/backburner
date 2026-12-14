"""Density-based clustering (DBSCAN) and the k-distance heuristic."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClusterMixin
from backburner.metrics._clustering import (
    _chunk_rows,
    _distance_block,
    _distance_chunks,
    _prepare,
)
from backburner.validation import check_array, check_in_options, check_scalar

__all__ = ["DBSCAN", "k_distance"]

_METRICS = ("euclidean", "cosine")


class DBSCAN(BaseEstimator, ClusterMixin):
    r"""Density-based spatial clustering of applications with noise.

    Definitions (Ester, Kriegel, Sander and Xu, 1996), for a distance
    :math:`d`, radius ``eps`` and density threshold ``min_samples``:

    * The neighborhood of :math:`p` is
      :math:`N_\varepsilon(p) = \{q : d(p, q) \le \varepsilon\}`. It contains
      :math:`p` itself.
    * :math:`p` is a **core point** if
      :math:`\lvert N_\varepsilon(p) \rvert \ge` ``min_samples``.
    * :math:`q` is **directly density-reachable** from a core point :math:`p`
      if :math:`q \in N_\varepsilon(p)`; it is **density-reachable** if a
      chain of such steps through core points leads to it.
    * A **cluster** is a core point together with everything
      density-reachable from it. Non-core members are **border points**.
      Points reachable from no core point are **noise** (label ``-1``).

    Algorithm. A first pass over blocks of the pairwise distance matrix
    counts every neighborhood and so identifies the core points. Then, for
    each core point not yet labeled (in index order), a breadth-first search
    grows a new cluster: the neighborhoods of the current frontier are
    computed, every unlabeled point in them joins the cluster, and the core
    points among the newcomers form the next frontier. Neighborhoods are
    recomputed from distance blocks rather than stored, so memory is
    ``O(block_rows * n_samples)`` (about 64 MB) while time is
    ``O(n_samples^2 * n_features)``.

    A border point within ``eps`` of core points from several clusters is
    given to the cluster that is discovered first, which makes the result
    depend on the order of the rows (as in every DBSCAN implementation);
    core points and noise do not depend on the order.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius :math:`\varepsilon` (inclusive).
    min_samples : int, default=5
        Minimum neighborhood size for a core point, counting the point
        itself.
    metric : {"euclidean", "cosine"}, default="euclidean"
        Distance function. ``"cosine"`` is ``1 - cosine similarity`` and
        rejects all-zero rows.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster index ``0..n_clusters_-1`` of every row; ``-1`` is noise.
    core_sample_indices_ : ndarray of shape (n_core_samples,)
        Row indices of the core points, ascending.
    components_ : ndarray of shape (n_core_samples, n_features)
        Copy of the core points.
    n_clusters_ : int
        Number of clusters found (noise excluded).
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    DBSCAN has no ``predict``: a new point has no cluster until the density
    structure is recomputed. Use ``fit_predict``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.clustering import DBSCAN
    >>> X = np.array([[0.0], [1.0], [2.0], [10.0]])
    >>> DBSCAN(eps=1.5, min_samples=2).fit_predict(X).tolist()
    [0, 0, 0, -1]
    """

    def __init__(
        self, eps: float = 0.5, min_samples: int = 5, metric: str = "euclidean"
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric

    def _validate_params(self) -> None:
        check_scalar(self.eps, "eps", target_type=float, min_val=0.0, include_min=False)
        check_scalar(self.min_samples, "min_samples", target_type=int, min_val=1)
        check_in_options(self.metric, "metric", _METRICS)

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Cluster the rows of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to cluster.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid.
        """
        self._validate_params()
        X_arr = check_array(X)
        n_samples, n_features = X_arr.shape
        points = _prepare(X_arr, self.metric)
        eps = float(self.eps)

        # Pass 1: neighborhood sizes -> core points.
        neighbor_counts = np.empty(n_samples, dtype=np.intp)
        for start, dist in _distance_chunks(points, points, self.metric):
            rows = np.arange(dist.shape[0])
            dist[rows, start + rows] = 0.0  # a point is always its own neighbor
            neighbor_counts[start : start + dist.shape[0]] = np.count_nonzero(
                dist <= eps, axis=1
            )
        is_core = neighbor_counts >= self.min_samples

        # Pass 2: breadth-first expansion from each unlabeled core point.
        labels = np.full(n_samples, -1, dtype=np.intp)
        points_sq = (
            np.einsum("ij,ij->i", points, points)
            if self.metric == "euclidean"
            else None
        )
        step = _chunk_rows(n_samples)
        cluster = 0
        for seed in np.flatnonzero(is_core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            frontier = np.array([seed], dtype=np.intp)
            while frontier.size:
                reached = np.zeros(n_samples, dtype=bool)
                for start in range(0, frontier.size, step):
                    block = frontier[start : start + step]
                    dist = _distance_block(
                        points[block], points, self.metric, points_sq
                    )
                    reached |= np.any(dist <= eps, axis=0)
                newcomers = reached & (labels == -1)
                labels[newcomers] = cluster
                frontier = np.flatnonzero(newcomers & is_core)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = X_arr[is_core].copy()
        self.n_clusters_ = cluster
        self.n_features_in_ = n_features
        return self


def k_distance(X: ArrayLike, k: int, metric: str = "euclidean") -> NDArray[np.float64]:
    """Return the sorted distance from every point to its k-th neighbor.

    This is the "k-distance graph" used to choose ``eps`` for
    :class:`DBSCAN`: plot the returned values and read ``eps`` off the knee,
    where the curve turns sharply upward. Points left of the knee sit in
    dense regions; points right of it would be noise. For a given
    ``min_samples`` use ``k = min_samples - 1``, because DBSCAN counts the
    point itself and this function does not.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Data.
    k : int
        Which neighbor to measure, with ``1 <= k <= n_samples - 1``. The
        point itself is not counted as a neighbor (an exact duplicate of it
        is).
    metric : {"euclidean", "cosine"}, default="euclidean"
        Distance function.

    Returns
    -------
    ndarray of shape (n_samples,)
        k-th nearest neighbor distances in ascending order.

    Raises
    ------
    TypeError, ValueError
        If the data are invalid or ``k`` is out of range.
    """
    check_in_options(metric, "metric", _METRICS)
    X_arr = check_array(X, min_samples=2)
    n_samples = X_arr.shape[0]
    check_scalar(k, "k", target_type=int, min_val=1, max_val=n_samples - 1)
    points = _prepare(X_arr, metric)
    result = np.empty(n_samples, dtype=np.float64)
    for start, dist in _distance_chunks(points, points, metric):
        rows = np.arange(dist.shape[0])
        dist[rows, start + rows] = 0.0
        # Position 0 of each sorted row is the point itself, so position k is
        # its k-th other neighbor.
        result[start : start + dist.shape[0]] = np.partition(dist, int(k), axis=1)[:, k]
    return np.sort(result)
