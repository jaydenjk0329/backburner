"""k-means clustering with Lloyd's algorithm."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClusterMixin, TransformerMixin
from backburner.validation import (
    check_array,
    check_in_options,
    check_is_fitted,
    check_n_features,
    check_random_state,
    check_scalar,
)

__all__ = ["KMeans"]

# Upper bound on the entries of one temporary (rows x n_clusters) block.
_CHUNK_ENTRIES = 2**23


def _squared_distances(
    X: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Squared Euclidean distances, shape ``(n_samples, n_clusters)``."""
    D = (
        np.einsum("ij,ij->i", X, X)[:, None]
        - 2.0 * (X @ centers.T)
        + np.einsum("ij,ij->i", centers, centers)[None, :]
    )
    np.maximum(D, 0.0, out=D)
    return D


def _assign(
    X: NDArray[np.float64],
    centers: NDArray[np.float64],
    x_sq: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Nearest center and squared distance to it for every row, in chunks."""
    n_samples = X.shape[0]
    labels = np.empty(n_samples, dtype=np.intp)
    nearest = np.empty(n_samples, dtype=np.float64)
    if x_sq is None:
        x_sq = np.einsum("ij,ij->i", X, X)
    centers_sq = np.einsum("ij,ij->i", centers, centers)
    step = max(1, _CHUNK_ENTRIES // centers.shape[0])
    for start in range(0, n_samples, step):
        # ||x||^2 is the same for every center, so the nearest center is the
        # argmin of ||mu||^2 - 2 x.mu; ||x||^2 is added back afterwards.
        partial = X[start : start + step] @ centers.T
        partial *= -2.0
        partial += centers_sq
        chunk_labels = np.argmin(partial, axis=1)
        labels[start : start + step] = chunk_labels
        nearest[start : start + step] = (
            partial[np.arange(partial.shape[0]), chunk_labels]
            + x_sq[start : start + step]
        )
    np.maximum(nearest, 0.0, out=nearest)
    return labels, nearest


class KMeans(BaseEstimator, ClusterMixin, TransformerMixin):
    r"""k-means clustering (Lloyd's algorithm).

    Partitions the rows of :math:`X` into :math:`k` clusters with centers
    :math:`\mu_1, \dots, \mu_k` by minimizing the within-cluster sum of
    squares (the *inertia*)

    .. math::

        J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert_2^2 .

    Lloyd's algorithm alternates two steps, neither of which can increase
    :math:`J`:

    1. **Assignment**: :math:`c_i \leftarrow \arg\min_j
       \lVert x_i - \mu_j \rVert_2^2`.
    2. **Update**: :math:`\mu_j \leftarrow` mean of the points assigned to
       cluster :math:`j`.

    It stops when the assignments no longer change, when the total squared
    movement of the centers :math:`\sum_j \lVert \mu_j^{new} - \mu_j \rVert^2`
    is at most ``tol`` times the mean per-feature variance of ``X``, or after
    ``max_iter`` iterations. The result is a local minimum that depends on
    the starting centers, so the algorithm is restarted ``n_init`` times and
    the run with the lowest inertia is kept.

    **Initialization.** ``"k-means++"`` picks the first center uniformly at
    random and each later one with probability proportional to its squared
    distance :math:`D(x)^2` from the nearest center chosen so far (Arthur and
    Vassilvitskii, 2007). ``"random"`` picks ``k`` distinct rows uniformly.

    **Empty clusters.** If a cluster receives no points, the point farthest
    from its assigned center (among clusters that have more than one member)
    is moved into the empty cluster and becomes its center. This keeps
    exactly ``k`` clusters and cannot increase the inertia.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters :math:`k`.
    init : {"k-means++", "random"}, default="k-means++"
        Initialization method.
    n_init : int, default=10
        Number of restarts from different initial centers.
    max_iter : int, default=300
        Maximum number of Lloyd iterations per restart.
    tol : float, default=1e-4
        Relative tolerance on center movement (see above). ``0`` runs until
        the assignments are stable or ``max_iter`` is reached.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the initial centers.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centers of the best run.
    labels_ : ndarray of shape (n_samples,)
        Index of the nearest final center for every training row.
    inertia_ : float
        Sum of squared distances from each training row to its center.
    n_iter_ : int
        Number of center updates performed in the best run.
    inertia_history_ : ndarray of shape (n_iter_ + 1,)
        Inertia after each assignment step of the best run (the first entry
        belongs to the initial centers, the last equals ``inertia_``). It is
        non-increasing.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Distances use the expansion :math:`\lVert x \rVert^2 - 2 x^\top \mu +
    \lVert \mu \rVert^2`, evaluated in row blocks so memory stays bounded.
    Unlike scikit-learn, k-means++ here draws a single candidate per step (no
    greedy local trials), so individual runs differ from scikit-learn's even
    with the same seed; on well-separated data both reach the same partition.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.clustering import KMeans
    >>> X = np.array([[0.0, 0.0], [0.0, 2.0], [10.0, 0.0], [10.0, 2.0]])
    >>> model = KMeans(n_clusters=2, random_state=0).fit(X)
    >>> sorted(model.cluster_centers_.tolist())
    [[0.0, 1.0], [10.0, 1.0]]
    >>> model.inertia_
    4.0
    """

    def __init__(
        self,
        n_clusters: int = 8,
        init: str = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _validate_params(self) -> None:
        check_scalar(self.n_clusters, "n_clusters", target_type=int, min_val=1)
        check_in_options(self.init, "init", ["k-means++", "random"])
        check_scalar(self.n_init, "n_init", target_type=int, min_val=1)
        check_scalar(self.max_iter, "max_iter", target_type=int, min_val=1)
        check_scalar(self.tol, "tol", target_type=float, min_val=0.0)

    def _init_centers(
        self, X: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        n_samples = X.shape[0]
        k = int(self.n_clusters)
        if self.init == "random":
            return X[rng.choice(n_samples, size=k, replace=False)].copy()
        centers = np.empty((k, X.shape[1]), dtype=np.float64)
        centers[0] = X[rng.integers(n_samples)]
        closest = _squared_distances(X, centers[:1])[:, 0]
        for j in range(1, k):
            total = closest.sum()
            # fit() guarantees at least k distinct rows, so some point is
            # still at a positive distance from every chosen center.
            index = rng.choice(n_samples, p=closest / total)
            centers[j] = X[index]
            np.minimum(
                closest, _squared_distances(X, centers[j : j + 1])[:, 0], out=closest
            )
        return centers

    @staticmethod
    def _update_centers(
        X: NDArray[np.float64],
        labels: NDArray[np.intp],
        nearest: NDArray[np.float64],
        n_clusters: int,
    ) -> NDArray[np.float64]:
        """Mean of each cluster, after refilling any empty cluster.

        ``labels`` and ``nearest`` are modified in place when a point is
        moved into an empty cluster.
        """
        counts = np.bincount(labels, minlength=n_clusters)
        for empty in np.flatnonzero(counts == 0):
            movable = np.where(counts[labels] > 1, nearest, -1.0)
            far = int(np.argmax(movable))
            counts[labels[far]] -= 1
            labels[far] = empty
            counts[empty] = 1
            nearest[far] = 0.0
        centers = np.empty((n_clusters, X.shape[1]), dtype=np.float64)
        for feature in range(X.shape[1]):
            centers[:, feature] = np.bincount(
                labels, weights=X[:, feature], minlength=n_clusters
            )
        return centers / counts[:, None]

    def _lloyd(
        self, X: NDArray[np.float64], centers: NDArray[np.float64], tol: float
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], list[float], int]:
        k = centers.shape[0]
        x_sq = np.einsum("ij,ij->i", X, X)
        labels, nearest = _assign(X, centers, x_sq)
        history = [float(nearest.sum())]
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):  # noqa: B007
            new_centers = self._update_centers(X, labels, nearest, k)
            shift = float(np.sum((new_centers - centers) ** 2))
            centers = new_centers
            new_labels, nearest = _assign(X, centers, x_sq)
            history.append(float(nearest.sum()))
            unchanged = np.array_equal(new_labels, labels)
            labels = new_labels
            if unchanged or shift <= tol:
                break
        return centers, labels, history, n_iter

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Find ``n_clusters`` centers that locally minimize the inertia.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid, or ``X`` has fewer
            distinct rows than ``n_clusters``.
        """
        self._validate_params()
        X_arr = check_array(X)
        n_samples, n_features = X_arr.shape
        k = int(self.n_clusters)
        n_distinct = n_samples if k == 1 else np.unique(X_arr, axis=0).shape[0]
        if n_distinct < k:
            raise ValueError(
                f"n_clusters={k} is larger than the number of distinct points "
                f"in X ({n_distinct}); every cluster needs its own center."
            )
        rng = check_random_state(self.random_state)
        tol = float(self.tol) * float(np.mean(np.var(X_arr, axis=0)))

        best: tuple[NDArray, NDArray, list[float], int] | None = None
        for _ in range(int(self.n_init)):
            run = self._lloyd(X_arr, self._init_centers(X_arr, rng), tol)
            if best is None or run[2][-1] < best[2][-1]:
                best = run
        assert best is not None
        centers, labels, history, n_iter = best

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = history[-1]
        self.n_iter_ = n_iter
        self.inertia_history_ = np.asarray(history, dtype=np.float64)
        self.n_features_in_ = n_features
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Assign each row of ``X`` to its nearest center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to assign.

        Returns
        -------
        ndarray of shape (n_samples,)
            Index of the nearest row of ``cluster_centers_``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, "cluster_centers_")
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return _assign(X_arr, self.cluster_centers_)[0]

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the Euclidean distance from each row to every center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to transform.

        Returns
        -------
        ndarray of shape (n_samples, n_clusters)
            ``D[i, j]`` is the distance from ``X[i]`` to center ``j``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, "cluster_centers_")
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return np.sqrt(_squared_distances(X_arr, self.cluster_centers_))
