"""Brute-force k-nearest-neighbors classification and regression."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClassifierMixin, RegressorMixin
from backburner.validation import (
    check_array,
    check_classification_targets,
    check_in_options,
    check_is_fitted,
    check_n_features,
    check_scalar,
    check_X_y,
)

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor"]

# Upper bound on the size of one (n_queries_in_chunk, n_train) distance block.
_CHUNK_BYTES = 64 * 2**20

# Relative slack used when deciding whether a Euclidean neighbor set is
# ambiguous. The expansion ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x loses about
# machine-epsilon * (||q||^2 + ||x||^2) to cancellation; 1e-10 is far above
# that and far below any distance gap that matters.
_EUCLIDEAN_SLACK = 1e-10


def _exact_distances(
    queries: NDArray[np.float64], points: NDArray[np.float64], metric: str
) -> NDArray[np.float64]:
    """Distances computed directly from coordinate differences.

    Parameters
    ----------
    queries : ndarray of shape (n_queries, n_features)
        Query points.
    points : ndarray of shape (n_queries, k, n_features)
        ``k`` candidate points per query.
    metric : {"euclidean", "manhattan"}
        Distance to compute.

    Returns
    -------
    ndarray of shape (n_queries, k)
        Distances. Identical points give exactly ``0.0`` because the
        difference is formed before squaring.
    """
    diff = points - queries[:, None, :]
    if metric == "euclidean":
        return np.sqrt(np.einsum("qkf,qkf->qk", diff, diff))
    return np.abs(diff).sum(axis=2)


class _BaseKNeighbors(BaseEstimator):
    """Neighbor search shared by the k-NN classifier and regressor."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

    def _validate_params(self) -> None:
        check_scalar(self.n_neighbors, "n_neighbors", target_type=int, min_val=1)
        check_in_options(self.weights, "weights", ["uniform", "distance"])
        check_in_options(self.metric, "metric", ["euclidean", "manhattan"])

    def _store_training_data(self, X: NDArray[np.float64]) -> None:
        if self.n_neighbors > X.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} is larger than the number of "
                f"training samples ({X.shape[0]})."
            )
        # Copy so that later changes to the caller's array cannot change the
        # model ("fitting" k-NN is just memorizing the data).
        self.X_fit_ = np.array(X, dtype=np.float64, copy=True)
        self.n_samples_fit_ = X.shape[0]
        self.n_features_in_ = X.shape[1]
        # Distances are translation invariant. Centering keeps the squared
        # norms small, which limits cancellation in the Euclidean expansion.
        self._center_ = self.X_fit_.mean(axis=0)
        self._X_centered_ = self.X_fit_ - self._center_
        self._sq_norms_ = np.einsum("ij,ij->i", self._X_centered_, self._X_centered_)

    def _coarse_distances(
        self, queries: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Distance block used only to *select* neighbors.

        Returns ``(block, slack)``: for Euclidean, squared distances from the
        dot-product expansion plus a per-row tolerance covering its rounding
        error; for Manhattan, exact distances and zero tolerance.
        """
        if self.metric == "euclidean":
            centered = queries - self._center_
            q_sq = np.einsum("ij,ij->i", centered, centered)
            block = centered @ self._X_centered_.T
            block *= -2.0
            block += q_sq[:, None]
            block += self._sq_norms_[None, :]
            slack = _EUCLIDEAN_SLACK * (q_sq + self._sq_norms_.max())
            return block, slack
        block = np.zeros((queries.shape[0], self.n_samples_fit_))
        scratch = np.empty_like(block)
        columns = np.ascontiguousarray(self.X_fit_.T)
        for j in range(self.n_features_in_):
            # One feature at a time, written into a reused buffer, keeps
            # memory at two blocks instead of (n_queries, n_train, n_features).
            np.subtract(queries[:, j, None], columns[j][None, :], out=scratch)
            np.abs(scratch, out=scratch)
            block += scratch
        return block, np.zeros(queries.shape[0])

    def _kneighbors_chunk(
        self, queries: NDArray[np.float64], k: int
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        n_train = self.n_samples_fit_
        block, slack = self._coarse_distances(queries)
        if k < n_train:
            indices = np.argpartition(block, k - 1, axis=1)[:, :k]
            kth = np.take_along_axis(block, indices, axis=1).max(axis=1)
        else:
            indices = np.tile(np.arange(n_train), (queries.shape[0], 1))
            kth = block.max(axis=1)
        threshold = kth + slack
        n_candidates = (block <= threshold[:, None]).sum(axis=1)
        distances = _exact_distances(queries, self.X_fit_[indices], self.metric)

        # argpartition picks arbitrarily among points tied at the k-th
        # distance. For those rows, gather every candidate within the
        # threshold and keep the k best by (exact distance, training index).
        for row in np.flatnonzero(n_candidates > k):
            candidates = np.flatnonzero(block[row] <= threshold[row])
            exact = _exact_distances(
                queries[row : row + 1], self.X_fit_[candidates][None], self.metric
            )[0]
            best = np.lexsort((candidates, exact))[:k]
            indices[row] = candidates[best]
            distances[row] = exact[best]

        order = np.lexsort((indices, distances), axis=-1)
        return (
            np.take_along_axis(distances, order, axis=1),
            np.take_along_axis(indices, order, axis=1),
        )

    def kneighbors(
        self, X: ArrayLike, n_neighbors: int | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Find the nearest training points of every query row.

        Queries are processed in chunks so that the pairwise distance block
        never exceeds about 64 MB, whatever the number of queries.
        ``numpy.argpartition`` selects the ``k`` smallest entries of each row
        in linear time; only those ``k`` are then sorted.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points. A training point passed as a query is its own
            nearest neighbor at distance 0.
        n_neighbors : int, optional
            Number of neighbors; defaults to the ``n_neighbors`` given at
            construction.

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors)
            Distances in increasing order.
        indices : ndarray of shape (n_queries, n_neighbors)
            Row indices into the training data. Ties in distance are broken
            by the smaller training index, so results are deterministic.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid, has the wrong number of features, or
            ``n_neighbors`` exceeds the number of training samples.
        """
        check_is_fitted(self, ["X_fit_", "n_features_in_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        check_scalar(k, "n_neighbors", target_type=int, min_val=1)
        if k > self.n_samples_fit_:
            raise ValueError(
                f"n_neighbors={k} is larger than the number of training "
                f"samples ({self.n_samples_fit_})."
            )
        n_queries = X_arr.shape[0]
        chunk_rows = max(1, _CHUNK_BYTES // (8 * self.n_samples_fit_))
        distances = np.empty((n_queries, k))
        indices = np.empty((n_queries, k), dtype=np.intp)
        for start in range(0, n_queries, chunk_rows):
            stop = min(start + chunk_rows, n_queries)
            distances[start:stop], indices[start:stop] = self._kneighbors_chunk(
                X_arr[start:stop], k
            )
        return distances, indices

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vote weights for each neighbor.

        ``"uniform"`` gives every neighbor weight 1. ``"distance"`` gives
        ``1 / d``; when a query coincides with one or more training points
        (``d == 0``) those points get weight 1 and all others 0, the limit of
        ``1 / d`` after normalization.
        """
        if self.weights == "uniform":
            return np.ones_like(distances)
        is_zero = distances == 0.0
        with np.errstate(divide="ignore"):
            weights = 1.0 / distances
        has_zero = is_zero.any(axis=1)
        weights[has_zero] = is_zero[has_zero].astype(np.float64)
        return weights


class KNeighborsClassifier(_BaseKNeighbors, ClassifierMixin):
    r"""Classify by a (weighted) vote among the nearest training points.

    For a query :math:`x`, let :math:`N_k(x)` be the indices of the
    :math:`k` training points closest to it under the chosen metric

    .. math::

        d_2(x, x') = \sqrt{\textstyle\sum_j (x_j - x'_j)^2}
        \quad\text{or}\quad
        d_1(x, x') = \textstyle\sum_j \lvert x_j - x'_j \rvert .

    The estimated class probabilities are

    .. math::

        P(y = c \mid x) =
        \frac{\sum_{i \in N_k(x)} w_i \, \mathbb{1}[y_i = c]}
             {\sum_{i \in N_k(x)} w_i},

    with :math:`w_i = 1` (``"uniform"``) or :math:`w_i = 1 / d(x, x_i)`
    (``"distance"``), and the prediction is the class with the largest
    probability.

    The search is brute force: every query is compared with every training
    point, in memory-bounded chunks. Features should be on comparable scales,
    since the metric treats all coordinates alike.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`.
    weights : {"uniform", "distance"}, default="uniform"
        Vote weighting.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance function.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted unique labels seen in ``fit``.
    X_fit_ : ndarray of shape (n_samples, n_features)
        Copy of the training features.
    y_fit_ : ndarray of shape (n_samples,)
        Training labels encoded as indices into ``classes_``.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.neighbors import KNeighborsClassifier
    >>> X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    >>> y = np.array(["low", "low", "low", "high", "high", "high"])
    >>> KNeighborsClassifier(n_neighbors=3).fit(X, y).predict([[1.5], [9.0]]).tolist()
    ['low', 'high']
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
    ) -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights, metric=metric)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Memorize the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (ints, strings or bools).

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid, or ``n_neighbors``
            exceeds the number of samples.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        classes, y_encoded = check_classification_targets(y_arr)
        self._store_training_data(X_arr)
        self.classes_ = classes
        self.y_fit_ = y_encoded
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted share of each class among the neighbors.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            Probabilities with columns in ``classes_`` order; rows sum to 1.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["classes_", "y_fit_"])
        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances)
        n_queries, n_classes = distances.shape[0], self.classes_.shape[0]
        # Flatten (query, class) into one index so a single bincount adds up
        # all the votes.
        flat = np.arange(n_queries)[:, None] * n_classes + self.y_fit_[indices]
        votes = np.bincount(
            flat.ravel(), weights=weights.ravel(), minlength=n_queries * n_classes
        ).reshape(n_queries, n_classes)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the class with the largest neighbor vote.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points.

        Returns
        -------
        ndarray of shape (n_queries,)
            Labels drawn from ``classes_``. A tied vote goes to the class
            that comes first in ``classes_``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class KNeighborsRegressor(_BaseKNeighbors, RegressorMixin):
    r"""Predict the (weighted) mean target of the nearest training points.

    With :math:`N_k(x)` the :math:`k` nearest training points of :math:`x`,

    .. math::

        \hat y(x) = \frac{\sum_{i \in N_k(x)} w_i \, y_i}
                         {\sum_{i \in N_k(x)} w_i},

    where :math:`w_i = 1` (``"uniform"``) or :math:`w_i = 1 / d(x, x_i)`
    (``"distance"``). With distance weighting a query that coincides with
    training points returns the mean target of exactly those points.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`.
    weights : {"uniform", "distance"}, default="uniform"
        Averaging weights.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance function.

    Attributes
    ----------
    X_fit_ : ndarray of shape (n_samples, n_features)
        Copy of the training features.
    y_fit_ : ndarray of shape (n_samples,)
        Training targets.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.neighbors import KNeighborsRegressor
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([0.0, 10.0, 20.0, 30.0])
    >>> KNeighborsRegressor(n_neighbors=2).fit(X, y).predict([[1.4]]).tolist()
    [15.0]
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
    ) -> None:
        super().__init__(n_neighbors=n_neighbors, weights=weights, metric=metric)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Memorize the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid, or ``n_neighbors``
            exceeds the number of samples.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y)
        self._store_training_data(X_arr)
        self.y_fit_ = np.array(y_arr, dtype=np.float64, copy=True)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted mean target of the neighbors.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points.

        Returns
        -------
        ndarray of shape (n_queries,)
            Predicted targets.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, "y_fit_")
        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances)
        return (weights * self.y_fit_[indices]).sum(axis=1) / weights.sum(axis=1)
