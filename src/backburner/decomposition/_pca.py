"""Principal component analysis through the singular value decomposition."""

from __future__ import annotations

import numbers
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, TransformerMixin
from backburner.validation import (
    check_array,
    check_is_fitted,
    check_n_features,
    check_scalar,
)

__all__ = ["PCA"]


class PCA(BaseEstimator, TransformerMixin):
    r"""Principal component analysis (PCA).

    Let :math:`X_c = X - \mathbf{1}\mu^\top` be the column-centered data with
    :math:`n` rows. PCA finds the orthonormal directions
    :math:`v_1, \dots, v_k` that successively maximize the sample variance of
    the projection :math:`X_c v`. They are the leading right singular vectors
    of the thin SVD

    .. math::

        X_c = U \Sigma V^\top ,

    and the variance captured by the :math:`j`-th direction is
    :math:`\lambda_j = \sigma_j^2 / (n - 1)`, the :math:`j`-th eigenvalue of
    the sample covariance matrix :math:`X_c^\top X_c / (n - 1)`. The SVD is
    used instead of an eigendecomposition of the covariance matrix because it
    avoids squaring the condition number.

    The projection is :math:`Z = X_c V_k` (divided column-wise by
    :math:`\sqrt{\lambda_j}` when ``whiten=True``), and the reconstruction is
    :math:`\hat X = Z V_k^\top + \mu` after reversing any whitening.
    By the Eckart-Young theorem this is the best rank-:math:`k` approximation,
    with squared error
    :math:`\lVert X_c - \hat X_c \rVert_F^2 = \sum_{j > k} \sigma_j^2`.

    Singular vectors are only defined up to sign. To make results
    reproducible, each component is flipped so that its largest-magnitude
    loading is positive.

    Parameters
    ----------
    n_components : int, float or None, default=None
        Number of components to keep.

        * ``None`` keeps all ``min(n_samples, n_features)`` components.
        * An ``int`` in ``[1, min(n_samples, n_features)]`` keeps that many.
        * A ``float`` strictly between 0 and 1 keeps the smallest number of
          components whose cumulative explained-variance ratio reaches that
          fraction.
    whiten : bool, default=False
        If True, scale the projected coordinates to unit sample variance.
        Treat singular values at or below
        :math:`\epsilon \max(n, p) \sigma_1` as numerical zeros, where
        :math:`\epsilon` is machine precision and :math:`p` is the feature
        count. The corresponding coordinates stay zero.

    Attributes
    ----------
    components_ : ndarray of shape (n_components_, n_features)
        Principal directions (rows), orthonormal, sorted by decreasing
        explained variance.
    explained_variance_ : ndarray of shape (n_components_,)
        Variance :math:`\lambda_j` captured by each component.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        ``explained_variance_`` divided by the total variance of the data
        (all zeros if the data have no variance).
    singular_values_ : ndarray of shape (n_components_,)
        Singular values :math:`\sigma_j` of the centered data.
    mean_ : ndarray of shape (n_features,)
        Per-feature mean :math:`\mu` of the training data.
    n_components_ : int
        Number of components actually kept.
    noise_variance_ : float
        Mean of the discarded eigenvalues :math:`\lambda_j`, :math:`j > k`
        (the noise variance of probabilistic PCA); ``0.0`` if nothing was
        discarded.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_samples_ : int
        Number of training rows.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.decomposition import PCA
    >>> X = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    >>> pca = PCA(n_components=1).fit(X)
    >>> np.round(pca.components_, 6).tolist()
    [[0.707107, 0.707107]]
    >>> float(pca.explained_variance_[0])
    2.0
    """

    def __init__(
        self, n_components: int | float | None = None, whiten: bool = False
    ) -> None:
        self.n_components = n_components
        self.whiten = whiten

    def _validate_params(self) -> None:
        check_scalar(self.whiten, "whiten", target_type=bool)
        n_components = self.n_components
        if n_components is None:
            return
        if isinstance(n_components, numbers.Integral) and not isinstance(
            n_components, bool
        ):
            check_scalar(n_components, "n_components", target_type=int, min_val=1)
        elif isinstance(n_components, numbers.Real) and not isinstance(
            n_components, bool
        ):
            check_scalar(
                n_components,
                "n_components",
                target_type=float,
                min_val=0.0,
                max_val=1.0,
                include_min=False,
                include_max=False,
            )
        else:
            raise TypeError(
                "n_components must be None, an int, or a float in (0, 1); got "
                f"{n_components!r} ({type(n_components).__name__})."
            )

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Compute the principal components of ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data; at least two rows are needed to define a variance.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid, or an integer
            ``n_components`` exceeds ``min(n_samples, n_features)``.
        """
        self._validate_params()
        X_arr = check_array(X, min_samples=2)
        n_samples, n_features = X_arr.shape
        max_rank = min(n_samples, n_features)
        is_int = isinstance(self.n_components, numbers.Integral)
        if is_int and self.n_components > max_rank:
            raise ValueError(
                f"n_components={self.n_components} must be <= "
                f"min(n_samples, n_features)={max_rank}."
            )

        mean = X_arr.mean(axis=0)
        X_centered = X_arr - mean
        _, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Deterministic signs: largest-magnitude loading of each row positive.
        pivot = np.argmax(np.abs(Vt), axis=1)
        signs = np.sign(Vt[np.arange(Vt.shape[0]), pivot])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]

        explained_variance = singular_values**2 / (n_samples - 1)
        total_variance = explained_variance.sum()
        if total_variance > 0:
            ratio = explained_variance / total_variance
        else:
            ratio = np.zeros_like(explained_variance)

        if self.n_components is None:
            k = max_rank
        elif is_int:
            k = int(self.n_components)
        else:
            # Smallest k whose cumulative ratio reaches the requested
            # fraction; the clip guards against round-off in the last sum.
            cumulative = np.cumsum(ratio)
            k = int(np.searchsorted(cumulative, self.n_components, side="left")) + 1
            k = min(k, max_rank)

        self.components_ = Vt[:k].copy()
        self.explained_variance_ = explained_variance[:k].copy()
        self.explained_variance_ratio_ = ratio[:k].copy()
        self.singular_values_ = singular_values[:k].copy()
        self.mean_ = mean
        self.n_components_ = k
        self.noise_variance_ = (
            float(explained_variance[k:].mean()) if k < max_rank else 0.0
        )
        self.n_features_in_ = n_features
        self.n_samples_ = n_samples
        return self

    def _whitening_scale(self) -> NDArray[np.float64]:
        # A relative rank tolerance is invariant to a change of measurement
        # units. An absolute epsilon can erase small signals or amplify noise.
        scale = self.singular_values_ / np.sqrt(self.n_samples_ - 1)
        tol = np.finfo(float).eps * max(self.n_samples_, self.n_features_in_)
        return np.where(scale > scale[0] * tol, scale, 0.0)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` onto the principal components.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to project.

        Returns
        -------
        ndarray of shape (n_samples, n_components_)
            Coordinates ``(X - mean_) @ components_.T``, divided by
            ``sqrt(explained_variance_)`` when ``whiten=True``. Components
            with (numerically) zero variance stay at zero.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["components_", "mean_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        Z = (X_arr - self.mean_) @ self.components_.T
        if self.whiten:
            scale = self._whitening_scale()
            Z = np.divide(Z, scale, out=np.zeros_like(Z), where=scale > 0)
        return Z

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Map projected coordinates back to the original feature space.

        Parameters
        ----------
        Z : array-like of shape (n_samples, n_components_)
            Coordinates produced by :meth:`transform`.

        Returns
        -------
        ndarray of shape (n_samples, n_features_in_)
            Reconstruction ``Z @ components_ + mean_`` (after undoing the
            whitening scale). Exact only when no variance was discarded.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``Z`` is invalid or does not have ``n_components_`` columns.
        """
        check_is_fitted(self, ["components_", "mean_"])
        Z_arr = check_array(Z, name="Z")
        if Z_arr.shape[1] != self.n_components_:
            raise ValueError(
                f"Z has {Z_arr.shape[1]} columns, but PCA kept "
                f"{self.n_components_} components."
            )
        if self.whiten:
            Z_arr = Z_arr * self._whitening_scale()
        return Z_arr @ self.components_ + self.mean_
