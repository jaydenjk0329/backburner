"""Feature scaling: standardization and min-max scaling."""

from __future__ import annotations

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

__all__ = ["MinMaxScaler", "StandardScaler"]


class StandardScaler(BaseEstimator, TransformerMixin):
    r"""Standardize features to zero mean and unit variance.

    Each feature :math:`j` is transformed as

    .. math::

        z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j},

    where :math:`\mu_j` and :math:`\sigma_j` are the mean and the population
    standard deviation (``ddof=0``) of that feature **in the data passed to
    fit**. Fit on the training split only and reuse the fitted scaler on
    validation and test data; fitting on everything leaks test statistics.

    A constant feature has :math:`\sigma_j = 0`; its scale is replaced by 1,
    so it is mapped to 0 rather than dividing by zero.

    Parameters
    ----------
    with_mean : bool, default=True
        Subtract the mean.
    with_std : bool, default=True
        Divide by the standard deviation.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
        Per-feature mean of the training data.
    var_ : ndarray of shape (n_features,)
        Per-feature population variance of the training data.
    scale_ : ndarray of shape (n_features,)
        Divisor actually used: ``sqrt(var_)`` with zeros replaced by 1.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.preprocessing import StandardScaler
    >>> StandardScaler().fit_transform(np.array([[1.0], [3.0]])).ravel().tolist()
    [-1.0, 1.0]
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True) -> None:
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Learn the per-feature mean and standard deviation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted scaler.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid.
        """
        check_scalar(self.with_mean, "with_mean", target_type=bool)
        check_scalar(self.with_std, "with_std", target_type=bool)
        X_arr = check_array(X)
        self.mean_ = X_arr.mean(axis=0)
        self.var_ = X_arr.var(axis=0)
        scale = np.sqrt(self.var_)
        # A column counts as constant when its spread is at round-off level
        # relative to its magnitude; dividing by that would amplify noise.
        tiny = 10 * np.finfo(np.float64).eps * np.maximum(np.abs(self.mean_), 1.0)
        self.scale_ = np.where(scale <= tiny, 1.0, scale)
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Standardize ``X`` with the statistics learned in ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to scale.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Scaled copy of ``X``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["mean_", "scale_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        Z = X_arr - self.mean_ if self.with_mean else X_arr.copy()
        if self.with_std:
            Z /= self.scale_
        return Z

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Undo :meth:`transform`.

        Parameters
        ----------
        Z : array-like of shape (n_samples, n_features)
            Scaled data.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Data in the original units.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``Z`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["mean_", "scale_"])
        Z_arr = check_array(Z, name="Z")
        check_n_features(self, Z_arr)
        X = Z_arr * self.scale_ if self.with_std else Z_arr.copy()
        if self.with_mean:
            X += self.mean_
        return X


class MinMaxScaler(BaseEstimator, TransformerMixin):
    r"""Rescale each feature linearly to a fixed range.

    With target range :math:`[a, b]` and the per-feature minimum and maximum
    **of the data passed to fit**,

    .. math::

        z_{ij} = a + (b - a)\, \frac{x_{ij} - \min_j}{\max_j - \min_j} .

    A constant feature has :math:`\max_j = \min_j`; its range is replaced by
    1, so it is mapped to :math:`a` rather than dividing by zero. New data
    outside the training range map outside :math:`[a, b]`; nothing is
    clipped.

    Parameters
    ----------
    feature_range : tuple of (float, float), default=(0.0, 1.0)
        Target range ``(a, b)`` with ``a < b``.

    Attributes
    ----------
    data_min_ : ndarray of shape (n_features,)
        Per-feature minimum of the training data.
    data_max_ : ndarray of shape (n_features,)
        Per-feature maximum of the training data.
    data_range_ : ndarray of shape (n_features,)
        ``data_max_ - data_min_``.
    scale_ : ndarray of shape (n_features,)
        Multiplier ``(b - a) / data_range_`` (zero ranges replaced by 1).
    min_ : ndarray of shape (n_features,)
        Offset ``a - data_min_ * scale_``, so ``transform`` is
        ``X * scale_ + min_``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.preprocessing import MinMaxScaler
    >>> X = np.array([[1.0, 5.0], [3.0, 5.0], [2.0, 5.0]])
    >>> MinMaxScaler().fit_transform(X).tolist()
    [[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]]
    """

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Learn the per-feature minimum and maximum.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted scaler.

        Raises
        ------
        TypeError, ValueError
            If ``feature_range`` is not an increasing pair of numbers or the
            data are invalid.
        """
        if not isinstance(self.feature_range, tuple | list) or (
            len(self.feature_range) != 2
        ):
            raise TypeError(
                f"feature_range must be a (min, max) pair; got {self.feature_range!r}."
            )
        low = check_scalar(self.feature_range[0], "feature_range[0]", target_type=float)
        high = check_scalar(
            self.feature_range[1], "feature_range[1]", target_type=float
        )
        if low >= high:
            raise ValueError(
                f"feature_range must satisfy min < max; got {self.feature_range!r}."
            )
        X_arr = check_array(X)
        self.data_min_ = X_arr.min(axis=0)
        self.data_max_ = X_arr.max(axis=0)
        self.data_range_ = self.data_max_ - self.data_min_
        safe_range = np.where(self.data_range_ == 0, 1.0, self.data_range_)
        self.scale_ = (high - low) / safe_range
        self.min_ = low - self.data_min_ * self.scale_
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Rescale ``X`` with the range learned in ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to scale.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Scaled copy of ``X``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["scale_", "min_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return X_arr * self.scale_ + self.min_

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Undo :meth:`transform`.

        Parameters
        ----------
        Z : array-like of shape (n_samples, n_features)
            Scaled data.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Data in the original units.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``Z`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["scale_", "min_"])
        Z_arr = check_array(Z, name="Z")
        check_n_features(self, Z_arr)
        return (Z_arr - self.min_) / self.scale_
