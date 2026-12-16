"""Shared estimator contract for every model in :mod:`backburner`.

Design rules (every estimator in the package follows them):

* ``__init__`` only stores configuration, verbatim, under the same attribute
  name as the keyword argument. It never looks at data and never validates
  (validation happens in ``fit`` so ``set_params`` cannot bypass it).
* ``fit`` validates configuration and data, learns state, stores every learned
  quantity in an attribute whose name ends with an underscore
  (``coef_``, ``n_features_in_`` ...), and returns ``self``.
* ``predict`` / ``transform`` / ``predict_proba`` first call
  :func:`backburner.validation.check_is_fitted` and raise
  :class:`NotFittedError` when ``fit`` has not been called.
* Randomized estimators take ``random_state`` and draw all randomness from
  :func:`backburner.validation.check_random_state`.

This mirrors the scikit-learn conventions so the package is easy to compare
with a trusted reference, but nothing here imports scikit-learn.
"""

from __future__ import annotations

import inspect
from copy import deepcopy
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "BaseEstimator",
    "ClassifierMixin",
    "ClusterMixin",
    "NotFittedError",
    "RegressorMixin",
    "TransformerMixin",
]


class NotFittedError(ValueError, AttributeError):
    """Raised when an estimator is used before ``fit`` has been called."""


class BaseEstimator:
    """Base class providing parameter introspection and a readable ``repr``.

    Subclasses must declare every configuration option as an explicit keyword
    argument of ``__init__`` (no ``*args`` / ``**kwargs``) and store it under
    the same name.
    """

    @classmethod
    def _param_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        names = []
        for name, parameter in signature.parameters.items():
            if name == "self":
                continue
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                raise TypeError(
                    f"{cls.__name__}.__init__ must list its parameters "
                    "explicitly (no *args or **kwargs)."
                )
            names.append(name)
        return sorted(names)

    def get_params(self) -> dict[str, Any]:
        """Return the configuration (not the learned state) as a dictionary.

        Returns
        -------
        dict of str to Any
            Mapping from ``__init__`` argument name to its current value.
        """
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> Self:
        """Update configuration values in place.

        All names are checked before any value is changed. Fit the estimator
        again to learn state for the updated configuration.

        Parameters
        ----------
        **params : Any
            Configuration values keyed by ``__init__`` argument name.

        Returns
        -------
        Self
            The estimator, to allow chaining.

        Raises
        ------
        ValueError
            If a key is not a configuration parameter of this estimator.
        """
        valid = self._param_names()
        for name in params:
            if name not in valid:
                raise ValueError(
                    f"Invalid parameter {name!r} for {type(self).__name__}. "
                    f"Valid parameters are: {valid}."
                )
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def clone(self) -> Self:
        """Copy the configuration into an independent, unfitted estimator.

        Returns
        -------
        Self
            A new instance with no learned attributes. Mutable parameters,
            including a NumPy random generator at its current state, are
            copied so that fitting the clone leaves the original unchanged.
        """
        return type(self)(**deepcopy(self.get_params()))

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"


class RegressorMixin:
    """Adds ``score`` (coefficient of determination) to regressors."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return :math:`R^2 = 1 - SS_{res} / SS_{tot}` on ``(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            True targets.

        Returns
        -------
        float
            ``1.0`` is a perfect fit; ``0.0`` matches predicting the mean of
            ``y``; negative values are worse than that constant.
        """
        from backburner.metrics import r2_score

        return r2_score(y, self.predict(X))  # type: ignore[attr-defined]


class ClassifierMixin:
    """Adds ``score`` (accuracy) to classifiers."""

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the fraction of rows of ``X`` classified as in ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            True class labels.

        Returns
        -------
        float
            Accuracy in ``[0, 1]``.
        """
        from backburner.metrics import accuracy_score

        return accuracy_score(y, self.predict(X))  # type: ignore[attr-defined]


class TransformerMixin:
    """Adds ``fit_transform`` to transformers."""

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> NDArray:
        """Fit to ``X`` and return the transformed ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to fit and transform.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        ndarray
            Transformed data.
        """
        return self.fit(X, y).transform(X)  # type: ignore[attr-defined]


class ClusterMixin:
    """Adds ``fit_predict`` to clustering estimators."""

    def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> NDArray[np.intp]:
        """Fit to ``X`` and return the cluster label of every row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to cluster.
        y : array-like, optional
            Ignored; present for API consistency.

        Returns
        -------
        ndarray of shape (n_samples,)
            Integer cluster labels (``-1`` marks noise where applicable).
        """
        self.fit(X, y)  # type: ignore[attr-defined]
        return self.labels_  # type: ignore[attr-defined]
