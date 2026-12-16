"""Input, hyperparameter, and fitted-state validation shared by all estimators.

Every public ``fit`` / ``predict`` goes through these helpers so that bad
input fails early with a message that names the problem, instead of
surfacing later as an obscure NumPy broadcasting error.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import NotFittedError

__all__ = [
    "check_X_y",
    "check_array",
    "check_classification_targets",
    "check_in_options",
    "check_is_fitted",
    "check_n_features",
    "check_random_state",
    "check_scalar",
]


def check_array(
    X: ArrayLike,
    *,
    name: str = "X",
    ensure_2d: bool = True,
    min_samples: int = 1,
    dtype: type | None = np.float64,
) -> NDArray:
    """Convert ``X`` to a finite NumPy array and validate its shape.

    Parameters
    ----------
    X : array-like
        Input data.
    name : str, default="X"
        Name used in error messages.
    ensure_2d : bool, default=True
        If True, require shape ``(n_samples, n_features)`` with at least one
        feature. If False, require a 1-D array.
    min_samples : int, default=1
        Minimum number of rows (or elements for 1-D input).
    dtype : type or None, default=numpy.float64
        Target dtype. ``None`` keeps the input dtype (used for class labels,
        which may be strings).

    Returns
    -------
    ndarray
        A validated array (a copy only if conversion required one).

    Raises
    ------
    ValueError
        If the input is ragged / non-numeric, has the wrong number of
        dimensions, has too few samples, has zero features, or contains NaN
        or infinity.
    """
    try:
        raw = np.asarray(X)
        if np.iscomplexobj(raw):
            raise ValueError("Complex values are not supported.")
        array = np.asarray(raw, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} could not be converted to a numeric array: {exc}"
        ) from exc
    if ensure_2d:
        if array.ndim != 2:
            raise ValueError(
                f"{name} must be 2-dimensional (n_samples, n_features); got an "
                f"array with shape {array.shape}. Reshape a single feature "
                "with X.reshape(-1, 1) or a single sample with X.reshape(1, -1)."
            )
        if array.shape[1] == 0:
            raise ValueError(f"{name} has 0 features; at least one is required.")
    elif array.ndim != 1:
        raise ValueError(
            f"{name} must be 1-dimensional; got an array with shape {array.shape}."
        )
    if array.shape[0] < min_samples:
        raise ValueError(
            f"{name} has {array.shape[0]} sample(s); at least {min_samples} required."
        )
    if np.issubdtype(array.dtype, np.number) and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinity.")
    return array


def check_X_y(
    X: ArrayLike,
    y: ArrayLike,
    *,
    min_samples: int = 1,
    y_numeric: bool = True,
) -> tuple[NDArray[np.float64], NDArray]:
    """Validate a feature matrix and target vector together.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Targets. A column vector of shape ``(n_samples, 1)`` is rejected so
        that silent broadcasting bugs cannot occur.
    min_samples : int, default=1
        Minimum number of rows.
    y_numeric : bool, default=True
        If True convert ``y`` to float64 (regression). If False keep its dtype
        (classification labels may be strings or integers).

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)

    Raises
    ------
    ValueError
        If either array is invalid or the numbers of samples differ.
    """
    X_checked = check_array(X, name="X", min_samples=min_samples)
    y_checked = check_array(
        y,
        name="y",
        ensure_2d=False,
        min_samples=min_samples,
        dtype=np.float64 if y_numeric else None,
    )
    if X_checked.shape[0] != y_checked.shape[0]:
        raise ValueError(
            f"X and y have inconsistent numbers of samples: {X_checked.shape[0]} "
            f"and {y_checked.shape[0]}."
        )
    return X_checked, y_checked


def check_classification_targets(y: NDArray) -> tuple[NDArray, NDArray[np.intp]]:
    """Encode class labels as integers ``0..n_classes-1``.

    Parameters
    ----------
    y : ndarray of shape (n_samples,)
        Class labels (ints, strings or bools). Float labels are rejected
        unless every value is integral, because a continuous target passed to
        a classifier is almost always a bug.

    Returns
    -------
    classes : ndarray of shape (n_classes,)
        Sorted unique labels.
    y_encoded : ndarray of shape (n_samples,)
        Index into ``classes`` for every sample.

    Raises
    ------
    ValueError
        If ``y`` contains missing, incompatible, or continuous values.
    """
    if y.dtype.kind == "O":
        # Object columns can hide missing values or continuous numeric labels.
        # Reject mixed types before np.unique tries to sort incomparable values.
        if all(isinstance(v, numbers.Real) for v in y):
            if any(not np.isfinite(v) or v != int(v) for v in y):
                raise ValueError("y must contain finite, discrete class labels.")
        elif not all(isinstance(v, str | bytes) for v in y):
            raise ValueError(
                "y must contain numeric or string labels without missing values."
            )
    if np.issubdtype(y.dtype, np.floating) and not np.all(np.mod(y, 1) == 0):
        raise ValueError(
            "y contains non-integer float values; classifiers need discrete "
            "class labels. Did you mean to use a regressor?"
        )
    try:
        classes, y_encoded = np.unique(y, return_inverse=True)
    except TypeError as exc:
        raise ValueError("y must contain mutually comparable class labels.") from exc
    return classes, y_encoded.astype(np.intp)


def check_is_fitted(estimator: Any, attributes: str | Iterable[str]) -> None:
    """Raise :class:`NotFittedError` unless all ``attributes`` exist.

    Parameters
    ----------
    estimator : object
        Estimator instance to inspect.
    attributes : str or iterable of str
        Names of learned attributes (ending in ``_``) that ``fit`` sets.

    Raises
    ------
    NotFittedError
        If any attribute is missing.
    """
    if isinstance(attributes, str):
        attributes = [attributes]
    missing = [attr for attr in attributes if not hasattr(estimator, attr)]
    if missing:
        raise NotFittedError(
            f"This {type(estimator).__name__} instance is not fitted yet. "
            "Call 'fit' with appropriate arguments before using this method."
        )


def check_n_features(estimator: Any, X: NDArray) -> None:
    """Check that ``X`` has the number of features seen during ``fit``.

    Parameters
    ----------
    estimator : object
        Fitted estimator with an ``n_features_in_`` attribute.
    X : ndarray of shape (n_samples, n_features)
        Data passed to ``predict`` / ``transform``.

    Raises
    ------
    ValueError
        If the feature counts differ.
    """
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has {X.shape[1]} features, but {type(estimator).__name__} was "
            f"fitted with {estimator.n_features_in_} features."
        )


def check_random_state(
    seed: int | np.random.Generator | None,
) -> np.random.Generator:
    """Turn ``seed`` into a :class:`numpy.random.Generator`.

    Parameters
    ----------
    seed : int, numpy.random.Generator or None
        ``None`` gives fresh OS entropy (not reproducible); an int gives a
        reproducible generator; a Generator is returned unchanged so callers
        can share one stream.

    Returns
    -------
    numpy.random.Generator

    Raises
    ------
    ValueError
        If ``seed`` is a negative int or an unsupported type.
    """
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, numbers.Integral) and not isinstance(seed, bool):
        if seed < 0:
            raise ValueError(f"random_state must be non-negative; got {seed}.")
        return np.random.default_rng(int(seed))
    raise ValueError(
        "random_state must be None, a non-negative int, or a "
        f"numpy.random.Generator; got {seed!r}."
    )


def check_scalar(
    value: Any,
    name: str,
    *,
    target_type: type | tuple[type, ...],
    min_val: float | None = None,
    max_val: float | None = None,
    include_min: bool = True,
    include_max: bool = True,
) -> Any:
    """Validate a scalar hyperparameter's type and range.

    Parameters
    ----------
    value : Any
        The hyperparameter value.
    name : str
        Its name, for error messages.
    target_type : type or tuple of types
        Accepted type(s). ``int`` accepts any integral number except ``bool``;
        ``float`` accepts any real number except ``bool``.
    min_val, max_val : float, optional
        Bounds of the valid interval.
    include_min, include_max : bool, default=True
        Whether each bound itself is allowed.

    Returns
    -------
    Any
        ``value`` unchanged.

    Raises
    ------
    TypeError
        If the type is wrong.
    ValueError
        If the value is outside the interval or not finite.
    """
    types = target_type if isinstance(target_type, tuple) else (target_type,)
    ok = False
    for t in types:
        if t is int:
            ok |= isinstance(value, numbers.Integral) and not isinstance(value, bool)
        elif t is float:
            ok |= isinstance(value, numbers.Real) and not isinstance(value, bool)
        else:
            ok |= isinstance(value, t)
    if not ok:
        names = " or ".join(t.__name__ for t in types)
        raise TypeError(
            f"{name} must be of type {names}; got {value!r} ({type(value).__name__})."
        )
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite; got {value!r}.")
        if min_val is not None and (
            value < min_val or (not include_min and value == min_val)
        ):
            op = ">=" if include_min else ">"
            raise ValueError(f"{name} must be {op} {min_val}; got {value!r}.")
        if max_val is not None and (
            value > max_val or (not include_max and value == max_val)
        ):
            op = "<=" if include_max else "<"
            raise ValueError(f"{name} must be {op} {max_val}; got {value!r}.")
    return value


def check_in_options(value: Any, name: str, options: Iterable[Any]) -> Any:
    """Validate that a hyperparameter is one of a fixed set of choices.

    Parameters
    ----------
    value : Any
        The hyperparameter value.
    name : str
        Its name, for error messages.
    options : iterable
        Allowed values.

    Returns
    -------
    Any
        ``value`` unchanged.

    Raises
    ------
    ValueError
        If ``value`` is not among ``options``.
    """
    options = list(options)
    if value not in options:
        raise ValueError(f"{name} must be one of {options}; got {value!r}.")
    return value
