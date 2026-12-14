"""Regression metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.validation import check_array

__all__ = [
    "mean_absolute_error",
    "mean_squared_error",
    "r2_score",
    "root_mean_squared_error",
]


def _check_pair(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate two equal-length 1-D numeric vectors."""
    true = check_array(y_true, name="y_true", ensure_2d=False)
    pred = check_array(y_pred, name="y_pred", ensure_2d=False)
    if true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred have different lengths: {true.shape[0]} and "
            f"{pred.shape[0]}."
        )
    return true, pred


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Mean squared error :math:`\frac{1}{n}\sum_i (y_i - \hat y_i)^2`.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Observed targets.
    y_pred : array-like of shape (n_samples,)
        Predicted targets.

    Returns
    -------
    float
        Non-negative; in squared target units.
    """
    true, pred = _check_pair(y_true, y_pred)
    return float(np.mean((true - pred) ** 2))


def root_mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Square root of :func:`mean_squared_error` (same units as the target).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Observed targets.
    y_pred : array-like of shape (n_samples,)
        Predicted targets.

    Returns
    -------
    float
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Mean absolute error :math:`\frac{1}{n}\sum_i |y_i - \hat y_i|`.

    Less sensitive to a few very large errors than the squared error, and
    reads directly in target units ("off by $31 on average").

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Observed targets.
    y_pred : array-like of shape (n_samples,)
        Predicted targets.

    Returns
    -------
    float
    """
    true, pred = _check_pair(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    r"""Coefficient of determination.

    .. math:: R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Observed targets.
    y_pred : array-like of shape (n_samples,)
        Predicted targets.

    Returns
    -------
    float
        ``1.0`` for a perfect fit, ``0.0`` for a model no better than the
        mean of ``y_true``, negative when worse. If ``y_true`` is constant the
        denominator is zero; then the score is ``1.0`` for a perfect
        prediction and ``0.0`` otherwise (same convention as scikit-learn).
    """
    true, pred = _check_pair(y_true, y_pred)
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot
