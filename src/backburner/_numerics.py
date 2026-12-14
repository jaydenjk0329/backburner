"""Numerically stable building blocks shared by the probabilistic models.

Naive formulas such as ``1 / (1 + exp(-z))`` or ``log(sum(exp(z)))`` overflow
for logits of a few hundred. The versions here are algebraically identical but
only ever exponentiate non-positive numbers, so they stay finite for any
finite input.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["log_softmax", "logsumexp", "sigmoid", "softmax"]


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Logistic function :math:`\sigma(z) = 1 / (1 + e^{-z})`, without overflow.

    For :math:`z \ge 0` the textbook form is used. For :math:`z < 0` the
    equivalent :math:`e^{z} / (1 + e^{z})` is used, so the exponent is never
    positive.

    Parameters
    ----------
    z : ndarray
        Logits of any shape.

    Returns
    -------
    ndarray
        Values in ``[0, 1]`` with the shape of ``z``.
    """
    z = np.asarray(z, dtype=np.float64)
    exp_neg_abs = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0, exp_neg_abs) / (1.0 + exp_neg_abs)


def logsumexp(Z: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Row-wise :math:`\log \sum_k e^{Z_{ik}}` using the max-shift trick.

    :math:`\log \sum_k e^{Z_{ik}} = m_i + \log \sum_k e^{Z_{ik} - m_i}` with
    :math:`m_i = \max_k Z_{ik}`, so every exponent is at most zero.

    Parameters
    ----------
    Z : ndarray of shape (n_samples, n_classes)
        Logits.

    Returns
    -------
    ndarray of shape (n_samples,)
    """
    row_max = Z.max(axis=1, keepdims=True)
    return row_max[:, 0] + np.log(np.exp(Z - row_max).sum(axis=1))


def log_softmax(Z: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Row-wise :math:`\log \mathrm{softmax}(Z) = Z - \mathrm{logsumexp}(Z)`.

    Parameters
    ----------
    Z : ndarray of shape (n_samples, n_classes)
        Logits.

    Returns
    -------
    ndarray of shape (n_samples, n_classes)
        Log-probabilities (all finite for finite ``Z``).
    """
    return Z - logsumexp(Z)[:, None]


def softmax(Z: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Row-wise softmax :math:`e^{Z_{ik}} / \sum_j e^{Z_{ij}}`, without overflow.

    Parameters
    ----------
    Z : ndarray of shape (n_samples, n_classes)
        Logits.

    Returns
    -------
    ndarray of shape (n_samples, n_classes)
        Probabilities; every row sums to 1.
    """
    shifted = np.exp(Z - Z.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)
