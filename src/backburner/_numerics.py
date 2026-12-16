"""Numerically stable probability and distance calculations.

Naive formulas such as ``1 / (1 + exp(-z))`` or ``log(sum(exp(z)))`` overflow
for logits of a few hundred. The versions here are algebraically identical but
only ever exponentiate non-positive numbers, so they stay finite for any
finite input.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["log_softmax", "logsumexp", "sigmoid", "softmax", "squared_distances"]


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
    # Subtracting logsumexp from *unshifted* logits loses log(k) when
    # the common offset is much larger than a unit in the last place.
    shifted = Z - Z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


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


def squared_distances(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    x_sq: NDArray[np.float64] | None = None,
    y_sq: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Pairwise squared Euclidean distances for two validated row blocks.

    Use the fast inner-product expansion for well-separated points. For
    close pairs roundoff can swamp the result, so form differences directly.
    Bound the size of the temporary arrays even for many duplicate rows.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Query observations.
    Y : ndarray of shape (n_references, n_features)
        Reference observations.
    x_sq : ndarray of shape (n_samples,), optional
        Cached squared norms of the rows of `X`.
    y_sq : ndarray of shape (n_references,), optional
        Cached squared norms of the rows of `Y`.

    Returns
    -------
    ndarray of shape (n_samples, n_references)
        Entry `(i, j)` is the squared distance between `X[i]` and `Y[j]`.
    """
    if x_sq is None:
        x_sq = np.einsum("ij,ij->i", X, X)
    if y_sq is None:
        y_sq = np.einsum("ij,ij->i", Y, Y)
    distances = X @ Y.T
    distances *= -2.0
    distances += y_sq[None, :]
    distances += x_sq[:, None]
    # Cancellation costs roughly eps * (||x||² + ||y||²). Recompute when
    # about half of the significant digits could have been lost.
    tolerance = np.sqrt(np.finfo(float).eps)
    rows_per_block = max(1, 2**18 // len(Y))
    pairs_per_block = max(1, 2**18 // X.shape[1])
    for start in range(0, len(X), rows_per_block):
        block = distances[start : start + rows_per_block]
        scale = x_sq[start : start + len(block), None] + y_sq[None, :]
        rows, cols = np.nonzero(block <= tolerance * scale)
        for offset in range(0, len(rows), pairs_per_block):
            batch = slice(offset, offset + pairs_per_block)
            i, j = rows[batch], cols[batch]
            delta = X[start + i] - Y[j]
            block[i, j] = np.einsum("ij,ij->i", delta, delta)
    return distances
