"""Classification metrics.

Three families live here:

* label metrics computed from hard predictions (accuracy, confusion matrix,
  precision, recall, F1);
* probability metrics that score predicted probabilities directly (log-loss,
  Brier score, calibration curve);
* ranking metrics that sweep a decision threshold over a score (ROC and
  precision-recall curves and the areas under them).

Binary metrics identify the positive class with ``pos_label``. When it is
``None`` the positive class is ``1`` for labels drawn from ``{0, 1}`` or
``{-1, 1}``, and otherwise the larger of the two labels present, which is the
class in column 1 of a classifier's ``predict_proba``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "accuracy_score",
    "average_precision_score",
    "brier_score",
    "calibration_curve",
    "confusion_matrix",
    "f1_score",
    "log_loss",
    "precision_recall_curve",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "roc_curve",
]


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Fraction of predictions that equal the true label.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_pred : array-like of shape (n_samples,)
        Predicted class labels.

    Returns
    -------
    float
        Accuracy in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are empty or have different lengths.
    """
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.ndim != 1 or true.shape != pred.shape:
        raise ValueError(
            "y_true and y_pred must be 1-dimensional with the same length; got "
            f"shapes {true.shape} and {pred.shape}."
        )
    if true.size == 0:
        raise ValueError("y_true is empty.")
    return float(np.mean(true == pred))


# ---------------------------------------------------------------------------
# Shared validation
# ---------------------------------------------------------------------------


def _check_pair(
    y_true: ArrayLike, y_other: ArrayLike, other_name: str, *, numeric: bool
) -> tuple[NDArray, NDArray]:
    """Return two non-empty 1-D arrays of equal length."""
    true = np.asarray(y_true)
    other = np.asarray(y_other, dtype=np.float64) if numeric else np.asarray(y_other)
    if true.ndim != 1 or other.ndim != 1 or true.shape != other.shape:
        raise ValueError(
            f"y_true and {other_name} must be 1-dimensional with the same "
            f"length; got shapes {true.shape} and {other.shape}."
        )
    if true.size == 0:
        raise ValueError("y_true is empty.")
    if numeric and not np.all(np.isfinite(other)):
        raise ValueError(f"{other_name} contains NaN or infinity.")
    return true, other


def _binarize(y_true: NDArray, pos_label: Any) -> NDArray[np.bool_]:
    """Boolean indicator of the positive class in a binary target."""
    labels = np.unique(y_true)
    if labels.size > 2:
        raise ValueError(
            f"This metric needs a binary target; y_true has {labels.size} "
            f"classes: {labels.tolist()}."
        )
    if pos_label is None:
        if labels.dtype.kind in "biuf" and (
            np.all(np.isin(labels, [0, 1])) or np.all(np.isin(labels, [-1, 1]))
        ):
            pos_label = 1
        elif labels.size == 2:
            pos_label = labels[1]
        else:
            raise ValueError(
                f"y_true contains the single label {labels[0]!r}, so the "
                "positive class is ambiguous; pass pos_label."
            )
    return y_true == pos_label


def _check_probabilities(y_prob: NDArray[np.float64], name: str = "y_prob") -> None:
    if np.any(y_prob < 0.0) or np.any(y_prob > 1.0):
        raise ValueError(f"{name} must contain probabilities in [0, 1].")


# ---------------------------------------------------------------------------
# Label metrics
# ---------------------------------------------------------------------------


def confusion_matrix(
    y_true: ArrayLike, y_pred: ArrayLike, *, labels: ArrayLike | None = None
) -> NDArray[np.int64]:
    """Count how often each true class was predicted as each class.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_pred : array-like of shape (n_samples,)
        Predicted class labels.
    labels : array-like of shape (n_classes,), optional
        Row/column order. Defaults to the sorted labels that appear in either
        input. Samples whose true or predicted label is not listed are
        ignored.

    Returns
    -------
    ndarray of shape (n_classes, n_classes)
        ``C[i, j]`` is the number of samples with true label ``labels[i]``
        predicted as ``labels[j]``. For binary labels ``(negative, positive)``
        this is ``[[TN, FP], [FN, TP]]``.

    Raises
    ------
    ValueError
        If the inputs are empty or have different lengths, or ``labels`` is
        empty or has duplicates.
    """
    true, pred = _check_pair(y_true, y_pred, "y_pred", numeric=False)
    if labels is None:
        label_arr = np.unique(np.concatenate([true, pred]))
    else:
        label_arr = np.asarray(labels)
        if label_arr.ndim != 1 or label_arr.size == 0:
            raise ValueError("labels must be a non-empty 1-dimensional array.")
        if np.unique(label_arr).size != label_arr.size:
            raise ValueError("labels contains duplicates.")
    n_labels = label_arr.size

    def positions(values: NDArray) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
        # Position of each value in label_arr, plus a mask of values found.
        order = np.argsort(label_arr, kind="stable")
        slot = np.searchsorted(label_arr[order], values).clip(max=n_labels - 1)
        return order[slot], label_arr[order][slot] == values

    true_pos, true_known = positions(true)
    pred_pos, pred_known = positions(pred)
    keep = true_known & pred_known
    counts = np.bincount(
        true_pos[keep] * n_labels + pred_pos[keep], minlength=n_labels**2
    )
    return counts.reshape(n_labels, n_labels).astype(np.int64)


def _safe_divide(
    numerator: NDArray, denominator: NDArray, zero_division: float
) -> NDArray:
    """Element-wise ratio, with ``zero_division`` where the denominator is 0."""
    result = np.full(numerator.shape, float(zero_division))
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def _precision_recall_f1(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    average: str,
    pos_label: Any,
    zero_division: float,
) -> tuple[float, float, float]:
    """Precision, recall and F1 from per-class TP / FP / FN counts."""
    if average not in ("binary", "macro"):
        raise ValueError(f"average must be 'binary' or 'macro'; got {average!r}.")
    true, pred = _check_pair(y_true, y_pred, "y_pred", numeric=False)
    labels = np.unique(np.concatenate([true, pred]))
    matrix = confusion_matrix(true, pred, labels=labels)
    tp = np.diag(matrix).astype(np.float64)
    fp = matrix.sum(axis=0) - tp
    fn = matrix.sum(axis=1) - tp
    if average == "binary":
        if labels.size > 2:
            raise ValueError(
                f"average='binary' needs at most 2 classes; found {labels.size} "
                f"({labels.tolist()}). Use average='macro'."
            )
        present = labels == pos_label
        if not present.any():
            if labels.size == 2:
                raise ValueError(
                    f"pos_label={pos_label!r} is not one of the labels "
                    f"{labels.tolist()}."
                )
            # Only the negative class occurs: there are no positives at all.
            tp, fp, fn = np.zeros(1), np.zeros(1), np.zeros(1)
        else:
            tp, fp, fn = tp[present], fp[present], fn[present]
    precision = _safe_divide(tp, tp + fp, zero_division)
    recall = _safe_divide(tp, tp + fn, zero_division)
    f1 = _safe_divide(2 * tp, 2 * tp + fp + fn, zero_division)
    return float(precision.mean()), float(recall.mean()), float(f1.mean())


def precision_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    average: str = "binary",
    pos_label: Any = 1,
    zero_division: float = 0.0,
) -> float:
    r"""Precision :math:`TP / (TP + FP)`: how many predicted positives are real.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_pred : array-like of shape (n_samples,)
        Predicted class labels.
    average : {"binary", "macro"}, default="binary"
        ``"binary"`` reports the score of the ``pos_label`` class.
        ``"macro"`` computes the score of every class (one-vs-rest) and
        returns their unweighted mean, so rare classes count as much as
        common ones.
    pos_label : label, default=1
        Positive class for ``average="binary"``.
    zero_division : float, default=0.0
        Value used for a class with a zero denominator (nothing predicted as
        that class).

    Returns
    -------
    float
        Precision in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid, ``average="binary"`` is used with more
        than two classes, or ``pos_label`` is absent from a two-class problem.
    """
    return _precision_recall_f1(y_true, y_pred, average, pos_label, zero_division)[0]


def recall_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    average: str = "binary",
    pos_label: Any = 1,
    zero_division: float = 0.0,
) -> float:
    r"""Recall :math:`TP / (TP + FN)`: how many real positives were found.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_pred : array-like of shape (n_samples,)
        Predicted class labels.
    average : {"binary", "macro"}, default="binary"
        ``"binary"`` reports the score of the ``pos_label`` class;
        ``"macro"`` is the unweighted mean over classes.
    pos_label : label, default=1
        Positive class for ``average="binary"``.
    zero_division : float, default=0.0
        Value used for a class with a zero denominator (no true samples of
        that class).

    Returns
    -------
    float
        Recall in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid, ``average="binary"`` is used with more
        than two classes, or ``pos_label`` is absent from a two-class problem.
    """
    return _precision_recall_f1(y_true, y_pred, average, pos_label, zero_division)[1]


def f1_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    average: str = "binary",
    pos_label: Any = 1,
    zero_division: float = 0.0,
) -> float:
    r"""F1 score, the harmonic mean of precision and recall.

    .. math::

        F_1 = \frac{2 \, P \, R}{P + R} = \frac{2\,TP}{2\,TP + FP + FN}

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_pred : array-like of shape (n_samples,)
        Predicted class labels.
    average : {"binary", "macro"}, default="binary"
        ``"binary"`` reports the score of the ``pos_label`` class;
        ``"macro"`` is the unweighted mean of the per-class F1 scores (not
        the F1 of the macro precision and recall).
    pos_label : label, default=1
        Positive class for ``average="binary"``.
    zero_division : float, default=0.0
        Value used for a class with ``TP = FP = FN = 0``.

    Returns
    -------
    float
        F1 in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid, ``average="binary"`` is used with more
        than two classes, or ``pos_label`` is absent from a two-class problem.
    """
    return _precision_recall_f1(y_true, y_pred, average, pos_label, zero_division)[2]


# ---------------------------------------------------------------------------
# Probability metrics
# ---------------------------------------------------------------------------


def log_loss(
    y_true: ArrayLike, y_prob: ArrayLike, *, labels: ArrayLike | None = None
) -> float:
    r"""Mean negative log-likelihood of the true labels (cross-entropy).

    .. math::

        L = -\frac{1}{n} \sum_{i=1}^{n} \log p_{i, y_i}

    Probabilities are clipped to :math:`[\epsilon, 1 - \epsilon]` with
    machine epsilon so a confident mistake gives a large finite loss instead
    of infinity.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True class labels.
    y_prob : array-like of shape (n_samples,) or (n_samples, n_classes)
        Predicted probabilities. A 1-D array is the probability of the
        positive (second) class of a binary problem. A 2-D array has one
        column per class in sorted-label order, as returned by
        ``predict_proba``.
    labels : array-like of shape (n_classes,), optional
        All class labels, needed when ``y_true`` does not contain every
        class. Defaults to the sorted unique values of ``y_true``.

    Returns
    -------
    float
        Log-loss (``0`` is perfect; ``log(n_classes)`` matches uniform
        guessing).

    Raises
    ------
    ValueError
        If shapes are inconsistent, values are not probabilities, the number
        of columns does not match the number of labels, or ``y_true``
        contains a label not in ``labels``.
    """
    true = np.asarray(y_true)
    prob = np.asarray(y_prob, dtype=np.float64)
    if true.ndim != 1 or true.size == 0:
        raise ValueError("y_true must be a non-empty 1-dimensional array.")
    if prob.ndim == 1:
        prob = np.column_stack([1.0 - prob, prob])
    if prob.ndim != 2 or prob.shape[0] != true.shape[0]:
        raise ValueError(
            "y_prob must have shape (n_samples,) or (n_samples, n_classes) "
            f"matching y_true; got {np.shape(y_prob)} for {true.shape[0]} samples."
        )
    if not np.all(np.isfinite(prob)):
        raise ValueError("y_prob contains NaN or infinity.")
    _check_probabilities(prob)
    label_arr = np.unique(true) if labels is None else np.unique(np.asarray(labels))
    if label_arr.size != prob.shape[1]:
        raise ValueError(
            f"y_prob has {prob.shape[1]} column(s) but there are "
            f"{label_arr.size} label(s) {label_arr.tolist()}; pass labels= "
            "if y_true does not contain every class."
        )
    column = np.searchsorted(label_arr, true).clip(max=label_arr.size - 1)
    if not np.all(label_arr[column] == true):
        raise ValueError("y_true contains labels that are not in labels.")
    eps = np.finfo(np.float64).eps
    chosen = np.clip(prob[np.arange(true.shape[0]), column], eps, 1.0 - eps)
    return float(-np.mean(np.log(chosen)))


def brier_score(
    y_true: ArrayLike, y_prob: ArrayLike, *, pos_label: Any = None
) -> float:
    r"""Mean squared error of predicted probabilities for a binary outcome.

    .. math::

        BS = \frac{1}{n} \sum_{i=1}^{n} (p_i - o_i)^2,
        \qquad o_i = \mathbb{1}[y_i = \text{pos\_label}]

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_prob : array-like of shape (n_samples,)
        Predicted probability of the positive class.
    pos_label : label, optional
        Positive class (see the module docstring for the default).

    Returns
    -------
    float
        Brier score in ``[0, 1]``; lower is better, and always predicting
        ``0.5`` scores ``0.25``.

    Raises
    ------
    ValueError
        If the inputs are invalid, not binary, or not probabilities.
    """
    true, prob = _check_pair(y_true, y_prob, "y_prob", numeric=True)
    _check_probabilities(prob)
    outcome = _binarize(true, pos_label).astype(np.float64)
    return float(np.mean((prob - outcome) ** 2))


def calibration_curve(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 5,
    strategy: str = "uniform",
    pos_label: Any = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compare predicted probabilities with observed frequencies, by bin.

    Predictions are grouped into bins; for each non-empty bin the mean
    predicted probability and the observed share of positives are returned.
    A calibrated model has the two equal (the reliability diagram lies on the
    diagonal).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_prob : array-like of shape (n_samples,)
        Predicted probability of the positive class.
    n_bins : int, default=5
        Number of bins.
    strategy : {"uniform", "quantile"}, default="uniform"
        ``"uniform"`` uses equal-width bins on ``[0, 1]``; ``"quantile"``
        uses bin edges at quantiles of ``y_prob`` so bins hold about the same
        number of samples.
    pos_label : label, optional
        Positive class (see the module docstring for the default).

    Returns
    -------
    prob_true : ndarray of shape (n_nonempty_bins,)
        Observed fraction of positives in each non-empty bin.
    prob_pred : ndarray of shape (n_nonempty_bins,)
        Mean predicted probability in each non-empty bin.

    Raises
    ------
    ValueError
        If the inputs are invalid, not binary, not probabilities, ``n_bins``
        is not a positive integer, or ``strategy`` is unknown.
    """
    true, prob = _check_pair(y_true, y_prob, "y_prob", numeric=True)
    _check_probabilities(prob)
    if isinstance(n_bins, bool) or not isinstance(n_bins, int | np.integer):
        raise ValueError(f"n_bins must be a positive integer; got {n_bins!r}.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer; got {n_bins!r}.")
    outcome = _binarize(true, pos_label).astype(np.float64)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.percentile(prob, np.linspace(0.0, 100.0, n_bins + 1))
    else:
        raise ValueError(f"strategy must be 'uniform' or 'quantile'; got {strategy!r}.")
    # Interior edges only: values on an edge go to the bin on its left and
    # the outermost bins absorb 0 and 1.
    bin_index = np.searchsorted(edges[1:-1], prob)
    counts = np.bincount(bin_index, minlength=n_bins)
    sum_pred = np.bincount(bin_index, weights=prob, minlength=n_bins)
    sum_true = np.bincount(bin_index, weights=outcome, minlength=n_bins)
    nonempty = counts > 0
    return sum_true[nonempty] / counts[nonempty], sum_pred[nonempty] / counts[nonempty]


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


def _threshold_counts(
    y_true: ArrayLike, y_score: ArrayLike, pos_label: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """True/false positive counts at every distinct score threshold.

    Samples are sorted by decreasing score. Predicting positive when
    ``score >= t`` for each distinct score ``t`` (highest first) gives
    cumulative counts of positives (``tps``) and negatives (``fps``) at the
    last position of each run of tied scores.
    """
    true, score = _check_pair(y_true, y_score, "y_score", numeric=True)
    positive = _binarize(true, pos_label)
    order = np.argsort(-score, kind="stable")
    score = score[order]
    positive = positive[order]
    last_of_run = np.r_[np.flatnonzero(np.diff(score)), score.size - 1]
    tps = np.cumsum(positive)[last_of_run].astype(np.float64)
    fps = 1.0 + last_of_run - tps
    return fps, tps, score[last_of_run]


def roc_curve(
    y_true: ArrayLike, y_score: ArrayLike, *, pos_label: Any = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r"""Receiver operating characteristic curve.

    For every threshold :math:`t`, classify as positive when
    ``y_score >= t`` and report

    .. math::

        TPR(t) = \frac{TP(t)}{P}, \qquad FPR(t) = \frac{FP(t)}{N}.

    Every distinct score is a threshold (no points are dropped), and the
    curve starts at ``(0, 0)`` with threshold ``inf``.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_score : array-like of shape (n_samples,)
        Scores where larger means more likely positive (probabilities or
        decision-function values).
    pos_label : label, optional
        Positive class (see the module docstring for the default).

    Returns
    -------
    fpr : ndarray of shape (n_thresholds,)
        False positive rates, non-decreasing.
    tpr : ndarray of shape (n_thresholds,)
        True positive rates, non-decreasing.
    thresholds : ndarray of shape (n_thresholds,)
        Decreasing thresholds; the first is ``inf``.

    Raises
    ------
    ValueError
        If the inputs are invalid or ``y_true`` does not contain both a
        positive and a negative sample.
    """
    fps, tps, thresholds = _threshold_counts(y_true, y_score, pos_label)
    if tps[-1] == 0 or fps[-1] == 0:
        raise ValueError(
            "The ROC curve needs at least one positive and one negative "
            "sample in y_true."
        )
    fpr = np.r_[0.0, fps / fps[-1]]
    tpr = np.r_[0.0, tps / tps[-1]]
    return fpr, tpr, np.r_[np.inf, thresholds]


def roc_auc_score(
    y_true: ArrayLike, y_score: ArrayLike, *, pos_label: Any = None
) -> float:
    r"""Area under the ROC curve, by the trapezoidal rule.

    Equals the probability that a randomly chosen positive is scored above a
    randomly chosen negative, counting ties as one half:

    .. math::

        AUC = P(s_+ > s_-) + \tfrac12 P(s_+ = s_-).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_score : array-like of shape (n_samples,)
        Scores where larger means more likely positive.
    pos_label : label, optional
        Positive class (see the module docstring for the default).

    Returns
    -------
    float
        AUC in ``[0, 1]``; ``0.5`` is a random ranking.

    Raises
    ------
    ValueError
        If the inputs are invalid or ``y_true`` has only one class.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos_label)
    return float(np.trapezoid(tpr, fpr))


def precision_recall_curve(
    y_true: ArrayLike, y_score: ArrayLike, *, pos_label: Any = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r"""Precision and recall at every score threshold.

    For each distinct score :math:`t` (classifying as positive when
    ``y_score >= t``), :math:`P(t) = TP / (TP + FP)` and
    :math:`R(t) = TP / (TP + FN)`.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_score : array-like of shape (n_samples,)
        Scores where larger means more likely positive.
    pos_label : label, optional
        Positive class (see the module docstring for the default).

    Returns
    -------
    precision : ndarray of shape (n_thresholds + 1,)
        ``precision[i]`` is the precision at ``thresholds[i]``; the last
        element is 1 by convention.
    recall : ndarray of shape (n_thresholds + 1,)
        Non-increasing recall; the last element is 0.
    thresholds : ndarray of shape (n_thresholds,)
        Increasing distinct scores.

    Raises
    ------
    ValueError
        If the inputs are invalid or ``y_true`` has no positive sample.
    """
    fps, tps, thresholds = _threshold_counts(y_true, y_score, pos_label)
    if tps[-1] == 0:
        raise ValueError(
            "The precision-recall curve needs at least one positive sample."
        )
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return (
        np.r_[precision[::-1], 1.0],
        np.r_[recall[::-1], 0.0],
        thresholds[::-1].copy(),
    )


def average_precision_score(
    y_true: ArrayLike, y_score: ArrayLike, *, pos_label: Any = None
) -> float:
    r"""Area under the precision-recall curve as a step-function sum.

    .. math::

        AP = \sum_n (R_n - R_{n-1}) \, P_n

    where :math:`P_n, R_n` are precision and recall at the :math:`n`-th
    threshold. No interpolation is used, so the value is not optimistic the
    way a trapezoidal area would be. A random ranking scores about the share
    of positives.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels.
    y_score : array-like of shape (n_samples,)
        Scores where larger means more likely positive.
    pos_label : label, optional
        Positive class (see the module docstring for the default).

    Returns
    -------
    float
        Average precision in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the inputs are invalid or ``y_true`` has no positive sample.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_score, pos_label=pos_label)
    # Recall decreases along the arrays, hence the minus sign.
    return float(-np.sum(np.diff(recall) * precision[:-1]))
