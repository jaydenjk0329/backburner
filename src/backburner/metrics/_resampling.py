"""Bootstrap uncertainty for any metric."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from backburner.validation import check_random_state, check_scalar

__all__ = ["BootstrapResult", "bootstrap_metric"]


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate and percentile interval of a metric.

    Attributes
    ----------
    estimate : float
        Metric on the full evaluation set.
    low, high : float
        Bounds of the percentile confidence interval.
    confidence : float
        Nominal coverage of the interval, for example ``0.95``.
    n_resamples : int
        Number of bootstrap resamples that produced a finite value.
    """

    estimate: float
    low: float
    high: float
    confidence: float
    n_resamples: int

    def __str__(self) -> str:
        pct = round(100 * self.confidence)
        return f"{self.estimate:.3f} ({pct}% CI {self.low:.3f} to {self.high:.3f})"


def bootstrap_metric(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    groups: ArrayLike | None = None,
    n_resamples: int = 500,
    confidence: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> BootstrapResult:
    """Estimate how much a test-set metric would vary across similar samples.

    The evaluation rows are resampled with replacement ``n_resamples`` times
    and the metric is recomputed on each resample; the interval is read off
    the empirical quantiles (the percentile bootstrap).

    When ``groups`` is given, whole groups are resampled instead of rows (the
    cluster bootstrap). Use it when rows are not independent, for example
    several search-day observations of the same flight: resampling rows would
    treat those near-copies as independent evidence and report an interval
    that is too narrow.

    The interval reflects sampling variability of the evaluation set only.
    It does not cover model-fitting variability or a shift in the data
    distribution after the evaluation period.

    Parameters
    ----------
    metric : callable
        ``metric(y_true, y_pred) -> float``.
    y_true : array-like of shape (n_samples,)
        True targets or labels.
    y_pred : array-like of shape (n_samples,) or (n_samples, k)
        Predictions, scores or probabilities aligned with ``y_true``.
    groups : array-like of shape (n_samples,), optional
        Group label of each row for the cluster bootstrap.
    n_resamples : int, default=500
        Number of bootstrap resamples.
    confidence : float, default=0.95
        Nominal coverage, strictly between 0 and 1.
    random_state : int, numpy.random.Generator or None
        Seed for reproducible resampling.

    Returns
    -------
    BootstrapResult

    Raises
    ------
    TypeError, ValueError
        If arguments are invalid, lengths differ, or every resample produced
        a non-finite metric (for example a one-class sample for ROC AUC).
    """
    check_scalar(n_resamples, "n_resamples", target_type=int, min_val=1)
    check_scalar(
        confidence,
        "confidence",
        target_type=float,
        min_val=0.0,
        max_val=1.0,
        include_min=False,
        include_max=False,
    )
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or true.shape[0] == 0:
        raise ValueError("y_true must be a non-empty 1-dimensional array.")
    if pred.ndim not in (1, 2) or (pred.ndim == 2 and pred.shape[1] == 0):
        raise ValueError(
            "y_pred must be a vector or a matrix with at least one column."
        )
    if pred.shape[0] != true.shape[0]:
        raise ValueError(
            f"y_true and y_pred have different lengths: {true.shape[0]} and "
            f"{pred.shape[0]}."
        )
    rng = check_random_state(random_state)
    n = true.shape[0]

    if groups is None:
        members = None
        n_units = n
    else:
        group_arr = np.asarray(groups)
        if group_arr.shape != (n,):
            raise ValueError("groups must have one label per sample.")
        # Row indices of each group, stored as one sorted index array plus
        # offsets, so a resample of groups expands to rows without a Python
        # loop over rows.
        _, inverse = np.unique(group_arr, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        members = (order, starts, counts)
        n_units = counts.shape[0]

    values = []
    for _ in range(n_resamples):
        drawn = rng.integers(0, n_units, size=n_units)
        if members is None:
            rows = drawn
        else:
            order, starts, counts = members
            # Expand the drawn groups to row positions without a Python loop:
            # each drawn group g contributes the consecutive positions
            # starts[g], ..., starts[g] + counts[g] - 1 of `order`.
            lengths = counts[drawn]
            ends = np.cumsum(lengths)
            within_group = np.arange(ends[-1]) - np.repeat(ends - lengths, lengths)
            rows = order[np.repeat(starts[drawn], lengths) + within_group]
        try:
            value = float(metric(true[rows], pred[rows]))
        except ValueError:
            # A resample can be degenerate for some metrics (one class only).
            continue
        if np.isfinite(value):
            values.append(value)
    if not values:
        raise ValueError("The metric was not finite on any bootstrap resample.")
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return BootstrapResult(
        estimate=float(metric(true, pred)),
        low=float(low),
        high=float(high),
        confidence=float(confidence),
        n_resamples=len(values),
    )
