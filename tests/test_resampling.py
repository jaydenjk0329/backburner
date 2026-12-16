"""Tests for backburner.metrics.bootstrap_metric."""

from __future__ import annotations

import numpy as np
import pytest

from backburner.metrics import bootstrap_metric, mean_absolute_error


def test_zero_error_gives_degenerate_interval() -> None:
    y = np.arange(20.0)
    result = bootstrap_metric(mean_absolute_error, y, y, random_state=0)
    assert (result.estimate, result.low, result.high) == (0.0, 0.0, 0.0)
    assert result.n_resamples == 500


def test_interval_matches_normal_theory_for_a_mean() -> None:
    # MAE of predicting 0 for |N(0,1)| draws is a sample mean, so the 95%
    # interval half-width should be close to 1.96 * sd / sqrt(n).
    rng = np.random.default_rng(1)
    y = np.abs(rng.normal(size=2000))
    result = bootstrap_metric(
        mean_absolute_error, y, np.zeros_like(y), n_resamples=2000, random_state=2
    )
    half_width = (result.high - result.low) / 2
    assert result.low < result.estimate < result.high
    assert half_width == pytest.approx(1.96 * y.std() / np.sqrt(y.size), rel=0.1)


def test_cluster_bootstrap_is_wider_when_rows_are_duplicated() -> None:
    # 50 independent errors, each copied 20 times. Treating the 1000 rows as
    # independent understates the uncertainty by about sqrt(20).
    rng = np.random.default_rng(3)
    errors = np.repeat(rng.normal(size=50), 20)
    groups = np.repeat(np.arange(50), 20)
    zeros = np.zeros_like(errors)
    naive = bootstrap_metric(mean_absolute_error, errors, zeros, random_state=4)
    grouped = bootstrap_metric(
        mean_absolute_error, errors, zeros, groups=groups, random_state=4
    )
    ratio = (grouped.high - grouped.low) / (naive.high - naive.low)
    assert ratio == pytest.approx(np.sqrt(20), rel=0.35)
    assert grouped.estimate == naive.estimate


def test_cluster_bootstrap_resamples_whole_groups_of_unequal_size() -> None:
    # Groups of sizes 1, 2 and 3, given in scrambled row order. Each row's
    # "prediction" is its own group size, and y is 0, so a resample's MAE is
    # the size-weighted mean group size of the drawn groups. Every resample
    # must therefore consist of complete groups: its total |error| must be a
    # sum of squares of group sizes drawn (1, 4 or 9 per drawn group).
    groups = np.array(["c", "a", "c", "b", "c", "b"])
    size = np.array([3.0, 1.0, 3.0, 2.0, 3.0, 2.0])
    seen: list[tuple[float, int]] = []

    def record(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        seen.append((float(np.abs(y_pred - y_true).sum()), y_true.size))
        return float(np.mean(np.abs(y_pred - y_true)))

    bootstrap_metric(
        record, np.zeros(6), size, groups=groups, n_resamples=200, random_state=0
    )
    resamples = seen[:-1]  # the last call is the full-sample estimate
    allowed_totals = {
        a + b + c for a in (1, 4, 9) for b in (1, 4, 9) for c in (1, 4, 9)
    }
    assert {total for total, _ in resamples} <= allowed_totals
    # Row counts vary because groups differ in size (3 rows up to 9 rows).
    assert {n for _, n in resamples} <= set(range(3, 10))
    assert len({n for _, n in resamples}) > 1
    assert seen[-1] == (14.0, 6)


def test_seed_makes_it_reproducible_and_str_is_readable() -> None:
    rng = np.random.default_rng(5)
    y, p = rng.normal(size=100), rng.normal(size=100)
    a = bootstrap_metric(mean_absolute_error, y, p, random_state=7)
    b = bootstrap_metric(mean_absolute_error, y, p, random_state=7)
    c = bootstrap_metric(mean_absolute_error, y, p, random_state=8)
    assert a == b
    assert (a.low, a.high) != (c.low, c.high)
    assert "95% CI" in str(a)


def test_degenerate_resamples_are_skipped_and_all_degenerate_raises() -> None:
    def needs_both_classes(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if np.unique(y_true).size < 2:
            raise ValueError("one class")
        return float(np.mean(y_true == y_pred))

    y = np.array([0, 0, 0, 1])
    result = bootstrap_metric(needs_both_classes, y, y, n_resamples=200, random_state=0)
    assert 0 < result.n_resamples < 200
    with pytest.raises(ValueError, match="not finite on any"):
        bootstrap_metric(needs_both_classes, np.zeros(5), np.zeros(5), random_state=0)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"n_resamples": 0}, ValueError),
        ({"n_resamples": 10.5}, TypeError),
        ({"confidence": 1.0}, ValueError),
        ({"confidence": 0.0}, ValueError),
        ({"groups": np.zeros(3)}, ValueError),
    ],
)
def test_invalid_arguments(kwargs, error) -> None:
    y = np.arange(10.0)
    with pytest.raises(error):
        bootstrap_metric(mean_absolute_error, y, y, **kwargs)


def test_mismatched_or_empty_inputs() -> None:
    with pytest.raises(ValueError, match="different lengths"):
        bootstrap_metric(mean_absolute_error, np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_metric(mean_absolute_error, np.zeros(0), np.zeros(0))


@pytest.mark.parametrize("pred", [0.5, np.empty((3, 0)), np.ones((3, 1, 2))])
def test_rejects_predictions_without_one_value_or_vector_per_row(pred) -> None:
    with pytest.raises(ValueError, match="y_pred"):
        bootstrap_metric(mean_absolute_error, np.arange(3), pred)
