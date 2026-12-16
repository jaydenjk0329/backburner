"""Independent checks of the dollar errors reported by the fare studies."""

import numpy as np
import pytest
from sklearn import metrics as reference

from backburner.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (mean_absolute_error, 5 / 3),
        (mean_squared_error, 13 / 3),
        (root_mean_squared_error, np.sqrt(13 / 3)),
        (r2_score, 1 - 13 / 8),
    ],
)
def test_errors_by_hand_and_against_reference(metric, expected) -> None:
    # Errors of 0, +2 and -3. The centered targets are -2, 0 and 2.
    y = [1, 3, 5]
    predictions = [1, 5, 2]
    assert metric(y, predictions) == pytest.approx(expected)
    assert metric(y, predictions) == pytest.approx(
        getattr(reference, metric.__name__)(y, predictions)
    )
    with pytest.raises(ValueError, match="different lengths"):
        metric(y, [1, 2])
    with pytest.raises(ValueError, match="NaN"):
        metric(y, [1, 2, np.nan])


def test_r2_constant_target_uses_finite_convention() -> None:
    assert r2_score([3, 3], [3, 3]) == 1.0
    assert r2_score([3, 3], [4, 4]) == 0.0
