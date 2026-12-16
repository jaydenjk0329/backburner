"""Shared preprocessing and logistic config for notebooks 03 and 08."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from backburner.datasets import (
    WAIT_CATEGORICAL_FEATURES,
    WAIT_NUMERIC_FEATURES,
    DatasetSplits,
    load_wait_splits,
)
from backburner.decisions import attention_curve
from backburner.linear_models import LogisticRegression
from backburner.preprocessing import TabularPreprocessor
from backburner.validation import check_scalar

BOOK_NOW_THRESHOLD = 0.38
TOP_ATTENTION_FRACTION = 0.20

_LOGISTIC_ALPHA = 1e-3
_LOGISTIC_LEARNING_RATE = 2.0
_LOGISTIC_MAX_ITER = 600
_LOGISTIC_TOL = 1e-7

_WEEKEND_FLAG = "is_weekend_flight"
_NUMERIC_FEATURES = [name for name in WAIT_NUMERIC_FEATURES if name != _WEEKEND_FLAG]
_PASSTHROUGH_FLAGS = [_WEEKEND_FLAG]

__all__ = [
    "BOOK_NOW_THRESHOLD",
    "TOP_ATTENTION_FRACTION",
    "FareRiseBundle",
    "attention_share_at_top",
    "fit_fare_rise_logistic",
    "flight_route_label",
    "load_wait_splits",
    "make_flight_preprocessor",
    "soonest_departure_priority",
    "waiting_cost",
]


@dataclass(frozen=True)
class FareRiseBundle:
    """Fitted fare-rise logistic model and design matrices for all splits.

    Attributes
    ----------
    model : LogisticRegression
        Classifier fit on the training split.
    preprocessor : TabularPreprocessor
        Fitted on training rows only.
    splits : DatasetSplits
        Raw wait-task tables.
    design : dict of str to ndarray
        Preprocessed feature matrices keyed by ``train``, ``valid``, ``test``.
    rise_probability : dict of str to ndarray
        Positive-class probabilities per split.
    """

    model: LogisticRegression
    preprocessor: TabularPreprocessor
    splits: DatasetSplits
    design: dict[str, NDArray[np.float64]]
    rise_probability: dict[str, NDArray[np.float64]]


def make_flight_preprocessor(train: pd.DataFrame) -> TabularPreprocessor:
    """Build the notebook-03 ``TabularPreprocessor`` fit on training rows.

    Parameters
    ----------
    train : pandas.DataFrame
        Training partition from :func:`load_wait_splits`.

    Returns
    -------
    TabularPreprocessor
        Fitted preprocessor with standardized numerics and one-hot airports.
    """
    prep = TabularPreprocessor(
        numeric=_NUMERIC_FEATURES,
        passthrough=_PASSTHROUGH_FLAGS,
        categorical=WAIT_CATEGORICAL_FEATURES,
        drop_reference=True,
    )
    prep.fit(train)
    return prep


def waiting_cost(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Dollars lost by waiting a week: later cheapest fare minus today's.

    Parameters
    ----------
    frame : pandas.DataFrame
        Wait-task rows with ``min_fare`` and ``future_min_fare``.

    Returns
    -------
    ndarray of shape (n_rows,)
    """
    return (frame["future_min_fare"] - frame["min_fare"]).to_numpy(dtype=np.float64)


def soonest_departure_priority(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Priority score for the no-model baseline (higher means act sooner).

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows with ``days_to_departure``.

    Returns
    -------
    ndarray of shape (n_rows,)
    """
    return -frame["days_to_departure"].to_numpy(dtype=np.float64)


def attention_share_at_top(
    priority: NDArray[np.float64],
    cost: NDArray[np.float64],
    top_fraction: float = TOP_ATTENTION_FRACTION,
) -> float:
    """Share of total waiting cost in the top ``top_fraction`` of a ranking.

    Parameters
    ----------
    priority : ndarray of shape (n_items,)
        Higher values are acted on first.
    cost : ndarray of shape (n_items,)
        Realized waiting cost per item.
    top_fraction : float, default=0.20
        Fraction of the list treated as "acted on".

    Returns
    -------
    float
        :math:`G(f)` from notebook 08 at ``f =`` ``top_fraction``.
    """
    check_scalar(top_fraction, "top_fraction", target_type=float, min_val=0, max_val=1)
    _, share = attention_curve(priority, cost)
    index = int(round(top_fraction * len(cost)))
    return float(share[index])


def fit_fare_rise_logistic(
    splits: DatasetSplits,
) -> FareRiseBundle:
    """Fit logistic regression with the notebook-03 hyperparameters.

    Parameters
    ----------
    splits : DatasetSplits
        Wait-task train, validation, and test frames.

    Returns
    -------
    FareRiseBundle
        Model, preprocessor, design matrices, and rise probabilities.
    """
    parts = {
        "train": splits.train,
        "valid": splits.valid,
        "test": splits.test,
    }
    prep = make_flight_preprocessor(parts["train"])
    design = {name: prep.transform(part) for name, part in parts.items()}
    labels = splits.train["fare_rises"].to_numpy()
    model = LogisticRegression(
        alpha=_LOGISTIC_ALPHA,
        learning_rate=_LOGISTIC_LEARNING_RATE,
        max_iter=_LOGISTIC_MAX_ITER,
        tol=_LOGISTIC_TOL,
    ).fit(design["train"], labels)
    rise_probability = {name: model.predict_proba(design[name])[:, 1] for name in parts}
    return FareRiseBundle(
        model=model,
        preprocessor=prep,
        splits=splits,
        design=design,
        rise_probability=rise_probability,
    )


def flight_route_label(frame: pd.DataFrame) -> NDArray[np.str_]:
    """Format each row as ``ORIG->DEST`` for triage display.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows with ``startingAirport`` and ``destinationAirport``.

    Returns
    -------
    ndarray of str
    """
    origin = frame["startingAirport"].astype(str).to_numpy()
    dest = frame["destinationAirport"].astype(str).to_numpy()
    return np.char.add(np.char.add(origin, "->"), dest)
