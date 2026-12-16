"""Turn model outputs into the decisions the product user actually makes.

Classification metrics say how well a model separates "fare rises" from
"fare does not rise". The traveler cares about something else: how much they
end up paying if they follow the model's advice. This module scores a
book-now-or-wait rule in dollars, against the two rules that need no model
(always book now, always wait) and against perfect foresight.

The decision is simplified to a single choice: book today at today's cheapest
fare, or wait exactly ``horizon`` days and book at whatever the cheapest fare
is then. A real traveler can re-decide every day, so these numbers describe
this one-step rule, not an optimal stopping strategy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from backburner.validation import check_scalar

__all__ = [
    "BookingPolicyResult",
    "attention_curve",
    "compare_booking_policies",
    "evaluate_booking_policy",
    "threshold_policy",
]


@dataclass(frozen=True)
class BookingPolicyResult:
    """Dollar outcome of following one book-now-or-wait rule.

    Attributes
    ----------
    mean_price_paid : float
        Average fare paid across trips when following the rule.
    mean_saving_vs_book_now : float
        Average dollars saved per trip relative to always booking today
        (negative means the rule costs money).
    share_waiting : float
        Fraction of trips on which the rule says wait.
    wait_win_rate : float
        Among the trips where the rule waits, the fraction where the later
        fare was strictly lower. ``nan`` if the rule never waits.
    mean_regret_vs_oracle : float
        Average dollars paid above the best possible choice made with perfect
        knowledge of the later fare. Zero only for a perfect rule.
    n_trips : int
        Number of trips evaluated.
    """

    mean_price_paid: float
    mean_saving_vs_book_now: float
    share_waiting: float
    wait_win_rate: float
    mean_regret_vs_oracle: float
    n_trips: int


def _check_fares(
    current_fare: ArrayLike, future_fare: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    current = np.asarray(current_fare, dtype=float)
    future = np.asarray(future_fare, dtype=float)
    if current.ndim != 1 or current.size == 0:
        raise ValueError("current_fare must be a non-empty 1-dimensional array.")
    if future.shape != current.shape:
        raise ValueError(
            "current_fare and future_fare must have the same shape; got "
            f"{current.shape} and {future.shape}."
        )
    if not (np.all(np.isfinite(current)) and np.all(np.isfinite(future))):
        raise ValueError("Fares must be finite.")
    if np.any(current <= 0) or np.any(future <= 0):
        raise ValueError("Fares must be positive.")
    return current, future


def evaluate_booking_policy(
    current_fare: ArrayLike, future_fare: ArrayLike, wait: ArrayLike
) -> BookingPolicyResult:
    """Score a book-now-or-wait rule in dollars.

    For trip :math:`i` with today's fare :math:`p_i`, later fare :math:`q_i`
    and decision :math:`w_i \\in \\{0, 1\\}` (1 = wait), the price paid is
    :math:`c_i = w_i q_i + (1 - w_i) p_i`. The saving versus booking now is
    :math:`p_i - c_i`, and the regret versus perfect foresight is
    :math:`c_i - \\min(p_i, q_i)`.

    Parameters
    ----------
    current_fare : array-like of shape (n_trips,)
        Cheapest fare available today.
    future_fare : array-like of shape (n_trips,)
        Cheapest fare observed ``horizon`` days later.
    wait : array-like of bool of shape (n_trips,)
        True where the rule says wait.

    Returns
    -------
    BookingPolicyResult

    Raises
    ------
    ValueError
        If shapes differ, inputs are empty, fares are not positive and
        finite, or ``wait`` is not boolean (0/1).
    """
    current, future = _check_fares(current_fare, future_fare)
    wait_arr = np.asarray(wait)
    if wait_arr.shape != current.shape:
        raise ValueError("wait must have one decision per trip.")
    if wait_arr.dtype != bool:
        if not np.all(np.isin(wait_arr, (0, 1))):
            raise ValueError("wait must contain only booleans (or 0/1).")
        wait_arr = wait_arr.astype(bool)

    paid = np.where(wait_arr, future, current)
    best = np.minimum(current, future)
    waited = int(wait_arr.sum())
    win_rate = (
        float(np.mean(future[wait_arr] < current[wait_arr])) if waited else float("nan")
    )
    return BookingPolicyResult(
        mean_price_paid=float(paid.mean()),
        mean_saving_vs_book_now=float((current - paid).mean()),
        share_waiting=float(wait_arr.mean()),
        wait_win_rate=win_rate,
        mean_regret_vs_oracle=float((paid - best).mean()),
        n_trips=int(current.size),
    )


def threshold_policy(
    rise_probability: ArrayLike, threshold: float
) -> NDArray[np.bool_]:
    """Wait when the predicted probability of a fare rise is below ``threshold``.

    Parameters
    ----------
    rise_probability : array-like of shape (n_trips,)
        Model estimate of P(fare rises within the horizon), in ``[0, 1]``.
    threshold : float
        Book now when the probability is at or above this value, wait
        otherwise. ``0`` always books now; a value above 1 always waits.

    Returns
    -------
    ndarray of bool of shape (n_trips,)
        True where the rule says wait.

    Raises
    ------
    ValueError
        If a probability is outside ``[0, 1]`` or any input is not finite.
    TypeError
        If the threshold is not a real number.
    """
    check_scalar(threshold, "threshold", target_type=float)
    probability = np.asarray(rise_probability, dtype=float)
    if probability.ndim != 1 or probability.size == 0:
        raise ValueError("rise_probability must be a non-empty 1-dimensional array.")
    if not np.all(np.isfinite(probability)) or np.any(
        (probability < 0) | (probability > 1)
    ):
        raise ValueError("rise_probability must lie in [0, 1].")
    return probability < threshold


def attention_curve(
    priority: ArrayLike, cost_of_waiting: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """How much of the total cost of waiting the top of a ranked list covers.

    A person with a backlog acts on a few items first. If items are sorted by
    ``priority`` (highest first) and the person acts on the top fraction
    :math:`f`, they avoid the waiting cost of exactly those items. With costs
    :math:`c_{(1)}, \\dots, c_{(n)}` in ranked order, the curve is

    .. math:: G(k/n) = \\frac{\\sum_{i \\le k} c_{(i)}}{\\sum_{i \\le n} c_{(i)}}.

    A random order gives the diagonal :math:`G(f) = f` on average. A useful
    ranking rises above it. Costs may be negative (waiting would have saved
    money), so the curve can exceed 1 before returning to 1 at :math:`f = 1`.

    Parameters
    ----------
    priority : array-like of shape (n_items,)
        Score used to rank items; higher means act sooner. Ties keep their
        input order.
    cost_of_waiting : array-like of shape (n_items,)
        Realized cost of not acting on each item (for a fare, the later fare
        minus today's fare).

    Returns
    -------
    fraction : ndarray of shape (n_items + 1,)
        Fraction of the list acted on, from 0 to 1.
    share : ndarray of shape (n_items + 1,)
        Share of the total waiting cost avoided at each fraction.

    Raises
    ------
    ValueError
        If shapes differ, inputs are empty or not finite, or the total cost
        is not positive (the share would be undefined or sign-flipped).
    """
    score = np.asarray(priority, dtype=float)
    cost = np.asarray(cost_of_waiting, dtype=float)
    if score.ndim != 1 or score.size == 0:
        raise ValueError("priority must be a non-empty 1-dimensional array.")
    if cost.shape != score.shape:
        raise ValueError("priority and cost_of_waiting must have the same shape.")
    if not (np.all(np.isfinite(score)) and np.all(np.isfinite(cost))):
        raise ValueError("priority and cost_of_waiting must be finite.")
    total = float(cost.sum())
    if total <= 0:
        raise ValueError(
            "The total cost of waiting must be positive for a share to be "
            f"meaningful; got {total:.4g}."
        )
    order = np.argsort(-score, kind="stable")
    share = np.concatenate([[0.0], np.cumsum(cost[order]) / total])
    fraction = np.arange(score.size + 1) / score.size
    return fraction, share


def compare_booking_policies(
    current_fare: ArrayLike,
    future_fare: ArrayLike,
    policies: dict[str, ArrayLike],
) -> pd.DataFrame:
    """Score several rules side by side, with the model-free reference rules.

    Three reference rows are always included: ``"Always book now"``,
    ``"Always wait"`` and ``"Perfect foresight"`` (waits exactly when the
    later fare is lower; an upper bound no real rule can reach).

    Parameters
    ----------
    current_fare : array-like of shape (n_trips,)
        Cheapest fare available today.
    future_fare : array-like of shape (n_trips,)
        Cheapest fare observed ``horizon`` days later.
    policies : dict of str to array-like of bool
        Named wait decisions to evaluate.

    Returns
    -------
    pandas.DataFrame
        One row per rule, one column per field of
        :class:`BookingPolicyResult`.

    Raises
    ------
    ValueError
        If a policy name collides with a reference row or inputs are invalid.
    """
    current, future = _check_fares(current_fare, future_fare)
    reference = {
        "Always book now": np.zeros(current.shape, dtype=bool),
        "Always wait": np.ones(current.shape, dtype=bool),
        "Perfect foresight": future < current,
    }
    clash = sorted(set(policies) & set(reference))
    if clash:
        raise ValueError(f"Policy name(s) reserved for reference rules: {clash}.")
    rows = {
        name: vars(evaluate_booking_policy(current, future, wait))
        for name, wait in {**reference, **policies}.items()
    }
    return pd.DataFrame(rows).T.astype({"n_trips": int})
