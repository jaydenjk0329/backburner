"""Product ship/kill criteria for fare-rise triage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RANDOM_ATTENTION_BASELINE = 0.20
RANKING_KEEP_MARGIN_VS_SOONEST = 0.005
RANKING_KEEP_ABOVE_RANDOM_MARGIN = 0.005

ShipVerdict = Literal["KEEP", "KILL"]
ProductVerdict = Literal[
    "RANKING_AND_POLICY_USEFUL",
    "RANKING_USEFUL_POLICY_NOT_USEFUL",
    "RANKING_NOT_USEFUL_POLICY_NOT_USEFUL",
    "RANKING_NOT_USEFUL_POLICY_USEFUL",
]

__all__ = [
    "RANDOM_ATTENTION_BASELINE",
    "RANKING_KEEP_ABOVE_RANDOM_MARGIN",
    "RANKING_KEEP_MARGIN_VS_SOONEST",
    "ProductVerdict",
    "ShipDecision",
    "ShipVerdict",
    "decide_ship",
]


@dataclass(frozen=True)
class ShipDecision:
    """KEEP/KILL gates for ranking and booking policy.

    Attributes
    ----------
    ranking : {"KEEP", "KILL"}
        Whether rise-probability ranking clears the attention baseline.
    ranking_reasons : list of str
        Human-readable justification.
    policy : {"KEEP", "KILL"}
        Whether the threshold booking rule beats book-now on test.
    policy_reasons : list of str
        Human-readable justification.
    product_verdict : ProductVerdict
        Combined product stance.
    ranking_useful : bool
        True when ``ranking`` is KEEP.
    """

    ranking: ShipVerdict
    ranking_reasons: list[str]
    policy: ShipVerdict
    policy_reasons: list[str]
    product_verdict: ProductVerdict
    ranking_useful: bool


def decide_ship(
    *,
    mean_saving_vs_book_now: float,
    attention_top20_rise_prob: float,
    attention_top20_soonest: float,
) -> ShipDecision:
    """Apply product kill criteria to measured test metrics.

    Parameters
    ----------
    mean_saving_vs_book_now : float
        Average dollars saved versus always booking today at the chosen
        threshold (negative means book-now wins).
    attention_top20_rise_prob : float
        Share of waiting cost captured in the top 20% when ranking by
        rise probability.
    attention_top20_soonest : float
        Same metric for the soonest-departure baseline.

    Returns
    -------
    ShipDecision
    """
    policy_reasons: list[str] = []
    if mean_saving_vs_book_now < 0.0:
        policy: ShipVerdict = "KILL"
        policy_reasons.append(
            f"test mean_saving_vs_book_now={mean_saving_vs_book_now:.4f} < 0 "
            "(honest: book-now wins)"
        )
    else:
        policy = "KEEP"
        policy_reasons.append(
            f"test mean_saving_vs_book_now={mean_saving_vs_book_now:.4f} >= 0"
        )

    ranking_reasons: list[str] = []
    beats_soonest = (
        attention_top20_rise_prob
        >= attention_top20_soonest + RANKING_KEEP_MARGIN_VS_SOONEST
    )
    beats_random = (
        attention_top20_rise_prob
        >= RANDOM_ATTENTION_BASELINE + RANKING_KEEP_ABOVE_RANDOM_MARGIN
    )
    if beats_soonest:
        ranking_reasons.append(
            "rise-prob top-20% share beats soonest-departure baseline by "
            f">= {RANKING_KEEP_MARGIN_VS_SOONEST:.3f}"
        )
    if beats_random:
        ranking_reasons.append(
            "rise-prob top-20% share clearly above random 20% baseline"
        )
    if beats_soonest or beats_random:
        ranking: ShipVerdict = "KEEP"
    else:
        ranking = "KILL"
        ranking_reasons.append(
            "rise-prob ranking did not beat soonest baseline or random floor"
        )

    ranking_useful = ranking == "KEEP"
    if ranking_useful and policy == "KEEP":
        product: ProductVerdict = "RANKING_AND_POLICY_USEFUL"
    elif ranking_useful:
        product = "RANKING_USEFUL_POLICY_NOT_USEFUL"
    elif policy == "KEEP":
        product = "RANKING_NOT_USEFUL_POLICY_USEFUL"
    else:
        product = "RANKING_NOT_USEFUL_POLICY_NOT_USEFUL"

    return ShipDecision(
        ranking=ranking,
        ranking_reasons=ranking_reasons,
        policy=policy,
        policy_reasons=policy_reasons,
        product_verdict=product,
        ranking_useful=ranking_useful,
    )
