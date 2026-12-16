"""Product ship/kill criteria for fare-rise triage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from backburner.validation import check_scalar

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
    saving_ci_low: float | None = None,
    ranking_ci_low: float | None = None,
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
    saving_ci_low : float or None, default=None
        Lower 95% bound on mean saving. Without it no savings claim is made.
    ranking_ci_low : float or None, default=None
        Lower paired 95% bound on the ranking difference. The ranking screen
        uses point estimates. This bound qualifies the comparison.

    Returns
    -------
    ShipDecision
    """
    for name, value in (
        ("mean_saving_vs_book_now", mean_saving_vs_book_now),
        ("attention_top20_rise_prob", attention_top20_rise_prob),
        ("attention_top20_soonest", attention_top20_soonest),
    ):
        check_scalar(value, name, target_type=float)
    for name, bound in (
        ("saving_ci_low", saving_ci_low),
        ("ranking_ci_low", ranking_ci_low),
    ):
        if bound is not None:
            check_scalar(bound, name, target_type=float)
    policy: ShipVerdict = (
        "KEEP"
        if mean_saving_vs_book_now > 0
        and saving_ci_low is not None
        and saving_ci_low > 0
        else "KILL"
    )
    policy_reasons = [
        "Mean savings and their lower 95% bound exceed zero against book-now."
        if policy == "KEEP"
        else "No demonstrated savings over book-now at 95% confidence."
    ]
    beats_soonest = (
        attention_top20_rise_prob
        >= attention_top20_soonest + RANKING_KEEP_MARGIN_VS_SOONEST
    )
    beats_random = (
        attention_top20_rise_prob
        >= RANDOM_ATTENTION_BASELINE + RANKING_KEEP_ABOVE_RANDOM_MARGIN
    )
    ranking: ShipVerdict = "KEEP" if beats_soonest and beats_random else "KILL"
    ranking_reasons = [
        "Point estimates clear both margins for exploratory sorting."
        if ranking == "KEEP"
        else "Point estimates must clear both the departure-date and random baselines."
    ]
    if ranking_ci_low is None or ranking_ci_low <= 0:
        ranking_reasons.append("An advantage over departure-date sorting is unproven.")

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
