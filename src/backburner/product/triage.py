"""Run the Backburner triage view on held-out test trips."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backburner.datasets import load_wait_splits
from backburner.decisions import evaluate_booking_policy, threshold_policy
from backburner.product.wait_protocol import (
    BOOK_NOW_THRESHOLD,
    TOP_ATTENTION_FRACTION,
    FareRiseBundle,
    attention_share_at_top,
    fit_fare_rise_logistic,
    flight_route_label,
    soonest_departure_priority,
    waiting_cost,
)

__all__ = ["TriageReport", "run_triage"]


@dataclass(frozen=True)
class TriageReport:
    """Structured output of a triage run.

    Attributes
    ----------
    table : pandas.DataFrame
        Top-ranked test trips for display.
    attention_top20_rise_prob : float
        Share of waiting cost in the top 20% by rise probability.
    attention_top20_soonest : float
        Same metric for the soonest-departure baseline.
    attention_top20_random : float
        Expected share under a random order (0.20).
    mean_saving_vs_book_now : float
        Test dollars saved per trip at ``BOOK_NOW_THRESHOLD``.
    policy_claims_savings : bool
        False when mean saving is not positive (honest messaging).
    n_test : int
        Number of test trips scored.
    """

    table: pd.DataFrame
    attention_top20_rise_prob: float
    attention_top20_soonest: float
    attention_top20_random: float
    mean_saving_vs_book_now: float
    policy_claims_savings: bool
    n_test: int


def run_triage(
    top_n: int = 15,
    threshold: float = BOOK_NOW_THRESHOLD,
    max_train_rows: int | None = 40_000,
    max_eval_rows: int | None = 15_000,
    random_state: int = 0,
) -> TriageReport:
    """Fit the fare-rise model and rank test trips for triage.

    Parameters
    ----------
    top_n : int, default=15
        Number of rows to include in the display table.
    threshold : float, default=0.38
        Book-now threshold on rise probability (notebook 03).
    max_train_rows, max_eval_rows : int or None
        Subsample caps passed to :func:`load_wait_splits`.
    random_state : int, default=0
        Seed for subsampling.

    Returns
    -------
    TriageReport
    """
    splits = load_wait_splits(
        max_train_rows=max_train_rows,
        max_eval_rows=max_eval_rows,
        random_state=random_state,
    )
    bundle = fit_fare_rise_logistic(splits)
    return _triage_from_bundle(bundle, top_n=top_n, threshold=threshold)


def _triage_from_bundle(
    bundle: FareRiseBundle,
    *,
    top_n: int,
    threshold: float,
) -> TriageReport:
    test = bundle.splits.test
    probability = bundle.rise_probability["test"]
    cost = waiting_cost(test)
    wait = threshold_policy(probability, threshold)
    policy = evaluate_booking_policy(
        test["min_fare"].to_numpy(),
        test["future_min_fare"].to_numpy(),
        wait,
    )
    order = np.argsort(-probability, kind="stable")
    routes = flight_route_label(test)
    advice = np.where(wait, "wait", "book")
    ranked = pd.DataFrame(
        {
            "route": routes[order],
            "days_to_departure": test["days_to_departure"].to_numpy()[order],
            "min_fare": test["min_fare"].to_numpy()[order],
            "p_rise": probability[order],
            "advice": advice[order],
        }
    ).head(top_n)
    rise_share = attention_share_at_top(probability, cost, TOP_ATTENTION_FRACTION)
    soonest_share = attention_share_at_top(
        soonest_departure_priority(test), cost, TOP_ATTENTION_FRACTION
    )
    mean_saving = policy.mean_saving_vs_book_now
    return TriageReport(
        table=ranked,
        attention_top20_rise_prob=rise_share,
        attention_top20_soonest=soonest_share,
        attention_top20_random=TOP_ATTENTION_FRACTION,
        mean_saving_vs_book_now=mean_saving,
        policy_claims_savings=mean_saving > 0.0,
        n_test=len(test),
    )


def format_triage_summary(report: TriageReport) -> str:
    """Human-readable triage output for the CLI.

    Parameters
    ----------
    report : TriageReport
        Result of :func:`run_triage`.

    Returns
    -------
    str
    """
    lines = [
        f"Backburner triage — {report.n_test:,} test trips "
        f"(threshold p_rise >= {BOOK_NOW_THRESHOLD:.2f} → book now)",
        "",
        report.table.to_string(index=False, float_format=lambda x: f"{x:,.3f}"),
        "",
        "Attention curve (share of waiting cost in top 20%):",
        f"  rise-probability ranking: {report.attention_top20_rise_prob:.3f}",
        f"  soonest-departure baseline: {report.attention_top20_soonest:.3f}",
        f"  random 20% (expected): {report.attention_top20_random:.3f}",
    ]
    if report.policy_claims_savings:
        lines.append(
            f"Booking policy vs book-now: "
            f"${report.mean_saving_vs_book_now:+.2f} per trip (test)."
        )
    else:
        lines.append(
            "Booking policy: does not beat book-now on test "
            f"(mean ${report.mean_saving_vs_book_now:+.2f} per trip); "
            "ranking still guides what to look at first."
        )
    return "\n".join(lines)
