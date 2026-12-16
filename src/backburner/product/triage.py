"""Run the Backburner triage view on held-out test trips."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backburner.datasets import load_wait_splits
from backburner.evals.fare_rise import FareRiseEvalReport, evaluate_fare_rise_bundle
from backburner.product.wait_protocol import (
    BOOK_NOW_THRESHOLD,
    FareRiseBundle,
    fit_fare_rise_logistic,
    flight_route_label,
)
from backburner.validation import check_scalar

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
        True only when the mean saving and lower interval bound are positive.
    n_test : int
        Number of test searches scored.
    evaluation : FareRiseEvalReport
        Frozen comparisons and grouped bootstrap intervals.
    """

    table: pd.DataFrame
    attention_top20_rise_prob: float
    attention_top20_soonest: float
    attention_top20_random: float
    mean_saving_vs_book_now: float
    policy_claims_savings: bool
    n_test: int
    evaluation: FareRiseEvalReport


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
    check_scalar(top_n, "top_n", target_type=int, min_val=1)
    splits = load_wait_splits(
        max_train_rows=max_train_rows,
        max_eval_rows=max_eval_rows,
        random_state=random_state,
    )
    bundle = fit_fare_rise_logistic(splits)
    evaluation = evaluate_fare_rise_bundle(
        bundle, threshold=threshold, results_stem=None
    )
    return _triage_from_bundle(bundle, top_n=top_n, evaluation=evaluation)


def _triage_from_bundle(
    bundle: FareRiseBundle,
    *,
    top_n: int,
    evaluation: FareRiseEvalReport,
) -> TriageReport:
    test = bundle.splits.test
    probability = bundle.rise_probability["test"]
    check_scalar(top_n, "top_n", target_type=int, min_val=1)
    order = np.argsort(-probability, kind="stable")[:top_n]
    routes = flight_route_label(test)
    ranked = pd.DataFrame(
        {
            "route": routes[order],
            "days_to_departure": test["days_to_departure"].to_numpy()[order],
            "min_fare": test["min_fare"].to_numpy()[order],
            "p_rise": probability[order],
            "flight_date": test["flightDate"].dt.strftime("%Y-%m-%d").to_numpy()[order],
            "search_date": test["searchDate"].dt.strftime("%Y-%m-%d").to_numpy()[order],
        }
    )
    return TriageReport(
        table=ranked,
        attention_top20_rise_prob=evaluation.attention_top20_rise_prob,
        attention_top20_soonest=evaluation.attention_top20_soonest,
        attention_top20_random=evaluation.attention_top20_random,
        mean_saving_vs_book_now=evaluation.mean_saving_vs_book_now,
        policy_claims_savings=evaluation.ship_decision.policy == "KEEP",
        n_test=len(test),
        evaluation=evaluation,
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
        f"Backburner — {report.n_test:,} historical searches ranked for review",
        "",
        report.table.to_string(index=False, float_format=lambda x: f"{x:,.3f}"),
        "",
        "Attention curve (share of waiting cost in top 20%):",
        f"  rise-probability ranking: {report.attention_top20_rise_prob:.3f}",
        f"  soonest-departure baseline: {report.attention_top20_soonest:.3f}",
        f"  random 20% (expected): {report.attention_top20_random:.3f}",
    ]
    lines.extend(
        [
            f"  Paired share difference: {report.evaluation.ranking_difference}",
            f"  Mean saving vs booking now (USD): {report.evaluation.saving_interval}",
            *report.evaluation.ship_decision.ranking_reasons,
            *report.evaluation.ship_decision.policy_reasons,
        ]
    )
    return "\n".join(lines)
