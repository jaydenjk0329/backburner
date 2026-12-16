"""Product evaluation for the fare-rise wait task."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backburner.datasets import load_wait_splits
from backburner.decisions import evaluate_booking_policy, threshold_policy
from backburner.evals.criteria import ShipDecision, decide_ship
from backburner.metrics import BootstrapResult, bootstrap_metric, roc_auc_score
from backburner.product.wait_protocol import (
    BOOK_NOW_THRESHOLD,
    TOP_ATTENTION_FRACTION,
    FareRiseBundle,
    attention_share_at_top,
    fit_fare_rise_logistic,
    soonest_departure_priority,
    waiting_cost,
)
from backburner.reporting import load_records

__all__ = [
    "FareRiseEvalReport",
    "evaluate_fare_rise_bundle",
    "format_eval_summary",
    "run_fare_rise_eval",
]


@dataclass(frozen=True)
class FareRiseEvalReport:
    """Structured fare-rise product evaluation on the test split.

    Attributes
    ----------
    roc_auc : float
        Test ROC AUC of rise probability.
    mean_saving_vs_book_now : float
        Dollars saved per trip at ``BOOK_NOW_THRESHOLD``.
    attention_top20_rise_prob : float
        Attention share for rise-probability ranking.
    attention_top20_soonest : float
        Attention share for soonest-departure baseline.
    attention_top20_random : float
        Expected random baseline (0.20).
    saving_interval : BootstrapResult
        Mean saving per search with a 95% trip bootstrap interval.
    ranking_difference : BootstrapResult
        Difference in top-fifth shares versus earliest departure with a
        paired 95% trip bootstrap interval.
    n_test : int
        Number of test searches. A trip may have several searches.
    threshold : float
        Book-now probability threshold (notebook 03).
    ship_decision : ShipDecision
        KEEP/KILL gates and product verdict.
    notebook_reference : dict[str, Any] | None
        Optional row from ``examples/results/03_wait_models.json``.
    """

    roc_auc: float
    mean_saving_vs_book_now: float
    attention_top20_rise_prob: float
    attention_top20_soonest: float
    attention_top20_random: float
    saving_interval: BootstrapResult
    ranking_difference: BootstrapResult
    n_test: int
    threshold: float
    ship_decision: ShipDecision
    notebook_reference: dict[str, Any] | None

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return asdict(self)


def _load_notebook_logistic_row(
    results_stem: str | None,
) -> dict[str, Any] | None:
    if results_stem is None:
        return None
    try:
        records = load_records(results_stem)
    except FileNotFoundError:
        # The source checkout includes results. An installed wheel may not.
        return None
    for record in records:
        if record.get("model") == "Logistic regression":
            return record
    return None


def run_fare_rise_eval(
    *,
    max_train_rows: int | None = 40_000,
    max_eval_rows: int | None = 15_000,
    random_state: int = 0,
    threshold: float = BOOK_NOW_THRESHOLD,
    results_stem: str | None = "03_wait_models",
) -> FareRiseEvalReport:
    """Fit logistic regression and score product kill criteria on test data.

    Parameters
    ----------
    max_train_rows, max_eval_rows : int or None
        Subsample caps for :func:`load_wait_splits`.
    random_state : int, default=0
        Subsample seed.
    threshold : float, default=0.38
        Book-now threshold on rise probability.
    results_stem : str or None, default="03_wait_models"
        Optional ``examples/results`` file for cross-checking notebook numbers.
        Pass ``None`` to skip loading reference JSON.

    Returns
    -------
    FareRiseEvalReport

    Raises
    ------
    ValueError
        If the wait table cannot be scored (for example empty test split).
    """
    splits = load_wait_splits(
        max_train_rows=max_train_rows,
        max_eval_rows=max_eval_rows,
        random_state=random_state,
    )
    if splits.test.empty:
        raise ValueError("Test split is empty; cannot run fare-rise eval.")
    bundle = fit_fare_rise_logistic(splits)
    return evaluate_fare_rise_bundle(
        bundle, threshold=threshold, results_stem=results_stem
    )


def evaluate_fare_rise_bundle(
    bundle: FareRiseBundle,
    *,
    threshold: float = BOOK_NOW_THRESHOLD,
    results_stem: str | None = "03_wait_models",
) -> FareRiseEvalReport:
    """Score fixed predictions using the protocol of notebooks 03 and 08.

    Parameters
    ----------
    bundle : FareRiseBundle
        Training-only fit and probabilities on the chronological split.
    threshold : float, default=0.38
        Frozen validation threshold used for the retrospective policy.
    results_stem : str or None, default="03_wait_models"
        Optional reference table included with a source checkout.

    Returns
    -------
    FareRiseEvalReport
        Test estimates, uncertainty intervals and decision criteria.
    """
    test = bundle.splits.test
    if test.empty:
        raise ValueError("Test split is empty.")
    probability = bundle.rise_probability["test"]
    roc = float(roc_auc_score(test["fare_rises"].to_numpy(), probability))
    cost = waiting_cost(test)
    soonest = soonest_departure_priority(test)
    rise_share = attention_share_at_top(probability, cost)
    soonest_share = attention_share_at_top(soonest, cost)
    wait = threshold_policy(probability, threshold)

    # Resample whole trips, including repeated searches. Compare both
    # rankings on the same rows in each draw.
    groups = (
        test["startingAirport"]
        + test["destinationAirport"]
        + test["flightDate"].astype(str)
    ).to_numpy()
    saving = bootstrap_metric(
        lambda current, pair: (
            evaluate_booking_policy(
                current, pair[:, 0], pair[:, 1].astype(bool)
            ).mean_saving_vs_book_now
        ),
        test["min_fare"].to_numpy(),
        np.column_stack([test["future_min_fare"].to_numpy(), wait]),
        groups=groups,
        n_resamples=300,
        random_state=0,
    )
    difference = bootstrap_metric(
        lambda costs, scores: (
            attention_share_at_top(scores[:, 0], costs)
            - attention_share_at_top(scores[:, 1], costs)
        ),
        cost,
        np.column_stack([probability, soonest]),
        groups=groups,
        n_resamples=300,
        random_state=0,
    )
    ship = decide_ship(
        saving_ci_low=saving.low,
        ranking_ci_low=difference.low,
        mean_saving_vs_book_now=saving.estimate,
        attention_top20_rise_prob=rise_share,
        attention_top20_soonest=soonest_share,
    )
    reference = _load_notebook_logistic_row(results_stem)
    return FareRiseEvalReport(
        roc_auc=roc,
        mean_saving_vs_book_now=saving.estimate,
        attention_top20_rise_prob=rise_share,
        attention_top20_soonest=soonest_share,
        attention_top20_random=TOP_ATTENTION_FRACTION,
        saving_interval=saving,
        ranking_difference=difference,
        n_test=len(test),
        threshold=threshold,
        ship_decision=ship,
        notebook_reference=reference,
    )


def format_eval_summary(report: FareRiseEvalReport) -> str:
    """Short human-readable summary for ``backburner eval``.

    Parameters
    ----------
    report : FareRiseEvalReport

    Returns
    -------
    str
    """
    ship = report.ship_decision
    header = (
        f"Fare-rise eval ({report.n_test:,} test searches, "
        f"threshold={report.threshold:.2f})"
    )
    lines = [
        header,
        f"  ROC AUC: {report.roc_auc:.4f}",
        f"  Mean saving vs booking now (USD): {report.saving_interval}",
        "  attention top 20%:",
        f"    rise probability: {report.attention_top20_rise_prob:.4f}",
        f"    soonest departure: {report.attention_top20_soonest:.4f}",
        f"    random expected: {report.attention_top20_random:.4f}",
        f"  Paired share difference vs earliest departure: {report.ranking_difference}",
        f"  Exploratory ranking: {ship.ranking} — {' '.join(ship.ranking_reasons)}",
        f"  Booking rule: {ship.policy} — {' '.join(ship.policy_reasons)}",
        f"  product verdict: {ship.product_verdict}",
    ]
    if report.notebook_reference is not None:
        ref = report.notebook_reference
        lines.append(
            f"  NB 03 ({ref['n_test']:,} searches): ROC AUC {ref['roc_auc']:.4f}, "
            f"mean saving (USD) {ref['mean_saving_vs_book_now']:+.4f}"
        )
    return "\n".join(lines)


def write_eval_json(report: FareRiseEvalReport, path: Path) -> None:
    """Persist :func:`run_fare_rise_eval` output as JSON.

    Parameters
    ----------
    report : FareRiseEvalReport
    path : pathlib.Path
        Destination file.
    """
    path.write_text(
        json.dumps(report.to_json_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
