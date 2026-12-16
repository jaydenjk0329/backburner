"""Tests for product evaluation and ship criteria."""

from __future__ import annotations

import pytest

from backburner.evals import (
    RANKING_KEEP_MARGIN_VS_SOONEST,
    decide_ship,
    run_fare_rise_eval,
)
from backburner.evals.criteria import RANDOM_ATTENTION_BASELINE


def test_decide_ship_kills_policy_when_book_now_wins() -> None:
    ship = decide_ship(
        mean_saving_vs_book_now=-0.1,
        attention_top20_rise_prob=0.55,
        attention_top20_soonest=0.50,
    )
    assert ship.policy == "KILL"
    assert "book-now" in ship.policy_reasons[0]
    assert ship.ranking == "KEEP"
    assert ship.product_verdict == "RANKING_USEFUL_POLICY_NOT_USEFUL"
    assert ship.ranking_useful


def test_decide_ship_keeps_ranking_when_beats_soonest_margin() -> None:
    soonest = 0.40
    rise = soonest + RANKING_KEEP_MARGIN_VS_SOONEST
    ship = decide_ship(
        mean_saving_vs_book_now=0.0,
        attention_top20_rise_prob=rise,
        attention_top20_soonest=soonest,
    )
    assert ship.ranking == "KEEP"


def test_ranking_above_random_still_has_to_clear_departure_baseline() -> None:
    ship = decide_ship(
        mean_saving_vs_book_now=-1.0,
        attention_top20_rise_prob=RANDOM_ATTENTION_BASELINE + 0.01,
        attention_top20_soonest=RANDOM_ATTENTION_BASELINE + 0.02,
    )
    assert ship.ranking == "KILL"
    assert ship.policy == "KILL"


def test_decide_ship_kills_ranking_when_below_baselines() -> None:
    ship = decide_ship(
        mean_saving_vs_book_now=-1.0,
        attention_top20_rise_prob=0.201,
        attention_top20_soonest=0.30,
    )
    assert ship.ranking == "KILL"
    assert not ship.ranking_useful


def test_run_fare_rise_eval_returns_required_keys() -> None:
    report = run_fare_rise_eval(max_train_rows=500, max_eval_rows=200)
    payload = report.to_json_dict()
    for key in (
        "roc_auc",
        "mean_saving_vs_book_now",
        "attention_top20_rise_prob",
        "attention_top20_soonest",
        "attention_top20_random",
        "ship_decision",
        "n_test",
        "threshold",
    ):
        assert key in payload
    ship = payload["ship_decision"]
    assert ship["ranking"] in {"KEEP", "KILL"}
    assert ship["policy"] in {"KEEP", "KILL"}
    assert "product_verdict" in ship
    assert 0.0 <= payload["roc_auc"] <= 1.0


def test_run_fare_rise_eval_empty_test_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        run_fare_rise_eval(max_train_rows=0, max_eval_rows=0)


@pytest.mark.parametrize(
    ("mean", "low", "verdict"),
    [
        (0, 0, "KILL"),
        (1, None, "KILL"),
        (1, -0.1, "KILL"),
        (1, 0, "KILL"),
        (1, 0.25, "KEEP"),
    ],
)
def test_savings_require_positive_lower_bound(mean, low, verdict) -> None:
    ship = decide_ship(
        mean_saving_vs_book_now=mean,
        saving_ci_low=low,
        attention_top20_rise_prob=0.15,
        attention_top20_soonest=0.10,
    )
    assert ship.ranking == "KILL"
    assert ship.policy == verdict


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -float("inf")])
def test_nonfinite_claims_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        decide_ship(
            mean_saving_vs_book_now=value,
            attention_top20_rise_prob=0.5,
            attention_top20_soonest=0.25,
        )


def test_default_report_reproduces_notebook_results() -> None:
    from backburner.reporting import load_records

    report = run_fare_rise_eval()
    ref = report.notebook_reference
    assert ref is not None
    assert report.roc_auc == pytest.approx(ref["roc_auc"])
    assert report.threshold == ref["threshold"]
    assert report.saving_interval.estimate == pytest.approx(
        ref["mean_saving_vs_book_now"]
    )
    assert report.saving_interval.low < 0 < report.saving_interval.high
    margin = next(
        row
        for row in load_records("08_backlog")
        if row["task"] == "flight ranking difference"
    )
    assert report.ranking_difference.estimate == pytest.approx(margin["value"])
    assert report.ranking_difference.low == pytest.approx(margin["ci_low"])
    assert report.ranking_difference.high == pytest.approx(margin["ci_high"])
    assert report.ship_decision.policy == "KILL"
    assert "unproven" in " ".join(report.ship_decision.ranking_reasons)


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan")])
def test_attention_fraction_must_be_a_probability(fraction: float) -> None:
    import numpy as np

    from backburner.product import attention_share_at_top

    with pytest.raises(ValueError, match="top_fraction"):
        attention_share_at_top(np.array([1.0, 0.0]), np.array([2.0, 3.0]), fraction)
