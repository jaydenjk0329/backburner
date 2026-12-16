"""Tests for backburner.decisions (book-now-or-wait rules scored in dollars)."""

from __future__ import annotations

import numpy as np
import pytest

from backburner.decisions import (
    attention_curve,
    compare_booking_policies,
    evaluate_booking_policy,
    threshold_policy,
)

# Four trips: later fare is higher, lower, equal, lower.
NOW = np.array([100.0, 200.0, 300.0, 400.0])
LATER = np.array([150.0, 150.0, 300.0, 380.0])


def test_hand_computed_policy_outcome() -> None:
    wait = np.array([True, True, False, False])
    result = evaluate_booking_policy(NOW, LATER, wait)
    # Paid: 150, 150, 300, 400 -> mean 250. Book-now mean is 250 too.
    assert result.mean_price_paid == pytest.approx(250.0)
    assert result.mean_saving_vs_book_now == pytest.approx(0.0)
    assert result.share_waiting == pytest.approx(0.5)
    assert result.wait_win_rate == pytest.approx(0.5)  # won on trip 2 only
    # Best possible: 100, 150, 300, 380 -> regrets 50, 0, 0, 20 -> mean 17.5.
    assert result.mean_regret_vs_oracle == pytest.approx(17.5)
    assert result.n_trips == 4


def test_reference_policies_bracket_every_rule() -> None:
    rng = np.random.default_rng(0)
    now = rng.uniform(50, 500, size=200)
    later = now * rng.uniform(0.7, 1.4, size=200)
    table = compare_booking_policies(now, later, {"Coin flip": rng.random(200) < 0.5})
    assert list(table.index[:3]) == [
        "Always book now",
        "Always wait",
        "Perfect foresight",
    ]
    oracle = table.loc["Perfect foresight"]
    assert oracle["mean_regret_vs_oracle"] == pytest.approx(0.0)
    assert (table["mean_price_paid"] >= oracle["mean_price_paid"] - 1e-9).all()
    assert (table["mean_regret_vs_oracle"] >= -1e-12).all()
    assert table.loc["Always book now", "mean_saving_vs_book_now"] == 0.0
    assert table.loc["Always book now", "share_waiting"] == 0.0
    assert np.isnan(table.loc["Always book now", "wait_win_rate"])
    assert table.loc["Always wait", "mean_price_paid"] == pytest.approx(later.mean())
    # Saving and price paid are two views of the same number.
    np.testing.assert_allclose(
        table["mean_saving_vs_book_now"].to_numpy(float),
        now.mean() - table["mean_price_paid"].to_numpy(float),
    )


def test_unchanged_fare_is_not_a_win_and_oracle_does_not_wait_on_ties() -> None:
    table = compare_booking_policies(NOW, LATER, {})
    # Oracle waits only where LATER < NOW: trips 2 and 4.
    assert table.loc["Perfect foresight", "share_waiting"] == pytest.approx(0.5)
    always_wait = evaluate_booking_policy(NOW, LATER, np.ones(4, dtype=bool))
    assert always_wait.wait_win_rate == pytest.approx(0.5)


def test_threshold_policy_boundaries() -> None:
    p = np.array([0.0, 0.3, 0.5, 0.9, 1.0])
    np.testing.assert_array_equal(
        threshold_policy(p, 0.5), [True, True, False, False, False]
    )
    assert not threshold_policy(p, 0.0).any()  # never waits
    assert threshold_policy(p, 1.01).all()  # always waits
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        threshold_policy(np.array([0.2, 1.2]), 0.5)
    with pytest.raises(ValueError, match="1-dimensional"):
        threshold_policy(np.zeros((2, 2)), 0.5)


def test_accepts_zero_one_decisions_and_rejects_other_values() -> None:
    as_int = evaluate_booking_policy(NOW, LATER, np.array([1, 1, 0, 0]))
    as_bool = evaluate_booking_policy(NOW, LATER, np.array([True, True, False, False]))
    assert as_int == as_bool
    with pytest.raises(ValueError, match="only booleans"):
        evaluate_booking_policy(NOW, LATER, np.array([0.2, 0.9, 0.1, 0.4]))


@pytest.mark.parametrize(
    ("now", "later", "match"),
    [
        (np.array([]), np.array([]), "non-empty"),
        (NOW, LATER[:3], "same shape"),
        (np.array([100.0, -5.0]), np.array([90.0, 80.0]), "positive"),
        (np.array([100.0, np.nan]), np.array([90.0, 80.0]), "finite"),
    ],
)
def test_invalid_fares(now, later, match) -> None:
    with pytest.raises(ValueError, match=match):
        evaluate_booking_policy(now, later, np.zeros(len(now), dtype=bool))


def test_attention_curve_hand_computed() -> None:
    # Costs 10, 30, 0, 60 (total 100). Ranked by priority: items 3, 1, 0, 2.
    fraction, share = attention_curve([0.2, 0.7, 0.1, 0.9], [10.0, 30.0, 0.0, 60.0])
    np.testing.assert_allclose(fraction, [0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(share, [0.0, 0.6, 0.9, 1.0, 1.0])


def test_attention_curve_perfect_and_reversed_rankings() -> None:
    cost = np.array([5.0, 1.0, 3.0, 1.0])
    _, best = attention_curve(cost, cost)
    _, worst = attention_curve(-cost, cost)
    # Ranking by the cost itself dominates every other order at every depth.
    assert np.all(best >= worst - 1e-12)
    assert best[1] == pytest.approx(0.5) and worst[1] == pytest.approx(0.1)
    assert best[-1] == worst[-1] == pytest.approx(1.0)


def test_attention_curve_ties_keep_input_order_and_allow_negative_costs() -> None:
    # Equal priorities: the stable sort keeps input order. A negative cost
    # (waiting would have saved money) pushes the curve above 1.
    _, share = attention_curve([1.0, 1.0, 1.0], [8.0, 4.0, -2.0])
    np.testing.assert_allclose(share, [0.0, 0.8, 1.2, 1.0])


@pytest.mark.parametrize(
    ("priority", "cost", "match"),
    [
        ([], [], "non-empty"),
        ([1.0, 2.0], [1.0], "same shape"),
        ([1.0, np.nan], [1.0, 2.0], "finite"),
        ([1.0, 2.0], [1.0, -1.0], "must be positive"),
    ],
)
def test_attention_curve_invalid_inputs(priority, cost, match) -> None:
    with pytest.raises(ValueError, match=match):
        attention_curve(priority, cost)


def test_wrong_decision_length_and_reserved_names() -> None:
    with pytest.raises(ValueError, match="one decision per trip"):
        evaluate_booking_policy(NOW, LATER, np.array([True]))
    with pytest.raises(ValueError, match="reserved"):
        compare_booking_policies(NOW, LATER, {"Always wait": np.ones(4, dtype=bool)})


@pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
def test_threshold_policy_requires_a_finite_cutoff(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        threshold_policy([0.2, 0.8], threshold)
