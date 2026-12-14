"""Tests for backburner.metrics classification metrics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import calibration as sk_calibration
from sklearn import metrics as sk

from backburner.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score,
    calibration_curve,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Worked example used by several tests.
#   y_true = 1 1 1 1 0 0 0 0 0 0
#   y_pred = 1 1 1 0 1 0 0 0 0 0   ->  TP=3, FN=1, FP=1, TN=5
HAND_TRUE = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
HAND_PRED = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])


@pytest.fixture
def binary() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Imbalanced labels, informative noisy scores, thresholded predictions."""
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.3).astype(int)
    prob = np.clip(
        0.3 + 0.35 * (2 * y - 1) * rng.random(500) + 0.2 * rng.normal(size=500), 0, 1
    )
    return y, prob, (prob >= 0.4).astype(int)


@pytest.fixture
def multiclass() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    y = rng.choice(4, size=400, p=[0.5, 0.25, 0.15, 0.1])
    logits = rng.normal(size=(400, 4))
    logits[np.arange(400), y] += 1.5
    prob = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return y, prob, prob.argmax(axis=1)


# --------------------------------------------------------------------------
# Confusion matrix, precision, recall, F1
# --------------------------------------------------------------------------


def test_confusion_matrix_by_hand() -> None:
    matrix = confusion_matrix(HAND_TRUE, HAND_PRED)
    assert matrix.tolist() == [[5, 1], [1, 3]]
    assert matrix.dtype == np.int64
    assert matrix.sum() == 10
    assert np.trace(matrix) / matrix.sum() == accuracy_score(HAND_TRUE, HAND_PRED)


def test_precision_recall_f1_by_hand() -> None:
    assert precision_score(HAND_TRUE, HAND_PRED) == pytest.approx(3 / 4)
    assert recall_score(HAND_TRUE, HAND_PRED) == pytest.approx(3 / 4)
    assert f1_score(HAND_TRUE, HAND_PRED) == pytest.approx(3 / 4)
    # Treating 0 as the positive class: TP=5, FP=1, FN=1.
    assert precision_score(HAND_TRUE, HAND_PRED, pos_label=0) == pytest.approx(5 / 6)
    assert recall_score(HAND_TRUE, HAND_PRED, pos_label=0) == pytest.approx(5 / 6)
    # Macro = unweighted mean of the two one-vs-rest scores.
    macro = (3 / 4 + 5 / 6) / 2
    assert precision_score(HAND_TRUE, HAND_PRED, average="macro") == pytest.approx(
        macro
    )
    assert f1_score(HAND_TRUE, HAND_PRED, average="macro") == pytest.approx(macro)


def test_f1_is_harmonic_mean_when_precision_and_recall_differ() -> None:
    y_true = np.array([1, 1, 1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 0, 0, 0])  # P = 1, R = 1/4
    assert precision_score(y_true, y_pred) == 1.0
    assert recall_score(y_true, y_pred) == 0.25
    assert f1_score(y_true, y_pred) == pytest.approx(2 * 1 * 0.25 / 1.25)


def test_confusion_matrix_matches_sklearn(binary, multiclass) -> None:
    for y, _, pred in (binary, multiclass):
        np.testing.assert_array_equal(
            confusion_matrix(y, pred), sk.confusion_matrix(y, pred)
        )
    y, _, pred = multiclass
    order = [3, 0, 2]
    np.testing.assert_array_equal(
        confusion_matrix(y, pred, labels=order),
        sk.confusion_matrix(y, pred, labels=order),
    )
    # A label that never occurs still gets a row and a column.
    np.testing.assert_array_equal(
        confusion_matrix(y, pred, labels=[0, 1, 2, 3, 9]),
        sk.confusion_matrix(y, pred, labels=[0, 1, 2, 3, 9]),
    )


def test_confusion_matrix_with_string_labels() -> None:
    y_true = np.array(["late", "early", "late", "on_time", "early"])
    y_pred = np.array(["late", "late", "early", "on_time", "early"])
    np.testing.assert_array_equal(
        confusion_matrix(y_true, y_pred), sk.confusion_matrix(y_true, y_pred)
    )
    assert precision_score(y_true == "late", y_pred == "late", pos_label=True) == 0.5
    assert f1_score(y_true, y_pred, average="macro") == pytest.approx(
        sk.f1_score(y_true, y_pred, average="macro")
    )


@pytest.mark.parametrize(
    ("ours", "ref"),
    [
        (precision_score, sk.precision_score),
        (recall_score, sk.recall_score),
        (f1_score, sk.f1_score),
    ],
)
def test_precision_recall_f1_match_sklearn(binary, multiclass, ours, ref) -> None:
    y, _, pred = binary
    assert ours(y, pred) == pytest.approx(ref(y, pred))
    assert ours(y, pred, pos_label=0) == pytest.approx(ref(y, pred, pos_label=0))
    assert ours(y, pred, average="macro") == pytest.approx(
        ref(y, pred, average="macro")
    )
    ym, _, predm = multiclass
    assert ours(ym, predm, average="macro") == pytest.approx(
        ref(ym, predm, average="macro")
    )
    # A class that is never predicted has undefined precision -> zero_division.
    never = np.where(predm == 3, 0, predm)
    for value in (0.0, 1.0):
        assert ours(ym, never, average="macro", zero_division=value) == pytest.approx(
            ref(ym, never, average="macro", zero_division=value)
        )


def test_zero_division_cases() -> None:
    y_true = np.array([0, 0, 1, 1])
    nothing_predicted = np.zeros(4, dtype=int)
    assert precision_score(y_true, nothing_predicted) == 0.0
    assert precision_score(y_true, nothing_predicted, zero_division=1.0) == 1.0
    assert recall_score(y_true, nothing_predicted) == 0.0
    # No positives anywhere: every count is zero.
    all_negative = np.zeros(4, dtype=int)
    assert recall_score(all_negative, all_negative) == 0.0
    assert f1_score(all_negative, all_negative, zero_division=1.0) == 1.0


# --------------------------------------------------------------------------
# Log-loss, Brier score
# --------------------------------------------------------------------------


def test_log_loss_and_brier_by_hand() -> None:
    y = np.array([1, 0, 1])
    p = np.array([0.8, 0.1, 0.5])
    expected = -(np.log(0.8) + np.log(0.9) + np.log(0.5)) / 3
    assert log_loss(y, p) == pytest.approx(expected)
    assert log_loss(y, np.column_stack([1 - p, p])) == pytest.approx(expected)
    assert brier_score(y, p) == pytest.approx((0.04 + 0.01 + 0.25) / 3)
    # Uninformative forecasts: log(2) and 1/4.
    half = np.full(3, 0.5)
    assert log_loss(y, half) == pytest.approx(np.log(2.0))
    assert brier_score(y, half) == pytest.approx(0.25)


def test_log_loss_matches_sklearn(binary, multiclass) -> None:
    y, prob, _ = binary
    assert log_loss(y, prob) == pytest.approx(sk.log_loss(y, prob))
    ym, probm, _ = multiclass
    assert log_loss(ym, probm) == pytest.approx(sk.log_loss(ym, probm))
    # A subset missing class 3 needs the full label list.
    subset = ym != 3
    assert log_loss(ym[subset], probm[subset], labels=[0, 1, 2, 3]) == pytest.approx(
        sk.log_loss(ym[subset], probm[subset], labels=[0, 1, 2, 3])
    )
    names = np.array(["a", "b", "c", "d"])
    assert log_loss(names[ym], probm) == pytest.approx(sk.log_loss(names[ym], probm))


def test_log_loss_is_finite_for_confident_mistakes() -> None:
    value = log_loss(np.array([1, 0]), np.array([0.0, 1.0]))
    assert np.isfinite(value)
    assert value == pytest.approx(-np.log(np.finfo(float).eps))
    assert log_loss(np.array([1, 0]), np.array([1.0, 0.0])) == pytest.approx(
        0.0, abs=1e-12
    )


def test_brier_score_matches_sklearn(binary) -> None:
    y, prob, _ = binary
    assert brier_score(y, prob) == pytest.approx(sk.brier_score_loss(y, prob))
    assert brier_score(y, 1 - prob, pos_label=0) == pytest.approx(
        sk.brier_score_loss(y, 1 - prob, pos_label=0)
    )
    names = np.array(["no", "yes"])[y]
    assert brier_score(names, prob) == pytest.approx(
        sk.brier_score_loss(names, prob, pos_label="yes")
    )


# --------------------------------------------------------------------------
# ROC and precision-recall
# --------------------------------------------------------------------------


def test_roc_curve_by_hand() -> None:
    # Sorted by score: 0.9(+) 0.8(-) 0.7(+) 0.3(-): P = N = 2.
    y = np.array([0, 1, 0, 1])
    score = np.array([0.3, 0.9, 0.8, 0.7])
    fpr, tpr, thresholds = roc_curve(y, score)
    assert fpr.tolist() == [0.0, 0.0, 0.5, 0.5, 1.0]
    assert tpr.tolist() == [0.0, 0.5, 0.5, 1.0, 1.0]
    assert thresholds.tolist() == [np.inf, 0.9, 0.8, 0.7, 0.3]
    # Of the 4 (positive, negative) pairs, 3 are ranked correctly.
    assert roc_auc_score(y, score) == pytest.approx(0.75)


def test_precision_recall_curve_by_hand() -> None:
    y = np.array([0, 1, 0, 1])
    score = np.array([0.3, 0.9, 0.8, 0.7])
    precision, recall, thresholds = precision_recall_curve(y, score)
    assert thresholds.tolist() == [0.3, 0.7, 0.8, 0.9]
    assert precision == pytest.approx([2 / 4, 2 / 3, 1 / 2, 1.0, 1.0])
    assert recall.tolist() == [1.0, 1.0, 0.5, 0.5, 0.0]
    # AP = 0.5 * 1 (first positive at rank 1) + 0.5 * 2/3 (second at rank 3).
    assert average_precision_score(y, score) == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_perfect_random_and_inverted_rankings() -> None:
    y = np.array([0, 0, 1, 1])
    assert roc_auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert average_precision_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    # A constant score is one big tie: AUC 1/2, AP = share of positives.
    assert roc_auc_score(y, np.full(4, 0.5)) == 0.5
    assert average_precision_score(y, np.full(4, 0.5)) == 0.5


@pytest.mark.parametrize("ties", [False, True])
def test_ranking_metrics_match_sklearn(binary, ties) -> None:
    y, prob, _ = binary
    score = np.round(prob, 1) if ties else prob

    fpr, tpr, thresholds = roc_curve(y, score)
    ref_fpr, ref_tpr, ref_thresholds = sk.roc_curve(y, score, drop_intermediate=False)
    np.testing.assert_allclose(fpr, ref_fpr)
    np.testing.assert_allclose(tpr, ref_tpr)
    np.testing.assert_allclose(thresholds, ref_thresholds)
    assert roc_auc_score(y, score) == pytest.approx(sk.roc_auc_score(y, score))

    precision, recall, pr_thresholds = precision_recall_curve(y, score)
    ref_p, ref_r, ref_t = sk.precision_recall_curve(y, score)
    np.testing.assert_allclose(precision, ref_p)
    np.testing.assert_allclose(recall, ref_r)
    np.testing.assert_allclose(pr_thresholds, ref_t)
    assert average_precision_score(y, score) == pytest.approx(
        sk.average_precision_score(y, score)
    )


def test_auc_equals_pairwise_ranking_probability(binary) -> None:
    y, prob, _ = binary
    score = np.round(prob, 1)
    pos, neg = score[y == 1], score[y == 0]
    wins = (pos[:, None] > neg[None, :]).mean()
    draws = (pos[:, None] == neg[None, :]).mean()
    assert roc_auc_score(y, score) == pytest.approx(wins + 0.5 * draws)


def test_ranking_metrics_accept_decision_values_and_pos_label(binary) -> None:
    y, prob, _ = binary
    logit = np.log(np.clip(prob, 1e-6, 1 - 1e-6) / (1 - np.clip(prob, 1e-6, 1 - 1e-6)))
    assert roc_auc_score(y, logit) == pytest.approx(sk.roc_auc_score(y, logit))
    names = np.array(["on_time", "late"])[y]
    # Default positive class is the larger label ("on_time"), i.e. y == 0.
    assert roc_auc_score(names, -logit) == pytest.approx(sk.roc_auc_score(y, logit))
    assert roc_auc_score(names, logit, pos_label="late") == pytest.approx(
        sk.roc_auc_score(y, logit)
    )
    assert average_precision_score(names, logit, pos_label="late") == pytest.approx(
        sk.average_precision_score(y, logit)
    )


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def test_calibration_curve_by_hand() -> None:
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.8, 0.9])
    prob_true, prob_pred = calibration_curve(y, p, n_bins=2)
    # Bin [0, 0.5]: 1 of 3 positive, mean 0.2. Bin (0.5, 1]: 2 of 3, mean 0.7667.
    assert prob_true == pytest.approx([1 / 3, 2 / 3])
    assert prob_pred == pytest.approx([0.2, 2.3 / 3])
    # Empty bins are dropped.
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10)
    assert len(prob_true) == len(prob_pred) == 6


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("n_bins", [1, 5, 10])
def test_calibration_curve_matches_sklearn(binary, strategy, n_bins) -> None:
    y, prob, _ = binary
    prob_true, prob_pred = calibration_curve(y, prob, n_bins=n_bins, strategy=strategy)
    ref_true, ref_pred = sk_calibration.calibration_curve(
        y, prob, n_bins=n_bins, strategy=strategy
    )
    np.testing.assert_allclose(prob_true, ref_true)
    np.testing.assert_allclose(prob_pred, ref_pred)


def test_calibrated_forecasts_lie_on_the_diagonal() -> None:
    rng = np.random.default_rng(3)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10)
    np.testing.assert_allclose(prob_true, prob_pred, atol=0.01)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    [
        confusion_matrix,
        precision_score,
        recall_score,
        f1_score,
        brier_score,
        roc_curve,
        roc_auc_score,
        precision_recall_curve,
        average_precision_score,
        calibration_curve,
        log_loss,
    ],
)
def test_shape_errors(metric) -> None:
    with pytest.raises(ValueError):
        metric(np.array([0, 1, 1]), np.array([0.2, 0.7]))
    with pytest.raises(ValueError):
        metric(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        metric(np.array([[0, 1]]), np.array([[0.2, 0.7]]))


def test_binary_average_rejects_multiclass(multiclass) -> None:
    y, _, pred = multiclass
    with pytest.raises(ValueError, match="average='macro'"):
        f1_score(y, pred)
    with pytest.raises(ValueError, match="average must be"):
        f1_score(y, pred, average="weighted")
    with pytest.raises(ValueError, match="pos_label"):
        precision_score(np.array([0, 1]), np.array([1, 0]), pos_label=2)


def test_confusion_matrix_label_errors() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        confusion_matrix([0, 1], [0, 1], labels=[0, 0, 1])
    with pytest.raises(ValueError, match="non-empty"):
        confusion_matrix([0, 1], [0, 1], labels=[])


def test_probability_and_binary_errors() -> None:
    y = np.array([0, 1, 1])
    for metric in (brier_score, calibration_curve, log_loss):
        with pytest.raises(ValueError, match="probabilities"):
            metric(y, np.array([0.2, 1.2, 0.5]))
    with pytest.raises(ValueError, match="NaN"):
        roc_auc_score(y, np.array([0.2, np.nan, 0.5]))
    for metric in (brier_score, roc_auc_score, average_precision_score):
        with pytest.raises(ValueError, match="binary"):
            metric(np.array([0, 1, 2]), np.array([0.2, 0.3, 0.5]))
    with pytest.raises(ValueError, match="ambiguous"):
        brier_score(np.array(["a", "a"]), np.array([0.2, 0.3]))
    with pytest.raises(ValueError, match="column"):
        log_loss(np.array([0, 1, 2]), np.array([0.2, 0.3, 0.5]))
    with pytest.raises(ValueError, match="not in labels"):
        log_loss(np.array([0, 5]), np.array([0.2, 0.3]), labels=[0, 1])


def test_single_class_ranking_errors() -> None:
    score = np.array([0.1, 0.4, 0.8])
    with pytest.raises(ValueError, match="positive and one negative"):
        roc_auc_score(np.ones(3, dtype=int), score)
    with pytest.raises(ValueError, match="positive and one negative"):
        roc_curve(np.zeros(3, dtype=int), score)
    with pytest.raises(ValueError, match="at least one positive"):
        average_precision_score(np.zeros(3, dtype=int), score)


def test_calibration_parameter_errors() -> None:
    y, p = np.array([0, 1]), np.array([0.2, 0.7])
    with pytest.raises(ValueError, match="n_bins"):
        calibration_curve(y, p, n_bins=0)
    with pytest.raises(ValueError, match="n_bins"):
        calibration_curve(y, p, n_bins=2.5)
    with pytest.raises(ValueError, match="strategy"):
        calibration_curve(y, p, strategy="kmeans")
