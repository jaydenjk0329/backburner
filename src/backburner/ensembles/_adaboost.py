"""AdaBoost classification with the multiclass SAMME algorithm."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClassifierMixin
from backburner.trees._cart import encode_features
from backburner.trees._decision_tree import (
    DecisionTreeClassifier,
    check_sample_weight,
)
from backburner.validation import (
    check_array,
    check_classification_targets,
    check_is_fitted,
    check_n_features,
    check_random_state,
    check_scalar,
    check_X_y,
)

__all__ = ["AdaBoostClassifier"]

# After a round's reweighting the previous learner sits exactly at chance, so
# a learner that cannot improve on it has error 1 - 1/K only up to rounding.
# Errors within this distance of chance are treated as chance; the vote such
# a learner would receive is below 1e-9 and could not change a prediction.
_CHANCE_ATOL = 1e-10


class AdaBoostClassifier(BaseEstimator, ClassifierMixin):
    r"""AdaBoost with the SAMME algorithm over depth-limited decision trees.

    SAMME (Zhu, Zou, Rosset and Hastie, 2009) extends AdaBoost to
    :math:`K` classes. Starting from weights :math:`w_i = 1/n`, round
    :math:`m` does the following.

    1. Fit a weak learner :math:`h_m` to the training data with weights
       :math:`w`.
    2. Compute its weighted error

       .. math:: \varepsilon_m = \frac{\sum_i w_i [h_m(x_i) \ne y_i]}{\sum_i w_i}.

    3. Compute its vote

       .. math::

           \alpha_m = \eta \Bigl( \log\frac{1 - \varepsilon_m}{\varepsilon_m}
                      + \log(K - 1) \Bigr),

       where :math:`\eta` is ``learning_rate``. The :math:`\log(K-1)` term
       makes :math:`\alpha_m > 0` whenever the learner beats random guessing
       (:math:`\varepsilon_m < 1 - 1/K`); for :math:`K = 2` it vanishes and
       the method is the original AdaBoost.
    4. Up-weight the mistakes,
       :math:`w_i \leftarrow w_i \exp(\alpha_m [h_m(x_i) \ne y_i])`, and
       renormalize so the weights sum to 1.

    The ensemble predicts
    :math:`\arg\max_k \sum_m \alpha_m [h_m(x) = k]`.

    Boosting stops early in two cases. If :math:`\varepsilon_m = 0` the
    learner is perfect: it is kept with :math:`\alpha_m = 1` and no further
    rounds are run, because the weights would no longer change. If
    :math:`\varepsilon_m \ge 1 - 1/K` (up to an absolute tolerance of
    ``1e-10`` for rounding) the learner is no better than chance: it is
    discarded and boosting stops (it is an error if this happens in the
    first round).

    Parameters
    ----------
    n_estimators : int, default=50
        Maximum number of boosting rounds.
    learning_rate : float, default=1.0
        Shrinkage :math:`\eta` applied to every vote.
    max_depth : int, default=1
        Depth of each weak learner (1 is a decision stump).
    random_state : int, numpy.random.Generator or None, default=None
        Accepted for API consistency. The weak learners search every feature
        and reweight (rather than resample) the data, so fitting is
        deterministic.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The fitted weak learners that were kept.
    estimator_weights_ : ndarray of shape (len(estimators_),)
        Votes :math:`\alpha_m`.
    estimator_errors_ : ndarray of shape (len(estimators_),)
        Weighted errors :math:`\varepsilon_m`.
    classes_ : ndarray of shape (n_classes,)
        Sorted unique class labels.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        max_depth: int = 1,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def _validate_params(self) -> None:
        check_scalar(self.n_estimators, "n_estimators", target_type=int, min_val=1)
        check_scalar(
            self.learning_rate,
            "learning_rate",
            target_type=float,
            min_val=0.0,
            include_min=False,
        )
        check_scalar(self.max_depth, "max_depth", target_type=int, min_val=1)

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Run the boosting rounds.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels; at least two distinct classes are required.
        sample_weight : array-like of shape (n_samples,), optional
            Initial weights (uniform when omitted). They are normalized to
            sum to 1.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter, the data, or the weights are invalid, if
            ``y`` has a single class, or if the first weak learner is no
            better than random guessing.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        weights = check_sample_weight(sample_weight, X_arr.shape[0])
        classes, y_encoded = check_classification_targets(y_arr)
        n_classes = classes.shape[0]
        if n_classes < 2:
            raise ValueError(
                "AdaBoostClassifier needs at least 2 classes; y has only "
                f"{classes[0]!r}."
            )
        rng = check_random_state(self.random_state)
        weights = weights / weights.sum()
        # Rank-encode the features once; every round reuses the encoding.
        features = encode_features(X_arr)

        estimators: list[DecisionTreeClassifier] = []
        alphas: list[float] = []
        errors: list[float] = []
        for _ in range(self.n_estimators):
            learner = DecisionTreeClassifier(max_depth=self.max_depth)
            learner._fit_encoded(features, y_encoded, classes, weights, rng)
            predicted = np.argmax(learner.value_[learner._apply(X_arr)], axis=1)
            incorrect = predicted != y_encoded
            error = float(np.sum(weights[incorrect]) / np.sum(weights))

            if error <= 0.0:
                estimators.append(learner)
                alphas.append(1.0)
                errors.append(0.0)
                break
            if error >= 1.0 - 1.0 / n_classes - _CHANCE_ATOL:
                if not estimators:
                    raise ValueError(
                        "The first weak learner is no better than random "
                        f"guessing (weighted error {error:.3f} >= "
                        f"{1.0 - 1.0 / n_classes:.3f}); boosting cannot start. "
                        "Try a larger max_depth."
                    )
                break

            alpha = self.learning_rate * (
                np.log((1.0 - error) / error) + np.log(n_classes - 1.0)
            )
            estimators.append(learner)
            alphas.append(float(alpha))
            errors.append(error)
            weights = weights * np.exp(alpha * incorrect)
            weights = weights / weights.sum()

        self.estimators_ = estimators
        self.estimator_weights_ = np.asarray(alphas)
        self.estimator_errors_ = np.asarray(errors)
        self.classes_ = classes
        self.n_features_in_ = X_arr.shape[1]
        return self

    def _check_predict_input(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, ["estimators_", "estimator_weights_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return X_arr

    def _staged_votes(self, X: NDArray[np.float64]) -> Iterator[NDArray[np.float64]]:
        """Yield the cumulative vote matrix after each round.

        Entry ``[i, k]`` is the sum of ``alpha_m`` over the learners so far
        that predict class ``k`` for sample ``i``. The same array is updated
        in place between yields.
        """
        votes = np.zeros((X.shape[0], self.classes_.shape[0]))
        rows = np.arange(X.shape[0])
        for learner, alpha in zip(
            self.estimators_, self.estimator_weights_, strict=True
        ):
            predicted = np.argmax(learner.value_[learner._apply(X)], axis=1)
            votes[rows, predicted] += alpha
            yield votes

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        r"""Return the normalized, symmetrically coded ensemble score.

        With :math:`V_k(x) = \sum_m \alpha_m [h_m(x) = k]` and
        :math:`A = \sum_m \alpha_m`, the score of class :math:`k` is

        .. math::

            f_k(x) = \frac{1}{A} \Bigl( V_k(x) - \frac{A - V_k(x)}{K - 1} \Bigr),

        i.e. each learner contributes :math:`+\alpha_m` to the class it
        predicts and :math:`-\alpha_m / (K - 1)` to every other class, as in
        the SAMME paper. Scores lie in :math:`[-1/(K-1), 1]` and sum to zero
        across classes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Scores with columns in ``classes_`` order (two columns for a
            binary problem, the second being the negative of the first).

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        X_arr = self._check_predict_input(X)
        votes = np.zeros((X_arr.shape[0], self.classes_.shape[0]))
        for votes in self._staged_votes(X_arr):  # noqa: B007
            pass
        total = self.estimator_weights_.sum()
        n_classes = self.classes_.shape[0]
        return (votes - (total - votes) / (n_classes - 1)) / total

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        r"""Return class probabilities derived from the decision function.

        Following equation (15) of the SAMME paper,

        .. math:: \hat p_k(x) = \mathrm{softmax}_k\bigl( f(x) / (K - 1) \bigr).

        These are a monotone transformation of the votes, not calibrated
        probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities with columns in ``classes_`` order; rows sum to 1.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        scores = self.decision_function(X) / (self.classes_.shape[0] - 1)
        scores -= scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the class with the largest total vote.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels from ``classes_``. Ties go to the first class in
            ``classes_`` order.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray]:
        """Yield the ensemble prediction after each boosting round.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Yields
        ------
        ndarray of shape (n_samples,)
            Prediction using the first ``m`` learners, for
            ``m = 1, ..., len(estimators_)``. The last one equals
            ``predict(X)``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        X_arr = self._check_predict_input(X)
        for votes in self._staged_votes(X_arr):
            yield self.classes_[np.argmax(votes, axis=1)]
