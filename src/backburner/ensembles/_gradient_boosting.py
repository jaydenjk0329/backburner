"""Gradient-boosted regression trees for squared loss and binary log-loss."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClassifierMixin, RegressorMixin
from backburner.trees._cart import TREE_LEAF, encode_features
from backburner.trees._decision_tree import (
    DecisionTreeRegressor,
    resolve_max_features,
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

__all__ = ["GradientBoostingClassifier", "GradientBoostingRegressor"]


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic function ``1 / (1 + exp(-z))``."""
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


class _BaseGradientBoosting(BaseEstimator):
    """Stagewise additive fitting shared by the regressor and classifier."""

    n_estimators: int
    learning_rate: float
    max_depth: int
    min_samples_split: int
    min_samples_leaf: int
    subsample: float
    max_features: int | float | str | None
    random_state: int | np.random.Generator | None

    def _validate_params(self) -> None:
        check_scalar(self.n_estimators, "n_estimators", target_type=int, min_val=1)
        check_scalar(
            self.learning_rate,
            "learning_rate",
            target_type=float,
            min_val=0.0,
            include_min=False,
        )
        check_scalar(
            self.subsample,
            "subsample",
            target_type=float,
            min_val=0.0,
            max_val=1.0,
            include_min=False,
        )
        self._make_tree()._validate_params()

    def _make_tree(self) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
        )

    def _negative_gradient(
        self, y: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    def _loss(self, y: NDArray[np.float64], raw: NDArray[np.float64]) -> float:
        raise NotImplementedError

    def _update_leaves(
        self,
        tree: DecisionTreeRegressor,
        leaves: NDArray[np.intp],
        y: NDArray[np.float64],
        raw: NDArray[np.float64],
    ) -> None:
        """Replace leaf values by the loss-specific optimal step (if needed)."""

    def _boost(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        """Fit ``n_estimators`` trees to successive negative gradients."""
        n_samples, n_features = X.shape
        resolve_max_features(self.max_features, n_features)
        rng = check_random_state(self.random_state)
        n_sub = max(1, int(self.subsample * n_samples))
        ones = np.ones(n_sub)
        # Rank-encode the features once; every stage reuses the encoding.
        features = encode_features(X)

        raw = np.full(n_samples, self.init_)
        estimators = []
        scores = np.empty(self.n_estimators)
        importances = np.zeros(n_features)
        for m in range(self.n_estimators):
            residual = self._negative_gradient(y, raw)
            if n_sub < n_samples:
                rows = rng.choice(n_samples, size=n_sub, replace=False)
                X_fit, y_fit, raw_fit = X[rows], y[rows], raw[rows]
                r_fit, features_fit = residual[rows], features.take(rows)
            else:
                X_fit, y_fit, raw_fit = X, y, raw
                r_fit, features_fit = residual, features
            tree = self._make_tree()
            tree._fit_validated(features_fit, r_fit, ones, rng)
            self._update_leaves(tree, tree._apply(X_fit), y_fit, raw_fit)
            raw = raw + self.learning_rate * tree.value_[tree._apply(X)]
            scores[m] = self._loss(y, raw)
            importances += tree.feature_importances_
            estimators.append(tree)

        self.estimators_ = estimators
        self.train_score_ = scores
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = n_features

    def _check_predict_input(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, ["estimators_", "init_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return X_arr

    def _staged_raw(self, X: NDArray[np.float64]) -> Iterator[NDArray[np.float64]]:
        """Yield the raw additive score after each stage (updated in place)."""
        raw = np.full(X.shape[0], self.init_)
        for tree in self.estimators_:
            raw += self.learning_rate * tree.value_[tree._apply(X)]
            yield raw

    def _raw_predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        raw = np.full(X.shape[0], self.init_)
        for raw in self._staged_raw(X):  # noqa: B007
            pass
        return raw


class GradientBoostingRegressor(_BaseGradientBoosting, RegressorMixin):
    r"""Gradient boosting for squared loss (Friedman, 2001).

    The model is an additive expansion of regression trees,

    .. math:: F_M(x) = F_0 + \nu \sum_{m=1}^{M} h_m(x),

    fit stagewise to minimize :math:`L = \frac{1}{2} \sum_i (y_i - F(x_i))^2`.
    :math:`F_0` is the mean of ``y``. At stage :math:`m` the negative
    gradient of the loss with respect to the current predictions is the
    residual

    .. math:: r_i = -\frac{\partial L}{\partial F(x_i)} = y_i - F_{m-1}(x_i),

    a :class:`~backburner.trees.DecisionTreeRegressor` :math:`h_m` is fit to
    :math:`(x_i, r_i)`, and the model takes a shrunken step
    :math:`F_m = F_{m-1} + \nu h_m` with ``learning_rate`` :math:`\nu`. For
    squared loss the leaf means of :math:`h_m` are already the optimal
    per-leaf steps. With ``subsample < 1`` each tree sees a random fraction
    of the rows, drawn without replacement (stochastic gradient boosting).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages :math:`M`.
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu`.
    max_depth : int, default=3
        Depth of each tree.
    min_samples_split : int, default=2
        Minimum number of rows a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each child of a split.
    subsample : float, default=1.0
        Fraction of rows used to fit each tree, in ``(0, 1]``.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Features examined per split.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for row and feature subsampling.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees :math:`h_m`.
    init_ : float
        Initial prediction :math:`F_0`.
    train_score_ : ndarray of shape (n_estimators,)
        Mean squared error on the full training set after each stage.
    feature_importances_ : ndarray of shape (n_features,)
        Normalized sum of the trees' impurity-decrease importances.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        max_features: int | float | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    def _negative_gradient(
        self, y: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return y - raw

    def _loss(self, y: NDArray[np.float64], raw: NDArray[np.float64]) -> float:
        return float(np.mean((y - raw) ** 2))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the boosted ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y)
        self.init_ = float(y_arr.mean())
        self._boost(X_arr, y_arr)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict targets with the full ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted targets.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        return self._raw_predict(self._check_predict_input(X))

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        """Yield predictions after each boosting stage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Yields
        ------
        ndarray of shape (n_samples,)
            Prediction of the first ``m`` stages, ``m = 1, ..., n_estimators``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        X_arr = self._check_predict_input(X)
        for raw in self._staged_raw(X_arr):
            yield raw.copy()


class GradientBoostingClassifier(_BaseGradientBoosting, ClassifierMixin):
    r"""Gradient boosting for binary classification with log-loss.

    With labels coded :math:`y_i \in \{0, 1\}` (the second entry of
    ``classes_`` is the positive class), the model is a boosted estimate of
    the log-odds, :math:`p(x) = \sigma(F(x))`, minimizing the binomial
    deviance

    .. math::

        L = -\sum_i \bigl[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \bigr].

    :math:`F_0 = \log(\bar y / (1 - \bar y))` is the prior log-odds. At each
    stage a regression tree is fit to the negative gradient

    .. math:: r_i = -\frac{\partial L}{\partial F(x_i)} = y_i - p_i ,

    which fixes the tree's partition into leaves :math:`R_j`. The value of
    each leaf is then replaced by one Newton step on the loss within that
    leaf (Friedman, 2001),

    .. math::

        \gamma_j = \frac{\sum_{i \in R_j} r_i}{\sum_{i \in R_j} p_i (1 - p_i)},

    and the model is updated as
    :math:`F_m = F_{m-1} + \nu \sum_j \gamma_j [x \in R_j]`.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages.
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu`.
    max_depth : int, default=3
        Depth of each tree.
    min_samples_split : int, default=2
        Minimum number of rows a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each child of a split.
    subsample : float, default=1.0
        Fraction of rows used to fit each tree, in ``(0, 1]``.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Features examined per split.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for row and feature subsampling.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees, with leaf values :math:`\gamma_j`.
    classes_ : ndarray of shape (2,)
        Sorted class labels; ``classes_[1]`` is the positive class.
    init_ : float
        Prior log-odds :math:`F_0`.
    train_score_ : ndarray of shape (n_estimators,)
        Mean log-loss on the full training set after each stage.
    feature_importances_ : ndarray of shape (n_features,)
        Normalized sum of the trees' impurity-decrease importances.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        max_features: int | float | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    def _negative_gradient(
        self, y: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return y - _sigmoid(raw)

    def _loss(self, y: NDArray[np.float64], raw: NDArray[np.float64]) -> float:
        # -[y log p + (1-y) log(1-p)] = log(1 + exp(F)) - y F.
        return float(np.mean(np.logaddexp(0.0, raw) - y * raw))

    def _update_leaves(
        self,
        tree: DecisionTreeRegressor,
        leaves: NDArray[np.intp],
        y: NDArray[np.float64],
        raw: NDArray[np.float64],
    ) -> None:
        p = _sigmoid(raw)
        n_nodes = tree.value_.shape[0]
        numerator = np.bincount(leaves, weights=y - p, minlength=n_nodes)
        denominator = np.bincount(leaves, weights=p * (1.0 - p), minlength=n_nodes)
        is_leaf = tree.children_left_ == TREE_LEAF
        # A leaf whose samples are all predicted with certainty has zero
        # curvature; it needs no correction, so its step is zero.
        flat = denominator < 1e-150
        step = np.where(flat, 0.0, numerator / np.where(flat, 1.0, denominator))
        tree.value_ = np.where(is_leaf, step, tree.value_)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the boosted ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels with exactly two distinct values.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid, or ``y`` does not
            have exactly two classes.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        classes, y_encoded = check_classification_targets(y_arr)
        if classes.shape[0] != 2:
            raise ValueError(
                "GradientBoostingClassifier supports binary classification "
                f"only; y has {classes.shape[0]} class(es)."
            )
        target = y_encoded.astype(np.float64)
        prior = target.mean()
        self.classes_ = classes
        self.init_ = float(np.log(prior / (1.0 - prior)))
        self._boost(X_arr, target)
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the boosted log-odds of the positive class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            :math:`F(x)`; positive values favor ``classes_[1]``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        return self._raw_predict(self._check_predict_input(X))

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities ``[1 - sigmoid(F), sigmoid(F)]``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Probabilities with columns in ``classes_`` order; rows sum to 1.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        positive = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict ``classes_[1]`` where the log-odds are positive.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels from ``classes_``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        raw = self.decision_function(X)
        return self.classes_[(raw > 0).astype(np.intp)]

    def staged_predict_proba(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        """Yield probabilities after each stage in fitted class order.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features to score using each successive prefix of the ensemble.

        Yields
        ------
        ndarray of shape (n_samples, 2)
            Independent probability matrix after each tree is added.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        X_arr = self._check_predict_input(X)
        for raw in self._staged_raw(X_arr):
            positive = _sigmoid(raw)
            yield np.column_stack((1.0 - positive, positive))

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray]:
        """Yield class predictions after each boosting stage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Yields
        ------
        ndarray of shape (n_samples,)
            Prediction of the first ``m`` stages, ``m = 1, ..., n_estimators``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        X_arr = self._check_predict_input(X)
        for raw in self._staged_raw(X_arr):
            yield self.classes_[(raw > 0).astype(np.intp)]
