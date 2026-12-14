"""Random forests: bagged, feature-subsampled CART trees."""

from __future__ import annotations

import warnings
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClassifierMixin, RegressorMixin
from backburner.trees._cart import FeatureCodes, encode_features
from backburner.trees._decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    resolve_max_features,
)
from backburner.validation import (
    check_array,
    check_classification_targets,
    check_in_options,
    check_is_fitted,
    check_n_features,
    check_random_state,
    check_scalar,
    check_X_y,
)

__all__ = ["RandomForestClassifier", "RandomForestRegressor"]


class _BaseForest(BaseEstimator):
    """Bootstrap sampling, tree growing, and out-of-bag bookkeeping."""

    n_estimators: int
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int
    min_impurity_decrease: float
    max_features: int | float | str | None
    bootstrap: bool
    oob_score: bool
    random_state: int | np.random.Generator | None

    def _validate_params(self) -> None:
        check_scalar(self.n_estimators, "n_estimators", target_type=int, min_val=1)
        check_scalar(self.bootstrap, "bootstrap", target_type=bool)
        check_scalar(self.oob_score, "oob_score", target_type=bool)
        if self.oob_score and not self.bootstrap:
            raise ValueError(
                "oob_score=True requires bootstrap=True: without resampling "
                "every tree sees every row and no row is out of bag."
            )
        # The remaining tree hyperparameters are validated by the tree class.
        self._make_tree()._validate_params()

    def _make_tree(self) -> DecisionTreeClassifier | DecisionTreeRegressor:
        raise NotImplementedError

    def _fit_tree(
        self,
        tree: DecisionTreeClassifier | DecisionTreeRegressor,
        features: FeatureCodes,
        y: NDArray,
        rng: np.random.Generator,
    ) -> None:
        raise NotImplementedError

    def _tree_output(
        self, tree: DecisionTreeClassifier | DecisionTreeRegressor, X: NDArray
    ) -> NDArray[np.float64]:
        """Per-sample tree output: class probabilities or a predicted mean."""
        return tree.value_[tree._apply(X)]

    def _grow_forest(
        self, X: NDArray[np.float64], y: NDArray, n_outputs: int
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Fit all trees; return summed out-of-bag outputs and vote counts."""
        n_samples, n_features = X.shape
        resolve_max_features(self.max_features, n_features)
        rng = check_random_state(self.random_state)
        # Rank-encode the features once; each tree takes a row subset.
        features = encode_features(X)
        # One child generator per tree: the trees' random streams are
        # statistically independent and tree i does not depend on how much
        # randomness trees 0..i-1 consumed.
        streams = rng.spawn(self.n_estimators)

        oob_sum = np.zeros((n_samples, n_outputs))
        oob_count = np.zeros(n_samples, dtype=np.intp)
        estimators = []
        importances = np.zeros(n_features)
        for stream in streams:
            tree = self._make_tree()
            if self.bootstrap:
                rows = stream.integers(0, n_samples, size=n_samples)
                self._fit_tree(tree, features.take(rows), y[rows], stream)
            else:
                self._fit_tree(tree, features, y, stream)
            if self.oob_score:
                out = np.ones(n_samples, dtype=bool)
                out[rows] = False
                oob_sum[out] += self._tree_output(tree, X[out]).reshape(-1, n_outputs)
                oob_count[out] += 1
            importances += tree.feature_importances_
            estimators.append(tree)

        self.estimators_ = estimators
        self.feature_importances_ = importances / self.n_estimators
        self.n_features_in_ = n_features
        return oob_sum, oob_count

    def _average_output(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "estimators_")
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        total = self._tree_output(self.estimators_[0], X_arr).copy()
        for tree in self.estimators_[1:]:
            total += self._tree_output(tree, X_arr)
        return total / len(self.estimators_)


def _warn_if_missing_oob(oob_count: NDArray[np.intp]) -> NDArray[np.bool_]:
    seen = oob_count > 0
    if not seen.all():
        warnings.warn(
            f"{int((~seen).sum())} sample(s) were in every bootstrap sample and "
            "have no out-of-bag prediction (NaN); they are excluded from "
            "oob_score_. Use more trees for a reliable estimate.",
            UserWarning,
            stacklevel=3,
        )
    return seen


class RandomForestClassifier(_BaseForest, ClassifierMixin):
    r"""Random forest classifier (Breiman, 2001).

    Tree :math:`b = 1, \dots, B` is a :class:`DecisionTreeClassifier` grown on
    a bootstrap sample (``n_samples`` rows drawn with replacement) and
    restricted, at every node, to a fresh random subset of ``max_features``
    features. The forest averages the trees' leaf class proportions
    (soft voting),

    .. math::

        \hat p_k(x) = \frac{1}{B} \sum_{b=1}^{B} \hat p_k^{(b)}(x), \qquad
        \hat y(x) = \arg\max_k \hat p_k(x).

    Each row is left out of about :math:`(1 - 1/n)^n \approx 36.8\%` of the
    bootstrap samples. Averaging only the trees that did not see a row gives
    an out-of-bag (OOB) prediction for it, and the accuracy of those
    predictions estimates the test accuracy without a held-out set.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`.
    criterion : {"gini", "entropy"}, default="gini"
        Impurity measure of the trees.
    max_depth : int or None, default=None
        Maximum tree depth; ``None`` grows trees fully.
    min_samples_split : int, default=2
        Minimum number of rows a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each child of a split.
    min_impurity_decrease : float, default=0.0
        Minimum weighted impurity decrease of a split.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        Features examined per split.
    bootstrap : bool, default=True
        Whether each tree is fit on a bootstrap sample. If False every tree
        sees all rows.
    oob_score : bool, default=False
        Whether to compute the out-of-bag estimate (requires ``bootstrap``).
    random_state : int, numpy.random.Generator or None, default=None
        Seed. Every tree receives its own independent child generator, used
        for both its bootstrap sample and its feature subsets.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The fitted trees.
    classes_ : ndarray of shape (n_classes,)
        Sorted unique class labels.
    feature_importances_ : ndarray of shape (n_features,)
        Mean of the trees' normalized impurity-decrease importances.
    n_features_in_ : int
        Number of features seen during ``fit``.
    oob_decision_function_ : ndarray of shape (n_samples, n_classes)
        Out-of-bag class probabilities of the training rows (NaN for a row
        that was in every bootstrap sample). Only with ``oob_score=True``.
    oob_score_ : float
        Accuracy of the out-of-bag predictions. Only with ``oob_score=True``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

    def _validate_params(self) -> None:
        check_in_options(self.criterion, "criterion", ["gini", "entropy"])
        super()._validate_params()

    def _make_tree(self) -> DecisionTreeClassifier:
        return DecisionTreeClassifier(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_features=self.max_features,
        )

    def _fit_tree(
        self,
        tree: DecisionTreeClassifier,
        features: FeatureCodes,
        y: NDArray,
        rng: np.random.Generator,
    ) -> None:
        tree._fit_encoded(features, y, self.classes_, np.ones(y.shape[0]), rng)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the forest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels.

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
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        classes, y_encoded = check_classification_targets(y_arr)
        self.classes_ = classes
        oob_sum, oob_count = self._grow_forest(X_arr, y_encoded, classes.shape[0])
        if self.oob_score:
            seen = _warn_if_missing_oob(oob_count)
            decision = np.full(oob_sum.shape, np.nan)
            decision[seen] = oob_sum[seen] / oob_count[seen, None]
            self.oob_decision_function_ = decision
            oob_pred = np.argmax(decision[seen], axis=1)
            self.oob_score_ = float(np.mean(oob_pred == y_encoded[seen]))
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' class probabilities.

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
        return self._average_output(X)

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the class with the highest averaged probability.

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
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class RandomForestRegressor(_BaseForest, RegressorMixin):
    r"""Random forest regressor (Breiman, 2001).

    Tree :math:`b = 1, \dots, B` is a :class:`DecisionTreeRegressor` grown on
    a bootstrap sample with a fresh random subset of ``max_features``
    features at every node. The forest predicts the mean of the trees,

    .. math::

        \hat f(x) = \frac{1}{B} \sum_{b=1}^{B} \hat f^{(b)}(x).

    Averaging :math:`B` trees with pairwise correlation :math:`\rho` and
    variance :math:`\sigma^2` has variance
    :math:`\rho \sigma^2 + (1 - \rho) \sigma^2 / B`; feature subsampling
    lowers :math:`\rho`, which is why the default examines one third of the
    features per split. Out-of-bag predictions average, for each training
    row, only the trees whose bootstrap sample missed that row.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`.
    max_depth : int or None, default=None
        Maximum tree depth; ``None`` grows trees fully.
    min_samples_split : int, default=2
        Minimum number of rows a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each child of a split.
    min_impurity_decrease : float, default=0.0
        Minimum weighted variance reduction of a split.
    max_features : int, float, {"sqrt", "log2"} or None, default=1/3
        Features examined per split (the default is one third of the
        features, at least one).
    bootstrap : bool, default=True
        Whether each tree is fit on a bootstrap sample.
    oob_score : bool, default=False
        Whether to compute the out-of-bag estimate (requires ``bootstrap``).
    random_state : int, numpy.random.Generator or None, default=None
        Seed. Every tree receives its own independent child generator.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
        The fitted trees.
    feature_importances_ : ndarray of shape (n_features,)
        Mean of the trees' normalized impurity-decrease importances.
    n_features_in_ : int
        Number of features seen during ``fit``.
    oob_prediction_ : ndarray of shape (n_samples,)
        Out-of-bag prediction of each training row (NaN for a row that was in
        every bootstrap sample). Only with ``oob_score=True``.
    oob_score_ : float
        :math:`R^2` of the out-of-bag predictions. Only with
        ``oob_score=True``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = 1.0 / 3.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state

    def _make_tree(self) -> DecisionTreeRegressor:
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_features=self.max_features,
        )

    def _fit_tree(
        self,
        tree: DecisionTreeRegressor,
        features: FeatureCodes,
        y: NDArray,
        rng: np.random.Generator,
    ) -> None:
        tree._fit_validated(features, y, np.ones(y.shape[0]), rng)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the forest.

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
        oob_sum, oob_count = self._grow_forest(X_arr, y_arr, 1)
        if self.oob_score:
            from backburner.metrics import r2_score

            seen = _warn_if_missing_oob(oob_count)
            prediction = np.full(X_arr.shape[0], np.nan)
            prediction[seen] = oob_sum[seen, 0] / oob_count[seen]
            self.oob_prediction_ = prediction
            self.oob_score_ = float(r2_score(y_arr[seen], prediction[seen]))
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict the mean of the trees' predictions.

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
        return self._average_output(X)
