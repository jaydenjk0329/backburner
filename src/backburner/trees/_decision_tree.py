"""CART decision trees for classification and regression."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, ClassifierMixin, RegressorMixin
from backburner.trees._cart import (
    TREE_LEAF,
    CostFunction,
    FeatureCodes,
    Tree,
    build_tree,
    encode_features,
    entropy_cost,
    gini_cost,
    squared_error_cost,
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

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor"]

_CLASSIFICATION_COSTS: dict[str, CostFunction] = {
    "gini": gini_cost,
    "entropy": entropy_cost,
}


def resolve_max_features(
    max_features: int | float | str | None, n_features: int
) -> int:
    """Turn a ``max_features`` setting into a number of features per split.

    Parameters
    ----------
    max_features : None, int, float, "sqrt" or "log2"
        ``None`` uses every feature; an int is used as given; a float in
        ``(0, 1]`` is a fraction of the features; ``"sqrt"`` and ``"log2"``
        use ``floor(sqrt(n))`` and ``floor(log2(n))``. Fractions and the
        named rules never go below one feature.
    n_features : int
        Number of features in the training data.

    Returns
    -------
    int
        Number of features in ``[1, n_features]``.

    Raises
    ------
    TypeError
        If ``max_features`` has an unsupported type.
    ValueError
        If it is an unknown string or out of range.
    """
    if max_features is None:
        return n_features
    if isinstance(max_features, str):
        check_in_options(max_features, "max_features", ["sqrt", "log2"])
        if max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        return max(1, int(np.log2(n_features)))
    check_scalar(max_features, "max_features", target_type=float)
    if isinstance(max_features, int | np.integer):
        if not 1 <= max_features <= n_features:
            raise ValueError(
                f"max_features must be in [1, {n_features}] for this data; "
                f"got {max_features}."
            )
        return int(max_features)
    check_scalar(
        max_features,
        "max_features",
        target_type=float,
        min_val=0.0,
        max_val=1.0,
        include_min=False,
    )
    return max(1, int(max_features * n_features))


def check_sample_weight(
    sample_weight: ArrayLike | None, n_samples: int
) -> NDArray[np.float64]:
    """Validate per-sample weights, defaulting to uniform weights of one.

    Parameters
    ----------
    sample_weight : array-like of shape (n_samples,) or None
        Non-negative weights with a positive sum.
    n_samples : int
        Number of training rows.

    Returns
    -------
    ndarray of shape (n_samples,)
        The weights as float64.

    Raises
    ------
    ValueError
        If the weights have the wrong length, a negative entry, or sum to
        zero.
    """
    if sample_weight is None:
        return np.ones(n_samples)
    weights = check_array(sample_weight, name="sample_weight", ensure_2d=False)
    if weights.shape[0] != n_samples:
        raise ValueError(
            f"sample_weight has {weights.shape[0]} entries but X has "
            f"{n_samples} samples."
        )
    if np.any(weights < 0):
        raise ValueError("sample_weight must be non-negative.")
    if weights.sum() <= 0:
        raise ValueError("sample_weight must have a positive sum.")
    return weights


class _BaseDecisionTree(BaseEstimator):
    """Hyperparameter validation, storage, and traversal shared by both trees."""

    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int
    min_impurity_decrease: float
    max_features: int | float | str | None
    random_state: int | np.random.Generator | None

    def _validate_params(self) -> None:
        if self.max_depth is not None:
            check_scalar(self.max_depth, "max_depth", target_type=int, min_val=1)
        check_scalar(
            self.min_samples_split, "min_samples_split", target_type=int, min_val=2
        )
        check_scalar(
            self.min_samples_leaf, "min_samples_leaf", target_type=int, min_val=1
        )
        check_scalar(
            self.min_impurity_decrease,
            "min_impurity_decrease",
            target_type=float,
            min_val=0.0,
        )

    def _grow(
        self,
        features: FeatureCodes,
        stats: NDArray[np.float64],
        target: NDArray,
        cost_fn: CostFunction,
        rng: np.random.Generator,
    ) -> Tree:
        n_features = features.codes.shape[1]
        tree = build_tree(
            features,
            stats,
            target,
            cost_fn,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_features=resolve_max_features(self.max_features, n_features),
            rng=rng,
        )
        self.children_left_ = tree.children_left
        self.children_right_ = tree.children_right
        self.feature_ = tree.feature
        self.threshold_ = tree.threshold
        self.n_node_samples_ = tree.n_node_samples
        self.weighted_n_node_samples_ = tree.weighted_n_node_samples
        self.impurity_ = tree.impurity
        self.node_depth_ = tree.depth
        total = tree.importances.sum()
        self.feature_importances_ = (
            tree.importances / total if total > 0 else tree.importances
        )
        self.n_features_in_ = n_features
        return tree

    def _apply(self, X: NDArray[np.float64]) -> NDArray[np.intp]:
        """Leaf index of every row of an already validated ``X``."""
        node = np.zeros(X.shape[0], dtype=np.intp)
        moving = np.flatnonzero(self.children_left_[node] != TREE_LEAF)
        while moving.size:
            current = node[moving]
            go_left = X[moving, self.feature_[current]] <= self.threshold_[current]
            node[moving] = np.where(
                go_left, self.children_left_[current], self.children_right_[current]
            )
            moving = moving[self.children_left_[node[moving]] != TREE_LEAF]
        return node

    def _check_predict_input(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, ["children_left_", "value_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return X_arr

    def apply(self, X: ArrayLike) -> NDArray[np.intp]:
        """Return the index of the leaf that each sample ends up in.

        Starting at the root, a sample moves to ``children_left_`` when
        ``x[feature_] <= threshold_`` and to ``children_right_`` otherwise,
        until it reaches a leaf. All samples are advanced together, one tree
        level per NumPy step.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Leaf node indices into the flat tree arrays.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        return self._apply(self._check_predict_input(X))

    def get_depth(self) -> int:
        """Return the depth of the tree (a single leaf has depth 0).

        Returns
        -------
        int
            Largest number of splits between the root and a leaf.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        """
        check_is_fitted(self, "node_depth_")
        return int(self.node_depth_.max())

    def get_n_leaves(self) -> int:
        """Return the number of leaves.

        Returns
        -------
        int
            Number of nodes without children.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        """
        check_is_fitted(self, "children_left_")
        return int(np.sum(self.children_left_ == TREE_LEAF))


class DecisionTreeClassifier(_BaseDecisionTree, ClassifierMixin):
    r"""CART classification tree.

    The tree is grown greedily. For a node :math:`t` holding weighted class
    proportions :math:`p_k`, the impurity is

    .. math::

        \text{gini: } I(t) = 1 - \sum_k p_k^2, \qquad
        \text{entropy: } I(t) = -\sum_k p_k \log_2 p_k .

    Among all features :math:`j` and thresholds :math:`s` (midpoints between
    consecutive distinct values of feature :math:`j` in the node), the split
    ``x[j] <= s`` chosen is the one maximizing the weighted impurity decrease

    .. math::

        \Delta(j, s) = \frac{W_t}{W} \Bigl( I(t) - \frac{W_L}{W_t} I(t_L)
                       - \frac{W_R}{W_t} I(t_R) \Bigr),

    where :math:`W` are sums of sample weights (:math:`W` without subscript is
    the total training weight). A leaf predicts its weighted class
    proportions. Splits that are equally good up to floating-point rounding
    are tied; ties go to the lowest feature index, then the lowest threshold.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Impurity measure.
    max_depth : int or None, default=None
        Maximum depth. ``None`` grows until leaves are pure or too small.
    min_samples_split : int, default=2
        Minimum number of rows a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each child of a split.
    min_impurity_decrease : float, default=0.0
        A split is kept only if :math:`\Delta` is at least this value.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features drawn (without replacement, independently per
        node) as split candidates. If none of the drawn features can split a
        node, the remaining features are searched as well.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the feature subsets (only used when ``max_features`` selects
        fewer than all features).

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted unique class labels.
    children_left_, children_right_ : ndarray of shape (n_nodes,)
        Child node indices; ``-1`` marks a leaf. Nodes are numbered
        breadth-first with the root at index 0.
    feature_ : ndarray of shape (n_nodes,)
        Split feature of each node (``-2`` for leaves).
    threshold_ : ndarray of shape (n_nodes,)
        Split threshold of each node (``-2.0`` for leaves).
    value_ : ndarray of shape (n_nodes, n_classes)
        Weighted class proportions of the training samples in each node.
    n_node_samples_ : ndarray of shape (n_nodes,)
        Number of training rows in each node.
    weighted_n_node_samples_ : ndarray of shape (n_nodes,)
        Total sample weight in each node.
    impurity_ : ndarray of shape (n_nodes,)
        Impurity of each node.
    node_depth_ : ndarray of shape (n_nodes,)
        Depth of each node.
    feature_importances_ : ndarray of shape (n_features,)
        Total :math:`\Delta` contributed by each feature, normalized to sum
        to 1 (all zeros if the tree is a single leaf).
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.trees import DecisionTreeClassifier
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array(["no", "no", "yes", "yes"])
    >>> tree = DecisionTreeClassifier().fit(X, y)
    >>> float(tree.threshold_[0]), tree.predict([[1.4], [1.6]]).tolist()
    (1.5, ['no', 'yes'])
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state

    def _validate_params(self) -> None:
        check_in_options(self.criterion, "criterion", list(_CLASSIFICATION_COSTS))
        super()._validate_params()

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (ints, strings or bools).
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative weights. An integer weight ``k`` has the same effect
            on impurities and predictions as repeating the row ``k`` times.
            ``min_samples_split`` and ``min_samples_leaf`` count rows, not
            weight.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter, the data, or the weights are invalid.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        resolve_max_features(self.max_features, X_arr.shape[1])
        weights = check_sample_weight(sample_weight, X_arr.shape[0])
        classes, y_encoded = check_classification_targets(y_arr)
        rng = check_random_state(self.random_state)
        features = encode_features(X_arr)
        return self._fit_encoded(features, y_encoded, classes, weights, rng)

    def _fit_encoded(
        self,
        features: FeatureCodes,
        y_encoded: NDArray[np.intp],
        classes: NDArray,
        sample_weight: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> Self:
        """Fit on encoded features with labels already encoded as ``0..K-1``.

        Ensembles call this directly: they encode their training matrix once
        (:func:`~backburner.trees._cart.encode_features`) and every member
        tree shares the ensemble's ``classes`` even when a bootstrap sample
        misses a class.
        """
        n_samples = features.codes.shape[0]
        stats = np.zeros((n_samples, classes.shape[0]))
        stats[np.arange(n_samples), y_encoded] = sample_weight
        cost_fn = _CLASSIFICATION_COSTS[self.criterion]
        tree = self._grow(features, stats, y_encoded, cost_fn, rng)
        self.classes_ = classes
        self.value_ = tree.stats / tree.weighted_n_node_samples[:, None]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the class proportions of the leaf each sample falls in.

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
        leaves = self._apply(self._check_predict_input(X))
        return self.value_[leaves]

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the majority class of the leaf each sample falls in.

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
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class DecisionTreeRegressor(_BaseDecisionTree, RegressorMixin):
    r"""CART regression tree minimizing squared error.

    The impurity of a node is the weighted variance of its targets,

    .. math::

        I(t) = \frac{1}{W_t} \sum_{i \in t} w_i (y_i - \bar y_t)^2, \qquad
        \bar y_t = \frac{1}{W_t} \sum_{i \in t} w_i y_i ,

    and each split ``x[j] <= s`` is chosen to maximize the variance reduction

    .. math::

        \Delta(j, s) = \frac{W_t}{W} \Bigl( I(t) - \frac{W_L}{W_t} I(t_L)
                       - \frac{W_R}{W_t} I(t_R) \Bigr).

    Candidate thresholds are midpoints between consecutive distinct feature
    values. A leaf predicts :math:`\bar y_t`, the constant minimizing squared
    error on its training samples. Targets are centered before the search so
    that the running sums :math:`\sum w y` and :math:`\sum w y^2` stay well
    conditioned.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth. ``None`` grows until leaves are pure or too small.
    min_samples_split : int, default=2
        Minimum number of rows a node needs to be split.
    min_samples_leaf : int, default=1
        Minimum number of rows in each child of a split.
    min_impurity_decrease : float, default=0.0
        A split is kept only if :math:`\Delta` is at least this value.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features drawn (without replacement, independently per
        node) as split candidates. If none of the drawn features can split a
        node, the remaining features are searched as well.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the feature subsets (only used when ``max_features`` selects
        fewer than all features).

    Attributes
    ----------
    children_left_, children_right_ : ndarray of shape (n_nodes,)
        Child node indices; ``-1`` marks a leaf. Nodes are numbered
        breadth-first with the root at index 0.
    feature_ : ndarray of shape (n_nodes,)
        Split feature of each node (``-2`` for leaves).
    threshold_ : ndarray of shape (n_nodes,)
        Split threshold of each node (``-2.0`` for leaves).
    value_ : ndarray of shape (n_nodes,)
        Weighted mean target of the training samples in each node.
    n_node_samples_ : ndarray of shape (n_nodes,)
        Number of training rows in each node.
    weighted_n_node_samples_ : ndarray of shape (n_nodes,)
        Total sample weight in each node.
    impurity_ : ndarray of shape (n_nodes,)
        Weighted variance of the targets in each node.
    node_depth_ : ndarray of shape (n_nodes,)
        Depth of each node.
    feature_importances_ : ndarray of shape (n_features,)
        Total :math:`\Delta` contributed by each feature, normalized to sum
        to 1 (all zeros if the tree is a single leaf).
    n_features_in_ : int
        Number of features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.trees import DecisionTreeRegressor
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([1.0, 1.0, 5.0, 5.0])
    >>> tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    >>> float(tree.threshold_[0]), tree.predict([[0.5], [2.5]]).tolist()
    (1.5, [1.0, 5.0])
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative weights. An integer weight ``k`` has the same effect
            on impurities and predictions as repeating the row ``k`` times.
            ``min_samples_split`` and ``min_samples_leaf`` count rows, not
            weight.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter, the data, or the weights are invalid.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y)
        resolve_max_features(self.max_features, X_arr.shape[1])
        weights = check_sample_weight(sample_weight, X_arr.shape[0])
        rng = check_random_state(self.random_state)
        return self._fit_validated(encode_features(X_arr), y_arr, weights, rng)

    def _fit_validated(
        self,
        features: FeatureCodes,
        y: NDArray[np.float64],
        sample_weight: NDArray[np.float64],
        rng: np.random.Generator,
    ) -> Self:
        """Fit on encoded features and validated targets (used by ensembles)."""
        offset = float(np.average(y, weights=sample_weight))
        centered = y - offset
        stats = np.column_stack(
            [sample_weight, sample_weight * centered, sample_weight * centered**2]
        )
        tree = self._grow(features, stats, centered, squared_error_cost, rng)
        self.value_ = tree.stats[:, 1] / tree.weighted_n_node_samples + offset
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict the mean training target of the leaf each sample falls in.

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
        leaves = self._apply(self._check_predict_input(X))
        return self.value_[leaves]
