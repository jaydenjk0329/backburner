"""Private CART builder shared by the classification and regression trees.

The builder is criterion-agnostic. Every sample carries a row of *sufficient
statistics* whose sum over a node determines that node's impurity:

* classification: ``stats[i, k] = w_i * [y_i = k]`` (weighted class counts);
* regression: ``stats[i] = (w_i, w_i y_i, w_i y_i^2)``.

A *cost function* maps summed statistics to ``(W * impurity, W)`` where ``W``
is the node's total sample weight. The best split of a node is the one that
minimizes the summed cost of its two children, which is the same as
maximizing the weighted impurity decrease.

The tree is grown one depth level at a time. Feature values are first replaced
by their ranks among the distinct values (:func:`encode_features`). Within a
level, every open node is searched at once for a given feature, either by
ordering samples by ``(node, value)`` and taking cumulative sums, or, for a
feature with few distinct values, by summing the statistics into a
``(node, value)`` table. The amount of Python work is therefore proportional
to ``depth * n_features``, not to the number of nodes or thresholds.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.validation import check_array

__all__ = [
    "TREE_LEAF",
    "TREE_UNDEFINED",
    "FeatureCodes",
    "Tree",
    "build_tree",
    "encode_features",
    "entropy_cost",
    "entropy_impurity",
    "gini_cost",
    "gini_impurity",
    "squared_error_cost",
    "variance_impurity",
]

TREE_LEAF = -1
TREE_UNDEFINED = -2

# Relative cost difference below which two candidate splits count as tied.
_TIE_RTOL = 1e-10

# A feature is searched with the (node, value) table when the table has at
# most this many cells per active sample; otherwise with the sorted scan.
_TABLE_CELLS_PER_SAMPLE = 1.0

CostFunction = Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray]]


def gini_cost(stats: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray]:
    r"""Weighted Gini cost :math:`W \cdot (1 - \sum_k p_k^2)` of class counts.

    Parameters
    ----------
    stats : ndarray of shape (..., n_classes)
        Weighted class counts :math:`c_k`; :math:`W = \sum_k c_k` and
        :math:`p_k = c_k / W`.

    Returns
    -------
    cost : ndarray of shape (...)
        ``W * gini``; zero where ``W`` is zero.
    weight : ndarray of shape (...)
        Total weight ``W``.
    """
    weight = stats.sum(axis=-1)
    safe = np.where(weight > 0, weight, 1.0)
    cost = weight - np.square(stats).sum(axis=-1) / safe
    return np.maximum(cost, 0.0), weight


def entropy_cost(stats: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray]:
    r"""Weighted entropy cost :math:`-W \sum_k p_k \log_2 p_k` of class counts.

    Parameters
    ----------
    stats : ndarray of shape (..., n_classes)
        Weighted class counts. Terms with :math:`p_k = 0` contribute zero.

    Returns
    -------
    cost : ndarray of shape (...)
        ``W * entropy`` (entropy in bits).
    weight : ndarray of shape (...)
        Total weight ``W``.
    """
    weight = stats.sum(axis=-1)
    safe = np.where(weight > 0, weight, 1.0)
    p = stats / safe[..., None]
    logs = np.zeros_like(p)
    np.log2(p, out=logs, where=p > 0)
    cost = -weight * (p * logs).sum(axis=-1)
    return np.maximum(cost, 0.0), weight


def squared_error_cost(
    stats: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray]:
    r"""Weighted squared-error cost :math:`\sum_i w_i (y_i - \bar y)^2`.

    Parameters
    ----------
    stats : ndarray of shape (..., 3)
        Sums of ``(w, w*y, w*y**2)``. The cost equals
        :math:`\sum w y^2 - (\sum w y)^2 / \sum w`, i.e. ``W * variance``.

    Returns
    -------
    cost : ndarray of shape (...)
        ``W * variance``, clipped at zero against rounding.
    weight : ndarray of shape (...)
        Total weight ``W``.
    """
    weight = stats[..., 0]
    safe = np.where(weight > 0, weight, 1.0)
    cost = stats[..., 2] - np.square(stats[..., 1]) / safe
    return np.maximum(cost, 0.0), weight


def _checked_weights(values: ArrayLike, name: str) -> NDArray[np.float64]:
    weights = check_array(values, name=name, ensure_2d=False)
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError(f"{name} must be non-negative with a positive sum.")
    # Scaling leaves probabilities and weighted means unchanged.
    return weights / weights.max()


def gini_impurity(class_weights: ArrayLike) -> float:
    r"""Gini impurity :math:`1 - \sum_k p_k^2` of a vector of class counts.

    Parameters
    ----------
    class_weights : array-like of shape (n_classes,)
        Non-negative (weighted) class counts with a positive sum.

    Returns
    -------
    float
        Impurity in ``[0, 1 - 1/n_classes]``.
    """
    cost, weight = gini_cost(_checked_weights(class_weights, "class_weights"))
    return float(cost / weight)


def entropy_impurity(class_weights: ArrayLike) -> float:
    r"""Shannon entropy :math:`-\sum_k p_k \log_2 p_k` of class counts, in bits.

    Parameters
    ----------
    class_weights : array-like of shape (n_classes,)
        Non-negative (weighted) class counts with a positive sum.

    Returns
    -------
    float
        Impurity in ``[0, log2(n_classes)]``.
    """
    cost, weight = entropy_cost(_checked_weights(class_weights, "class_weights"))
    return float(cost / weight)


def variance_impurity(y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
    r"""Weighted variance :math:`\sum_i w_i (y_i - \bar y)^2 / \sum_i w_i`.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Targets in a node.
    sample_weight : array-like of shape (n_samples,), optional
        Non-negative weights; uniform when omitted.

    Returns
    -------
    float
        The mean squared error of predicting the weighted mean of ``y``.
    """
    y_arr = check_array(y, name="y", ensure_2d=False)
    w = None
    if sample_weight is not None:
        w = _checked_weights(sample_weight, "sample_weight")
        if w.shape != y_arr.shape:
            raise ValueError("sample_weight must contain one weight per target.")
    # Center first to avoid cancellation in E[y²] - E[y]².
    centered = y_arr - np.average(y_arr, weights=w)
    return float(np.average(centered**2, weights=w))


@dataclass
class Tree:
    """Flat-array representation of a fitted binary tree.

    Nodes are numbered in breadth-first order, so node ``0`` is the root and
    a parent always has a smaller index than its children.

    Attributes
    ----------
    children_left, children_right : ndarray of shape (n_nodes,)
        Child indices; ``TREE_LEAF`` (-1) for leaves.
    feature : ndarray of shape (n_nodes,)
        Split feature; ``TREE_UNDEFINED`` (-2) for leaves.
    threshold : ndarray of shape (n_nodes,)
        Split threshold; samples with ``x[feature] <= threshold`` go left.
    stats : ndarray of shape (n_nodes, n_stats)
        Summed sufficient statistics of the training samples in each node.
    n_node_samples : ndarray of shape (n_nodes,)
        Number of training rows in each node.
    weighted_n_node_samples : ndarray of shape (n_nodes,)
        Total sample weight in each node.
    impurity : ndarray of shape (n_nodes,)
        Impurity of each node.
    depth : ndarray of shape (n_nodes,)
        Depth of each node (root is 0).
    importances : ndarray of shape (n_features,)
        Unnormalized total weighted impurity decrease per feature.
    """

    children_left: NDArray[np.intp]
    children_right: NDArray[np.intp]
    feature: NDArray[np.intp]
    threshold: NDArray[np.float64]
    stats: NDArray[np.float64]
    n_node_samples: NDArray[np.intp]
    weighted_n_node_samples: NDArray[np.float64]
    impurity: NDArray[np.float64]
    depth: NDArray[np.intp]
    importances: NDArray[np.float64]


@dataclass
class FeatureCodes:
    """Order-preserving integer encoding of a feature matrix.

    Column ``j`` of ``codes`` holds, for every sample, the index of its value
    in ``uniques[j]`` (the sorted distinct values of feature ``j``). Comparing
    codes is the same as comparing values, so the split search can work on
    small integers, and an ensemble can encode its training matrix once and
    hand each member tree a row subset.

    Attributes
    ----------
    codes : ndarray of shape (n_samples, n_features), int32, Fortran order
        Value indices into ``uniques``.
    uniques : list of ndarray
        Sorted distinct values of each feature.
    """

    codes: NDArray[np.int32]
    uniques: list[NDArray[np.float64]]

    def take(self, rows: NDArray[np.intp]) -> FeatureCodes:
        """Return the encoding of a row subset (rows may repeat).

        Parameters
        ----------
        rows : ndarray of shape (n_rows,)
            Row indices, for example a bootstrap sample.

        Returns
        -------
        FeatureCodes
            Codes of the selected rows, sharing the same ``uniques``.
        """
        return FeatureCodes(np.asfortranarray(self.codes[rows]), self.uniques)


def encode_features(X: NDArray[np.float64]) -> FeatureCodes:
    """Replace every feature value by its rank among the distinct values.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Validated feature matrix.

    Returns
    -------
    FeatureCodes
        The encoding; costs one sort per feature.
    """
    n_samples, n_features = X.shape
    codes = np.empty((n_samples, n_features), dtype=np.int32, order="F")
    uniques = []
    for j in range(n_features):
        values, inverse = np.unique(X[:, j], return_inverse=True)
        codes[:, j] = inverse
        uniques.append(values)
    return FeatureCodes(codes, uniques)


def _group_starts(groups: NDArray[np.intp]) -> NDArray[np.intp]:
    """Return the first position of every run in a sorted group-id array."""
    change = np.empty(groups.size, dtype=bool)
    change[0] = True
    np.not_equal(groups[1:], groups[:-1], out=change[1:])
    return np.flatnonzero(change)


def _midpoints(low: NDArray[np.float64], high: NDArray[np.float64]) -> NDArray:
    """Thresholds halfway between consecutive distinct feature values."""
    midpoint = low / 2.0 + high / 2.0
    # Guard against the midpoint rounding up to ``high``, which would send
    # the right-hand sample left.
    return np.where(midpoint >= high, low, midpoint)


def _best_splits(
    features: FeatureCodes,
    stats: NDArray[np.float64],
    rows: NDArray[np.intp],
    groups: NDArray[np.intp],
    totals: NDArray[np.float64],
    counts: NDArray[np.intp],
    cost_fn: CostFunction,
    min_samples_leaf: int,
    max_features: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.intp], NDArray]:
    """Find the best split of every node on one level.

    Two equivalent searches are used, chosen per feature:

    *Sorted scan* (many distinct values). Samples are ordered by
    ``(node, value)``; the running sum of the statistics along that order,
    restarted at each node, is the left-child statistic of the split after
    each position.

    *Value table* (few distinct values, e.g. a 0/1 indicator). The statistics
    are summed into a ``(node, distinct value)`` table with ``bincount`` and
    accumulated along the value axis. This is exact, not a binned
    approximation: every distinct value has its own cell.

    Both consider exactly the thresholds between consecutive distinct values
    present in a node.

    Parameters
    ----------
    features : FeatureCodes
        Encoded training features.
    stats : ndarray of shape (n_active, n_stats)
        Sufficient statistics of the samples in ``rows`` (same order).
    rows : ndarray of shape (n_active,)
        Sample indices belonging to the nodes being split, grouped by node.
    groups : ndarray of shape (n_active,)
        Node index ``0..n_nodes-1`` of every entry of ``rows`` (sorted).
    totals : ndarray of shape (n_nodes, n_stats)
        Summed statistics of every node.
    counts : ndarray of shape (n_nodes,)
        Number of rows in every node.
    cost_fn : callable
        Maps summed statistics to ``(W * impurity, W)``.
    min_samples_leaf : int
        Minimum number of rows on each side of a split.
    max_features : int
        Number of features examined per node.
    rng : numpy.random.Generator
        Source of the per-node feature subsets.

    Returns
    -------
    score : ndarray of shape (n_nodes,)
        Negative summed child cost of the best split; ``-inf`` if a node has
        no valid split.
    feature : ndarray of shape (n_nodes,)
        Best split feature.
    code : ndarray of shape (n_nodes,)
        Largest value code sent to the left child.
    threshold : ndarray of shape (n_nodes,)
        Best split threshold.
    """
    n_features = features.codes.shape[1]
    n_nodes, n_stats = totals.shape
    best_score = np.full(n_nodes, -np.inf)
    best_feature = np.full(n_nodes, TREE_UNDEFINED, dtype=np.intp)
    best_code = np.zeros(n_nodes, dtype=np.intp)
    best_threshold = np.zeros(n_nodes)
    # Two splits whose costs differ only by rounding are treated as tied, and
    # ties go to the lowest feature index, then the lowest threshold.
    tolerance = _TIE_RTOL * cost_fn(totals)[0]

    def record(
        j: int,
        nodes: NDArray[np.intp],
        score: NDArray[np.float64],
        low: NDArray[np.intp],
        high: NDArray[np.intp],
    ) -> None:
        values = features.uniques[j]
        best_score[nodes] = score
        best_feature[nodes] = j
        best_code[nodes] = low
        best_threshold[nodes] = _midpoints(values[low], values[high])

    def scan_table(
        j: int,
        n_values: int,
        codes: NDArray[np.intp],
        groups_j: NDArray[np.intp],
        stats_j: NDArray[np.float64],
        use: NDArray[np.bool_] | None,
    ) -> None:
        cell = groups_j * n_values + codes
        n_cells = n_nodes * n_values
        shape = (n_nodes, n_values)
        count = np.bincount(cell, minlength=n_cells).reshape(shape)
        table = np.empty((n_nodes, n_values, n_stats))
        for c in range(n_stats):
            table[:, :, c] = np.bincount(
                cell, weights=stats_j[:, c], minlength=n_cells
            ).reshape(shape)
        # Column b describes the split "values 0..b go left".
        left = np.cumsum(table, axis=1)[:, :-1]
        right = totals[:, None, :] - left
        n_left = np.cumsum(count, axis=1)[:, :-1]
        n_right = counts[:, None] - n_left
        # A split after value b exists in a node only if b occurs there and a
        # larger value does too.
        valid = (count[:, :-1] > 0) & (n_right > 0)
        if use is not None:
            valid &= use[:, None]
        valid &= (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
        cost_left, weight_left = cost_fn(left)
        cost_right, weight_right = cost_fn(right)
        valid &= (weight_left > 0) & (weight_right > 0)
        score = np.where(valid, -(cost_left + cost_right), -np.inf)

        node_max = score.max(axis=1)
        better = node_max > best_score + tolerance
        if not better.any():
            return
        nodes = np.flatnonzero(better)
        tied = score[nodes] >= (node_max - tolerance)[nodes, None]
        low = np.argmax(tied, axis=1)  # first tied value
        # The next larger value present in the same node.
        present = np.where(count[nodes] > 0, np.arange(n_values), n_values)
        next_present = np.minimum.accumulate(present[:, ::-1], axis=1)[:, ::-1]
        high = next_present[np.arange(nodes.size), low + 1]
        record(j, nodes, node_max[nodes], low, high)

    def scan_sorted(
        j: int,
        n_values: int,
        codes: NDArray[np.intp],
        groups_j: NDArray[np.intp],
        stats_j: NDArray[np.float64],
    ) -> None:
        size = codes.size
        order = np.argsort(groups_j * n_values + codes)
        sorted_codes = codes[order]

        starts = _group_starts(groups_j)
        node_of_group = groups_j[starts]
        sizes = np.diff(np.append(starts, size))
        group = np.repeat(np.arange(starts.size), sizes)
        # A running sum over the whole level would carry every earlier node's
        # total into the next node. Subtracting that total at each node's
        # first sample restarts the sum, so left[i] holds the statistics of
        # positions start..i of its own node without large cancellations.
        ordered = stats_j[order]
        ordered[starts[1:]] -= totals[node_of_group[:-1]]
        left = np.cumsum(ordered, axis=0)
        right = totals[groups_j] - left
        n_left = np.arange(size) - starts[group] + 1
        n_right = counts[groups_j] - n_left

        # Position i is a candidate "split between i and i+1": both samples
        # must be in the same node and have distinct feature values.
        valid = np.zeros(size, dtype=bool)
        valid[:-1] = (sorted_codes[1:] > sorted_codes[:-1]) & (
            groups_j[1:] == groups_j[:-1]
        )
        valid &= (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
        cost_left, weight_left = cost_fn(left)
        cost_right, weight_right = cost_fn(right)
        valid &= (weight_left > 0) & (weight_right > 0)
        score = np.where(valid, -(cost_left + cost_right), -np.inf)

        group_max = np.maximum.reduceat(score, starts)
        slack = tolerance[node_of_group]
        better = group_max > best_score[node_of_group] + slack
        if not better.any():
            return
        tied = score >= (group_max - slack)[group]
        position = np.where(tied, np.arange(size), size)
        first = np.minimum.reduceat(position, starts)[better]
        record(
            j,
            node_of_group[better],
            group_max[better],
            sorted_codes[first],
            sorted_codes[first + 1],
        )

    def scan(j: int, use: NDArray[np.bool_] | None) -> None:
        """Search feature ``j`` in the nodes flagged by ``use`` (all if None)."""
        n_values = features.uniques[j].size
        if n_values < 2:
            return  # a constant feature cannot split anything
        if n_nodes * n_values <= _TABLE_CELLS_PER_SAMPLE * rows.size:
            # The table is cheap enough to fill for every node; nodes that
            # did not draw this feature are masked out afterwards.
            codes = features.codes[rows, j].astype(np.intp)
            scan_table(j, n_values, codes, groups, stats, use)
        elif use is None:
            codes = features.codes[rows, j].astype(np.intp)
            scan_sorted(j, n_values, codes, groups, stats)
        else:
            selected = use[groups]
            codes = features.codes[rows[selected], j].astype(np.intp)
            scan_sorted(j, n_values, codes, groups[selected], stats[selected])

    if max_features >= n_features:
        for j in range(n_features):
            scan(j, None)
        return best_score, best_feature, best_code, best_threshold

    # Each node draws its own subset of ``max_features`` features.
    keys = rng.random((n_nodes, n_features))
    chosen = np.argpartition(keys, max_features - 1, axis=1)[:, :max_features]
    mask = np.zeros((n_nodes, n_features), dtype=bool)
    np.put_along_axis(mask, chosen, True, axis=1)
    for attempt in range(2):
        if attempt == 1:
            # Nodes whose sampled features were all constant fall back to the
            # features they did not sample, so a split is found if one exists.
            failed = ~np.isfinite(best_score)
            if not failed.any():
                break
            mask = ~mask & failed[:, None]
        for j in range(n_features):
            use = mask[:, j]
            if use.any():
                scan(j, use)
    return best_score, best_feature, best_code, best_threshold


def build_tree(
    features: FeatureCodes,
    stats: NDArray[np.float64],
    target: NDArray,
    cost_fn: CostFunction,
    *,
    max_depth: int | None,
    min_samples_split: int,
    min_samples_leaf: int,
    min_impurity_decrease: float,
    max_features: int,
    rng: np.random.Generator,
) -> Tree:
    r"""Grow a CART tree level by level.

    A node :math:`t` with weight :math:`W_t` and impurity :math:`I_t` is split
    on the feature/threshold pair minimizing
    :math:`W_L I_L + W_R I_R`. The split is kept when its weighted impurity
    decrease

    .. math::

        \Delta = \frac{W_t I_t - W_L I_L - W_R I_R}{W_{root}}

    is at least ``min_impurity_decrease``. Candidate thresholds are midpoints
    between consecutive distinct feature values in the node.

    Parameters
    ----------
    features : FeatureCodes
        Encoded training features (see :func:`encode_features`).
    stats : ndarray of shape (n_samples, n_stats)
        Per-sample sufficient statistics (see the module docstring).
    target : ndarray of shape (n_samples,)
        Encoded class or regression target; a node whose targets are all
        equal is pure and is never split.
    cost_fn : callable
        Maps summed statistics to ``(W * impurity, W)``.
    max_depth : int or None
        Maximum depth; ``None`` grows until every leaf is pure or too small.
    min_samples_split : int
        Minimum number of rows a node needs to be considered for splitting.
    min_samples_leaf : int
        Minimum number of rows in each child.
    min_impurity_decrease : float
        Minimum weighted impurity decrease of a split.
    max_features : int
        Number of features examined per node (already resolved to an int).
    rng : numpy.random.Generator
        Source of randomness for feature subsampling.

    Returns
    -------
    Tree
        The fitted tree in flat-array form.
    """
    n_samples, n_features = features.codes.shape
    root_weight = float(cost_fn(stats.sum(axis=0))[1])
    eps = np.finfo(np.float64).eps
    importances = np.zeros(n_features)
    levels: list[tuple[NDArray, ...]] = []

    rows = np.arange(n_samples)  # active samples, grouped by node
    groups = np.zeros(n_samples, dtype=np.intp)  # node index within the level
    n_nodes = 0
    depth = 0
    while rows.size:
        starts = _group_starts(groups)
        n_level = starts.size
        counts = np.diff(np.append(starts, rows.size))
        level_stats = stats[rows]
        totals = np.add.reduceat(level_stats, starts, axis=0)
        cost, weight = cost_fn(totals)
        level_target = target[rows]
        impure = np.minimum.reduceat(level_target, starts) < np.maximum.reduceat(
            level_target, starts
        )

        left = np.full(n_level, TREE_LEAF, dtype=np.intp)
        right = np.full(n_level, TREE_LEAF, dtype=np.intp)
        feature = np.full(n_level, TREE_UNDEFINED, dtype=np.intp)
        threshold = np.full(n_level, float(TREE_UNDEFINED))

        can_split = (
            impure
            & (cost > 0)
            & (counts >= min_samples_split)
            & (counts >= 2 * min_samples_leaf)
        )
        if max_depth is not None and depth >= max_depth:
            can_split[:] = False

        next_rows = np.empty(0, dtype=np.intp)
        next_groups = np.empty(0, dtype=np.intp)
        if can_split.any():
            candidates = np.flatnonzero(can_split)
            keep = can_split[groups]
            cand_rows = rows[keep]
            cand_groups = (np.cumsum(can_split) - 1)[groups[keep]]
            score, best_feature, best_code, best_threshold = _best_splits(
                features,
                level_stats[keep],
                cand_rows,
                cand_groups,
                totals[candidates],
                counts[candidates],
                cost_fn,
                min_samples_leaf,
                max_features,
                rng,
            )
            found = np.isfinite(score)
            gain = np.where(found, cost[candidates] + score, 0.0) / root_weight
            accept = found & (gain + eps >= min_impurity_decrease)
            if accept.any():
                parents = candidates[accept]
                first_child = n_nodes + n_level + 2 * np.arange(parents.size)
                left[parents] = first_child
                right[parents] = first_child + 1
                feature[parents] = best_feature[accept]
                threshold[parents] = best_threshold[accept]
                np.add.at(importances, best_feature[accept], gain[accept])

                moving = accept[cand_groups]
                moved_rows = cand_rows[moving]
                node = cand_groups[moving]
                go_right = (
                    features.codes[moved_rows, best_feature[node]] > best_code[node]
                )
                child = 2 * (np.cumsum(accept) - 1)[node] + go_right
                regroup = np.argsort(child, kind="stable")
                next_rows = moved_rows[regroup]
                next_groups = child[regroup]

        safe_weight = np.where(weight > 0, weight, 1.0)
        levels.append(
            (
                left,
                right,
                feature,
                threshold,
                totals,
                counts,
                weight,
                cost / safe_weight,
                np.full(n_level, depth, dtype=np.intp),
            )
        )
        n_nodes += n_level
        depth += 1
        rows, groups = next_rows, next_groups

    columns = [np.concatenate(parts) for parts in zip(*levels, strict=True)]
    return Tree(
        children_left=columns[0],
        children_right=columns[1],
        feature=columns[2],
        threshold=columns[3],
        stats=columns[4],
        n_node_samples=columns[5].astype(np.intp),
        weighted_n_node_samples=columns[6],
        impurity=columns[7],
        depth=columns[8],
        importances=np.maximum(importances, 0.0),
    )
