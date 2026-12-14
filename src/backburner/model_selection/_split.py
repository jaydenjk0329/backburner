"""Train/test splitting and cross-validation index generators."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator
from backburner.validation import check_array, check_random_state, check_scalar

__all__ = [
    "KFold",
    "StratifiedKFold",
    "group_train_test_split",
    "time_ordered_split",
    "train_test_split",
]

IndexArray = NDArray[np.intp]


def _n_samples(array: Any) -> int:
    if hasattr(array, "shape") and len(array.shape) > 0:
        return int(array.shape[0])
    return len(array)


def _check_lengths(arrays: tuple[Any, ...]) -> int:
    if not arrays:
        raise ValueError("At least one array is required.")
    lengths = [_n_samples(array) for array in arrays]
    if len(set(lengths)) != 1:
        raise ValueError(f"Arrays have inconsistent numbers of samples: {lengths}.")
    return lengths[0]


def _take(array: Any, indices: IndexArray) -> Any:
    """Select rows by position from an ndarray, a pandas object, or a list."""
    if hasattr(array, "iloc"):
        return array.iloc[indices]
    return np.asarray(array)[indices]


def _test_count(test_size: float | int, n: int, what: str = "samples") -> int:
    """Turn ``test_size`` into a count that leaves both sides non-empty."""
    if isinstance(test_size, numbers.Integral) and not isinstance(test_size, bool):
        check_scalar(test_size, "test_size", target_type=int, min_val=1)
        n_test = int(test_size)
    else:
        check_scalar(
            test_size,
            "test_size",
            target_type=float,
            min_val=0.0,
            max_val=1.0,
            include_min=False,
            include_max=False,
        )
        n_test = math.ceil(float(test_size) * n)
    if not 1 <= n_test <= n - 1:
        raise ValueError(
            f"test_size={test_size!r} gives {n_test} test and {n - n_test} "
            f"train {what} out of {n}; both sides need at least one."
        )
    return n_test


def _split_arrays(
    arrays: tuple[Any, ...], train: IndexArray, test: IndexArray
) -> list[Any]:
    result: list[Any] = []
    for array in arrays:
        result.extend([_take(array, train), _take(array, test)])
    return result


def train_test_split(
    *arrays: Any,
    test_size: float | int = 0.25,
    shuffle: bool = True,
    stratify: ArrayLike | None = None,
    random_state: int | np.random.Generator | None = None,
) -> list[Any]:
    r"""Split any number of aligned arrays into train and test parts.

    Every array is split with the same row indices, so rows stay aligned.

    With ``stratify``, each class :math:`c` with :math:`n_c` members
    contributes :math:`\lfloor n_c \cdot n_{test} / n \rfloor` test rows; the
    rows still missing from :math:`n_{test}` go one each to the classes with
    the largest fractional remainders. The class proportions of both parts
    therefore match the full data to within one row per class.

    Parameters
    ----------
    *arrays : sequence of array-likes with the same first dimension
        NumPy arrays, lists, or pandas objects (split with ``.iloc``).
    test_size : float or int, default=0.25
        A float in ``(0, 1)`` is the test fraction (rounded up to a whole
        row); an int is the number of test rows.
    shuffle : bool, default=True
        Shuffle before splitting. If False the last rows form the test set,
        and ``stratify`` must be None.
    stratify : array-like of shape (n_samples,), optional
        Class labels whose proportions should be preserved.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the shuffle.

    Returns
    -------
    list
        ``[a_train, a_test, b_train, b_test, ...]``, two entries per input.
        Lists come back as NumPy arrays.

    Raises
    ------
    TypeError, ValueError
        If the arrays differ in length, ``test_size`` leaves a side empty,
        ``stratify`` is combined with ``shuffle=False``, or a class is too
        small to appear on both sides.
    """
    n = _check_lengths(arrays)
    check_scalar(shuffle, "shuffle", target_type=bool)
    n_test = _test_count(test_size, n)
    if not shuffle:
        if stratify is not None:
            raise ValueError("stratify requires shuffle=True.")
        indices = np.arange(n, dtype=np.intp)
        return _split_arrays(arrays, indices[: n - n_test], indices[n - n_test :])

    rng = check_random_state(random_state)
    if stratify is None:
        permutation = rng.permutation(n)
        return _split_arrays(arrays, permutation[n_test:], permutation[:n_test])

    labels = check_array(stratify, name="stratify", ensure_2d=False, dtype=None)
    if labels.shape[0] != n:
        raise ValueError(
            f"stratify has {labels.shape[0]} samples but the arrays have {n}."
        )
    classes, encoded = np.unique(labels, return_inverse=True)
    counts = np.bincount(encoded, minlength=classes.shape[0])
    if counts.min() < 2:
        raise ValueError(
            "The least populated class in stratify has only 1 member; each "
            "class needs at least 2 to appear in both train and test."
        )
    n_classes = classes.shape[0]
    if n_test < n_classes or n - n_test < n_classes:
        raise ValueError(
            f"Both parts need at least one row per class ({n_classes} classes); "
            f"got {n - n_test} train and {n_test} test rows."
        )
    exact = counts * n_test / n
    per_class = np.floor(exact).astype(np.intp)
    remainder_order = np.argsort(-(exact - per_class), kind="stable")
    per_class[remainder_order[: n_test - per_class.sum()]] += 1
    # Keep at least one row of every class on each side, then restore the
    # requested total by adjusting the classes that are furthest from their
    # exact share. The size checks above guarantee this terminates.
    per_class = np.clip(per_class, 1, counts - 1)
    while per_class.sum() > n_test:
        excess = np.where(per_class > 1, per_class - exact, -np.inf)
        per_class[int(np.argmax(excess))] -= 1
    while per_class.sum() < n_test:
        deficit = np.where(per_class < counts - 1, exact - per_class, -np.inf)
        per_class[int(np.argmax(deficit))] += 1

    train_parts, test_parts = [], []
    for index in range(n_classes):
        members = rng.permutation(np.flatnonzero(encoded == index))
        test_parts.append(members[: per_class[index]])
        train_parts.append(members[per_class[index] :])
    # Shuffle again so the output is not grouped by class.
    train = rng.permutation(np.concatenate(train_parts))
    test = rng.permutation(np.concatenate(test_parts))
    return _split_arrays(arrays, train, test)


def group_train_test_split(
    *arrays: Any,
    groups: ArrayLike,
    test_size: float | int = 0.25,
    random_state: int | np.random.Generator | None = None,
) -> list[Any]:
    """Split arrays so that no group appears in both train and test.

    Whole groups are shuffled and assigned to one side. Use this when rows
    of the same entity (the same aircraft, customer, repository, ...) are
    correlated: a plain random split would let the model see the test
    entities during training and overstate its accuracy.

    Parameters
    ----------
    *arrays : sequence of array-likes with the same first dimension
        Data to split (NumPy arrays, lists, or pandas objects).
    groups : array-like of shape (n_samples,)
        Group identifier of every row.
    test_size : float or int, default=0.25
        A float in ``(0, 1)`` is the fraction of **groups** (not rows) put in
        the test set, rounded up; an int is the number of test groups. The
        fraction of test rows differs from it when group sizes are uneven.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the shuffle of the groups.

    Returns
    -------
    list
        ``[a_train, a_test, b_train, b_test, ...]``. Rows keep their original
        relative order within each part.

    Raises
    ------
    TypeError, ValueError
        If lengths differ, there are fewer than two groups, or ``test_size``
        leaves a side without groups.
    """
    n = _check_lengths(arrays)
    group_array = check_array(groups, name="groups", ensure_2d=False, dtype=None)
    if group_array.shape[0] != n:
        raise ValueError(
            f"groups has {group_array.shape[0]} samples but the arrays have {n}."
        )
    unique_groups, encoded = np.unique(group_array, return_inverse=True)
    n_groups = unique_groups.shape[0]
    if n_groups < 2:
        raise ValueError("At least two distinct groups are required to split.")
    n_test_groups = _test_count(test_size, n_groups, what="groups")
    rng = check_random_state(random_state)
    in_test_group = np.zeros(n_groups, dtype=bool)
    in_test_group[rng.permutation(n_groups)[:n_test_groups]] = True
    is_test = in_test_group[encoded]
    return _split_arrays(arrays, np.flatnonzero(~is_test), np.flatnonzero(is_test))


def time_ordered_split(
    times: ArrayLike,
    *,
    test_fraction: float | None = None,
    cutoff: Any = None,
) -> tuple[IndexArray, IndexArray]:
    """Split row indices so that training strictly precedes testing in time.

    ``train = {i : times[i] < c}`` and ``test = {i : times[i] >= c}`` for a
    cutoff ``c``, so every training time is strictly earlier than every test
    time. This mimics deployment, where a model only ever predicts the
    future, and avoids the look-ahead leakage of a random split.

    Give exactly one of ``test_fraction`` and ``cutoff``. With
    ``test_fraction`` the cutoff is the time of the row at position
    ``n - ceil(test_fraction * n)`` in sorted order. Rows that share the
    cutoff time all go to the test side, so with tied timestamps the test
    part can be slightly larger than requested; it is never smaller.

    Parameters
    ----------
    times : array-like of shape (n_samples,)
        Timestamp of every row: numbers, ``numpy.datetime64`` values, or a
        pandas datetime Series. The rows need not be sorted.
    test_fraction : float, optional
        Fraction of the latest rows to hold out, in ``(0, 1)``.
    cutoff : scalar, optional
        Explicit cutoff, comparable with ``times`` (for example
        ``numpy.datetime64("2024-01-01")``).

    Returns
    -------
    train_indices : ndarray of shape (n_train,)
    test_indices : ndarray of shape (n_test,)
        Ascending row positions.

    Raises
    ------
    TypeError, ValueError
        If ``times`` is not 1-dimensional, contains NaN or NaT, both or
        neither of ``test_fraction`` and ``cutoff`` are given, or one side
        would be empty.
    """
    if (test_fraction is None) == (cutoff is None):
        raise ValueError("Give exactly one of test_fraction and cutoff.")
    time_array = np.asarray(times)
    if time_array.ndim != 1:
        raise ValueError(
            f"times must be 1-dimensional; got an array with shape {time_array.shape}."
        )
    if time_array.dtype.kind not in "iufmM":
        raise ValueError(
            "times must be numeric or datetime64; got dtype "
            f"{time_array.dtype}. Convert strings with numpy.datetime64 or "
            "pandas.to_datetime first."
        )
    n = time_array.shape[0]
    if n < 2:
        raise ValueError(f"times has {n} sample(s); at least 2 required.")
    missing = (
        np.isnat(time_array)
        if time_array.dtype.kind in "mM"
        else ~np.isfinite(time_array)
    )
    if missing.any():
        raise ValueError("times contains NaN, infinity or NaT.")

    if cutoff is None:
        check_scalar(
            test_fraction,
            "test_fraction",
            target_type=float,
            min_val=0.0,
            max_val=1.0,
            include_min=False,
            include_max=False,
        )
        n_test = min(math.ceil(float(test_fraction) * n), n - 1)
        threshold = np.sort(time_array, kind="stable")[n - n_test]
    else:
        try:
            threshold = np.asarray(cutoff).astype(time_array.dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"cutoff={cutoff!r} is not comparable with times of dtype "
                f"{time_array.dtype}."
            ) from exc
    is_test = time_array >= threshold
    train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    if train.size == 0 or test.size == 0:
        raise ValueError(
            f"The cutoff {threshold!r} leaves {train.size} train and "
            f"{test.size} test rows; both sides need at least one."
        )
    return train, test


class KFold(BaseEstimator):
    """K-fold cross-validation index generator.

    The rows are cut into ``n_splits`` consecutive folds; the first
    ``n_samples % n_splits`` folds get one extra row. Each fold is the test
    set exactly once while the other folds form the training set, so every
    row is tested exactly once.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds, at least 2.
    shuffle : bool, default=False
        Shuffle the rows once before cutting the folds.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the shuffle; only used when ``shuffle=True``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.model_selection import KFold
    >>> [test.tolist() for _, test in KFold(n_splits=2).split(np.zeros((4, 1)))]
    [[0, 1], [2, 3]]
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _validate(self, n: int) -> None:
        check_scalar(self.n_splits, "n_splits", target_type=int, min_val=2)
        check_scalar(self.shuffle, "shuffle", target_type=bool)
        if self.n_splits > n:
            raise ValueError(
                f"n_splits={self.n_splits} is greater than the number of samples ({n})."
            )

    def get_n_splits(self) -> int:
        """Return the number of folds."""
        return int(self.n_splits)

    def split(self, X: Any, y: Any = None) -> Iterator[tuple[IndexArray, IndexArray]]:
        """Generate ``(train_indices, test_indices)`` for every fold.

        Parameters
        ----------
        X : array-like with ``n_samples`` rows
            Only its length is used.
        y : object, optional
            Ignored; present for API consistency.

        Yields
        ------
        train_indices : ndarray
        test_indices : ndarray
            Row positions, each ascending.

        Raises
        ------
        TypeError, ValueError
            If a parameter is invalid or ``n_splits > n_samples``.
        """
        n = _n_samples(X)
        self._validate(n)
        indices = np.arange(n, dtype=np.intp)
        if self.shuffle:
            indices = check_random_state(self.random_state).permutation(n)
        sizes = np.full(self.n_splits, n // self.n_splits, dtype=np.intp)
        sizes[: n % self.n_splits] += 1
        stops = np.cumsum(sizes)
        for start, stop in zip(stops - sizes, stops, strict=True):
            test = np.sort(indices[start:stop])
            train = np.sort(np.concatenate([indices[:start], indices[stop:]]))
            yield train, test


class StratifiedKFold(BaseEstimator):
    """K-fold cross-validation that preserves class proportions.

    The members of each class are dealt out to the folds one at a time, like
    cards, continuing around the table from one class to the next. Each
    fold therefore receives either ``floor`` or ``ceil`` of
    ``n_c / n_splits`` members of every class ``c``, and fold sizes differ
    by at most one.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds, at least 2.
    shuffle : bool, default=False
        Shuffle the members of each class before dealing. Without it, rows
        are dealt in their original order.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the shuffle; only used when ``shuffle=True``.

    Notes
    -----
    Every class needs at least ``n_splits`` members so that it appears in
    every test fold; otherwise ``split`` raises (scikit-learn only warns).
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(self) -> int:
        """Return the number of folds."""
        return int(self.n_splits)

    def split(self, X: Any, y: ArrayLike) -> Iterator[tuple[IndexArray, IndexArray]]:
        """Generate ``(train_indices, test_indices)`` for every fold.

        Parameters
        ----------
        X : array-like with ``n_samples`` rows
            Only its length is used.
        y : array-like of shape (n_samples,)
            Class labels to stratify by.

        Yields
        ------
        train_indices : ndarray
        test_indices : ndarray
            Row positions, each ascending.

        Raises
        ------
        TypeError, ValueError
            If a parameter is invalid, lengths differ, or a class has fewer
            than ``n_splits`` members.
        """
        check_scalar(self.n_splits, "n_splits", target_type=int, min_val=2)
        check_scalar(self.shuffle, "shuffle", target_type=bool)
        labels = check_array(y, name="y", ensure_2d=False, dtype=None)
        n = _n_samples(X)
        if labels.shape[0] != n:
            raise ValueError(
                f"X and y have inconsistent numbers of samples: {n} and "
                f"{labels.shape[0]}."
            )
        classes, encoded = np.unique(labels, return_inverse=True)
        counts = np.bincount(encoded, minlength=classes.shape[0])
        if counts.min() < self.n_splits:
            raise ValueError(
                f"The least populated class has {counts.min()} member(s), fewer "
                f"than n_splits={self.n_splits}."
            )
        rng = check_random_state(self.random_state) if self.shuffle else None
        fold_of = np.empty(n, dtype=np.intp)
        dealt = 0
        for index in range(classes.shape[0]):
            members = np.flatnonzero(encoded == index)
            if rng is not None:
                members = rng.permutation(members)
            fold_of[members] = (dealt + np.arange(members.size)) % self.n_splits
            dealt += members.size
        for fold in range(self.n_splits):
            is_test = fold_of == fold
            yield np.flatnonzero(~is_test), np.flatnonzero(is_test)
