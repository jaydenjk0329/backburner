"""Tests for backburner.model_selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backburner.model_selection import (
    KFold,
    StratifiedKFold,
    group_train_test_split,
    time_ordered_split,
    train_test_split,
)


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    X = np.arange(200).reshape(100, 2)
    y = np.array([0] * 70 + [1] * 20 + [2] * 10)
    return X, y


# ------------------------------------------------------------- train_test_split


def test_split_is_a_partition_and_keeps_rows_aligned(data) -> None:
    X, y = data
    ids = np.arange(100)
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, ids, test_size=0.3, random_state=0
    )
    assert len(id_te) == 30 and len(id_tr) == 70
    assert set(id_tr.tolist()).isdisjoint(id_te.tolist())
    assert sorted(id_tr.tolist() + id_te.tolist()) == list(range(100))
    # Every array was cut with the same indices.
    np.testing.assert_array_equal(X_tr, X[id_tr])
    np.testing.assert_array_equal(X_te, X[id_te])
    np.testing.assert_array_equal(y_tr, y[id_tr])
    np.testing.assert_array_equal(y_te, y[id_te])
    # Shuffled: the test rows are not simply the tail.
    assert id_te.tolist() != list(range(70, 100))


@pytest.mark.parametrize(
    ("test_size", "expected"), [(0.25, 25), (0.101, 11), (7, 7), (0.99, 99)]
)
def test_split_test_size(data, test_size, expected) -> None:
    X, _ = data
    X_tr, X_te = train_test_split(X, test_size=test_size, random_state=0)
    assert len(X_te) == expected and len(X_tr) == 100 - expected


def test_split_without_shuffle_takes_the_tail(data) -> None:
    X, y = data
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)
    np.testing.assert_array_equal(X_tr, X[:80])
    np.testing.assert_array_equal(X_te, X[80:])
    np.testing.assert_array_equal(y_te, y[80:])


def test_split_is_deterministic_and_seed_dependent(data) -> None:
    X, _ = data
    first = train_test_split(X, random_state=4)
    second = train_test_split(X, random_state=4)
    other = train_test_split(X, random_state=5)
    np.testing.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[1], other[1])


def test_stratified_split_preserves_class_proportions(data) -> None:
    X, y = data
    ids = np.arange(100)
    id_tr, id_te, y_tr, y_te = train_test_split(
        ids, y, test_size=0.2, stratify=y, random_state=1
    )
    # 70/20/10 with a 20% test share -> exactly 14/4/2 and 56/16/8.
    assert np.bincount(y_te).tolist() == [14, 4, 2]
    assert np.bincount(y_tr).tolist() == [56, 16, 8]
    assert sorted(id_tr.tolist() + id_te.tolist()) == list(range(100))
    np.testing.assert_array_equal(y_te, y[id_te])
    # The output is not grouped by class.
    assert y_te.tolist() != sorted(y_te.tolist())


def test_stratified_split_with_uneven_counts_and_string_labels() -> None:
    y = np.array(["late"] * 7 + ["ontime"] * 26)
    ids = np.arange(33)
    _, id_te = train_test_split(ids, test_size=0.3, stratify=y, random_state=0)
    assert len(id_te) == 10  # ceil(0.3 * 33)
    n_late = int(np.sum(y[id_te] == "late"))
    # Exact share is 7 * 10 / 33 = 2.12 -> 2 late rows, 8 on-time rows.
    assert n_late == 2


def test_stratified_split_rare_class_is_on_both_sides() -> None:
    y = np.array([0] * 98 + [1] * 2)
    _, y_te = train_test_split(y, test_size=0.1, stratify=y, random_state=0)
    # The exact share of the rare class is 0.2 rows, which would round to
    # zero; it still gets one test row and the total stays at 10.
    assert np.bincount(y_te, minlength=2).tolist() == [9, 1]


def test_split_accepts_lists_and_pandas() -> None:
    frame = pd.DataFrame({"a": range(10), "b": list("abcdefghij")})
    series = pd.Series(range(10, 20), index=list("klmnopqrst"))
    f_tr, f_te, s_tr, s_te, l_tr, l_te = train_test_split(
        frame, series, list(range(10)), test_size=0.3, random_state=0
    )
    assert isinstance(f_te, pd.DataFrame) and isinstance(s_te, pd.Series)
    assert isinstance(l_te, np.ndarray)
    assert f_te["a"].tolist() == l_te.tolist()
    assert (s_te.to_numpy() - 10).tolist() == l_te.tolist()
    assert len(f_tr) == 7 and len(s_tr) == 7 and len(l_tr) == 7


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"test_size": 0.0}, ValueError, "test_size"),
        ({"test_size": 1.0}, ValueError, "test_size"),
        ({"test_size": 100}, ValueError, "both sides"),
        ({"test_size": "half"}, TypeError, "test_size"),
        ({"shuffle": False, "stratify": np.zeros(100)}, ValueError, "shuffle"),
        ({"stratify": np.zeros(99)}, ValueError, "stratify"),
        ({"stratify": np.arange(100)}, ValueError, "only 1 member"),
        ({"random_state": -1}, ValueError, "random_state"),
    ],
)
def test_split_invalid_arguments(data, kwargs, error, match) -> None:
    X, _ = data
    with pytest.raises(error, match=match):
        train_test_split(X, **kwargs)


def test_split_invalid_arrays(data) -> None:
    X, y = data
    with pytest.raises(ValueError, match="At least one array"):
        train_test_split()
    with pytest.raises(ValueError, match="inconsistent"):
        train_test_split(X, y[:50])


# ----------------------------------------------------------------------- KFold


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize(("n", "k"), [(10, 5), (11, 3), (7, 7), (100, 6)])
def test_kfold_tests_every_row_exactly_once(n, k, shuffle) -> None:
    splitter = KFold(n_splits=k, shuffle=shuffle, random_state=0)
    seen = []
    sizes = []
    for train, test in splitter.split(np.zeros((n, 2))):
        assert set(train.tolist()).isdisjoint(test.tolist())
        assert len(train) + len(test) == n
        assert train.dtype == np.intp and test.dtype == np.intp
        seen.extend(test.tolist())
        sizes.append(len(test))
    assert sorted(seen) == list(range(n))
    assert len(sizes) == k == splitter.get_n_splits()
    assert max(sizes) - min(sizes) <= 1


def test_kfold_by_hand() -> None:
    # 5 rows in 2 folds: the first fold gets the extra row.
    folds = list(KFold(n_splits=2).split(np.zeros((5, 1))))
    assert [test.tolist() for _, test in folds] == [[0, 1, 2], [3, 4]]
    assert [train.tolist() for train, _ in folds] == [[3, 4], [0, 1, 2]]


def test_kfold_shuffle_is_deterministic() -> None:
    X = np.zeros((20, 1))
    first = [t.tolist() for _, t in KFold(4, shuffle=True, random_state=3).split(X)]
    second = [t.tolist() for _, t in KFold(4, shuffle=True, random_state=3).split(X)]
    plain = [t.tolist() for _, t in KFold(4).split(X)]
    assert first == second
    assert first != plain


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"n_splits": 1}, ValueError),
        ({"n_splits": 11}, ValueError),
        ({"n_splits": 2.0}, TypeError),
        ({"shuffle": "yes"}, TypeError),
    ],
)
def test_kfold_invalid(params, error) -> None:
    with pytest.raises(error):
        list(KFold(**params).split(np.zeros((10, 1))))


# ------------------------------------------------------------- StratifiedKFold


@pytest.mark.parametrize("shuffle", [False, True])
def test_stratified_kfold_partition_and_proportions(data, shuffle) -> None:
    X, y = data
    splitter = StratifiedKFold(n_splits=5, shuffle=shuffle, random_state=0)
    seen = []
    for train, test in splitter.split(X, y):
        assert set(train.tolist()).isdisjoint(test.tolist())
        assert len(train) + len(test) == 100
        # 70/20/10 over 5 folds -> exactly 14/4/2 in every test fold.
        assert np.bincount(y[test]).tolist() == [14, 4, 2]
        seen.extend(test.tolist())
    assert sorted(seen) == list(range(100))


def test_stratified_kfold_uneven_counts_differ_by_at_most_one() -> None:
    y = np.array(["a"] * 23 + ["b"] * 11 + ["c"] * 7)
    rng = np.random.default_rng(0)
    y = y[rng.permutation(len(y))]
    sizes = []
    for _, test in StratifiedKFold(n_splits=4).split(np.zeros(len(y)), y):
        sizes.append(len(test))
        for label, total in (("a", 23), ("b", 11), ("c", 7)):
            count = int(np.sum(y[test] == label))
            assert total // 4 <= count <= -(-total // 4)
    assert sum(sizes) == 41 and max(sizes) - min(sizes) <= 1


def test_stratified_kfold_determinism(data) -> None:
    X, y = data
    make = lambda seed: [  # noqa: E731
        t.tolist()
        for _, t in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
    ]
    assert make(1) == make(1)
    assert make(1) != make(2)


def test_stratified_kfold_invalid(data) -> None:
    X, y = data
    with pytest.raises(ValueError, match="fewer than n_splits"):
        list(StratifiedKFold(n_splits=11).split(X, y))
    with pytest.raises(ValueError, match="inconsistent"):
        list(StratifiedKFold().split(X, y[:50]))
    with pytest.raises(ValueError):
        list(StratifiedKFold(n_splits=1).split(X, y))


# ------------------------------------------------------ group_train_test_split


def test_group_split_keeps_groups_on_one_side() -> None:
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 30, size=400)
    ids = np.arange(400)
    X = rng.normal(size=(400, 3))
    X_tr, X_te, id_tr, id_te = group_train_test_split(
        X, ids, groups=groups, test_size=0.2, random_state=0
    )
    train_groups, test_groups = set(groups[id_tr]), set(groups[id_te])
    assert train_groups.isdisjoint(test_groups)
    assert len(test_groups) == 6 and len(train_groups) == 24
    assert sorted(id_tr.tolist() + id_te.tolist()) == list(range(400))
    np.testing.assert_array_equal(X_te, X[id_te])
    # Rows keep their original order within each side.
    assert np.all(np.diff(id_tr) > 0) and np.all(np.diff(id_te) > 0)


def test_group_split_string_groups_and_determinism() -> None:
    groups = np.array(["N1", "N2", "N3", "N4"] * 5)
    ids = np.arange(20)
    first = group_train_test_split(ids, groups=groups, test_size=1, random_state=7)
    second = group_train_test_split(ids, groups=groups, test_size=1, random_state=7)
    np.testing.assert_array_equal(first[1], second[1])
    assert len(set(groups[first[1]])) == 1 and len(first[1]) == 5
    picks = {
        groups[
            group_train_test_split(ids, groups=groups, test_size=1, random_state=s)[1]
        ][0]
        for s in range(30)
    }
    assert len(picks) > 1


def test_group_split_invalid() -> None:
    ids = np.arange(6)
    with pytest.raises(ValueError, match="two distinct groups"):
        group_train_test_split(ids, groups=np.zeros(6))
    with pytest.raises(ValueError, match="groups has"):
        group_train_test_split(ids, groups=np.arange(5))
    with pytest.raises(ValueError, match="both sides"):
        group_train_test_split(ids, groups=np.array([0, 0, 0, 1, 1, 1]), test_size=2)


# ---------------------------------------------------------- time_ordered_split


def test_time_split_by_fraction_unsorted_input() -> None:
    times = np.array([5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 0.0])
    train, test = time_ordered_split(times, test_fraction=0.3)
    assert sorted(times[test].tolist()) == [7.0, 8.0, 9.0]
    assert times[train].max() < times[test].min()
    assert sorted(train.tolist() + test.tolist()) == list(range(10))
    assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)


def test_time_split_ties_go_to_test_so_order_stays_strict() -> None:
    times = np.array([1, 2, 3, 3, 3, 4])
    # One third would be the last two rows (3, 4), but the other 3s share the
    # cutoff time, so all of them move to the test side.
    train, test = time_ordered_split(times, test_fraction=1 / 3)
    assert times[train].tolist() == [1, 2]
    assert times[test].tolist() == [3, 3, 3, 4]
    assert times[train].max() < times[test].min()


@pytest.mark.parametrize("seed", range(5))
def test_time_split_is_always_strictly_ordered(seed) -> None:
    rng = np.random.default_rng(seed)
    times = rng.integers(0, 40, size=300)  # many ties
    for fraction in (0.05, 0.2, 0.5, 0.9):
        train, test = time_ordered_split(times, test_fraction=fraction)
        assert times[train].max() < times[test].min()
        assert len(test) >= np.ceil(fraction * 300)
        assert len(train) + len(test) == 300
        assert set(train.tolist()).isdisjoint(test.tolist())


def test_time_split_with_datetime_cutoff() -> None:
    dates = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    train, test = time_ordered_split(dates, cutoff=np.datetime64("2024-01-08"))
    assert train.tolist() == list(range(7)) and test.tolist() == [7, 8, 9]
    train, test = time_ordered_split(dates.to_numpy(), test_fraction=0.2)
    assert test.tolist() == [8, 9]
    train, test = time_ordered_split(np.arange(10.0), cutoff=4.5)
    assert train.tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("times", "kwargs", "match"),
    [
        (np.arange(5.0), {}, "exactly one"),
        (np.arange(5.0), {"test_fraction": 0.2, "cutoff": 3.0}, "exactly one"),
        (np.arange(5.0), {"cutoff": 100.0}, "both sides"),
        (np.arange(5.0), {"cutoff": 0.0}, "both sides"),
        (np.full(5, 2.0), {"test_fraction": 0.4}, "both sides"),
        (np.array([1.0, np.nan]), {"test_fraction": 0.5}, "NaN"),
        (np.array(["2024-01-01", "NaT"], dtype="M8[D]"), {"test_fraction": 0.5}, "NaT"),
        (np.zeros((3, 2)), {"test_fraction": 0.5}, "1-dimensional"),
        (np.array(["a", "b"]), {"test_fraction": 0.5}, "numeric or datetime64"),
        (np.arange(5.0), {"test_fraction": 1.0}, "test_fraction"),
        (np.array([1.0]), {"test_fraction": 0.5}, "at least 2"),
    ],
)
def test_time_split_invalid(times, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        time_ordered_split(times, **kwargs)
