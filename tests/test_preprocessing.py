"""Tests for backburner.preprocessing scalers and OneHotEncoder."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler as SkMinMaxScaler
from sklearn.preprocessing import OneHotEncoder as SkOneHotEncoder
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from backburner import NotFittedError
from backburner.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


@pytest.fixture
def numeric_data() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(loc=[0.0, 50.0, -3.0], scale=[1.0, 20.0, 0.01], size=(120, 3))


@pytest.fixture
def categorical_data() -> np.ndarray:
    rng = np.random.default_rng(1)
    airline = rng.choice(["AA", "DL", "UA", "WN"], size=60)
    origin = rng.choice(["IAH", "HOU", "DFW"], size=60)
    return np.column_stack([airline, origin]).astype(object)


# ---------------------------------------------------------------- StandardScaler


def test_standard_scaler_by_hand() -> None:
    # Column 0: mean 2, population std sqrt(2/3). Column 1 is constant.
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]])
    scaler = StandardScaler().fit(X)
    assert scaler.mean_ == pytest.approx([2.0, 7.0])
    assert scaler.var_ == pytest.approx([2.0 / 3.0, 0.0])
    assert scaler.scale_ == pytest.approx([np.sqrt(2.0 / 3.0), 1.0])
    Z = scaler.transform(X)
    np.testing.assert_allclose(Z[:, 0], [-np.sqrt(1.5), 0.0, np.sqrt(1.5)])
    # The constant column maps to exactly zero, with no division by zero.
    np.testing.assert_array_equal(Z[:, 1], 0.0)


def test_standard_scaler_output_has_zero_mean_unit_variance(numeric_data) -> None:
    Z = StandardScaler().fit_transform(numeric_data)
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(Z.std(axis=0), 1.0, atol=1e-10)


@pytest.mark.parametrize(
    ("with_mean", "with_std"), [(True, True), (True, False), (False, True)]
)
def test_standard_scaler_matches_sklearn(numeric_data, with_mean, with_std) -> None:
    ours = StandardScaler(with_mean=with_mean, with_std=with_std).fit(numeric_data)
    ref = SkStandardScaler(with_mean=with_mean, with_std=with_std).fit(numeric_data)
    X_new = numeric_data[:10] * 1.7 + 0.3
    np.testing.assert_allclose(ours.transform(X_new), ref.transform(X_new), atol=1e-10)
    np.testing.assert_allclose(ours.mean_, ref.mean_)
    if with_std:
        # scikit-learn sets var_ to None when with_std=False; this package
        # always stores it, so it is only comparable when with_std=True.
        np.testing.assert_allclose(ours.var_, ref.var_)
    else:
        np.testing.assert_allclose(ours.var_, numeric_data.var(axis=0))


def test_standard_scaler_nearly_constant_column_is_not_blown_up() -> None:
    # 0.1 repeated has a round-off-level variance, not an exact zero.
    X = np.column_stack([np.full(50, 0.1) + 0.2, np.arange(50.0)])
    Z = StandardScaler().fit_transform(X)
    assert np.all(np.abs(Z[:, 0]) < 1e-9)


def test_standard_scaler_learns_only_from_fit_data(numeric_data) -> None:
    train, test = numeric_data[:80], numeric_data[80:] + 100.0
    scaler = StandardScaler().fit(train)
    mean_before, scale_before = scaler.mean_.copy(), scaler.scale_.copy()
    Z_test = scaler.transform(test)
    np.testing.assert_array_equal(scaler.mean_, mean_before)
    np.testing.assert_array_equal(scaler.scale_, scale_before)
    np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
    # Shifted test data must not be re-centered to zero.
    assert np.all(Z_test.mean(axis=0) > 1.0)


@pytest.mark.parametrize("scaler_class", [StandardScaler, MinMaxScaler])
def test_scaler_inverse_transform_roundtrip(numeric_data, scaler_class) -> None:
    scaler = scaler_class().fit(numeric_data)
    Z = scaler.transform(numeric_data)
    np.testing.assert_allclose(scaler.inverse_transform(Z), numeric_data, atol=1e-9)


@pytest.mark.parametrize("scaler_class", [StandardScaler, MinMaxScaler])
def test_scaler_contract(numeric_data, scaler_class) -> None:
    X_copy = numeric_data.copy()
    scaler = scaler_class()
    with pytest.raises(NotFittedError):
        scaler.transform(numeric_data)
    assert scaler.fit(numeric_data) is scaler
    Z = scaler.transform(numeric_data)
    assert Z.shape == numeric_data.shape and Z.dtype == np.float64
    assert scaler.n_features_in_ == 3
    np.testing.assert_array_equal(numeric_data, X_copy)
    with pytest.raises(ValueError, match="3 features"):
        scaler.transform(numeric_data[:, :2])
    with pytest.raises(ValueError, match="NaN"):
        scaler_class().fit(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError, match="2-dimensional"):
        scaler_class().fit(np.arange(4.0))


def test_standard_scaler_invalid_params() -> None:
    with pytest.raises(TypeError):
        StandardScaler(with_mean=1).fit(np.zeros((2, 1)))


# ------------------------------------------------------------------ MinMaxScaler


def test_minmax_scaler_by_hand() -> None:
    X = np.array([[1.0, 5.0], [3.0, 5.0], [2.0, 5.0]])
    scaler = MinMaxScaler().fit(X)
    assert scaler.data_min_ == pytest.approx([1.0, 5.0])
    assert scaler.data_max_ == pytest.approx([3.0, 5.0])
    Z = scaler.transform(X)
    # Constant column maps to the lower bound without dividing by zero.
    np.testing.assert_allclose(Z, [[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
    assert np.all(np.isfinite(Z))


def test_minmax_scaler_custom_range_and_out_of_range_values() -> None:
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(np.array([[0.0], [10.0]]))
    Z = scaler.transform(np.array([[0.0], [5.0], [10.0], [20.0]]))
    # 20 lies outside the training range and is extrapolated, not clipped.
    np.testing.assert_allclose(Z.ravel(), [-1.0, 0.0, 1.0, 3.0])


@pytest.mark.parametrize("feature_range", [(0.0, 1.0), (-2.0, 5.0)])
def test_minmax_scaler_matches_sklearn(numeric_data, feature_range) -> None:
    X = np.column_stack([numeric_data, np.full(len(numeric_data), 4.0)])
    ours = MinMaxScaler(feature_range=feature_range).fit(X)
    ref = SkMinMaxScaler(feature_range=feature_range).fit(X)
    X_new = X[:10] * 1.3
    np.testing.assert_allclose(ours.transform(X_new), ref.transform(X_new), atol=1e-10)
    np.testing.assert_allclose(ours.scale_, ref.scale_)
    np.testing.assert_allclose(ours.min_, ref.min_)


@pytest.mark.parametrize(
    ("feature_range", "error"),
    [((1.0, 1.0), ValueError), ((2.0, 1.0), ValueError), (1.0, TypeError)],
)
def test_minmax_scaler_invalid_range(feature_range, error) -> None:
    with pytest.raises(error):
        MinMaxScaler(feature_range=feature_range).fit(np.zeros((2, 1)))


# ----------------------------------------------------------------- OneHotEncoder


def test_one_hot_by_hand() -> None:
    X = np.array([["red", "S"], ["blue", "M"], ["red", "M"]], dtype=object)
    encoder = OneHotEncoder().fit(X)
    assert [c.tolist() for c in encoder.categories_] == [["blue", "red"], ["M", "S"]]
    # Columns: color=blue, color=red, size=M, size=S.
    expected = np.array(
        [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]]
    )
    np.testing.assert_array_equal(encoder.transform(X), expected)
    assert encoder.get_feature_names(["color", "size"]) == [
        "color=blue",
        "color=red",
        "size=M",
        "size=S",
    ]
    assert encoder.get_feature_names() == ["x0=blue", "x0=red", "x1=M", "x1=S"]


def test_one_hot_drop_first_by_hand() -> None:
    X = np.array([["a"], ["b"], ["c"]], dtype=object)
    encoder = OneHotEncoder(drop_first=True).fit(X)
    np.testing.assert_array_equal(
        encoder.transform(X), [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    )
    assert encoder.get_feature_names(["f"]) == ["f=b", "f=c"]
    assert encoder.n_features_out_ == 2


def test_one_hot_unknown_category_error_names_the_value() -> None:
    encoder = OneHotEncoder().fit(np.array([["AA"], ["DL"]], dtype=object))
    with pytest.raises(ValueError, match="'ZZ'"):
        encoder.transform(np.array([["ZZ"]], dtype=object))


def test_one_hot_unknown_category_ignored_is_all_zero() -> None:
    encoder = OneHotEncoder(handle_unknown="ignore").fit(
        np.array([["AA", "IAH"], ["DL", "HOU"]], dtype=object)
    )
    Z = encoder.transform(np.array([["ZZ", "IAH"], ["DL", "???"]], dtype=object))
    np.testing.assert_array_equal(Z, [[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]])


@pytest.mark.parametrize("drop_first", [False, True])
def test_one_hot_matches_sklearn(categorical_data, drop_first) -> None:
    train, test = categorical_data[:40], categorical_data[40:]
    ours = OneHotEncoder(drop_first=drop_first).fit(train)
    ref = SkOneHotEncoder(
        sparse_output=False, drop="first" if drop_first else None
    ).fit(train)
    np.testing.assert_array_equal(ours.transform(test), ref.transform(test))
    for mine, theirs in zip(ours.categories_, ref.categories_, strict=True):
        assert mine.tolist() == theirs.tolist()


def test_one_hot_matches_sklearn_with_unknowns(categorical_data) -> None:
    train = categorical_data[:40]
    test = categorical_data[40:].copy()
    test[0, 0] = "NEW"
    test[3, 1] = "XXX"
    ours = OneHotEncoder(handle_unknown="ignore").fit(train)
    ref = SkOneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(train)
    np.testing.assert_array_equal(ours.transform(test), ref.transform(test))


def test_one_hot_learns_only_from_fit_data() -> None:
    train = np.array([["AA"], ["DL"]], dtype=object)
    test = np.array([["UA"], ["AA"]], dtype=object)
    encoder = OneHotEncoder(handle_unknown="ignore").fit(train)
    Z = encoder.transform(test)
    # "UA" was never in the training data, so it gets no column.
    assert Z.shape == (2, 2)
    assert [c.tolist() for c in encoder.categories_] == [["AA", "DL"]]


def test_one_hot_accepts_dataframe_string_and_numeric_columns() -> None:
    frame = pd.DataFrame({"airline": ["AA", "DL", "AA"], "month": [1, 12, 1]})
    encoder = OneHotEncoder().fit(frame)
    assert encoder.feature_names_in_ == ["airline", "month"]
    assert encoder.get_feature_names() == [
        "airline=AA",
        "airline=DL",
        "month=1",
        "month=12",
    ]
    Z = encoder.transform(frame)
    assert Z.dtype == np.float64 and Z.shape == (3, 4)
    np.testing.assert_array_equal(Z.sum(axis=1), 2.0)
    # A NumPy string (non-object) array works too.
    str_array = np.array([["AA"], ["DL"]])
    np.testing.assert_array_equal(
        OneHotEncoder().fit_transform(str_array), [[1.0, 0.0], [0.0, 1.0]]
    )


def test_one_hot_rows_sum_to_number_of_columns(categorical_data) -> None:
    Z = OneHotEncoder().fit_transform(categorical_data)
    np.testing.assert_array_equal(Z.sum(axis=1), 2.0)
    assert set(np.unique(Z)) == {0.0, 1.0}


@pytest.mark.parametrize(
    ("X", "match"),
    [
        (np.array(["a", "b"], dtype=object), "2-dimensional"),
        (np.array([["a"], [None]], dtype=object), "missing"),
        (np.array([["a"], [np.nan]], dtype=object), "missing"),
        (np.array([["a"], [1]], dtype=object), "cannot be ordered"),
        (np.empty((0, 2), dtype=object), "at least one row"),
    ],
)
def test_one_hot_invalid_data(X, match) -> None:
    with pytest.raises(ValueError, match=match):
        OneHotEncoder().fit(X)


def test_one_hot_contract() -> None:
    X = np.array([["a", "x"], ["b", "y"]], dtype=object)
    with pytest.raises(NotFittedError):
        OneHotEncoder().transform(X)
    with pytest.raises(NotFittedError):
        OneHotEncoder().get_feature_names()
    with pytest.raises(ValueError, match="handle_unknown"):
        OneHotEncoder(handle_unknown="skip").fit(X)
    with pytest.raises(TypeError):
        OneHotEncoder(drop_first="yes").fit(X)
    encoder = OneHotEncoder().fit(X)
    with pytest.raises(ValueError, match="2 features"):
        encoder.transform(X[:, :1])
    with pytest.raises(ValueError, match="input_features"):
        encoder.get_feature_names(["only_one"])
    X_copy = X.copy()
    encoder.transform(X)
    np.testing.assert_array_equal(X, X_copy)
