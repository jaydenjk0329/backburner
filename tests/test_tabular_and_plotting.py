"""Tests for TabularPreprocessor and the shared plotting style."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from backburner import NotFittedError
from backburner.plotting import (
    MODEL_COLORS,
    ROLE_COLORS,
    model_color,
    role_color,
    use_style,
)
from backburner.preprocessing import TabularPreprocessor


@pytest.fixture
def train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "miles": [100.0, 200.0, 300.0],
            "stops": [0.0, 1.0, 2.0],
            "airline": ["DL", "UA", "DL"],
        }
    )


def test_hand_computed_design_matrix(train) -> None:
    prep = TabularPreprocessor(numeric=["miles", "stops"], categorical=["airline"])
    Z = prep.fit_transform(train)
    # miles: mean 200, population std sqrt(20000/3); stops: mean 1, std sqrt(2/3).
    z = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0 / 3.0)
    expected = np.column_stack([z, z, [1, 0, 1], [0, 1, 0]])
    np.testing.assert_allclose(Z, expected)
    assert prep.feature_names_ == ["miles", "stops", "airline=DL", "airline=UA"]
    assert prep.n_features_out_ == 4 and prep.n_features_in_ == 3


def test_statistics_come_from_fit_rows_only(train) -> None:
    prep = TabularPreprocessor(numeric=["miles"], categorical=["airline"]).fit(train)
    test = pd.DataFrame({"miles": [200.0, 10_000.0], "airline": ["UA", "F9"]})
    Z = prep.transform(test)
    # 200 is the *training* mean, so it maps to exactly 0 whatever else is in test.
    assert Z[0, 0] == pytest.approx(0.0)
    # F9 never appeared in training: all indicator columns are zero.
    np.testing.assert_array_equal(Z[1, 1:], [0.0, 0.0])
    np.testing.assert_array_equal(Z[0, 1:], [0.0, 1.0])


def test_options_scale_passthrough_and_reference_level(train) -> None:
    raw = TabularPreprocessor(numeric=["miles"], scale=False).fit_transform(train)
    np.testing.assert_array_equal(raw[:, 0], [100.0, 200.0, 300.0])

    # A passthrough column is copied unscaled, between numeric and indicators.
    flags = TabularPreprocessor(
        numeric=["miles"], passthrough=["stops"], categorical=["airline"]
    ).fit(train)
    assert flags.feature_names_ == ["miles", "stops", "airline=DL", "airline=UA"]
    np.testing.assert_array_equal(flags.transform(train)[:, 1], [0.0, 1.0, 2.0])

    # The dropped reference is the MOST FREQUENT level (DL: 2 rows), not the
    # alphabetically first by accident: add an earlier-sorting rare level.
    more = pd.concat(
        [train, pd.DataFrame({"miles": [1.0], "stops": [0.0], "airline": ["AA"]})]
    )
    dropped = TabularPreprocessor(
        numeric=["miles"], categorical=["airline"], drop_reference=True
    ).fit(more)
    assert dropped.reference_levels_ == {"airline": "DL"}
    assert dropped.feature_names_ == ["miles", "airline=AA", "airline=UA"]
    # A reference-level row has all indicators equal to zero.
    np.testing.assert_array_equal(dropped.transform(more)[0, 1:], [0.0, 0.0])

    only_cat = TabularPreprocessor(numeric=[], categorical=["airline"]).fit(train)
    assert only_cat.transform(train).shape == (3, 2)


def test_rare_categories_are_grouped_into_other() -> None:
    frame = pd.DataFrame({"airline": ["DL"] * 5 + ["UA"] * 3 + ["F9", "SY"]})
    prep = TabularPreprocessor(
        numeric=[], categorical=["airline"], min_category_count=3
    ).fit(frame)
    assert prep.kept_categories_ == {"airline": ["DL", "UA"]}
    assert prep.feature_names_ == ["airline=DL", "airline=UA", "airline=other"]
    Z = prep.transform(frame)
    np.testing.assert_array_equal(Z.sum(axis=0), [5.0, 3.0, 2.0])
    # A category never seen in fit also lands in "other", not in a real level.
    unseen = prep.transform(pd.DataFrame({"airline": ["NK"]}))
    np.testing.assert_array_equal(unseen, [[0.0, 0.0, 1.0]])
    # With no grouping there is no "other" level: unseen rows are all zero.
    plain = TabularPreprocessor(numeric=[], categorical=["airline"]).fit(frame)
    assert "airline=other" not in plain.feature_names_
    assert plain.transform(pd.DataFrame({"airline": ["NK"]})).sum() == 0.0
    # Grouping must not silently absorb a real category called "other".
    clash = pd.DataFrame({"airline": ["other", "DL", "DL"]})
    with pytest.raises(ValueError, match="already contains a category named"):
        TabularPreprocessor(
            numeric=[], categorical=["airline"], min_category_count=2
        ).fit(clash)


def test_does_not_mutate_input(train) -> None:
    before = train.copy()
    TabularPreprocessor(numeric=["miles"], categorical=["airline"]).fit_transform(train)
    pd.testing.assert_frame_equal(train, before)


def test_invalid_use_raises(train) -> None:
    prep = TabularPreprocessor(numeric=["miles"], categorical=["airline"])
    with pytest.raises(NotFittedError):
        prep.transform(train)
    with pytest.raises(TypeError, match="DataFrame"):
        prep.fit(train.to_numpy())
    with pytest.raises(ValueError, match="missing required"):
        TabularPreprocessor(numeric=["nope"]).fit(train)
    with pytest.raises(ValueError, match="more than once"):
        TabularPreprocessor(numeric=["miles"], categorical=["miles"]).fit(train)
    with pytest.raises(ValueError, match="At least one column"):
        TabularPreprocessor(numeric=[]).fit(train)
    with pytest.raises(TypeError, match="scale"):
        TabularPreprocessor(numeric=["miles"], scale="yes").fit(train)
    with pytest.raises(ValueError, match="min_category_count"):
        TabularPreprocessor(numeric=["miles"], min_category_count=0).fit(train)
    holes = train.assign(miles=[1.0, np.nan, 3.0])
    with pytest.raises(ValueError, match="missing values"):
        prep.fit(holes)
    prep.fit(train)
    with pytest.raises(ValueError, match="missing values"):
        prep.transform(holes)
    with pytest.raises(ValueError, match="0 rows"):
        prep.transform(train.iloc[:0])


def test_plotting_palette_is_semantic_and_stable() -> None:
    assert model_color("Random forest") == MODEL_COLORS["Random forest"]
    assert role_color("test") == ROLE_COLORS["test"]
    # The two classes shown together and train/valid/test must be distinguishable.
    assert ROLE_COLORS["rises"] != ROLE_COLORS["not_rises"]
    assert len({ROLE_COLORS[k] for k in ("train", "valid", "test")}) == 3
    with pytest.raises(KeyError, match="Known models"):
        model_color("Perceptron 9000")
    with pytest.raises(KeyError, match="Known roles"):
        role_color("holdout")


def test_use_style_sets_shared_defaults() -> None:
    with mpl.rc_context():
        use_style()
        assert mpl.rcParams["figure.constrained_layout.use"] is True
        assert mpl.rcParams["axes.spines.top"] is False
        assert tuple(mpl.rcParams["figure.figsize"]) == (7.0, 4.2)
