"""Tests for backburner.decomposition.PCA."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA

from backburner import NotFittedError
from backburner.decomposition import PCA


@pytest.fixture
def correlated_data() -> np.ndarray:
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(150, 3)) * np.array([5.0, 2.0, 0.5])
    mixing = rng.normal(size=(3, 6))
    return latent @ mixing + rng.normal(scale=0.1, size=(150, 6)) + 10.0


def test_points_on_a_line_by_hand() -> None:
    # Points on y = x: the only direction with variance is (1, 1)/sqrt(2).
    # Projections are (-sqrt2, 0, sqrt2), so variance = (2 + 0 + 2) / 2 = 2
    # and the singular value is sqrt(4) = 2.
    X = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.mean_, [0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(pca.components_[0], [1, 1] / np.sqrt(2), atol=1e-12)
    np.testing.assert_allclose(pca.explained_variance_, [2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pca.explained_variance_ratio_, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(pca.singular_values_, [2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        pca.transform(X)[:, 0], [-np.sqrt(2), 0.0, np.sqrt(2)], atol=1e-12
    )


def test_axis_aligned_by_hand() -> None:
    # Diagonal covariance: variance 4*(2/3)... computed directly below.
    # x has values (-3, 0, 3) -> sample variance 9; y has (1, -2, 1) -> 3.
    X = np.array([[-3.0, 1.0], [0.0, -2.0], [3.0, 1.0]])
    pca = PCA().fit(X)
    np.testing.assert_allclose(pca.explained_variance_, [9.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(np.abs(pca.components_), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(pca.explained_variance_ratio_, [0.75, 0.25])


def test_components_are_orthonormal(correlated_data) -> None:
    pca = PCA().fit(correlated_data)
    gram = pca.components_ @ pca.components_.T
    np.testing.assert_allclose(gram, np.eye(pca.n_components_), atol=1e-10)


def test_sign_convention_largest_loading_positive(correlated_data) -> None:
    pca = PCA().fit(correlated_data)
    pivots = np.argmax(np.abs(pca.components_), axis=1)
    assert np.all(pca.components_[np.arange(pca.n_components_), pivots] > 0)
    # Negating the data spans the same subspace; the convention must give the
    # same components, not their negatives.
    flipped = PCA().fit(-correlated_data + 3.0)
    np.testing.assert_allclose(flipped.components_, pca.components_, atol=1e-8)


def test_variance_identity_at_full_rank(correlated_data) -> None:
    pca = PCA().fit(correlated_data)
    total = correlated_data.var(axis=0, ddof=1).sum()
    assert pca.explained_variance_.sum() == pytest.approx(total)
    assert pca.explained_variance_ratio_.sum() == pytest.approx(1.0)
    assert pca.noise_variance_ == 0.0
    # Scores are uncorrelated with variances equal to explained_variance_.
    covariance = np.cov(pca.transform(correlated_data), rowvar=False)
    np.testing.assert_allclose(covariance, np.diag(pca.explained_variance_), atol=1e-8)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_reconstruction_error_equals_discarded_variance(correlated_data, k) -> None:
    full = PCA().fit(correlated_data)
    pca = PCA(n_components=k).fit(correlated_data)
    X_hat = pca.inverse_transform(pca.transform(correlated_data))
    n = correlated_data.shape[0]
    squared_error = np.sum((correlated_data - X_hat) ** 2) / (n - 1)
    discarded = full.explained_variance_[k:].sum()
    assert squared_error == pytest.approx(discarded)
    assert pca.noise_variance_ == pytest.approx(full.explained_variance_[k:].mean())


def test_full_rank_reconstruction_is_exact(correlated_data) -> None:
    for whiten in (False, True):
        pca = PCA(whiten=whiten).fit(correlated_data)
        X_hat = pca.inverse_transform(pca.transform(correlated_data))
        np.testing.assert_allclose(X_hat, correlated_data, atol=1e-9)


def test_whiten_gives_unit_variance_scores(correlated_data) -> None:
    Z = PCA(n_components=3, whiten=True).fit_transform(correlated_data)
    np.testing.assert_allclose(np.cov(Z, rowvar=False), np.eye(3), atol=1e-8)


def test_whiten_with_zero_variance_component_stays_finite() -> None:
    X = np.array([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    Z = PCA(whiten=True).fit_transform(X)
    assert np.all(np.isfinite(Z))
    np.testing.assert_allclose(Z[:, 1], 0.0, atol=1e-12)


def test_float_n_components_selects_smallest_sufficient_k(correlated_data) -> None:
    ratios = PCA().fit(correlated_data).explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    for fraction in (0.5, 0.9, 0.99, 0.9999):
        pca = PCA(n_components=fraction).fit(correlated_data)
        k = pca.n_components_
        assert cumulative[k - 1] >= fraction
        assert k == 1 or cumulative[k - 2] < fraction
        assert pca.components_.shape == (k, 6)


@pytest.mark.parametrize("n_components", [None, 2, 5, 0.95])
@pytest.mark.parametrize("whiten", [False, True])
def test_matches_sklearn_up_to_sign(correlated_data, n_components, whiten) -> None:
    ours = PCA(n_components=n_components, whiten=whiten).fit(correlated_data)
    ref = SkPCA(n_components=n_components, whiten=whiten, svd_solver="full").fit(
        correlated_data
    )
    assert ours.n_components_ == ref.n_components_
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, ref.explained_variance_ratio_
    )
    np.testing.assert_allclose(ours.singular_values_, ref.singular_values_)
    np.testing.assert_allclose(ours.mean_, ref.mean_)
    assert ours.noise_variance_ == pytest.approx(ref.noise_variance_, abs=1e-12)
    # A component and its negative are the same principal axis.
    signs = np.sign(np.sum(ours.components_ * ref.components_, axis=1))
    np.testing.assert_allclose(
        ours.components_, ref.components_ * signs[:, None], atol=1e-8
    )
    X_new = correlated_data[:20] + 0.5
    np.testing.assert_allclose(
        ours.transform(X_new), ref.transform(X_new) * signs, atol=1e-8
    )


def test_more_features_than_samples() -> None:
    X = np.random.default_rng(3).normal(size=(5, 12))
    pca = PCA().fit(X)
    ref = SkPCA(svd_solver="full").fit(X)
    assert pca.n_components_ == 5
    np.testing.assert_allclose(
        pca.explained_variance_, ref.explained_variance_, atol=1e-12
    )


def test_constant_data_has_zero_ratio_not_nan() -> None:
    pca = PCA().fit(np.ones((4, 3)))
    np.testing.assert_array_equal(pca.explained_variance_ratio_, 0.0)
    assert np.all(np.isfinite(pca.transform(np.ones((2, 3)))))


def test_output_contract(correlated_data) -> None:
    X_copy = correlated_data.copy()
    pca = PCA(n_components=2)
    before = pca.get_params()
    assert pca.fit(correlated_data) is pca
    assert pca.components_.shape == (2, 6)
    assert pca.explained_variance_.shape == (2,)
    assert pca.singular_values_.shape == (2,)
    assert pca.mean_.shape == (6,)
    assert pca.n_components_ == 2 and pca.n_features_in_ == 6
    assert isinstance(pca.noise_variance_, float)
    Z = pca.transform(correlated_data[:7])
    assert Z.shape == (7, 2) and Z.dtype == np.float64
    assert pca.inverse_transform(Z).shape == (7, 6)
    np.testing.assert_allclose(
        PCA(n_components=2).fit_transform(correlated_data),
        pca.transform(correlated_data),
    )
    np.testing.assert_array_equal(correlated_data, X_copy)
    assert pca.get_params() == before


def test_deterministic(correlated_data) -> None:
    first = PCA(n_components=3).fit(correlated_data)
    second = PCA(n_components=3).fit(correlated_data)
    np.testing.assert_array_equal(first.components_, second.components_)


def test_use_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        PCA().transform(np.zeros((2, 2)))
    with pytest.raises(NotFittedError):
        PCA().inverse_transform(np.zeros((2, 2)))


@pytest.mark.parametrize(
    ("n_components", "error"),
    [
        (0, ValueError),
        (7, ValueError),
        (-1, ValueError),
        (1.0, ValueError),
        (0.0, ValueError),
        (1.5, ValueError),
        ("two", TypeError),
        (True, TypeError),
    ],
)
def test_invalid_n_components(correlated_data, n_components, error) -> None:
    with pytest.raises(error):
        PCA(n_components=n_components).fit(correlated_data)


def test_invalid_whiten_and_data(correlated_data) -> None:
    with pytest.raises(TypeError):
        PCA(whiten="yes").fit(correlated_data)
    with pytest.raises(ValueError, match="at least 2"):
        PCA().fit(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="NaN"):
        PCA().fit(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="2-dimensional"):
        PCA().fit(np.arange(5.0))


def test_wrong_feature_counts(correlated_data) -> None:
    pca = PCA(n_components=2).fit(correlated_data)
    with pytest.raises(ValueError, match="6 features"):
        pca.transform(correlated_data[:, :4])
    with pytest.raises(ValueError, match="2 components"):
        pca.inverse_transform(np.zeros((3, 3)))


@pytest.mark.parametrize("factor", [1e-20, 1.0, 1e12])
def test_whitening_respects_numerical_rank_across_units(factor: float) -> None:
    x = np.arange(12.0)
    X = np.column_stack([x, 3 * x]) * factor
    pca = PCA(whiten=True)
    Z = pca.fit_transform(X)
    assert np.std(Z[:, 0], ddof=1) == pytest.approx(1)
    np.testing.assert_array_equal(Z[:, 1], 0)
    np.testing.assert_allclose(
        pca.inverse_transform(Z) / factor, X / factor, atol=1e-12
    )
