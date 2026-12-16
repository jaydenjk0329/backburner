"""Estimator contracts shared by the seven algorithm subpackages."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from backburner import (
    BaseEstimator,
    clustering,
    decomposition,
    ensembles,
    linear_models,
    neighbors,
    neural_networks,
    trees,
)

MODULES = (
    clustering,
    decomposition,
    ensembles,
    linear_models,
    neighbors,
    neural_networks,
    trees,
)
ESTIMATORS = [
    candidate
    for module in MODULES
    for name in module.__all__
    if inspect.isclass(candidate := getattr(module, name))
    and issubclass(candidate, BaseEstimator)
]


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=lambda cls: cls.__name__)
def test_documented_configuration_round_trip(estimator: type[BaseEstimator]) -> None:
    model = estimator()
    parameters = inspect.signature(estimator).parameters
    doc = inspect.getdoc(estimator)
    assert doc and "Parameters\n----------" in doc and "Attributes\n----------" in doc
    for name, option in parameters.items():
        assert option.annotation is not inspect.Parameter.empty
        assert f"{name} :" in doc
    defaults = {name: option.default for name, option in parameters.items()}
    assert model.get_params() == defaults
    assert model.set_params(**defaults) is model
    assert model.clone().get_params() == defaults
    assert model.fit.__annotations__.get("return") is not None


def test_unknown_parameter_leaves_previous_configuration_intact() -> None:
    model = linear_models.LinearRegression(alpha=0.25)
    with pytest.raises(ValueError, match="unrecognized"):
        model.set_params(alpha=3.0, unrecognized=4)
    assert model.alpha == 0.25


def test_cloning_a_fitted_model_does_not_advance_the_original_generator() -> None:
    rng = np.random.default_rng(42)
    X = np.array([[-2.0], [-1.9], [-1.8], [1.8], [1.9], [2.0]])
    original = clustering.KMeans(n_clusters=2, random_state=rng).fit(X)
    twin = original.clone()
    assert not hasattr(twin, "cluster_centers_")
    assert not hasattr(twin, "n_features_in_")
    assert twin.random_state is not rng
    before = rng.bit_generator.state
    twin.fit(X)
    assert rng.bit_generator.state == before
    # A refit from exactly that state must follow the same random draws.
    original.fit(X)
    np.testing.assert_array_equal(original.labels_, twin.labels_)
    np.testing.assert_allclose(original.cluster_centers_, twin.cluster_centers_)


def test_variadic_configuration_has_no_reproducible_parameter_list() -> None:
    class UnspecifiedEstimator(BaseEstimator):
        def __init__(self, *args: float) -> None:
            self.args = args

    with pytest.raises(TypeError, match="explicitly"):
        UnspecifiedEstimator(2).get_params()
