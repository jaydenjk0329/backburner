"""Smoke-test the installed wheel in an isolated, runtime-only environment."""

from __future__ import annotations

import sys
from importlib.resources import files
from pathlib import Path

import numpy as np

import backburner
from backburner.clustering import DBSCAN, KMeans
from backburner.decomposition import PCA
from backburner.ensembles import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from backburner.linear_models import LinearRegression, LogisticRegression
from backburner.neighbors import KNeighborsClassifier, KNeighborsRegressor
from backburner.neural_networks import MLPClassifier, MLPRegressor
from backburner.trees import DecisionTreeClassifier, DecisionTreeRegressor


def main() -> None:
    """Fit every estimator family and verify that the web assets shipped."""
    # The virtual environment may be reached through a symlink on macOS.
    package = Path(backburner.__file__).resolve()
    prefix = Path(sys.prefix).resolve()
    assert package.is_relative_to(prefix), f"{package} loaded outside {prefix}"
    X = np.array([[-2.0], [-1.9], [-1.8], [1.8], [1.9], [2.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    for model in (
        LinearRegression(),
        LogisticRegression(),
        KNeighborsClassifier(n_neighbors=1),
        KNeighborsRegressor(n_neighbors=1),
        DecisionTreeClassifier(),
        DecisionTreeRegressor(),
        RandomForestClassifier(n_estimators=3, random_state=0),
        RandomForestRegressor(n_estimators=3, random_state=0),
        GradientBoostingClassifier(n_estimators=3, random_state=0),
        GradientBoostingRegressor(n_estimators=3, random_state=0),
        AdaBoostClassifier(n_estimators=3, random_state=0),
        MLPClassifier(max_epochs=2, random_state=0),
        MLPRegressor(max_epochs=2, random_state=0),
    ):
        predictions = model.fit(X, y).predict(X)
        assert predictions.shape == y.shape and np.isfinite(predictions).all()
    assert PCA(n_components=1).fit_transform(X).shape == X.shape
    for clusterer in (KMeans(n_clusters=2, random_state=0), DBSCAN(min_samples=2)):
        labels = clusterer.fit_predict(X)
        assert len(np.unique(labels)) == 2
    static = files("backburner.web").joinpath("static")
    for asset in ("index.html", "app.js", "app.css"):
        assert static.joinpath(asset).read_bytes()
    print(f"Installed backburner {backburner.__version__} passed the wheel checks.")


if __name__ == "__main__":
    main()
