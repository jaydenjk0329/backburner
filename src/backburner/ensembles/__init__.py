"""Ensembles of decision trees: random forests, AdaBoost, gradient boosting."""

from backburner.ensembles._adaboost import AdaBoostClassifier
from backburner.ensembles._gradient_boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from backburner.ensembles._random_forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)

__all__ = [
    "AdaBoostClassifier",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
