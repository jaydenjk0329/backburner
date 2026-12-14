"""Backburner: from-scratch NumPy machine learning for deciding what can wait.

Subpackages
-----------
linear_models
    Linear and logistic regression.
neural_networks
    Multilayer perceptrons trained with backpropagation.
neighbors
    k-nearest-neighbor classification and regression.
trees
    CART classification and regression trees.
ensembles
    Random forests, AdaBoost, and gradient boosting.
decomposition
    Principal component analysis.
clustering
    k-means and DBSCAN.
preprocessing, model_selection, metrics, datasets
    Supporting tools used by the example notebooks.
"""

from backburner.base import BaseEstimator, NotFittedError

__version__ = "0.1.0"

__all__ = ["BaseEstimator", "NotFittedError", "__version__"]
