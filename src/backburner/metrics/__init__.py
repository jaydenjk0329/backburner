"""Evaluation metrics implemented with NumPy."""

from backburner.metrics._classification import (
    accuracy_score,
    average_precision_score,
    brier_score,
    calibration_curve,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from backburner.metrics._clustering import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    pairwise_distances,
    silhouette_samples,
    silhouette_score,
)
from backburner.metrics._regression import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from backburner.metrics._resampling import BootstrapResult, bootstrap_metric

__all__ = [
    "BootstrapResult",
    "accuracy_score",
    "average_precision_score",
    "brier_score",
    "calibration_curve",
    "confusion_matrix",
    "f1_score",
    "log_loss",
    "precision_recall_curve",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "roc_curve",
    "bootstrap_metric",
    "adjusted_rand_score",
    "homogeneity_completeness_v_measure",
    "pairwise_distances",
    "silhouette_samples",
    "silhouette_score",
    "mean_absolute_error",
    "mean_squared_error",
    "r2_score",
    "root_mean_squared_error",
]
