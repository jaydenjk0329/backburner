"""Binary and multinomial logistic regression trained by gradient descent."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner._numerics import log_softmax, sigmoid, softmax
from backburner.base import BaseEstimator, ClassifierMixin
from backburner.validation import (
    check_array,
    check_classification_targets,
    check_in_options,
    check_is_fitted,
    check_n_features,
    check_scalar,
    check_X_y,
)

__all__ = ["LogisticRegression"]


def _loss_and_gradient(
    X: NDArray[np.float64],
    y_encoded: NDArray[np.intp],
    sample_weight: NDArray[np.float64],
    coef: NDArray[np.float64],
    intercept: NDArray[np.float64],
    alpha: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    r"""Penalized weighted log-loss and its gradient.

    ``coef`` has one row for a binary problem (sigmoid link) and one row per
    class otherwise (softmax link).

    Binary, with :math:`z_i = x_i^\top w + b` and :math:`y_i \in \{0, 1\}`:

    .. math::

        J = \sum_i s_i \bigl[\log(1 + e^{z_i}) - y_i z_i\bigr]
            + \tfrac{\alpha}{2} \lVert w \rVert^2, \qquad
        \nabla_w J = X^\top \bigl[s \odot (\sigma(z) - y)\bigr] + \alpha w .

    Multinomial, with :math:`Z = X W^\top + b` and one-hot :math:`Y`:

    .. math::

        J = \sum_i s_i \bigl[\operatorname{logsumexp}(Z_i) - Z_{i, y_i}\bigr]
            + \tfrac{\alpha}{2} \lVert W \rVert_F^2, \qquad
        \nabla_W J = \bigl[S (\operatorname{softmax}(Z) - Y)\bigr]^\top X
            + \alpha W .

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Features.
    y_encoded : ndarray of shape (n_samples,)
        Class indices ``0..n_classes-1``.
    sample_weight : ndarray of shape (n_samples,)
        Non-negative weights :math:`s_i` that sum to 1 (so the data term is a
        weighted mean).
    coef : ndarray of shape (1 or n_classes, n_features)
        Weights.
    intercept : ndarray of shape (1 or n_classes,)
        Intercepts (never penalized).
    alpha : float
        L2 penalty strength.

    Returns
    -------
    loss : float
    grad_coef : ndarray with the shape of ``coef``
    grad_intercept : ndarray with the shape of ``intercept``
    """
    penalty = 0.5 * alpha * float(np.sum(coef**2))
    if coef.shape[0] == 1:
        z = X @ coef[0] + intercept[0]
        # log(1 + e^z) computed as logaddexp(0, z) never overflows.
        per_sample = np.logaddexp(0.0, np.where(y_encoded == 1, -z, z))
        residual = sample_weight * (sigmoid(z) - y_encoded)
        grad_coef = (residual @ X)[None, :] + alpha * coef
        grad_intercept = np.array([residual.sum()])
    else:
        rows = np.arange(X.shape[0])
        Z = X @ coef.T + intercept
        per_sample = -log_softmax(Z)[rows, y_encoded]
        residual = softmax(Z)
        residual[rows, y_encoded] -= 1.0
        residual *= sample_weight[:, None]
        grad_coef = residual.T @ X + alpha * coef
        grad_intercept = residual.sum(axis=0)
    loss = float(sample_weight @ per_sample) + penalty
    return loss, grad_coef, grad_intercept


class LogisticRegression(BaseEstimator, ClassifierMixin):
    r"""Logistic regression (binary or multinomial) with an L2 penalty.

    For two classes the model is :math:`P(y = c_1 \mid x) = \sigma(x^\top w + b)`
    with a single weight vector. For :math:`K > 2` classes it is the softmax
    model :math:`P(y = c_k \mid x) = \operatorname{softmax}(W x + b)_k` with one
    weight vector per class. In both cases ``fit`` minimizes

    .. math::

        J(W, b) = \frac{1}{\sum_i s_i} \sum_{i=1}^{n} s_i
                  \bigl[-\log P(y_i \mid x_i)\bigr]
                  + \frac{\alpha}{2} \lVert W \rVert_F^2 ,

    the weighted mean log-loss plus a ridge penalty. The intercept is never
    penalized. The sample weights :math:`s_i` are 1 by default, or
    :math:`n / (K \cdot n_{y_i})` with ``class_weight="balanced"`` so that every
    class contributes equally regardless of its frequency.

    The optimizer is full-batch gradient descent started from zero,
    :math:`\theta \leftarrow \theta - \eta \nabla J(\theta)`. The objective is
    convex, so for a small enough ``learning_rate`` it decreases monotonically
    towards the global minimum. Features should be standardized; otherwise the
    largest stable step is tiny and convergence is slow. There is no
    ``random_state`` parameter: initialization and updates are deterministic.

    The sigmoid and log-sum-exp are evaluated in overflow-free forms, so
    arbitrarily large logits give finite losses and probabilities.

    With ``alpha > 0`` this is the same problem scikit-learn solves with
    ``C = 1 / (n_samples * alpha)``.

    Parameters
    ----------
    alpha : float, default=0.0
        L2 penalty strength.
    fit_intercept : bool, default=True
        Whether to learn the intercept(s).
    class_weight : {None, "balanced"}, default=None
        ``None`` weights every sample equally. ``"balanced"`` weights each
        sample inversely to its class frequency.
    learning_rate : float, default=0.1
        Gradient-descent step size :math:`\eta`.
    max_iter : int, default=1000
        Maximum number of gradient steps.
    tol : float, default=1e-8
        Stop when the objective improves by less than ``tol`` in one step.

    Attributes
    ----------
    coef_ : ndarray of shape (1, n_features) or (n_classes, n_features)
        Weights. One row for a binary problem (the log-odds of
        ``classes_[1]``), one row per class otherwise.
    intercept_ : ndarray of shape (1,) or (n_classes,)
        Intercepts (zeros if ``fit_intercept=False``).
    classes_ : ndarray of shape (n_classes,)
        Sorted unique labels seen in ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_iter_ : int
        Gradient steps taken.
    loss_history_ : ndarray of shape (n_iter_ + 1,)
        Objective before each step and after the last one.
    converged_ : bool
        Whether the ``tol`` criterion was met before ``max_iter``.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.linear_models import LogisticRegression
    >>> X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    >>> y = np.array(["no", "no", "yes", "yes"])
    >>> model = LogisticRegression(alpha=0.1).fit(X, y)
    >>> model.predict(np.array([[-3.0], [3.0]])).tolist()
    ['no', 'yes']
    """

    def __init__(
        self,
        alpha: float = 0.0,
        fit_intercept: bool = True,
        class_weight: str | None = None,
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-8,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.class_weight = class_weight
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def _validate_params(self) -> None:
        check_scalar(self.alpha, "alpha", target_type=float, min_val=0.0)
        check_scalar(self.fit_intercept, "fit_intercept", target_type=bool)
        check_in_options(self.class_weight, "class_weight", [None, "balanced"])
        check_scalar(
            self.learning_rate,
            "learning_rate",
            target_type=float,
            min_val=0.0,
            include_min=False,
        )
        check_scalar(self.max_iter, "max_iter", target_type=int, min_val=1)
        check_scalar(self.tol, "tol", target_type=float, min_val=0.0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Learn the weights by full-batch gradient descent.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Class labels (ints, strings or bools).

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid, or ``y`` contains
            fewer than two classes.
        FloatingPointError
            If the objective becomes non-finite or rises above its value at
            the all-zero starting point (learning rate too large).
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        classes, y_encoded = check_classification_targets(y_arr)
        n_classes = classes.shape[0]
        if n_classes < 2:
            raise ValueError(
                "LogisticRegression needs at least 2 classes; y contains only "
                f"{classes[0]!r}."
            )
        n_samples, n_features = X_arr.shape

        if self.class_weight == "balanced":
            counts = np.bincount(y_encoded, minlength=n_classes)
            sample_weight = (n_samples / (n_classes * counts))[y_encoded]
        else:
            sample_weight = np.ones(n_samples)
        sample_weight = sample_weight / sample_weight.sum()

        n_outputs = 1 if n_classes == 2 else n_classes
        coef = np.zeros((n_outputs, n_features))
        intercept = np.zeros(n_outputs)
        loss, grad_coef, grad_intercept = _loss_and_gradient(
            X_arr, y_encoded, sample_weight, coef, intercept, self.alpha
        )
        history = [loss]
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):  # noqa: B007
            coef = coef - self.learning_rate * grad_coef
            if self.fit_intercept:
                intercept = intercept - self.learning_rate * grad_intercept
            loss, grad_coef, grad_intercept = _loss_and_gradient(
                X_arr, y_encoded, sample_weight, coef, intercept, self.alpha
            )
            # The objective is convex with a Lipschitz gradient, so a stable
            # step never increases it. Ending up above the starting value
            # (the all-zero model) therefore means the step is too large,
            # even when the loss is still a finite number.
            if not np.isfinite(loss) or loss > history[0]:
                raise FloatingPointError(
                    "Gradient descent diverged (objective is not finite or "
                    "rose above its starting value). Standardize the "
                    "features or lower learning_rate; a stable step needs "
                    "learning_rate < 2 / (L + alpha), where L is the "
                    "curvature of the data term."
                )
            history.append(loss)
            if abs(history[-2] - loss) < self.tol:
                converged = True
                break

        self.coef_ = coef
        self.intercept_ = intercept
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.n_iter_ = n_iter
        self.loss_history_ = np.asarray(history, dtype=np.float64)
        self.converged_ = converged
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the logits ``X @ coef_.T + intercept_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_classes)
            For a binary problem, the log-odds of ``classes_[1]``. Otherwise
            one unnormalized log-probability per class.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, ["coef_", "intercept_", "classes_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        scores = X_arr @ self.coef_.T + self.intercept_
        return scores[:, 0] if self.coef_.shape[0] == 1 else scores

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities with columns in ``classes_`` order; rows sum to 1.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        scores = self.decision_function(X)
        if scores.ndim == 1:
            # sigma(-z) = 1 - sigma(z), but keeps precision when sigma(z) ~ 1.
            return np.column_stack([sigmoid(-scores), sigmoid(scores)])
        return softmax(scores)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the most probable class label for every row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels drawn from ``classes_``. A binary tie (logit exactly 0)
            goes to ``classes_[0]``; a multiclass tie goes to the first tied
            class.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(np.intp)]
        return self.classes_[np.argmax(scores, axis=1)]
