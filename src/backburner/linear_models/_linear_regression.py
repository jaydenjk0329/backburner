"""Ordinary and ridge least-squares regression."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner.base import BaseEstimator, RegressorMixin
from backburner.validation import (
    check_array,
    check_in_options,
    check_is_fitted,
    check_n_features,
    check_scalar,
    check_X_y,
)

__all__ = ["LinearRegression"]


class LinearRegression(BaseEstimator, RegressorMixin):
    r"""Linear regression with an optional L2 (ridge) penalty.

    The model predicts :math:`\hat y = X w + b` and minimizes

    .. math::

        J(w, b) = \frac{1}{2n} \lVert y - Xw - b \rVert_2^2
                  + \frac{\alpha}{2} \lVert w \rVert_2^2 .

    The intercept :math:`b` is never penalized. Two solvers minimize the same
    objective, so they can be checked against each other:

    ``"lstsq"``
        Direct solution. The data are centered so the intercept drops out,
        then the (regularized) normal equations are solved through an
        SVD-based least-squares routine on an augmented system, which stays
        stable when features are collinear.
    ``"gd"``
        Full-batch gradient descent with the gradient
        :math:`\nabla_w J = -\frac{1}{n} X^\top (y - Xw - b) + \alpha w`.
        Needs standardized features to converge in a reasonable number of
        steps; included because it is the template for every iterative model
        in the package.

    Parameters
    ----------
    alpha : float, default=0.0
        L2 penalty strength (``0`` is ordinary least squares).
    fit_intercept : bool, default=True
        Whether to learn the intercept :math:`b`.
    solver : {"lstsq", "gd"}, default="lstsq"
        Optimization method.
    learning_rate : float, default=0.1
        Step size for ``solver="gd"``.
    max_iter : int, default=1000
        Maximum gradient-descent steps.
    tol : float, default=1e-8
        Gradient descent stops when the objective improves by less than
        ``tol`` between consecutive steps.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Learned weights :math:`w`.
    intercept_ : float
        Learned intercept :math:`b` (``0.0`` if ``fit_intercept=False``).
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_iter_ : int
        Gradient-descent steps taken (``0`` for ``solver="lstsq"``).
    loss_history_ : ndarray of shape (n_iter_ + 1,)
        Objective value before each step and after the last one
        (empty for ``solver="lstsq"``).
    converged_ : bool
        Whether the stopping tolerance was met (always True for ``"lstsq"``).

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.linear_models import LinearRegression
    >>> X = np.array([[0.0], [1.0], [2.0]])
    >>> y = np.array([1.0, 3.0, 5.0])
    >>> model = LinearRegression().fit(X, y)
    >>> round(float(model.coef_[0]), 6), round(model.intercept_, 6)
    (2.0, 1.0)
    """

    def __init__(
        self,
        alpha: float = 0.0,
        fit_intercept: bool = True,
        solver: str = "lstsq",
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-8,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def _validate_params(self) -> None:
        check_scalar(self.alpha, "alpha", target_type=float, min_val=0.0)
        check_scalar(self.fit_intercept, "fit_intercept", target_type=bool)
        check_in_options(self.solver, "solver", ["lstsq", "gd"])
        check_scalar(
            self.learning_rate,
            "learning_rate",
            target_type=float,
            min_val=0.0,
            include_min=False,
        )
        check_scalar(self.max_iter, "max_iter", target_type=int, min_val=1)
        check_scalar(self.tol, "tol", target_type=float, min_val=0.0)

    def _objective(
        self, X: NDArray, y: NDArray, coef: NDArray, intercept: float
    ) -> float:
        residual = y - X @ coef - intercept
        return float(0.5 * np.mean(residual**2) + 0.5 * self.alpha * np.sum(coef**2))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Estimate the weights and intercept from training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter or the data are invalid.
        FloatingPointError
            If gradient descent diverges (learning rate too large or
            unscaled features).
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y)
        n_samples, n_features = X_arr.shape

        if self.solver == "lstsq":
            coef, intercept = self._fit_lstsq(X_arr, y_arr)
            history: list[float] = []
            n_iter, converged = 0, True
        else:
            coef, intercept, history, n_iter, converged = self._fit_gd(X_arr, y_arr)

        self.coef_ = coef
        self.intercept_ = float(intercept)
        self.n_features_in_ = n_features
        self.n_iter_ = n_iter
        self.loss_history_ = np.asarray(history, dtype=np.float64)
        self.converged_ = converged
        return self

    def _fit_lstsq(self, X: NDArray, y: NDArray) -> tuple[NDArray, float]:
        n_samples, n_features = X.shape
        if self.fit_intercept:
            # Centering makes the optimal intercept b = mean(y) - mean(X) @ w,
            # so we can solve for w alone and keep b out of the penalty.
            x_mean = X.mean(axis=0)
            y_mean = y.mean()
        else:
            x_mean = np.zeros(n_features)
            y_mean = 0.0
        Xc = X - x_mean
        yc = y - y_mean
        if self.alpha > 0:
            # min ||yc - Xc w||^2 + n*alpha*||w||^2 is an ordinary least
            # squares problem on [Xc; sqrt(n*alpha) I] and [yc; 0].
            penalty = np.sqrt(n_samples * self.alpha) * np.eye(n_features)
            A = np.vstack([Xc, penalty])
            b = np.concatenate([yc, np.zeros(n_features)])
        else:
            A, b = Xc, yc
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        intercept = y_mean - x_mean @ coef
        return coef, float(intercept)

    def _fit_gd(
        self, X: NDArray, y: NDArray
    ) -> tuple[NDArray, float, list[float], int, bool]:
        n_samples, n_features = X.shape
        coef = np.zeros(n_features)
        intercept = 0.0
        history = [self._objective(X, y, coef, intercept)]
        converged = False
        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):  # noqa: B007
            # A diverging run overflows before it is caught below; the
            # explicit finiteness check replaces NumPy's overflow warnings.
            with np.errstate(over="ignore", invalid="ignore"):
                residual = y - X @ coef - intercept
                grad_coef = -(X.T @ residual) / n_samples + self.alpha * coef
                coef = coef - self.learning_rate * grad_coef
                if self.fit_intercept:
                    intercept = intercept + self.learning_rate * residual.mean()
                loss = self._objective(X, y, coef, intercept)
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Gradient descent diverged (objective is not finite). "
                    "Standardize the features or lower learning_rate."
                )
            history.append(loss)
            if abs(history[-2] - loss) < self.tol:
                converged = True
                break
        return coef, intercept, history, n_iter, converged

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict targets as ``X @ coef_ + intercept_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted targets.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has a different number of features than
            the training data.
        """
        check_is_fitted(self, ["coef_", "intercept_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return X_arr @ self.coef_ + self.intercept_
