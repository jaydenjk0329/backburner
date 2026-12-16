"""Multilayer perceptrons trained with hand-written backpropagation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from backburner._numerics import log_softmax, sigmoid, softmax
from backburner.base import BaseEstimator, ClassifierMixin, RegressorMixin
from backburner.validation import (
    check_array,
    check_classification_targets,
    check_in_options,
    check_is_fitted,
    check_n_features,
    check_random_state,
    check_scalar,
    check_X_y,
)

__all__ = [
    "MLPClassifier",
    "MLPRegressor",
    "init_mlp_weights",
    "mlp_loss_and_gradients",
]

_ACTIVATIONS = ("relu", "tanh", "logistic")
_SOLVERS = ("adam", "sgd")

# Adam constants from Kingma & Ba (2015).
_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.999
_ADAM_EPS = 1e-8


def _activate(z: NDArray[np.float64], activation: str) -> NDArray[np.float64]:
    """Apply the hidden-layer nonlinearity to pre-activations ``z``."""
    if activation == "relu":
        return np.maximum(z, 0.0)
    if activation == "tanh":
        return np.tanh(z)
    return sigmoid(z)


def _activation_derivative(a: NDArray[np.float64], activation: str) -> NDArray:
    """Derivative of the nonlinearity, written in terms of its *output* ``a``.

    relu: ``1[a > 0]``; tanh: ``1 - a^2``; logistic: ``a (1 - a)``.
    """
    if activation == "relu":
        return (a > 0.0).astype(np.float64)
    if activation == "tanh":
        return 1.0 - a**2
    return a * (1.0 - a)


def _forward(
    X: NDArray[np.float64],
    coefs: Sequence[NDArray[np.float64]],
    intercepts: Sequence[NDArray[np.float64]],
    activation: str,
) -> list[NDArray[np.float64]]:
    """Forward pass.

    Returns ``[a_0, a_1, ..., a_L]`` where ``a_0 = X``, hidden layers are
    ``a_l = f(a_{l-1} W_l + b_l)`` and the last entry is the *linear* output
    ``a_{L-1} W_L + b_L`` (the loss applies softmax itself where needed).
    """
    activations = [X]
    last = len(coefs) - 1
    for layer, (W, b) in enumerate(zip(coefs, intercepts, strict=True)):
        z = activations[-1] @ W + b
        activations.append(z if layer == last else _activate(z, activation))
    return activations


def mlp_loss_and_gradients(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    coefs: Sequence[NDArray[np.float64]],
    intercepts: Sequence[NDArray[np.float64]],
    activation: str,
    loss: str,
    alpha: float,
) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    r"""Objective and its gradient by backpropagation.

    With :math:`n` samples and network output :math:`O = a_L`:

    * ``loss="squared"``: :math:`\frac{1}{2n} \lVert O - Y \rVert_F^2`,
    * ``loss="cross_entropy"``:
      :math:`-\frac{1}{n} \sum_{i,k} Y_{ik} \log \operatorname{softmax}(O)_{ik}`,

    plus :math:`\frac{\alpha}{2} \sum_l \lVert W_l \rVert_F^2`.

    Both losses share the same output error
    :math:`\delta_L = (\hat Y - Y) / n` (with :math:`\hat Y = O` or
    :math:`\operatorname{softmax}(O)`). It is propagated backwards with

    .. math::

        \nabla_{W_l} = a_{l-1}^\top \delta_l + \alpha W_l, \qquad
        \nabla_{b_l} = \mathbf{1}^\top \delta_l, \qquad
        \delta_{l-1} = (\delta_l W_l^\top) \odot f'(a_{l-1}) .

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Inputs.
    Y : ndarray of shape (n_samples, n_outputs)
        Regression targets, or one-hot class indicators.
    coefs : sequence of ndarray
        Weight matrices ``W_l`` of shape ``(fan_in, fan_out)``.
    intercepts : sequence of ndarray
        Bias vectors ``b_l`` of shape ``(fan_out,)``.
    activation : {"relu", "tanh", "logistic"}
        Hidden-layer nonlinearity.
    loss : {"squared", "cross_entropy"}
        Data term.
    alpha : float
        L2 penalty strength (biases are not penalized).

    Returns
    -------
    loss : float
    coef_grads : list of ndarray
        Gradients with the shapes of ``coefs``.
    intercept_grads : list of ndarray
        Gradients with the shapes of ``intercepts``.

    Raises
    ------
    ValueError, TypeError
        If the options, dimensions, targets or parameter values are invalid.
    """
    check_in_options(activation, "activation", _ACTIVATIONS)
    check_in_options(loss, "loss", ("squared", "cross_entropy"))
    check_scalar(alpha, "alpha", target_type=float, min_val=0.0)
    X = check_array(X)
    Y = check_array(Y, name="Y")
    if len(coefs) == 0 or len(coefs) != len(intercepts):
        raise ValueError("Provide one weight matrix and bias vector per layer.")
    weights, biases = [], []
    width = X.shape[1]
    for index, (W, b) in enumerate(zip(coefs, intercepts, strict=True)):
        W = check_array(W, name=f"coefs[{index}]")
        b = check_array(b, name=f"intercepts[{index}]", ensure_2d=False)
        if W.shape != (width, len(b)):
            raise ValueError(f"Layer {index} needs weights of shape {(width, len(b))}.")
        weights.append(W)
        biases.append(b)
        width = len(b)
    if Y.shape != (len(X), width):
        raise ValueError(f"Y must have shape {(len(X), width)}, got {Y.shape}.")
    if loss == "cross_entropy" and (
        np.any(Y < 0) or not np.allclose(Y.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    ):
        raise ValueError(
            "Each cross-entropy target must be a probability distribution."
        )
    return _loss_and_gradients(X, Y, weights, biases, activation, loss, alpha)


def _loss_and_gradients(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    coefs: Sequence[NDArray[np.float64]],
    intercepts: Sequence[NDArray[np.float64]],
    activation: str,
    loss: str,
    alpha: float,
) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Compute backpropagation after validation, including in the training loop."""
    n_samples = X.shape[0]
    activations = _forward(X, coefs, intercepts, activation)
    output = activations[-1]
    if loss == "squared":
        error = output - Y
        data_loss = 0.5 * float(np.sum(error**2)) / n_samples
    else:
        data_loss = -float(np.sum(Y * log_softmax(output))) / n_samples
        error = softmax(output) - Y
    penalty = 0.5 * alpha * sum(float(np.sum(W**2)) for W in coefs)

    delta = error / n_samples
    coef_grads: list[NDArray[np.float64]] = [np.empty(0)] * len(coefs)
    intercept_grads: list[NDArray[np.float64]] = [np.empty(0)] * len(coefs)
    for layer in range(len(coefs) - 1, -1, -1):
        coef_grads[layer] = activations[layer].T @ delta + alpha * coefs[layer]
        intercept_grads[layer] = delta.sum(axis=0)
        if layer > 0:
            delta = (delta @ coefs[layer].T) * _activation_derivative(
                activations[layer], activation
            )
    return data_loss + penalty, coef_grads, intercept_grads


def init_mlp_weights(
    layer_sizes: Sequence[int], activation: str, rng: np.random.Generator
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    r"""Draw initial weights; biases start at zero.

    A layer followed by ReLU uses He initialization,
    :math:`W \sim \mathcal N(0, 2 / \text{fan\_in})`, which keeps the
    variance of activations constant when half the units are inactive. Every
    other layer (tanh, logistic, and the linear output layer) uses Glorot
    initialization, :math:`W \sim \mathcal U(-r, r)` with
    :math:`r = \sqrt{6 / (\text{fan\_in} + \text{fan\_out})}`.

    Exposed for finite-difference checks in teaching notebooks; training
    uses the same routine.

    Parameters
    ----------
    layer_sizes : sequence of int
        Positive widths including both the input and output layers.
    activation : {"relu", "tanh", "logistic"}
        Nonlinearity used for the hidden layers.
    rng : numpy.random.Generator
        Random stream from which to draw the weights.

    Returns
    -------
    coefs, intercepts : lists of ndarray
        One weight matrix and one zero bias vector for each adjacent pair.

    Raises
    ------
    TypeError, ValueError
        If a width, the activation or the random stream is invalid.
    """
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes must include input and output widths.")
    for width in layer_sizes:
        check_scalar(width, "layer_sizes entry", target_type=int, min_val=1)
    check_in_options(activation, "activation", _ACTIVATIONS)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")
    coefs, intercepts = [], []
    last = len(layer_sizes) - 2
    for layer, (fan_in, fan_out) in enumerate(
        zip(layer_sizes[:-1], layer_sizes[1:], strict=True)
    ):
        if activation == "relu" and layer != last:
            W = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
        else:
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            W = rng.uniform(-bound, bound, size=(fan_in, fan_out))
        coefs.append(W)
        intercepts.append(np.zeros(fan_out))
    return coefs, intercepts


class _BaseMLP(BaseEstimator):
    """Training loop shared by the MLP classifier and regressor."""

    _loss_name: str

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (100,),
        activation: str = "relu",
        solver: str = "adam",
        alpha: float = 1e-4,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        momentum: float = 0.9,
        max_epochs: int = 200,
        tol: float = 1e-4,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        shuffle: bool = True,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.max_epochs = max_epochs
        self.tol = tol
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.shuffle = shuffle
        self.random_state = random_state

    def _validate_params(self) -> None:
        if not isinstance(self.hidden_layer_sizes, tuple | list):
            raise TypeError(
                "hidden_layer_sizes must be a tuple or list of positive ints; "
                f"got {self.hidden_layer_sizes!r}."
            )
        for width in self.hidden_layer_sizes:
            check_scalar(width, "hidden_layer_sizes entry", target_type=int, min_val=1)
        check_in_options(self.activation, "activation", _ACTIVATIONS)
        check_in_options(self.solver, "solver", _SOLVERS)
        check_scalar(self.alpha, "alpha", target_type=float, min_val=0.0)
        check_scalar(self.batch_size, "batch_size", target_type=int, min_val=1)
        check_scalar(
            self.learning_rate,
            "learning_rate",
            target_type=float,
            min_val=0.0,
            include_min=False,
        )
        check_scalar(
            self.momentum,
            "momentum",
            target_type=float,
            min_val=0.0,
            max_val=1.0,
            include_max=False,
        )
        check_scalar(self.max_epochs, "max_epochs", target_type=int, min_val=1)
        check_scalar(self.tol, "tol", target_type=float, min_val=0.0)
        check_scalar(self.early_stopping, "early_stopping", target_type=bool)
        check_scalar(
            self.validation_fraction,
            "validation_fraction",
            target_type=float,
            min_val=0.0,
            max_val=1.0,
            include_min=False,
            include_max=False,
        )
        check_scalar(
            self.n_iter_no_change, "n_iter_no_change", target_type=int, min_val=1
        )
        check_scalar(self.shuffle, "shuffle", target_type=bool)

    def _validation_score(self, output: NDArray, Y: NDArray) -> float:
        """Score (higher is better) of raw network ``output`` against ``Y``."""
        raise NotImplementedError

    def _fit_network(self, X: NDArray[np.float64], Y: NDArray[np.float64]) -> None:
        """Run minibatch training on encoded targets ``Y`` and store the result."""
        rng = check_random_state(self.random_state)
        n_total, n_features = X.shape

        if self.early_stopping:
            n_val = max(1, int(round(self.validation_fraction * n_total)))
            if n_total - n_val < 1:
                raise ValueError(
                    "early_stopping needs at least one training and one "
                    f"validation sample; got {n_total} sample(s)."
                )
            order = rng.permutation(n_total)
            X_val, Y_val = X[order[:n_val]], Y[order[:n_val]]
            X, Y = X[order[n_val:]], Y[order[n_val:]]
        n_samples = X.shape[0]
        batch_size = min(self.batch_size, n_samples)

        layer_sizes = [n_features, *self.hidden_layer_sizes, Y.shape[1]]
        coefs, intercepts = init_mlp_weights(layer_sizes, self.activation, rng)
        params = coefs + intercepts
        n_layers = len(coefs)
        # First-moment / velocity and (Adam only) second-moment buffers.
        moment1 = [np.zeros_like(p) for p in params]
        moment2 = [np.zeros_like(p) for p in params]
        step = 0

        loss_curve: list[float] = []
        validation_scores: list[float] = []
        best_loss = np.inf
        best_score = -np.inf
        best_params = [p.copy() for p in params]
        stale_epochs = 0
        n_epochs = 0

        for n_epochs in range(1, self.max_epochs + 1):  # noqa: B007
            order = rng.permutation(n_samples) if self.shuffle else np.arange(n_samples)
            epoch_loss = 0.0
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                loss, coef_grads, intercept_grads = _loss_and_gradients(
                    X[batch],
                    Y[batch],
                    params[:n_layers],
                    params[n_layers:],
                    self.activation,
                    self._loss_name,
                    self.alpha,
                )
                epoch_loss += loss * batch.shape[0]
                grads = coef_grads + intercept_grads
                step += 1
                if self.solver == "sgd":
                    # v <- momentum * v - lr * g;  theta <- theta + v
                    for p, g, v in zip(params, grads, moment1, strict=True):
                        v *= self.momentum
                        v -= self.learning_rate * g
                        p += v
                else:
                    # m <- b1 m + (1-b1) g;  s <- b2 s + (1-b2) g^2
                    # theta <- theta - lr * m_hat / (sqrt(s_hat) + eps)
                    correction1 = 1.0 - _ADAM_BETA1**step
                    correction2 = 1.0 - _ADAM_BETA2**step
                    for p, g, m, s in zip(params, grads, moment1, moment2, strict=True):
                        m *= _ADAM_BETA1
                        m += (1.0 - _ADAM_BETA1) * g
                        s *= _ADAM_BETA2
                        s += (1.0 - _ADAM_BETA2) * g**2
                        p -= (
                            self.learning_rate
                            * (m / correction1)
                            / (np.sqrt(s / correction2) + _ADAM_EPS)
                        )
            epoch_loss /= n_samples
            if not np.isfinite(epoch_loss):
                raise FloatingPointError(
                    "Training diverged (loss is not finite). Standardize the "
                    "inputs and targets or lower learning_rate."
                )
            loss_curve.append(epoch_loss)

            if self.early_stopping:
                output = _forward(
                    X_val, params[:n_layers], params[n_layers:], self.activation
                )[-1]
                score = self._validation_score(output, Y_val)
                validation_scores.append(score)
                if score > best_score + self.tol:
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if score > best_score:
                    best_score = score
                    best_params = [p.copy() for p in params]
            else:
                if epoch_loss < best_loss - self.tol:
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                best_loss = min(best_loss, epoch_loss)
            if stale_epochs >= self.n_iter_no_change:
                break

        if self.early_stopping:
            params = best_params
        self.coefs_ = params[:n_layers]
        self.intercepts_ = params[n_layers:]
        self.n_features_in_ = n_features
        self.n_layers_ = n_layers + 1
        self.n_epochs_ = n_epochs
        self.loss_curve_ = np.asarray(loss_curve, dtype=np.float64)
        self.validation_scores_ = np.asarray(validation_scores, dtype=np.float64)
        self.best_validation_score_ = float(best_score) if self.early_stopping else None

    def _raw_output(self, X: ArrayLike) -> NDArray[np.float64]:
        """Validate ``X`` and return the linear output of the last layer."""
        check_is_fitted(self, ["coefs_", "intercepts_"])
        X_arr = check_array(X)
        check_n_features(self, X_arr)
        return _forward(X_arr, self.coefs_, self.intercepts_, self.activation)[-1]


_SHARED_PARAMETERS = r"""hidden_layer_sizes : tuple or list of int, default=(100,)
        Width of each hidden layer. ``()`` gives a linear model.
    activation : {"relu", "tanh", "logistic"}, default="relu"
        Hidden-layer nonlinearity :math:`f`.
    solver : {"adam", "sgd"}, default="adam"
        ``"sgd"`` is minibatch gradient descent with classical momentum,
        :math:`v \leftarrow \mu v - \eta g,\ \theta \leftarrow \theta + v`.
        ``"adam"`` rescales each coordinate by running estimates of the
        gradient's first and second moments
        (:math:`\beta_1 = 0.9,\ \beta_2 = 0.999,\ \epsilon = 10^{-8}`).
    alpha : float, default=1e-4
        L2 penalty strength on the weights (not the biases).
    batch_size : int, default=32
        Minibatch size (capped at the number of training samples).
    learning_rate : float, default=1e-3
        Step size :math:`\eta`.
    momentum : float, default=0.9
        Momentum :math:`\mu` in ``[0, 1)``; used only by ``solver="sgd"``.
    max_epochs : int, default=200
        Maximum number of passes over the training data.
    tol : float, default=1e-4
        Minimum improvement that counts as progress (see
        ``n_iter_no_change``).
    early_stopping : bool, default=False
        If True, hold out ``validation_fraction`` of the data, score it after
        every epoch, stop when the score stops improving, and keep the
        weights from the best epoch. If False, stop when the training loss
        stops improving.
    validation_fraction : float, default=0.1
        Share of the data held out when ``early_stopping=True``.
    n_iter_no_change : int, default=10
        Stop after this many consecutive epochs without an improvement of
        more than ``tol``.
    shuffle : bool, default=True
        Whether to reshuffle the training samples every epoch.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for weight initialization, the validation split and shuffling."""

_SHARED_ATTRIBUTES = """coefs_ : list of ndarray
        Weight matrices; ``coefs_[l]`` has shape ``(fan_in, fan_out)``.
    intercepts_ : list of ndarray
        Bias vectors; ``intercepts_[l]`` has shape ``(fan_out,)``.
    loss_curve_ : ndarray of shape (n_epochs_,)
        Mean training objective (data loss plus penalty) over the minibatches
        of each epoch.
    validation_scores_ : ndarray of shape (n_epochs_,)
        Held-out score after each epoch (empty unless ``early_stopping``).
    best_validation_score_ : float or None
        Best held-out score; ``None`` unless ``early_stopping``.
    n_epochs_ : int
        Number of epochs run.
    n_layers_ : int
        Number of layers including input and output.
    n_features_in_ : int
        Number of features seen during ``fit``."""


class MLPClassifier(_BaseMLP, ClassifierMixin):
    __doc__ = rf"""Multilayer perceptron classifier with a softmax output.

    The network computes :math:`a_0 = x`,
    :math:`a_l = f(a_{{l-1}} W_l + b_l)` for the hidden layers, and a linear
    output :math:`o = a_{{L-1}} W_L + b_L` with one unit per class.
    Probabilities are :math:`p = \operatorname{{softmax}}(o)` and training
    minimizes the mean cross-entropy plus an L2 penalty,

    .. math::

        J = -\frac{{1}}{{n}} \sum_{{i=1}}^{{n}} \log p_{{i, y_i}}
            + \frac{{\alpha}}{{2}} \sum_l \lVert W_l \rVert_F^2 .

    Gradients come from backpropagation written out in NumPy: the output
    error is :math:`\delta_L = (p - Y)/n` and
    :math:`\delta_{{l-1}} = (\delta_l W_l^\top) \odot f'(a_{{l-1}})`, giving
    :math:`\nabla_{{W_l}} J = a_{{l-1}}^\top \delta_l + \alpha W_l` and
    :math:`\nabla_{{b_l}} J = \mathbf 1^\top \delta_l`.

    A binary problem uses two softmax outputs, which is the same model as a
    single sigmoid output. Note that the penalty is ``alpha / 2`` per weight,
    not scikit-learn's ``alpha / (2 n)``.

    Inputs should be standardized.

    Parameters
    ----------
    {_SHARED_PARAMETERS}

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted unique labels seen in ``fit``.
    {_SHARED_ATTRIBUTES}

    Notes
    -----
    With ``early_stopping=True`` the validation score is accuracy.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.neural_networks import MLPClassifier
    >>> X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    >>> y = np.array([0, 1, 1, 0])  # XOR: not linearly separable
    >>> model = MLPClassifier(hidden_layer_sizes=(8,), activation="tanh",
    ...                       learning_rate=0.05, max_epochs=500, tol=0.0,
    ...                       alpha=0.0, random_state=0).fit(X, y)
    >>> model.predict(X).tolist()
    [0, 1, 1, 0]
    """

    _loss_name = "cross_entropy"

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (100,),
        activation: str = "relu",
        solver: str = "adam",
        alpha: float = 1e-4,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        momentum: float = 0.9,
        max_epochs: int = 200,
        tol: float = 1e-4,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        shuffle: bool = True,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate,
            momentum=momentum,
            max_epochs=max_epochs,
            tol=tol,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            shuffle=shuffle,
            random_state=random_state,
        )

    def _validation_score(self, output: NDArray, Y: NDArray) -> float:
        return float(np.mean(np.argmax(output, axis=1) == np.argmax(Y, axis=1)))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train the network with minibatch gradient descent.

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
            If the loss becomes non-finite.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y, y_numeric=False)
        classes, y_encoded = check_classification_targets(y_arr)
        if classes.shape[0] < 2:
            raise ValueError(
                f"MLPClassifier needs at least 2 classes; y contains only "
                f"{classes[0]!r}."
            )
        one_hot = np.zeros((y_encoded.shape[0], classes.shape[0]))
        one_hot[np.arange(y_encoded.shape[0]), y_encoded] = 1.0
        self._fit_network(X_arr, one_hot)
        self.classes_ = classes
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return softmax class probabilities.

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
        check_is_fitted(self, "classes_")
        return softmax(self._raw_output(X))

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the most probable class label for every row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels drawn from ``classes_``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid or has the wrong number of features.
        """
        check_is_fitted(self, "classes_")
        return self.classes_[np.argmax(self._raw_output(X), axis=1)]


class MLPRegressor(_BaseMLP, RegressorMixin):
    __doc__ = rf"""Multilayer perceptron regressor with a linear output.

    The network computes :math:`a_0 = x`,
    :math:`a_l = f(a_{{l-1}} W_l + b_l)` for the hidden layers, and the
    prediction :math:`\hat y = a_{{L-1}} W_L + b_L`. Training minimizes half
    the mean squared error plus an L2 penalty,

    .. math::

        J = \frac{{1}}{{2n}} \sum_{{i=1}}^{{n}} (\hat y_i - y_i)^2
            + \frac{{\alpha}}{{2}} \sum_l \lVert W_l \rVert_F^2 .

    Gradients come from backpropagation written out in NumPy: the output
    error is :math:`\delta_L = (\hat y - y)/n` and
    :math:`\delta_{{l-1}} = (\delta_l W_l^\top) \odot f'(a_{{l-1}})`, giving
    :math:`\nabla_{{W_l}} J = a_{{l-1}}^\top \delta_l + \alpha W_l` and
    :math:`\nabla_{{b_l}} J = \mathbf 1^\top \delta_l`.

    Note that the penalty is ``alpha / 2`` per weight, not scikit-learn's
    ``alpha / (2 n)``. Inputs and targets should be standardized.

    Parameters
    ----------
    {_SHARED_PARAMETERS}

    Attributes
    ----------
    {_SHARED_ATTRIBUTES}

    Notes
    -----
    With ``early_stopping=True`` the validation score is the negative mean
    squared error, which is defined for any validation set size.

    Examples
    --------
    >>> import numpy as np
    >>> from backburner.neural_networks import MLPRegressor
    >>> X = np.linspace(-1, 1, 50).reshape(-1, 1)
    >>> y = np.abs(X[:, 0])
    >>> model = MLPRegressor(hidden_layer_sizes=(16,), learning_rate=0.01,
    ...                      max_epochs=300, random_state=0).fit(X, y)
    >>> bool(model.score(X, y) > 0.95)
    True
    """

    _loss_name = "squared"

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (100,),
        activation: str = "relu",
        solver: str = "adam",
        alpha: float = 1e-4,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        momentum: float = 0.9,
        max_epochs: int = 200,
        tol: float = 1e-4,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        shuffle: bool = True,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate,
            momentum=momentum,
            max_epochs=max_epochs,
            tol=tol,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            shuffle=shuffle,
            random_state=random_state,
        )

    def _validation_score(self, output: NDArray, Y: NDArray) -> float:
        return -float(np.mean((output - Y) ** 2))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train the network with minibatch gradient descent.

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
            If the loss becomes non-finite.
        """
        self._validate_params()
        X_arr, y_arr = check_X_y(X, y)
        self._fit_network(X_arr, y_arr[:, None])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the network output for every row.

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
            If ``X`` is invalid or has the wrong number of features.
        """
        return self._raw_output(X)[:, 0]
