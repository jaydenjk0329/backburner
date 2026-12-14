"""One-hot encoding of categorical columns."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from backburner.base import BaseEstimator, TransformerMixin
from backburner.validation import check_in_options, check_is_fitted, check_scalar

__all__ = ["OneHotEncoder"]


def _as_object_matrix(X: Any, name: str = "X") -> NDArray[np.object_]:
    """Convert a 2-D table of categories to an object array, rejecting gaps."""
    array = np.asarray(X, dtype=object)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be 2-dimensional (n_samples, n_features); got an array "
            f"with shape {array.shape}. Reshape a single column with "
            "X.reshape(-1, 1)."
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one column.")
    for column in range(array.shape[1]):
        for value in array[:, column]:
            # NaN is the only value that differs from itself.
            if value is None or value != value:
                raise ValueError(
                    f"{name} contains a missing value (None or NaN) in column "
                    f"{column}. Fill missing categories (for example with the "
                    "string 'missing') before encoding."
                )
    return array


class OneHotEncoder(BaseEstimator, TransformerMixin):
    r"""Encode categorical columns as 0/1 indicator columns.

    For a column with sorted categories :math:`c_1 < \dots < c_m`, a value
    :math:`x` becomes the indicator vector
    :math:`(\mathbb{1}[x = c_1], \dots, \mathbb{1}[x = c_m])`. The encoded
    columns of all input columns are concatenated left to right.

    With ``drop_first=True`` the indicator of :math:`c_1` is removed from
    every column, leaving :math:`m - 1` indicators. The full set always sums
    to 1, which is collinear with an intercept; dropping one level removes
    that redundancy for unregularized linear models. The dropped level is
    then the baseline, encoded as all zeros.

    Categories are learned **only from the data passed to fit**. A category
    first seen in ``transform`` either raises (``handle_unknown="error"``)
    or is encoded as all zeros (``"ignore"``). Note that with
    ``handle_unknown="ignore"`` and ``drop_first=True`` an unknown category
    is indistinguishable from the dropped baseline level.

    Parameters
    ----------
    handle_unknown : {"error", "ignore"}, default="error"
        What to do with categories not seen during ``fit``.
    drop_first : bool, default=False
        Drop the first (smallest) category of every column.

    Attributes
    ----------
    categories_ : list of ndarray
        Sorted categories of each input column, in column order.
    n_features_in_ : int
        Number of input columns seen during ``fit``.
    n_features_out_ : int
        Number of indicator columns produced by ``transform``.
    feature_names_in_ : list of str
        Input column names: taken from ``X.columns`` when ``fit`` receives a
        pandas DataFrame, otherwise ``"x0", "x1", ...``.

    Notes
    -----
    The values of one column must be mutually comparable (all strings, or
    all numbers); values of different columns may differ in type. Missing
    values are rejected so that they are never silently treated as a
    category. The output is a dense ``float64`` array; a column with very
    many categories produces a correspondingly wide matrix.

    Examples
    --------
    >>> from backburner.preprocessing import OneHotEncoder
    >>> enc = OneHotEncoder().fit([["red"], ["blue"], ["red"]])
    >>> enc.get_feature_names()
    ['x0=blue', 'x0=red']
    >>> enc.transform([["blue"], ["red"]]).tolist()
    [[1.0, 0.0], [0.0, 1.0]]
    """

    def __init__(self, handle_unknown: str = "error", drop_first: bool = False) -> None:
        self.handle_unknown = handle_unknown
        self.drop_first = drop_first

    def fit(self, X: Any, y: Any = None) -> Self:
        """Learn the categories of every column.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Categorical data (strings, objects, or numbers); a pandas
            DataFrame is accepted.
        y : object, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self
            The fitted encoder.

        Raises
        ------
        TypeError, ValueError
            If a hyperparameter is invalid, ``X`` is not 2-dimensional,
            contains missing values, or mixes incomparable types within a
            column.
        """
        check_in_options(self.handle_unknown, "handle_unknown", ["error", "ignore"])
        check_scalar(self.drop_first, "drop_first", target_type=bool)
        columns = getattr(X, "columns", None)
        X_arr = _as_object_matrix(X)
        n_features = X_arr.shape[1]

        categories: list[NDArray[np.object_]] = []
        for column in range(n_features):
            try:
                levels = sorted(set(X_arr[:, column].tolist()))
            except TypeError as exc:
                raise ValueError(
                    f"Column {column} of X mixes values that cannot be ordered "
                    f"({exc}). Convert the column to a single type first."
                ) from exc
            level_array = np.empty(len(levels), dtype=object)
            level_array[:] = levels
            categories.append(level_array)

        self.categories_ = categories
        self.n_features_in_ = n_features
        offset = 1 if self.drop_first else 0
        self.n_features_out_ = sum(len(levels) - offset for levels in categories)
        if columns is not None:
            self.feature_names_in_ = [str(name) for name in columns]
        else:
            self.feature_names_in_ = [f"x{j}" for j in range(n_features)]
        return self

    def transform(self, X: Any) -> NDArray[np.float64]:
        """Encode ``X`` with the categories learned in ``fit``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Categorical data with the same columns as in ``fit``.

        Returns
        -------
        ndarray of shape (n_samples, n_features_out_)
            Dense indicator matrix of dtype ``float64``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``X`` is invalid, has the wrong number of columns, or holds an
            unseen category while ``handle_unknown="error"``.
        """
        check_is_fitted(self, "categories_")
        X_arr = _as_object_matrix(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, but OneHotEncoder was fitted "
                f"with {self.n_features_in_} features."
            )
        n_samples = X_arr.shape[0]
        offset = 1 if self.drop_first else 0
        encoded = np.zeros((n_samples, self.n_features_out_), dtype=np.float64)
        rows = np.arange(n_samples)
        start = 0
        for column, levels in enumerate(self.categories_):
            lookup = {level: index for index, level in enumerate(levels.tolist())}
            codes = np.fromiter(
                (lookup.get(value, -1) for value in X_arr[:, column].tolist()),
                dtype=np.intp,
                count=n_samples,
            )
            unknown = codes == -1
            if self.handle_unknown == "error" and unknown.any():
                examples = sorted({repr(v) for v in X_arr[unknown, column].tolist()})
                raise ValueError(
                    f"Column {column} of X contains categories not seen during "
                    f"fit: {', '.join(examples[:5])}. Use "
                    "handle_unknown='ignore' to encode them as all zeros."
                )
            target = codes - offset
            keep = target >= 0
            encoded[rows[keep], start + target[keep]] = 1.0
            start += len(levels) - offset
        return encoded

    def get_feature_names(self, input_features: list[str] | None = None) -> list[str]:
        """Return the name of every output column.

        Parameters
        ----------
        input_features : list of str, optional
            Names of the input columns. Defaults to ``feature_names_in_``.

        Returns
        -------
        list of str
            ``"<input name>=<category>"`` (for example ``"airline=DL"``) for
            each indicator column, in the column order of ``transform``. The
            ``=`` separator keeps names unambiguous when input names or
            categories themselves contain underscores.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``input_features`` has the wrong length.
        """
        check_is_fitted(self, "categories_")
        if input_features is None:
            input_features = self.feature_names_in_
        elif len(input_features) != self.n_features_in_:
            raise ValueError(
                f"input_features has {len(input_features)} names, but the "
                f"encoder was fitted with {self.n_features_in_} features."
            )
        offset = 1 if self.drop_first else 0
        return [
            f"{name}={level}"
            for name, levels in zip(input_features, self.categories_, strict=True)
            for level in levels.tolist()[offset:]
        ]
