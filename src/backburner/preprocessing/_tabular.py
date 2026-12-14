"""Turn a DataFrame with numeric and categorical columns into a design matrix."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from backburner.base import BaseEstimator, TransformerMixin
from backburner.preprocessing._encoders import OneHotEncoder
from backburner.preprocessing._scalers import StandardScaler
from backburner.validation import check_is_fitted, check_scalar

__all__ = ["TabularPreprocessor"]

OTHER = "other"


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    r"""Standardize numeric columns and one-hot encode categorical columns.

    The output is ``[Z | P | H]``:

    * ``Z`` holds the ``numeric`` columns standardized with the mean and
      standard deviation of the **fitting** rows,
      :math:`z_{ij} = (x_{ij} - \mu_j) / \sigma_j`;
    * ``P`` holds the ``passthrough`` columns unchanged (use it for 0/1 flags,
      so a linear weight reads as the effect of switching the flag on);
    * ``H`` holds one indicator column per category of each ``categorical``
      column.

    Fitting this once on the training split and reusing it for validation and
    test rows is what keeps evaluation data out of the preprocessing
    statistics.

    Rare categories
        A category seen in fewer than ``min_category_count`` fitting rows is
        merged into a shared level named ``"other"``. An indicator that is 1
        for only a handful of rows makes the least-squares problem badly
        conditioned (the Hessian gets an eigenvalue near ``count / n``), which
        slows gradient descent and makes that weight unstable. Categories that
        first appear at transform time also map to ``"other"`` when that level
        exists, and to all zeros otherwise.

    Reference level
        With ``drop_reference=True`` the most frequent category of each
        column gets no indicator and becomes the level every other category
        is measured against. This removes the exact collinearity between a
        full set of indicators and the intercept, and choosing the most
        frequent level (not the alphabetically first) keeps the comparison
        well determined.

    Parameters
    ----------
    numeric : list of str
        Names of numeric columns to standardize.
    categorical : list of str, default=()
        Names of categorical columns to one-hot encode.
    passthrough : list of str, default=()
        Names of numeric columns copied through unchanged.
    scale : bool, default=True
        Standardize the ``numeric`` columns. Set to False for tree models,
        which are invariant to monotone rescaling, to keep thresholds in
        original units.
    drop_reference : bool, default=False
        Drop the indicator of each column's most frequent category.
    min_category_count : int, default=1
        Categories with fewer fitting rows than this are merged into
        ``"other"``. The default keeps every category.

    Attributes
    ----------
    feature_names_ : list of str
        Name of every output column, in order.
    n_features_in_ : int
        Number of input columns used.
    n_features_out_ : int
        Number of output columns.
    scaler_ : StandardScaler or None
        Fitted scaler (``None`` when ``scale=False`` or no numeric columns).
    encoder_ : OneHotEncoder or None
        Fitted encoder (``None`` when there are no categorical columns).
    kept_categories_ : dict of str to list
        For each categorical column, the categories that kept their own level.
    reference_levels_ : dict of str to object
        For each categorical column, the dropped reference level (empty when
        ``drop_reference=False``).
    """

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str] | tuple[str, ...] = (),
        passthrough: list[str] | tuple[str, ...] = (),
        scale: bool = True,
        drop_reference: bool = False,
        min_category_count: int = 1,
    ) -> None:
        self.numeric = numeric
        self.categorical = categorical
        self.passthrough = passthrough
        self.scale = scale
        self.drop_reference = drop_reference
        self.min_category_count = min_category_count

    def _columns(self) -> list[str]:
        return [*self.numeric, *self.passthrough, *self.categorical]

    def _check_frame(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame; got {type(X).__name__}.")
        columns = self._columns()
        missing = [c for c in columns if c not in X.columns]
        if missing:
            raise ValueError(f"X is missing required column(s): {missing}.")
        if len(X) == 0:
            raise ValueError("X has 0 rows.")
        has_missing = X[columns].isna().any()
        if has_missing.any():
            bad = has_missing.index[has_missing].tolist()
            raise ValueError(f"X contains missing values in column(s): {bad}.")

    def _group_rare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace categories without their own level by ``"other"``."""
        grouped = {}
        for column in self.categorical:
            values = X[column].astype(object)
            keep = self.kept_categories_[column]
            grouped[column] = values.where(values.isin(keep), OTHER)
        return pd.DataFrame(grouped, index=X.index)

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:
        """Learn scaling statistics, category lists and reference levels.

        Parameters
        ----------
        X : pandas.DataFrame
            Fitting rows (the training split).
        y : object, optional
            Ignored; present for API consistency.

        Returns
        -------
        Self

        Raises
        ------
        TypeError
            If ``X`` is not a DataFrame or a hyperparameter has the wrong type.
        ValueError
            If no columns are configured, a column is listed twice or is
            missing, a used column has missing values, or a category is
            literally named ``"other"`` while rare-category grouping is on.
        """
        check_scalar(self.scale, "scale", target_type=bool)
        check_scalar(self.drop_reference, "drop_reference", target_type=bool)
        check_scalar(
            self.min_category_count, "min_category_count", target_type=int, min_val=1
        )
        columns = self._columns()
        if not columns:
            raise ValueError("At least one column is needed.")
        if len(set(columns)) != len(columns):
            raise ValueError("A column is listed more than once.")
        self._check_frame(X)

        names: list[str] = [*self.numeric, *self.passthrough]
        self.scaler_ = None
        if self.numeric and self.scale:
            self.scaler_ = StandardScaler().fit(
                X[list(self.numeric)].to_numpy(dtype=float)
            )

        self.encoder_ = None
        self.kept_categories_: dict[str, list] = {}
        self.reference_levels_: dict[str, object] = {}
        self._kept_indicator_columns: list[int] = []
        if self.categorical:
            for column in self.categorical:
                counts = X[column].astype(object).value_counts()
                if self.min_category_count > 1 and OTHER in counts.index:
                    raise ValueError(
                        f"Column {column!r} already contains a category named "
                        f"{OTHER!r}; rename it before grouping rare categories."
                    )
                kept = counts[counts >= self.min_category_count]
                self.kept_categories_[column] = sorted(kept.index.tolist())
            grouped = self._group_rare(X)
            self.encoder_ = OneHotEncoder(handle_unknown="ignore").fit(grouped)
            indicator_names = self.encoder_.get_feature_names(list(self.categorical))
            position = 0
            for column, levels in zip(
                self.categorical, self.encoder_.categories_, strict=True
            ):
                reference = None
                if self.drop_reference:
                    # Most frequent level; ties go to the first in sorted order.
                    level_counts = grouped[column].value_counts()
                    reference = max(levels, key=lambda lv: level_counts[lv])  # noqa: B023
                    self.reference_levels_[column] = reference
                for offset, level in enumerate(levels):
                    if level != reference:
                        self._kept_indicator_columns.append(position + offset)
                position += len(levels)
            names += [indicator_names[i] for i in self._kept_indicator_columns]

        self.feature_names_ = names
        self.n_features_in_ = len(columns)
        self.n_features_out_ = len(names)
        return self

    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Build the design matrix for ``X`` using the fitted statistics.

        Parameters
        ----------
        X : pandas.DataFrame
            Rows to transform; must contain the configured columns.

        Returns
        -------
        ndarray of shape (n_samples, n_features_out_)

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        TypeError, ValueError
            If ``X`` is not a DataFrame, lacks a column, or has missing values.
        """
        check_is_fitted(self, ["feature_names_", "n_features_out_"])
        self._check_frame(X)
        blocks: list[NDArray[np.float64]] = []
        if self.numeric:
            values = X[list(self.numeric)].to_numpy(dtype=float)
            blocks.append(
                self.scaler_.transform(values) if self.scaler_ is not None else values
            )
        if self.passthrough:
            blocks.append(X[list(self.passthrough)].to_numpy(dtype=float))
        if self.encoder_ is not None:
            indicators = self.encoder_.transform(self._group_rare(X))
            blocks.append(indicators[:, self._kept_indicator_columns])
        return np.hstack(blocks)
