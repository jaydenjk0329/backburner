# Development conventions

These rules keep every estimator in `backburner` consistent. The reference
example is `src/backburner/linear_models/_linear_regression.py` with
`tests/test_linear_regression.py`.

## Estimator contract

1. Subclass `backburner.base.BaseEstimator` plus the matching mixin
   (`RegressorMixin`, `ClassifierMixin`, `TransformerMixin`, `ClusterMixin`).
2. `__init__` takes explicit keyword arguments and only stores them under the
   same names. No validation, no data, no derived values.
3. `fit(X, y)` (or `fit(X, y=None)` for unsupervised estimators):
   - validates hyperparameters first (`_validate_params` using
     `check_scalar` / `check_in_options`), then data (`check_X_y`,
     `check_array`);
   - stores every learned quantity in an attribute ending in `_`, always
     including `n_features_in_`;
   - never mutates its inputs or its configuration attributes;
   - returns `self`.
4. `predict` / `predict_proba` / `transform` call `check_is_fitted`, then
   `check_array`, then `check_n_features`.
5. Classifiers accept any discrete labels (ints, strings, bools), store the
   sorted unique labels in `classes_`, and return labels from `classes_`.
   `predict_proba` returns shape `(n_samples, n_classes)` with columns in
   `classes_` order and rows summing to 1.
6. Randomized estimators take `random_state: int | np.random.Generator | None`
   and draw all randomness from `check_random_state(self.random_state)` inside
   `fit`. The same seed and data must give identical results.
7. Core algorithmic behavior is written with NumPy. Nothing under `src/`
   imports scikit-learn; it is a reference used only in tests and in clearly
   labeled notebook comparisons.

## Documentation and typing

- Type hints on every public function and method.
- NumPy-style docstrings with `Parameters`, `Returns`, `Raises`, and (for
  classes) `Attributes`. The class docstring states the mathematical objective
  or update rule that the code implements.

## Layout

- One private module per estimator family (`_name.py`), re-exported from the
  subpackage `__init__.py` with an explicit `__all__`.
- One test module per estimator family under `tests/`.

## Tests

Each estimator needs tests for:

- a small example whose answer can be worked out by hand;
- core computations (gradients checked by finite differences, impurity,
  distances, and so on);
- invalid data, invalid hyperparameters, and use before `fit`;
- output shapes and dtypes;
- determinism under a fixed `random_state`;
- agreement with scikit-learn where the objectives match, allowing for
  equivalent answers (PCA component signs, permuted cluster labels).

Tests are never weakened to make a failure pass. A real disagreement is fixed
in the implementation or explained in the test.

## Commands

```bash
uv sync --locked --group dev
uv run --locked pytest --doctest-modules src tests -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```
