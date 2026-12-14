# Notebook guide

Every notebook under `examples/` is a self-contained case study that answers
one question a Backburner user would ask. The reference example is
`examples/_src/01_fare_estimate_linear_regression.py`.

## How notebooks are authored

1. Write the notebook as a Python file in jupytext percent format under
   `examples/_src/NN_short_name.py` (`# %% [markdown]` and `# %%` cells).
2. Build and execute it from a clean kernel:
   `uv run python scripts/build_notebooks.py NN`
   This writes `examples/NN_short_name.ipynb` with outputs.
3. Read the executed outputs and look at every figure before writing the
   interpretation that follows it. Then rebuild.

Plain-text sources keep diffs reviewable; the executed `.ipynb` is what a
reader opens. Both are committed and CI checks that they agree.

## Required sections, in this order

Use these level-2 headings (the structure test looks for them):

1. `## 1. The question` : the user, the decision, what a useful answer looks
   like, and what the notebook does not answer.
2. `## 2. Data` : source, license, what one row is, every feature and the
   target, and anything deliberately excluded (with the reason).
3. `## 3. Exploration` : plots and tables on **training rows only**, each
   introduced by the question it answers and followed by what it shows and
   what it does not establish.
4. `## 4. Method` : intuition first, then the mathematics: notation, model,
   objective or update rule, fitted quantities, hyperparameters, assumptions.
   The math must match what the package code does.
5. `## 5. Preprocessing and splits` : the split rule and why it fits the
   data, the role of train / validation / test, and each preprocessing step.
   Preprocessing is fitted on training rows only.
6. `## 6. Models` : simple baselines first, then the package estimators.
   Hyperparameters and thresholds are chosen on the validation split.
7. `## 7. Evaluation` : final numbers on the test split, used once; metrics
   tied to the user's decision; uncertainty (for example
   `backburner.metrics.bootstrap_metric`); a subgroup breakdown.
8. `## 8. Limits and failure modes` : at least one failure shown with
   evidence (a plot or table), not only described.
9. `## 9. What this lets the user decide` : a bounded conclusion: what the
   result supports, what it does not, and what to try next.

## Rules

- Start the first code cell with `# %matplotlib inline`.
- Import every estimator, metric, loader and transform from `backburner`.
  Do not define an estimator or a reusable transform in a notebook; move it
  into `src/` and test it.
- scikit-learn may appear only in a cell marked as a reference comparison. It
  never produces a reported result.
- Use the shared loaders and split protocols in `backburner.datasets` so all
  notebooks on the same data agree on labels and boundaries.
- Use `backburner.plotting`: call `use_style()` once, color model families
  with `model_color(...)` and roles (train / valid / test, actual /
  predicted, rises / not_rises, noise) with `role_color(...)`.
- Every figure has a title, labeled axes with units, and a legend only when
  there is more than one series. Bounded metrics show their full range.
- Comment the code: say what a step does and why it is done that way.
- Seed everything that is random.
- Report what was measured, including when a simple baseline wins.
- Never describe a pattern that the executed output does not show. Titles
  and commentary are written after looking at the result.
- For clustering: explain how parameters were chosen, show noise points, and
  do not treat cluster IDs as ground truth.
- Keep the whole notebook under about three minutes of execution so CI can
  run it. Subsample deterministically and say so.
