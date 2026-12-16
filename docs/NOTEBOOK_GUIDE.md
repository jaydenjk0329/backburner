# Teaching notebook workflow

Each [numbered notebook](../examples/) has a corresponding
[Python source](../examples/_src/) in Jupytext percent format. Edit the
source so the changes are reviewable. Keep model code in
[the package](../src/backburner/) and import it into each example.

## Regenerating outputs

From the repository root, use the two-digit prefixes for selected examples.
Omit the prefixes to rebuild all eight in order.

```bash
uv run --locked python scripts/build_notebooks.py 01 02
uv run --locked python scripts/build_dashboard.py
uv run --locked pytest -q tests/test_notebooks.py
uv run --locked pytest -q -m notebooks
```

The builder executes each notebook from the first cell in a new kernel.
It saves the notebook with figures and writes the corresponding JSON table
in [examples/results](../examples/results/). Rebuild 02 after changing 01
and 08 after changing 03. Review the refreshed tables, plot labels and
interpretations before committing. Keep private data out of saved outputs.

The regular tests check source agreement, estimator use, section order,
figures, execution counts and file paths. The slower execution tests clear
the committed outputs, supply the prerequisite result files and direct
new writes to a temporary directory via `BACKBURNER_RESULTS_DIR`.

## Reading or extending a case study

| Section | Purpose |
| --- | --- |
| 1. Question | Identify the user, decision and measure of success. |
| 2. Data | Document source, license, observations, features, targets and exclusions. |
| 3. Exploration | Use training data to motivate assumptions. For clustering, identify the exploratory sample. |
| 4. Method | Connect the mathematical objective, update rule and fitted quantities to code. |
| 5. Preprocessing and splits | Explain how preprocessing, groups and time boundaries protect the evaluation. |
| 6. Models | Establish simple baselines, then choose settings using validation data or stated internal clustering criteria. |
| 7. Evaluation | Apply frozen choices, report uncertainty and interpret the metrics. |
| 8. Limits | Examine failures, subgroups and sensitivity. Identify any use of outcomes for retrospective diagnostics. |
| 9. Decision | Return to the original question and state which conclusions the evidence supports. |

Use seeded randomness, the [shared plotting tools](../src/backburner/plotting.py)
and explicit reference-comparison cells for any scikit-learn checks.
