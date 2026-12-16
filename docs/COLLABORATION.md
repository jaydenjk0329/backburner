# Collaboration and review (rubric §7)

This repository is a **single-author** final project. The only GitHub
collaborator is `jaydenjk0329`. No teammate, bot, or agent is a collaborator.
The course rubric allows a sole author to review their own work. Reviews still
happen on GitHub pull requests with an explicit checklist so changes are not
merged by silent push to `main`.

## Workflow

1. Work on a named branch (`feat/…`, `fix/…`, `strengthen/…`).
2. Open a pull request with a short summary and a test plan.
3. Post a **self-review** comment that walks the checklist below.
4. Wait for GitHub Actions (lint, tests on 3.11–3.13, wheel import, notebook
   execution) to pass.
5. Squash-merge only when checks are green; delete the branch afterward.

Meaningful commits describe *why* a change exists. Abandoned generated files
(`dist/`, caches) stay gitignored.

## Self-review checklist (paste into the PR comment)

```text
## Self-review (single-author, rubric §7)

Algorithms / package
- [ ] Every touched estimator still lives under src/backburner (no notebook class defs)
- [ ] No sklearn/scipy imports under src/ (CI greps this)
- [ ] Public API / docstrings / fitted state / validation still coherent
- [ ] random_state documented where behavior is random; deterministic solvers say so

Notebooks
- [ ] Sections 1–9 present; prose matches executed outputs (no INTERP_ leftovers)
- [ ] Estimators imported from the package; sklearn only in cells labeled reference
- [ ] Notebook rebuilt: uv run python scripts/build_notebooks.py NN

Tests / CI
- [ ] uv run pytest -q
- [ ] uv run ruff check . && uv run ruff format --check .
- [ ] CI green on this PR (incl. pytest -m notebooks)

Docs / data / product
- [ ] README algorithm↔notebook map still accurate
- [ ] data/README.md unchanged unless the build/provenance really changed
- [ ] Product CLI/web/eval (if touched) remain labeled stretch, not rubric substitutes
```

## Pull requests on this repository

| PR | Topic |
| --- | --- |
| [#1](https://github.com/jaydenjk0329/backburner/pull/1) | CI, package finish |
| [#2](https://github.com/jaydenjk0329/backburner/pull/2) | Teaching notebooks 02–08 |
| [#3](https://github.com/jaydenjk0329/backburner/pull/3) | Product triage / eval gates (stretch) |
| [#4](https://github.com/jaydenjk0329/backburner/pull/4) | Thin web UI (stretch) |
| [#5](https://github.com/jaydenjk0329/backburner/pull/5) | Public MLP helpers + rubric-first README |
| [#6](https://github.com/jaydenjk0329/backburner/pull/6) | Soft-risk strengthen: collab, disclosure, NB depth |
| [#7](https://github.com/jaydenjk0329/backburner/pull/7) | Sole collaborator is the student author |

Each merged PR carries a self-review comment and CI evidence.
