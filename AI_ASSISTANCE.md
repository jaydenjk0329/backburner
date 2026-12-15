# AI assistance disclosure

This project was built with substantial help from AI coding agents (Qualia in
an earlier workspace, then Cursor / T3 Code for the finishing pass). This file
says plainly what that means, so a grader can weigh the work accordingly. I
could not find a course policy on AI tools in the materials I had access to;
if the course has one, it takes precedence over anything here and this file
should be read against it.

## What the AI did

- Wrote most of the code under `src/backburner`, the tests, the data
  processing scripts and the CI workflow, working from the assignment rubric
  and from my direction on the project idea and scope.
- Drafted the notebooks, executed them, and wrote the interpretations from
  the executed outputs.
- Chose and downloaded the public datasets and wrote `data/README.md`.
- Wrote much of the commit messaging in earlier workspace commits
  (`Co-authored-by` trailers where used).
- Completed unfinished notebooks (including notebook 04), the root README,
  and submission hygiene in a closed finishing pass before the deadline.

## What I did

- Chose the product idea (deciding what to act on now and what can wait, from
  flight fare histories and the text of saved pages) and the scope.
- Decided the constraints: every algorithm written from scratch in NumPy, no
  library model inside the package, honest reporting when a baseline wins.
- Directed priorities for what to finish for the rubric (especially notebook
  04, teaching prose, README, and a reproducible GitHub repository).
- Own this disclosure: claims of personal authorship beyond product direction
  and constraints should not be assumed unless reflected elsewhere in the
  history.

## What can be verified from the repository

The package tests, CI workflow, notebook structure checks and executed
notebook outputs can be re-run from a fresh clone. Personal review effort is
not fully recoverable from git alone.

## How the work was checked

AI-written code is not trusted because it runs. Each estimator is tested
against quantities worked out by hand, against mathematical properties (for
example finite-difference gradient checks for logistic regression and the
neural network), and against scikit-learn as an independent reference. The
tests run in CI, and every notebook is re-executed from a clean kernel.

## Known limits of this disclosure

The split above is approximate. Where the AI wrote something and I accepted
it after review, it is counted as AI-written.
