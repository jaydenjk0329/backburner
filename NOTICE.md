# Notices and attribution

## Authorship and tools

**Author.** Jayden Kim (Rice CMOR 438 / INDE 577 final project).

**AI-assisted development.** Coding assistants were used for drafting,
refactoring, and mechanical edits under the author's direction. Every
algorithm under `src/backburner/`, every teaching notebook under `examples/`,
and every test was reviewed, executed, and accepted by the author. The
numerical claims in notebooks come from executed outputs, not from unchecked
model text. Assistants did not supply scikit-learn wrappers in place of the
from-scratch NumPy implementations.

**Collaboration.** This is a single-author repository. Pull-request
self-reviews follow [`docs/COLLABORATION.md`](docs/COLLABORATION.md), matching
the course rule that a sole author reviews their own work.

## Course starter template

This project was built for Rice University CMOR 438 / INDE 577 (Data Science
and Machine Learning). The assignment, its grading rubric and the expected
repository layout (`src/`, `tests/`, `examples/`, `data/`, CI, README) come
from the course starter template:

- Randy R. Davila, *Data-Science-Machine-Learning-Project-Template*,
  <https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template>,
  MIT License, Copyright (c) 2026 Randy Davila.

The template was used as a guide to what the project must contain. No
algorithm, test or notebook in this repository was copied from it. The only
file identical to the template is `.python-version` (the single line `3.12`).

## Data

The datasets are public and are redistributed here only as small processed
samples. Sources, licenses, checksums and the exact processing steps are in
[`data/README.md`](data/README.md).

| Dataset | Source | License |
| --- | --- | --- |
| Flight Prices (Expedia search results, 2022) | Kaggle, `dilwong/flightprices` | CC BY 4.0 |
| Website Classification | Kaggle, `hetulmehta/website-classification` | CC0 1.0 |
| News Aggregator | UCI Machine Learning Repository, via Kaggle `uciml/news-aggregator-dataset` | CC0 1.0 |

## Reference libraries

scikit-learn is a development dependency. It is used only in tests and in
notebook cells labeled as reference comparisons, to check that the
implementations in `src/backburner` agree with a mature library. No file
under `src/` imports scikit-learn or SciPy, and CI enforces this.
