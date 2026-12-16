# Backburner

From-scratch NumPy machine learning for deciding **what to act on now** and
**what can wait**. Final project for Rice CMOR 438 / INDE 577
([course site](https://randyrdavila.github.io/Data-Science-Machine-Learning-Fall-2026/index.html)).

**Scientific / practical goal.** A student with open flight searches and saved
pages needs honest triage: estimate fares, score whether a fare is likely to
rise, classify pages, cluster related reads, and rank a backlog by measurable
waiting cost—without pretending that a model that loses to “book now” in
dollars is good advice.

Estimators live under `src/backburner/`. Teaching notebooks under `examples/`
import those estimators; they do not redefine them. Optional product surfaces
(`backburner triage` / `eval` / `serve`) sit on top of the same package and
are **stretch**, not a substitute for the rubric items below.

Repository: https://github.com/jaydenjk0329/backburner

## Install and environment

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jaydenjk0329/backburner.git
cd backburner
uv sync --locked --group dev
```

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. A fresh
clone installs a reproducible environment; no credentials or machine-specific
paths are required.

## How to run tests

```bash
# Unit tests + notebook structure checks (default; skips slow execution)
uv run pytest -q

# Lint / format (also enforced in CI)
uv run ruff check .
uv run ruff format --check .

# Re-execute every example notebook from a clean kernel (slow; also CI)
uv run pytest -m notebooks -q
```

CI (`.github/workflows/ci.yml`) runs on every push and pull request: lint,
tests on Python 3.11–3.13, wheel build/import, product eval, and full notebook
execution.

## How to open and execute examples

Notebooks are authored as jupytext percent sources under `examples/_src/` and
built into executed `.ipynb` files:

```bash
uv run python scripts/build_notebooks.py          # all
uv run python scripts/build_notebooks.py 03       # one notebook
uv run jupyter lab examples/
```

CI checks that each `.ipynb` matches its `_src` file, has the required
teaching sections, imports from `src/`, and re-executes cleanly.

## Package organization

```
src/backburner/
├── linear_models/      # LinearRegression, LogisticRegression
├── neural_networks/    # MLPClassifier + MLPRegressor (both taught in 05)
├── neighbors/          # KNeighborsClassifier, KNeighborsRegressor
├── trees/              # DecisionTreeClassifier, DecisionTreeRegressor
├── ensembles/          # RandomForest*, AdaBoostClassifier, GradientBoosting*
├── decomposition/      # PCA
├── clustering/         # KMeans, DBSCAN
├── preprocessing/      # scalers, encoders, TF-IDF, TabularPreprocessor
├── model_selection/    # splits and CV helpers
├── metrics/            # regression, classification, clustering, bootstrap
├── datasets/           # loaders and split protocols
└── decisions.py        # book-now / wait scoring
```

Nothing under `src/` imports scikit-learn or SciPy (CI greps for this).
scikit-learn is a **dev** dependency used only in tests and in notebook cells
labeled as reference comparisons. Public APIs use NumPy-style docstrings,
type hints, explicit fitted state, input validation, and `random_state` where
behavior is random.

Optional stretch modules (`product/`, `evals/`, `web/`, `cli.py`) are for the
triage product; they are not required by the algorithm rubric.

## Notebook ↔ algorithm mapping (course rubric)

Every required algorithm is implemented under `src/` and taught in at least
one notebook that imports it from the package:

| Required algorithm | Package | Primary teaching notebook |
| --- | --- | --- |
| Linear regression | `linear_models.LinearRegression` | `01_fare_estimate_linear_regression` |
| Logistic regression | `linear_models.LogisticRegression` | `03_fare_rise_logistic_regression` |
| Neural network | `neural_networks.MLPClassifier` + `MLPRegressor` | `05_fare_rise_neural_network` |
| K-nearest neighbors | `neighbors.KNeighborsRegressor` / `Classifier` | `02_…` (regressor), `06_…` (classifier) |
| Classification & regression trees | `trees.DecisionTreeClassifier` / `Regressor` | `04_…` (class.), `02_…` (reg.) |
| Random forests | `ensembles.RandomForestClassifier` / `Regressor` | `04_…` / `02_…` |
| Additional ensemble | `ensembles.AdaBoostClassifier` (+ gradient boosting) | `04_fare_rise_trees_ensembles` |
| PCA | `decomposition.PCA` | `06_page_type_pca` |
| K-means | `clustering.KMeans` | `07_saved_reads_kmeans_dbscan` |
| DBSCAN | `clustering.DBSCAN` | `07_saved_reads_kmeans_dbscan` |

| Notebook | Question |
| --- | --- |
| `01_fare_estimate_linear_regression` | What should this flight cost? |
| `02_fare_estimate_knn_trees_forests` | Do nonlinear models price better? |
| `03_fare_rise_logistic_regression` | Will the fare be higher in a week? |
| `04_fare_rise_trees_ensembles` | Do trees/ensembles read the rise signal better? |
| `05_fare_rise_neural_network` | Does a neural net beat the linear model? |
| `06_page_type_pca` | What kind of page is this? |
| `07_saved_reads_kmeans_dbscan` | Which saved reads belong together? |
| `08_what_to_act_on_now` | What to act on first in a mixed backlog? |

## Data sources, licenses, and download

Processed tables in `data/processed/` are committed so notebooks and CI run
from a fresh clone with no download. Full provenance, licenses, checksums,
sampling limits, and ethics notes are in [`data/README.md`](data/README.md).

| Table | Source | License |
| --- | --- | --- |
| Flight route-day / itinerary sample | [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices) | CC BY 4.0 |
| Website pages | [Website Classification](https://www.kaggle.com/datasets/hetulmehta/website-classification) | CC0 |
| News headlines | [News Aggregator (UCI)](https://www.kaggle.com/datasets/uciml/news-aggregator-dataset) | CC0 |

Optional rebuild from the raw 31 GB flight CSV:

```bash
uv sync --locked --group data
uv run python scripts/build_flight_tables.py
uv run python scripts/build_text_tables.py
```

## Headline results (held-out test)

**Fare estimate** (MAE, USD; ticket + market features unless noted):

| Model | Notebook | MAE |
| --- | --- | ---: |
| Yesterday's trip median | 01 / 02 | 82.4 |
| Linear regression | 01 | 70.9 |
| KNN | 02 | 87.7 |
| Decision tree | 02 | 71.0 |
| Random forest | 02 | 67.9 |
| Gradient boosting | 02 | **67.3** |

**Fare rise** (mean saving vs always booking now, USD/trip):

| Model | Notebook | ROC AUC | Saving vs book now |
| --- | --- | ---: | ---: |
| Always book now | 03 | — | 0.00 |
| Always wait | 03 | — | −21.50 |
| Logistic regression | 03 | 0.762 | −0.10 |
| Gradient boosting | 04 | **0.789** | −0.17 |
| Neural network | 05 | 0.776 | +0.00 |

Nonlinear models improve ranking metrics; **none clearly beats “always book
now” in dollars** on this test window. Students are not graded on peak
accuracy; notebooks interpret that failure mode explicitly.

## Known limitations

- Flight data covers one summer of US domestic one-ways on Expedia between 16
  airports; levels and dynamics need not transfer to other years or markets.
- Fare-rise labels exist only when the same trip is listed again seven days
  later; near-departure trips are excluded.
- Train/validation/test splits are chronological with gaps for wait labels;
  preprocessing is fit on training only.
- Tree ensembles are single-threaded; some notebooks subsample deterministically
  for runtime.
- `GradientBoostingClassifier` is binary only.
- Page “urgency” is a user-stated type policy, not a learned personal label.

## Collaboration (rubric §7)

Single-author pull-request workflow, self-review checklist, and PR history:
[`docs/COLLABORATION.md`](docs/COLLABORATION.md). Sole author and collaborator
is `jaydenjk0329`; see [`NOTICE.md`](NOTICE.md).

## Development

See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and
[`docs/NOTEBOOK_GUIDE.md`](docs/NOTEBOOK_GUIDE.md).

## Optional product stretch (not graded as the algorithm package)

The triage CLI, offline eval gates, and local web UI reuse the same `src/`
estimators. They are **extra**. Graders can ignore them; the rubric
deliverable is the package, notebooks, tests, CI, and documentation above.

```bash
uv run backburner triage    # ranked backlog CLI
uv run backburner eval      # KEEP ranking / KILL booking-policy gates
uv run backburner serve     # local web UI → http://127.0.0.1:8765/
```

Details: [`PRODUCT.md`](PRODUCT.md), [`IMPOSSIBLE.md`](IMPOSSIBLE.md),
[`examples/product_dashboard.html`](examples/product_dashboard.html),
[`docs/backburner-triage-ui.jpg`](docs/backburner-triage-ui.jpg).
