# Backburner

From-scratch NumPy machine learning for deciding **what to act on now** and
**what can wait**. Final project for Rice CMOR 438 / INDE 577.

The package implements the required estimators under `src/backburner/`. The
notebooks under `examples/` are teaching case studies on public flight and
text data. They import those estimators; they do not redefine them.

## Goals

A student with open flight searches and a long list of saved pages needs a
triage aid:

1. **Is this fare normal?** (notebooks 01–02)
2. **Will the cheapest fare rise in a week — book now or wait?** (03–05)
3. **What kind of page is this?** (06)
4. **Which saved headlines belong together?** (07)
5. **If I can only clear the top of my backlog today, where is the waiting cost?** (08)

Results are reported with uncertainty and against simple baselines. Highest
accuracy is not the grading target; honest decision support is.

## Install

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <this-repo-url>
cd backburner
uv sync --locked --group dev
```

That installs the locked environment from `uv.lock`, including the editable
`backburner` package.

## Run tests

```bash
# Unit tests + notebook structure checks (default; skips slow execution)
uv run pytest -q

# Lint / format
uv run ruff check .
uv run ruff format --check .

# Re-execute every example notebook from a clean kernel (slow; also runs in CI)
uv run pytest -m notebooks -q
```

## Open and run the examples

Notebooks are authored as jupytext percent sources under `examples/_src/` and
built into executed `.ipynb` files:

```bash
uv run python scripts/build_notebooks.py          # all
uv run python scripts/build_notebooks.py 03       # one notebook
```

Then open `examples/*.ipynb` in JupyterLab:

```bash
uv run jupyter lab examples/
```

## Package organization

```
src/backburner/
├── linear_models/      # LinearRegression, LogisticRegression
├── neural_networks/    # MLPClassifier, MLPRegressor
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

Nothing under `src/` imports scikit-learn or SciPy. scikit-learn is a **dev**
dependency used only in tests and in notebook cells labeled as reference
checks.

## Notebook ↔ algorithm mapping

| Notebook | Question | Algorithms taught |
| --- | --- | --- |
| `01_fare_estimate_linear_regression` | What should this flight cost? | Linear regression |
| `02_fare_estimate_knn_trees_forests` | Do nonlinear models price better? | KNN, regression trees, random forests, gradient boosting |
| `03_fare_rise_logistic_regression` | Will the fare be higher in a week? | Logistic regression |
| `04_fare_rise_trees_ensembles` | Do trees/ensembles read the rise signal better? | Classification trees, random forests, AdaBoost, gradient boosting |
| `05_fare_rise_neural_network` | Does a neural net beat the linear model? | Multilayer perceptron |
| `06_page_type_pca` | What kind of page is this? | PCA (+ KNN / logistic on text) |
| `07_saved_reads_kmeans_dbscan` | Which saved reads belong together? | K-means, DBSCAN |
| `08_what_to_act_on_now` | What to act on first in a mixed backlog? | Synthesis (uses models from earlier notebooks) |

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

**Fare rise** (book now vs wait; mean saving vs always booking now, USD/trip):

| Model | Notebook | ROC AUC | Saving vs book now |
| --- | --- | ---: | ---: |
| Always book now | 03 | — | 0.00 |
| Always wait | 03 | — | −21.50 |
| Logistic regression | 03 | 0.762 | −0.10 |
| Gradient boosting | 04 | **0.789** | −0.17 |
| Neural network | 05 | 0.776 | +0.00 |

Nonlinear models improve ranking metrics; **none clearly beats “always book
now” in dollars** on this test window. The notebooks say so explicitly.

**Page type** (272 test pages): k-NN or logistic on TF-IDF / PCA reach about
0.89–0.91 accuracy; models are not cleanly ranked under bootstrap uncertainty.

## Data

Processed tables live in `data/processed/` so a fresh clone runs without
downloads. Sources, licenses, checksums, and sampling limits are documented
in [`data/README.md`](data/README.md).

| Table | Source | License |
| --- | --- | --- |
| Flight route-day / itinerary sample | [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices) | CC BY 4.0 |
| Website pages | [Website Classification](https://www.kaggle.com/datasets/hetulmehta/website-classification) | CC0 |
| News headlines | [News Aggregator (UCI)](https://www.kaggle.com/datasets/uciml/news-aggregator-dataset) | CC0 |

To rebuild flight tables from the raw 31 GB CSV (optional):

```bash
uv sync --locked --group data
uv run python scripts/build_flight_tables.py   # needs the raw archive locally
uv run python scripts/build_text_tables.py
```

## Known limitations

- Flight data covers one summer of US domestic one-ways on Expedia between 16
  airports; levels and dynamics need not transfer to other years or markets.
- Fare-rise labels exist only when the same trip is listed again seven days
  later; near-departure trips are excluded.
- Tree ensembles are single-threaded; notebook runtimes use deterministic
  subsamples where noted.
- `GradientBoostingClassifier` is binary only.
- Page “urgency” is a user-stated type policy, not a learned personal label.
- AI assistance is disclosed in [`AI_ASSISTANCE.md`](AI_ASSISTANCE.md).

## Development

See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and
[`docs/NOTEBOOK_GUIDE.md`](docs/NOTEBOOK_GUIDE.md). CI
(`.github/workflows/ci.yml`) lints, tests on Python 3.11–3.13, builds the
wheel, and re-executes notebooks on every push and pull request.
