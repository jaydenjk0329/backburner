# Backburner

**Product:** Triage a mixed backlog (open flight searches and saved pages) so the
top of the list captures waiting cost—not a vanity leaderboard of model accuracy.

Ship and kill criteria, review dates (ship **2026-12-15**, kill review **2027-01-15**),
and what we refuse to promise are in [`PRODUCT.md`](PRODUCT.md). Failed bets and
retry conditions are in [`IMPOSSIBLE.md`](IMPOSSIBLE.md). An offline ops snapshot
is [`examples/product_dashboard.html`](examples/product_dashboard.html) (open in a browser).

```bash
uv run backburner triage   # ranked backlog (CLI; see PRODUCT.md)
uv run backburner eval    # product gates vs examples/results/*.json
uv run backburner serve   # local web UI (see below)
```

### Web UI

The thin product shell is a stdlib HTTP server backed by the same triage and
eval pipelines as the CLI. First load fits the fare-rise logistic on a
subsample (defaults 20,000 train / 8,000 eval rows for a snappier UI; override
with `--max-train` / `--max-test`). Open the URL printed in the terminal.

```bash
uv run backburner serve
# → http://127.0.0.1:8765/
```

Layout and copy follow [`docs/backburner-triage-ui.jpg`](docs/backburner-triage-ui.jpg).
Static assets under `src/backburner/web/static/` may be replaced by the
full frontend build without changing the Python API routes.

The package is also a **from-scratch NumPy ML final project** for Rice CMOR 438 /
INDE 577: estimators live under `src/backburner/`; notebooks under `examples/` are
teaching case studies on public flight and text data.

---

## Product goals (triage)

A student with open flight searches and a long list of saved pages needs an honest
triage aid:

1. **Rank flights** by measurable waiting cost (rise probability beats soonest-departure on held-out data).
2. **Do not sell booking timing** as dollar-saving advice until `mean_saving_vs_book_now` passes gates (see PRODUCT.md).
3. **Map page type → urgency** with a **user-stated** policy; type is modeled, urgency is not learned.

Notebook questions map to these threads:

| Thread | Notebooks |
| --- | --- |
| Is this fare normal? | 01–02 |
| Will the cheapest fare rise in a week? (ranking signal; not ship as savings advice) | 03–05 |
| What kind of page is this? | 06 |
| Which saved headlines belong together? (grouping, not priority) | 07 |
| What to act on first in a mixed backlog? | 08 |

Results use uncertainty and baselines. Honest decision support beats peak accuracy.

---

## Install

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jaydenjk0329/backburner.git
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

## Notebook ↔ algorithm mapping (course rubric)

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
now” in dollars** on this test window. See PRODUCT.md for ship/kill policy.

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

## Development

See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and
[`docs/NOTEBOOK_GUIDE.md`](docs/NOTEBOOK_GUIDE.md). CI
(`.github/workflows/ci.yml`) lints, tests on Python 3.11–3.13, builds the
wheel, and re-executes notebooks on every push and pull request.