# Backburner

[![CI](https://github.com/jaydenjk0329/backburner/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jaydenjk0329/backburner/actions/workflows/ci.yml)

**Can a traveler save money by waiting a week to buy a ticket?** Backburner
uses historical Expedia listings to separate three questions. What is a
typical fare, which fares are likely to rise, and when would acting on a
prediction have saved money? Two related studies use page text and news
headlines to explore how a reader could organize saved links.

The project pairs a NumPy machine-learning package with eight executed
teaching notebooks. It was developed for [Rice CMOR 438 / INDE 577](https://randyrdavila.github.io/Data-Science-Machine-Learning-Fall-2026/index.html).
Start with [the fare study](examples/01_fare_estimate_linear_regression.ipynb)
for the reasoning behind a model or [the final comparison](examples/08_what_to_act_on_now.ipynb)
for the decision a traveler faces.

## What the experiments found

| Question | Result | Interpretation |
| --- | --- | --- |
| How unusual is a fare? | Gradient boosting reduced mean absolute error from USD 70.89 for linear regression to USD 67.28 on 15,000 later-departure listings. | The paired 95% interval for the improvement is USD 2.62–4.63. Adding recent market prices contributed more than changing models. |
| Is waiting cheaper? | Logistic regression achieved 0.762 ROC AUC. Its validation-selected rule lost USD 0.10 per September search on average. | The 95% interval for savings was −0.27 to +0.09 USD. The neural network’s estimated saving was less than a cent, also consistent with zero. |
| Which searches deserve a look? | The top fifth by rise probability captured 52.3% of net waiting cost. Earliest departure captured 50.9%. | The paired difference was +1.34 percentage points (95% interval −0.44 to +2.74). The simpler ordering remains credible. |
| Can pages be categorized? | Logistic regression on 100 principal components classified 248 of 275 pages correctly on unseen hosts. | Performance varies by class. The PCA neighbor model missed all three Forums pages. |
| Do headlines group by story? | On the first week, adjusted Rand index was 0.659 for k-means and 0.555 for DBSCAN with noise included. | DBSCAN left 14.1% of headlines unassigned. Conclusions depend on the projection and neighborhood radius. |

The [result tables](examples/results/) contain the measured values.
The [offline report](examples/product_dashboard.html) opens locally in a
browser after cloning. The [optional local dashboard](docs/PRODUCT.md) lets
you explore held-out examples.

## Run the project

Install [uv](https://docs.astral.sh/uv/). The default interpreter is Python
3.12. The [CI workflow](.github/workflows/ci.yml) also tests 3.11 and 3.13.

```bash
git clone https://github.com/jaydenjk0329/backburner.git
cd backburner
uv sync --locked --group dev
uv run --locked jupyter lab examples/
```

Open a numbered notebook, select the project’s Python kernel, and choose
**Restart Kernel and Run All Cells**. The public data and upstream result
files are included, so the examples run offline once dependencies are
installed. Notebook 02 reads notebook 01’s results. Notebook 08 reads
notebook 03’s threshold.

The package also works independently of Jupyter. This line has slope 2
and intercept 1, so the predicted value at 3 is 7.

```python
from backburner.linear_models import LinearRegression

model = LinearRegression().fit([[0.0], [1.0], [2.0]], [1.0, 3.0, 5.0])
print(model.predict([[3.0]]))  # [7.]
```

## Notebook and algorithm guide

Each notebook imports its estimators from [src/backburner](src/backburner/).
The package implements fitting and prediction with NumPy. Scikit-learn
appears in tests and explicitly marked reference comparisons.

| Notebook | Applied question | Algorithms implemented in the package |
| --- | --- | --- |
| [01 · Fare estimation](examples/01_fare_estimate_linear_regression.ipynb) | How much do recent prices explain? | [Linear regression](src/backburner/linear_models/) with direct and gradient-descent solvers |
| [02 · Nonlinear fare estimates](examples/02_fare_estimate_knn_trees_forests.ipynb) | Does flexibility improve the estimate for later flights? | Linear regression, [k-nearest neighbors](src/backburner/neighbors/) regression, [regression tree](src/backburner/trees/), [random forest and gradient boosting](src/backburner/ensembles/) regression |
| [03 · Fare rises](examples/03_fare_rise_logistic_regression.ipynb) | Will the cheapest listed fare be higher exactly seven days later? | [Logistic regression](src/backburner/linear_models/), calibration and threshold selection |
| [04 · Tree ensembles](examples/04_fare_rise_trees_ensembles.ipynb) | Can a better classifier lower the purchase price? | [Classification tree](src/backburner/trees/), [random forest, AdaBoost and gradient boosting](src/backburner/ensembles/) classifiers, logistic regression |
| [05 · Neural networks](examples/05_fare_rise_neural_network.ipynb) | How sensitive are predictions to initialization and overfitting? | [Multilayer perceptron](src/backburner/neural_networks/) classification and regression, backpropagation, SGD and Adam |
| [06 · Saved pages](examples/06_page_type_pca.ipynb) | What category information survives text compression? | [PCA](src/backburner/decomposition/), k-nearest neighbors classification, multinomial logistic regression and TF-IDF |
| [07 · News stories](examples/07_saved_reads_kmeans_dbscan.ipynb) | Can headlines be grouped without using story labels? | [k-means and DBSCAN](src/backburner/clustering/), PCA and TF-IDF |
| [08 · Reviewing a backlog](examples/08_what_to_act_on_now.ipynb) | Where is the cost of waiting concentrated? | Logistic regression for flights and pages, ranking, baselines and paired bootstrap comparisons |

Shared modules handle [datasets](src/backburner/datasets/),
[preprocessing](src/backburner/preprocessing/), [splits](src/backburner/model_selection/),
[metrics](src/backburner/metrics/) and [decision rules](src/backburner/decisions.py).
The [tests](tests/) cover analytical examples, gradients, split boundaries,
invalid inputs, output shapes, fitted state, reproducibility and independent
reference implementations.

## Verify or rebuild

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --doctest-modules src tests -q
uv run --locked pytest -m notebooks -q
uv build
```

The first test command includes notebook structure and source consistency.
The second executes all eight notebooks in fresh kernels and writes results
to temporary directories. To regenerate the published notebooks and report,
edit the [Jupytext sources](examples/_src/) and run the following from the
repository root.

```bash
uv run --locked python scripts/build_notebooks.py
uv run --locked python scripts/build_dashboard.py
```

For an individual notebook, append its two-digit number to the first command.
The [notebook guide](docs/NOTEBOOK_GUIDE.md) describes the workflow.

## Data and limits

| Public source | Terms | Scope |
| --- | --- | --- |
| [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices) · Dillon Wong | CC BY 4.0 | One-way Expedia offers among 16 US airports, April–October 2022 |
| [Website Classification](https://www.kaggle.com/datasets/hetulmehta/website-classification) · Hetul Mehta | CC0 | 1,359 pages across 15 categories |
| [News Aggregator](https://doi.org/10.24432/C5F61C) · Fabio Gasparetti, UCI | CC BY 4.0 | 18,821 headlines from 286 sampled stories in 2014 |

The [data guide](data/README.md) gives source links, download and rebuilding
commands, transformations, licensing, privacy considerations and checksums.
No raw download is needed for the examples.

- The fare-estimation split holds out departure months. Search dates can
  overlap, so notebooks 01 and 02 also report results for strictly later searches.
- The seven-day forecast uses chronological search periods with gaps for
  labels to mature. Trips missing a later listing cannot be scored. These
  are advertised fares from one season, with no purchase or sellout records.
- Text vocabulary and PCA for the page classifiers are fitted on training
  hosts. Rare classes and short pages remain difficult. The example urgency
  rules reflect a choice about page types. No personal priorities were measured.
- Clustering uses a separate week to test sensitivity. Story IDs are an
  external reference. The dense text and distance calculations limit scale.

## Project notes

[Development conventions](docs/DEVELOPMENT.md) · [Pull requests and review](docs/COLLABORATION.md) · [Attribution and tools](NOTICE.md) · [MIT license](LICENSE)
