# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Does a nonlinear model price a ticket better than a straight line?
#
# **Methods:** k-nearest neighbors, a CART regression tree, a random forest
# and gradient boosting, from `backburner.neighbors`, `backburner.trees` and
# `backburner.ensembles`.
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. Notebook 01 built a reference price for a flight ticket with
# linear regression. This notebook asks whether models that can bend do
# better on the same tickets.

# %% [markdown]
# ## 1. The question
#
# Notebook 01 showed that a **straight line in the features** explains a lot
# of the fare once the previous trip median is included. The same student is
# still on the search page. They now want to know whether **models that can
# bend**—local averaging, splits, and ensembles of trees—price tickets more
# accurately than that line.
#
# - **User:** a traveler comparing one-way US domestic tickets (same as
#   notebook 01).
# - **Decision supported:** whether the extra flexibility is worth the
#   complexity for this decision, measured in dollars of typical error.
# - **What a useful answer looks like:** test MAE on September–November
#   flights, with uncertainty and subgroup checks, plus an honest read on
#   when nonlinear models **fail** (for example, splits that let the model
#   memorize near-duplicates).
# - **What this notebook does not answer:** whether the fare will rise.
#   That is notebook 03. It also does not claim that a better $R^2$ on
#   logged fares automatically beats the user's mental model of "what this
#   trip cost on the last search."

# %%
# %matplotlib inline
# Standard scientific stack for tables and plots.
from itertools import islice

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Everything model-related comes from this project's own package (src/backburner).
from backburner.datasets import (
    FARE_BINARY_FEATURES,
    FARE_CATEGORICAL_FEATURES,
    FARE_MARKET_FEATURES,
    FARE_NUMERIC_FEATURES,
    load_fare_splits,
)
from backburner.ensembles import GradientBoostingRegressor, RandomForestRegressor
from backburner.linear_models import LinearRegression
from backburner.metrics import (
    bootstrap_metric,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from backburner.neighbors import KNeighborsRegressor
from backburner.plotting import model_color, role_color, use_style
from backburner.preprocessing import TabularPreprocessor
from backburner.reporting import load_records, save_records
from backburner.trees import DecisionTreeRegressor

use_style()  # one shared look for every notebook in the project
pd.set_option("display.float_format", "{:,.3f}".format)

# %% [markdown]
# ## 2. Data
#
# Dillon Wong's [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices)
# (CC BY 4.0) records one-way offers on Expedia between 16 US airports in
# 2022. Each row is one itinerary on one search date. We retain identifiers
# starting with `00` and predict the listed `totalFare` in US dollars,
# including taxes. `baseFare` would reveal most of that target and is excluded.
#
# | Inputs | What they measure |
# | --- | --- |
# | `startingAirport`, `destinationAirport`, `first_airline` | Route and carrier operating the first segment |
# | `days_to_departure`, `departure_hour`, `is_weekend_flight` | Lead time, local departure hour and a Saturday or Sunday departure |
# | `distance_miles`, `duration_minutes`, `n_segments` | Length, travel time and number of legs |
# | `seatsRemaining`, `is_basic_economy` | Reported availability and the basic economy flag |
# | `market_median_fare`, `market_min_fare` | Median and cheapest offers for the same route and departure on the most recent earlier search day, at most seven days ago |
#
# The market history requirement excludes newly listed trips. The prices
# are offers from one seller, so a low error here says little about fares
# actually paid or options outside this market.
#
# This notebook adds no new columns. It reuses `load_fare_splits()` so every
# row, split boundary and subsample matches notebook 01 exactly.

# %%
# Same loader, same split and same row subsample as notebook 01, so the
# numbers in the two notebooks are measured on identical tickets.
splits = load_fare_splits()
train, valid, test = splits.train, splits.valid, splits.test
print(splits.description)
print({n: len(p) for n, p in [("train", train), ("valid", valid), ("test", test)]})
train.head(3)

# %% [markdown]
# ## 3. Exploration
#
# All plots and tables below use **training rows only**, for the same reason
# as notebook 01: validation and test flights must not influence what we
# look for before choosing models.
#
# Notebook 01 already showed a nonlinear lead-time curve overall. Here the
# question is whether **nonstop and connecting tickets follow the same curve**,
# whether **the previous trip median** is enough context, and whether **many
# near-duplicate rows** will help or hurt memory-based and tree models.
#
# ### 3.1 Is the lead-time effect the same for every kind of ticket?

# %%
# Median fare at each lead time, separately for nonstop tickets and tickets
# with connections. Parallel curves would mean the two effects simply add.
shape = np.where(train["n_segments"] == 1, "Nonstop", "With connections")
by_lead = (
    train.assign(shape=shape)
    .groupby(["shape", "days_to_departure"])["totalFare"]
    .median()
    .unstack(0)
)

fig, ax = plt.subplots()
ax.plot(by_lead.index, by_lead["Nonstop"], color=role_color("test"), label="Nonstop")
ax.plot(
    by_lead.index,
    by_lead["With connections"],
    color=role_color("neutral"),
    label="With connections",
)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Median total fare (USD)",
    title="Median fare by lead time and itinerary shape (training flights)",
)
ax.set_ylim(bottom=0)
ax.legend()
plt.show()

lead_band = pd.cut(
    train["days_to_departure"], [0, 7, 21, 60], labels=["1-7", "8-21", "22-60"]
)
train.assign(shape=shape, lead=lead_band).pivot_table(
    index="lead", columns="shape", values="totalFare", aggfunc="median", observed=True
).round(0)

# %% [markdown]
# The two curves are **not parallel**. Nonstop tickets are cheaper at every
# lead-time band in the table (for example, median 270 vs 371 dollars in the
# 1–7 day band), and connecting tickets stay higher even far from departure.
# A single straight-line effect of lead time cannot capture that interaction,
# which motivates models that can split on `n_segments` and on lead time
# separately. This plot does not prove that booking earlier saves money; it
# only describes listed fares in the training period.
#
# ### 3.2 Where does the trip's recent price level stop being enough?

# %%
# Ratio of a ticket's fare to the previous median for the same trip, by fare
# class and number of flights. A ratio of 1 means "priced like the typical
# ticket for this trip".
ratio = train["totalFare"] / train["market_median_fare"]
ratio_table = (
    train.assign(
        ratio=ratio,
        fare_class=np.where(train["is_basic_economy"] == 1, "basic economy", "other"),
        flights=train["n_segments"].clip(upper=3).map({1: "1", 2: "2", 3: "3+"}),
    )
    .groupby(["fare_class", "flights"])["ratio"]
    .agg(
        tickets="size",
        median_ratio="median",
        q10=lambda s: s.quantile(0.1),
        q90=lambda s: s.quantile(0.9),
    )
)
ratio_table

# %%
fig, ax = plt.subplots()
bins = np.linspace(0, 3, 61)
for flights, color in [
    (1, role_color("test")),
    (2, role_color("valid")),
    (3, role_color("neutral")),
]:
    member = train["n_segments"].clip(upper=3) == flights
    ax.hist(
        ratio[member],
        bins=bins,
        histtype="step",
        density=True,
        color=color,
        linewidth=1.6,
        label=f"{flights}{'+' if flights == 3 else ''} flight(s)",
    )
ax.axvline(1.0, color="black", linewidth=0.8, linestyle=":")
ax.set(
    xlabel="Ticket fare / the previous median fare for the same trip",
    ylabel="Density",
    title="How far tickets sit from their trip's price level",
)
ax.legend(title="Itinerary")
plt.show()

# %% [markdown]
# For **non-basic** tickets, the median ratio to the trip median is near 1
# (0.965 for one-segment trips; 1.02–1.06 with connections), with wide
# tails out to about 1.5–2.0 on the 90th percentile. **Basic economy** sits
# systematically below the trip median (median ratio about 0.75–0.80). The
# histograms show the same story: mass near 1.0 for mainstream fares, plus a
# long right tail of premiums. The previous median is therefore a strong but
# incomplete summary—exactly the gap linear regression left, and exactly the
# kind of bend tree models can add **after** conditioning on
# `log_market_median_fare`.
#
# ### 3.3 How many near-copies does a ticket have?

# %%
# Each itinerary (legId + flight date) is listed on many search days. Count
# those repeats and how much the fare moves between them.
per_itinerary = train.groupby(["legId", "flightDate"])["totalFare"].agg(
    rows="size", low="min", high="max"
)
repeat = per_itinerary[per_itinerary["rows"] > 1]
print(f"Itineraries in the training split: {len(per_itinerary):,}")
print(
    f"Rows per itinerary: median {per_itinerary['rows'].median():.0f}, max {per_itinerary['rows'].max()}"
)
print(
    f"Rows that belong to an itinerary with more than one row: {repeat['rows'].sum() / len(train):.1%}"
)
print(
    f"Median (highest fare / lowest fare) within a repeated itinerary: {(repeat['high'] / repeat['low']).median():.2f}"
)
print(
    f"Repeated itineraries whose fare never changed: {(repeat['high'] == repeat['low']).mean():.1%}"
)

# %% [markdown]
# Most training rows (93.6%) belong to an itinerary that appears on **more
# than one search day**; the median itinerary contributes three rows. Within
# those repeats, the high-to-low fare ratio has median **1.30**, but only
# 10.7% of repeated itineraries are literally unchanged. K-nearest neighbors
# can memorize individual rows; a **flight-date split** (section 5) is what
# stops that from looking like skill. Section 8 shows how badly a random row
# split flatters memory models.

# %% [markdown]
# ## 4. Method
#
# Every model below predicts **log fare** and maps back with $\exp$, as in
# notebook 01. The methods differ in how they combine features.
#
# **k-nearest neighbors (KNN).** For query $x$, let $N_k(x)$ be the $k$
# training tickets with smallest distance. The prediction is a weighted average
# of their log fares,
#
# $$\hat y(x) = \frac{\sum_{i \in N_k(x)} w_i y_i}{\sum_{i \in N_k(x)} w_i},$$
#
# with $w_i = 1$ (**uniform**) or $w_i = 1/d(x,x_i)$ (**distance**). The
# implementation stores all training rows and searches them at prediction time
# (brute force). Distances are Euclidean on **standardized** features (section
# 5).
#
# **CART regression tree.** A node $t$ holds training tickets whose features
# satisfy the splits above it. Its impurity is the variance of log fare in
# that node. Each candidate split $x[j] \le s$ maximizes **variance reduction**
#
# $$\Delta(j,s) = \frac{W_t}{W}\Bigl(I(t) - \frac{W_L}{W_t}I(t_L) - \frac{W_R}{W_t}I(t_R)\Bigr),$$
#
# and a leaf predicts the mean log fare of its tickets. `max_depth` and
# `min_samples_leaf` cap how wiggly the surface can be.
#
# **Random forest.** Tree $b = 1,\ldots,B$ is fit on a **bootstrap sample** of
# rows; at each split only a random subset of features (default: one third) is
# considered. The forest prediction is the average of the trees,
# $\hat f(x) = \frac{1}{B}\sum_b \hat f^{(b)}(x)$. **Out-of-bag** rows—those
# left out of a tree's bootstrap bag—give a free validation estimate per
# training row by averaging only trees that did not see that row. Feature
# subsampling lowers correlation between trees, which is why averaging helps.
#
# **Gradient boosting.** An additive model $F_M(x) = F_0 + \nu\sum_{m=1}^M
# h_m(x)$ with learning rate $\nu$. At stage $m$ the **negative gradient** of
# squared error on log fare is the residual $r_i = y_i - F_{m-1}(x_i)$; a
# shallow tree $h_m$ is fit to $(x_i, r_i)$ and added with shrinkage. With
# `subsample < 1`, each tree sees a random fraction of rows (stochastic
# boosting).
#
# **Hyperparameters** ($k$, tree depth, number of trees or rounds) are chosen
# on validation flights only. Test flights are scored once in section 7.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Split rule and roles** match notebook 01: train on flights through July
# 2022, validate on August, test on September onward; itinerary rows stay
# together. Preprocessing is fitted on training rows. Search dates can
# overlap across departure months. We also evaluate the frozen models on
# the subset of searches made after August in section 7.4.
#
# Three preprocessor **families** share the same categories and log market
# fares, but differ where the geometry of each model requires it:
#
# - **Linear** (`family="linear"`): standardize continuous features; drop one
#   reference level per categorical feature (48 columns with market fares).
# - **KNN** (`family="knn"`): standardize continuous features; **keep every**
#   one-hot column so distances are not biased by an arbitrary reference
#   (51 columns with market fares).
# - **Tree** (`family="tree"`): **no scaling**; keep every indicator (51
#   columns). Splits compare raw feature values; tree depth already limits
#   flexibility.
#
# Market fares enter as `log_market_median_fare` and `log_market_min_fare`. The
# main feature set **ticket + market** is used for all reported models; section
# 7.1 refits the validation winner on **ticket only** for comparison with
# notebook 01.

# %%
LOG_MARKET = [f"log_{name}" for name in FARE_MARKET_FEATURES]


def add_log_market(frame: pd.DataFrame) -> pd.DataFrame:
    """Add log market fares (a fixed transform; nothing is learned here)."""
    return frame.assign(
        **{f"log_{name}": np.log(frame[name]) for name in FARE_MARKET_FEATURES}
    )


train, valid, test = add_log_market(train), add_log_market(valid), add_log_market(test)
parts = {"train": train, "valid": valid, "test": test}

CONTINUOUS = [f for f in FARE_NUMERIC_FEATURES if f not in FARE_BINARY_FEATURES]
feature_sets = {
    "ticket only": CONTINUOUS,
    "ticket + market": [*CONTINUOUS, *LOG_MARKET],
}
MAIN = "ticket + market"


def make_preprocessor(continuous: list[str], family: str) -> TabularPreprocessor:
    """Preprocessing for one model family, differing only where the model needs it.

    family = "linear": standardize, drop a reference level (notebook 01's recipe).
    family = "knn":    standardize, keep every indicator (distances need them all).
    family = "tree":   no scaling, keep every indicator.
    """
    return TabularPreprocessor(
        numeric=continuous,
        passthrough=FARE_BINARY_FEATURES,  # 0/1 flags stay 0/1
        categorical=FARE_CATEGORICAL_FEATURES,
        scale=family != "tree",
        drop_reference=family == "linear",
        min_category_count=100,  # rarer airlines merge into "other"
    )


# One fitted preprocessor per (feature set, family). Statistics and category
# lists are learned from TRAIN ONLY and reused on validation and test.
preps, X = {}, {}
for set_name, continuous in feature_sets.items():
    for family in ["linear", "knn", "tree"]:
        prep = make_preprocessor(continuous, family).fit(train)
        preps[set_name, family] = prep
        X[set_name, family] = {
            name: prep.transform(frame) for name, frame in parts.items()
        }
        print(
            f"{set_name:>16} / {family:<6}: {X[set_name, family]['train'].shape[1]} columns"
        )

y = {name: frame["totalFare"].to_numpy() for name, frame in parts.items()}
log_y_train = np.log(y["train"])  # every model below is fit on log fare

# %% [markdown]
# ## 6. Models
#
# Baselines and notebook 01's linear model are refit here so every method is
# scored on the **same** August validation and September–November test rows.
# Nonlinear models use **ticket + market** features unless noted. Validation
# MAE in dollars chooses hyperparameters; the test split is untouched until
# section 7.
#
# ### 6.1 Baselines and the linear model of notebook 01


# %%
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """The three metrics reported throughout notebooks 01 and 02."""
    return {
        "MAE (USD)": mean_absolute_error(y_true, y_pred),
        "RMSE (USD)": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def dollars(model, features: np.ndarray) -> np.ndarray:
    """Predict log fare and map back to dollars."""
    return np.exp(model.predict(features))


# Baseline: the median training fare of the ticket's route.
route_cols = ["startingAirport", "destinationAirport"]
route_median = train.groupby(route_cols)["totalFare"].median().rename("route_median")
overall_median = float(np.median(y["train"]))


def predict_route_median(frame: pd.DataFrame) -> np.ndarray:
    """Look up each row's route median, learned from training rows."""
    joined = frame.merge(route_median, left_on=route_cols, right_index=True, how="left")
    return joined["route_median"].fillna(overall_median).to_numpy()


# Notebook 01's final model, refit here so it is scored on identical rows:
# the ridge penalty selected in August, with the same log target and features.
linear = LinearRegression(alpha=0.001).fit(X[MAIN, "linear"]["train"], log_y_train)

valid_pred = {
    "Baseline: route median": predict_route_median(valid),
    "Baseline: the previous trip median": valid["market_median_fare"].to_numpy(),
    "Linear regression": dollars(linear, X[MAIN, "linear"]["valid"]),
}
pd.DataFrame({name: score(y["valid"], pred) for name, pred in valid_pred.items()}).T

# %% [markdown]
# On August flights, **the previous trip median** reaches 83 dollars MAE,
# already beating the route median (121 dollars). **Linear regression** on
# log fare with market features improves to 73.6 dollars. That line is the
# bar any nonlinear model must clear on validation before we trust a gain on
# test data.

# %% [markdown]
# ### 6.2 k-nearest neighbors: how many neighbors, and how to weight them?

# %%
# Brute-force KNN compares every query with all 40,000 training tickets, so
# the search over k uses fixed random subsets: 2,000 validation tickets and
# 1,000 training tickets to show training error (keeps CI under ~3 minutes).
rng = np.random.default_rng(0)
valid_sub = np.sort(rng.choice(len(valid), size=2000, replace=False))
train_sub = np.sort(rng.choice(len(train), size=1000, replace=False))
X_knn = X[MAIN, "knn"]

knn_rows = []
for weights in ["uniform", "distance"]:
    for k in [1, 3, 10, 30, 100]:
        model = KNeighborsRegressor(n_neighbors=k, weights=weights)
        model.fit(X_knn["train"], log_y_train)
        knn_rows.append(
            {
                "weights": weights,
                "k": k,
                # A training ticket is its own nearest neighbor (distance 0).
                "train MAE (USD)": mean_absolute_error(
                    y["train"][train_sub], dollars(model, X_knn["train"][train_sub])
                ),
                "valid MAE (USD)": mean_absolute_error(
                    y["valid"][valid_sub], dollars(model, X_knn["valid"][valid_sub])
                ),
            }
        )
knn_search = pd.DataFrame(knn_rows)
best_knn = knn_search.loc[knn_search["valid MAE (USD)"].idxmin()]
print(f"Chosen: k = {best_knn['k']}, weights = {best_knn['weights']}")
knn_search.pivot(index="k", columns="weights")

# %%
fig, ax = plt.subplots()
for weights, style in [("uniform", "-"), ("distance", "--")]:
    part = knn_search[knn_search["weights"] == weights]
    ax.plot(
        part["k"],
        part["train MAE (USD)"],
        style,
        marker="o",
        color=role_color("train"),
        label=f"Train, {weights} weights",
    )
    ax.plot(
        part["k"],
        part["valid MAE (USD)"],
        style,
        marker="o",
        color=role_color("valid"),
        label=f"Validation, {weights} weights",
    )
ax.set(
    xscale="log",
    xlabel="Number of neighbors k (log scale; small k = flexible model)",
    ylabel="Mean absolute error (USD)",
    title="KNN: error against the number of neighbors",
)
ax.set_ylim(bottom=0)
ax.legend()
plt.show()

# %%
# Does scaling matter? Refit the chosen KNN on the UNSCALED feature matrix
# (the tree preprocessor's output) and compare on the same validation subset.
knn = KNeighborsRegressor(n_neighbors=int(best_knn["k"]), weights=best_knn["weights"])
knn.fit(X_knn["train"], log_y_train)
knn_unscaled = KNeighborsRegressor(
    n_neighbors=int(best_knn["k"]), weights=best_knn["weights"]
)
knn_unscaled.fit(X[MAIN, "tree"]["train"], log_y_train)
scaled_mae = mean_absolute_error(
    y["valid"][valid_sub], dollars(knn, X_knn["valid"][valid_sub])
)
unscaled_mae = mean_absolute_error(
    y["valid"][valid_sub], dollars(knn_unscaled, X[MAIN, "tree"]["valid"][valid_sub])
)
spread = pd.Series(
    X[MAIN, "tree"]["train"].std(axis=0), index=preps[MAIN, "tree"].feature_names_
)
print(f"Validation MAE with standardized features: {scaled_mae:.1f} USD")
print(f"Validation MAE with raw features:          {unscaled_mae:.1f} USD")
print(
    "Largest raw standard deviations:",
    spread.sort_values(ascending=False).head(3).round(1).to_dict(),
)

# Full-size validation prediction of the chosen KNN, used in section 6.6.
valid_pred["KNN"] = dollars(knn, X_knn["valid"])

# %% [markdown]
# All 40,000 training tickets are candidate neighbors. Evaluating on
# 2,000 validation queries favors **distance-weighted KNN with k = 30**
# (80.3 dollars MAE). The 1,000 training queries include their own exact
# matches, so inverse-distance weighting gives zero training error at every
# tested $k$. Validation error exceeds 105 dollars at $k=1$ and rises again
# at $k=100$. **Standardization is essential**: the same $k$
# on raw features scores 122.4 dollars because `distance_miles` and
# `duration_minutes` dominate the Euclidean metric. Even tuned, KNN (79.2
# dollars on full validation) **does not beat** linear regression (73.6), so
# local memory is not the right tool for this feature mix.

# %% [markdown]
# ### 6.3 A regression tree: how deep?

# %%
X_tree = X[MAIN, "tree"]
tree_names = preps[MAIN, "tree"].feature_names_


def print_tree(
    tree: DecisionTreeRegressor, names: list[str], node: int = 0, indent: str = ""
) -> None:
    """Print a fitted tree as nested if/else rules, leaves in dollars."""
    if tree.children_left_[node] == -1:
        print(
            f"{indent}predict {np.exp(tree.value_[node]):,.0f} USD  ({tree.n_node_samples_[node]:,} tickets)"
        )
        return
    name, threshold = names[tree.feature_[node]], tree.threshold_[node]
    print(f"{indent}if {name} <= {threshold:.3g}:")
    print_tree(tree, names, tree.children_left_[node], indent + "    ")
    print(f"{indent}else:")
    print_tree(tree, names, tree.children_right_[node], indent + "    ")


# A depth-3 tree is small enough to read in full.
small_tree = DecisionTreeRegressor(max_depth=3).fit(X_tree["train"], log_y_train)
print_tree(small_tree, tree_names)

# %%
# Grow trees of increasing depth and score each on train and validation.
tree_rows, depth_trees = [], {}
for depth in [2, 4, 6, 8, 10, 12, 16, 20, None]:
    model = DecisionTreeRegressor(max_depth=depth).fit(X_tree["train"], log_y_train)
    depth_trees[depth] = model
    tree_rows.append(
        {
            "max_depth": "unlimited" if depth is None else depth,
            "actual depth": model.get_depth(),
            "leaves": model.get_n_leaves(),
            "train MAE (USD)": mean_absolute_error(
                y["train"], dollars(model, X_tree["train"])
            ),
            "valid MAE (USD)": mean_absolute_error(
                y["valid"], dollars(model, X_tree["valid"])
            ),
        }
    )
tree_search = pd.DataFrame(tree_rows)
tree_search

# %%
fig, ax = plt.subplots()
ax.plot(
    tree_search["leaves"],
    tree_search["train MAE (USD)"],
    marker="o",
    color=role_color("train"),
    label="Train",
)
ax.plot(
    tree_search["leaves"],
    tree_search["valid MAE (USD)"],
    marker="o",
    color=role_color("valid"),
    label="Validation",
)
linear_valid_mae = mean_absolute_error(y["valid"], valid_pred["Linear regression"])
ax.axhline(
    linear_valid_mae,
    color=model_color("Linear regression"),
    linestyle=":",
    label="Linear regression (validation)",
)
ax.set(
    xscale="log",
    xlabel="Number of leaves (log scale)",
    ylabel="Mean absolute error (USD)",
    title="Regression tree: error against tree size",
)
ax.set_ylim(bottom=0)
ax.legend()
plt.show()

# %%
# The other stopping rule: grow without a depth limit but require a minimum
# number of training tickets in every leaf.
leaf_rows = []
for leaf in [5, 20, 50, 100, 200]:
    model = DecisionTreeRegressor(min_samples_leaf=leaf).fit(
        X_tree["train"], log_y_train
    )
    leaf_rows.append(
        {
            "min_samples_leaf": leaf,
            "actual depth": model.get_depth(),
            "leaves": model.get_n_leaves(),
            "train MAE (USD)": mean_absolute_error(
                y["train"], dollars(model, X_tree["train"])
            ),
            "valid MAE (USD)": mean_absolute_error(
                y["valid"], dollars(model, X_tree["valid"])
            ),
        }
    )
leaf_search = pd.DataFrame(leaf_rows)

# Choose the single-tree configuration with the lowest validation MAE.
best_depth_row = tree_search.loc[tree_search["valid MAE (USD)"].idxmin()]
best_leaf_row = leaf_search.loc[leaf_search["valid MAE (USD)"].idxmin()]
if best_depth_row["valid MAE (USD)"] <= best_leaf_row["valid MAE (USD)"]:
    depth = (
        None
        if best_depth_row["max_depth"] == "unlimited"
        else int(best_depth_row["max_depth"])
    )
    tree_params = {"max_depth": depth}
else:
    tree_params = {"min_samples_leaf": int(best_leaf_row["min_samples_leaf"])}
tree = DecisionTreeRegressor(**tree_params).fit(X_tree["train"], log_y_train)
valid_pred["Decision tree"] = dollars(tree, X_tree["valid"])
print(f"Chosen tree: {tree_params}, {tree.get_n_leaves():,} leaves")
leaf_search

# %% [markdown]
# The readable depth-3 tree routes first on **log market median fare**, then on
# segments, duration and airline—matching section 3. The depth search shows the
# classic pattern: training MAE falls as leaves grow, but validation MAE bottoms
# near **245 leaves** (`max_depth = 8`, validation MAE 72.9 dollars) and rises
# when the tree memorizes (46 depth, 31k leaves, validation 99.5 dollars). That
# tuned tree barely edges linear regression on validation and is the reference
# for whether ensembles help.

# %% [markdown]
# ### 6.4 A random forest: how many trees, and can out-of-bag error be trusted?

# %%
# 40 trees, each on a bootstrap sample, each split choosing among a random
# third of the columns. Trees are capped at depth 14 with at least 3 tickets
# per leaf to keep the fit under a minute; only the NUMBER of trees is tuned
# below. 40 (not 25) makes it rare for a training row to land in every bag.
forest_params = {
    "n_estimators": 40,
    "max_depth": 14,
    "min_samples_leaf": 3,
    "oob_score": True,
    "random_state": 0,
}
# OOB can warn when a row lands in every bootstrap sample; the warning's
# text may include a temporary kernel path, which fails the notebook path
# check. Capture it and print only the message.
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    forest = RandomForestRegressor(**forest_params).fit(X_tree["train"], log_y_train)
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}")

# Validation error of the first m trees, for m = 1..n_estimators, by averaging
# the stored trees' predictions cumulatively.
tree_log_preds = np.array(
    [member.predict(X_tree["valid"]) for member in forest.estimators_]
)
running_mean = (
    np.cumsum(tree_log_preds, axis=0) / np.arange(1, len(tree_log_preds) + 1)[:, None]
)
forest_curve = np.array(
    [mean_absolute_error(y["valid"], np.exp(row)) for row in running_mean]
)
single_trees = np.array(
    [mean_absolute_error(y["valid"], np.exp(row)) for row in tree_log_preds]
)

fig, ax = plt.subplots()
ax.plot(
    np.arange(1, len(forest_curve) + 1),
    forest_curve,
    marker="o",
    markersize=3,
    color=model_color("Random forest"),
    label="Forest of the first m trees",
)
ax.scatter(
    np.arange(1, len(single_trees) + 1),
    single_trees,
    s=14,
    color=role_color("neutral"),
    label="Tree m on its own",
)
ax.axhline(
    mean_absolute_error(y["valid"], valid_pred["Decision tree"]),
    color=model_color("Decision tree"),
    linestyle=":",
    label="Tuned single tree",
)
ax.set(
    xlabel="Number of trees m",
    ylabel="Validation MAE (USD)",
    title="Random forest: averaging more trees",
)
ax.legend()
plt.show()

valid_pred["Random forest"] = dollars(forest, X_tree["valid"])
print(
    f"Validation MAE: 1 tree {forest_curve[0]:.1f}, 5 trees {forest_curve[4]:.1f}, "
    f"10 trees {forest_curve[9]:.1f}, {len(forest_curve)} trees {forest_curve[-1]:.1f} USD"
)
print(f"Mean validation MAE of the individual trees: {single_trees.mean():.1f} USD")

# %%
# Out-of-bag estimate against the validation flights, in the same units.
oob_dollars = np.exp(forest.oob_prediction_)
has_oob = np.isfinite(oob_dollars)
oob_compare = pd.DataFrame(
    {
        "out-of-bag (training period)": score(
            y["train"][has_oob], oob_dollars[has_oob]
        ),
        "in-sample (training period)": score(
            y["train"], dollars(forest, X_tree["train"])
        ),
        "validation (August flights)": score(y["valid"], valid_pred["Random forest"]),
    }
).T
print(f"Training tickets with an out-of-bag prediction: {has_oob.mean():.2%}")
print(f"Out-of-bag R2 on log fare (oob_score_): {forest.oob_score_:.3f}")
print(
    f"Validation R2 on log fare:              {r2_score(np.log(y['valid']), forest.predict(X_tree['valid'])):.3f}"
)
oob_compare

# %% [markdown]
# A single bootstrap tree scores about **81.7** dollars on validation; averaging
# **40** trees brings validation MAE down to **66.6**, below the tuned single
# tree (72.9). Individual trees average 82.3 dollars—averaging works because
# bagging plus one-third feature subsampling decorrelates them. **Out-of-bag**
# error on the training months looks excellent (MAE 63.1, $R^2$ 0.822 on log
# fare) but is **optimistic** versus August validation (MAE 66.6, $R^2$ 0.732):
# OOB rows are still inside the training calendar and share the same price
# regime. Every training row received an OOB prediction here (40 trees makes
# complete omission rare); treat OOB as a diagnostic, not a substitute for the
# flight-date validation split.

# %% [markdown]
# ### 6.5 Gradient boosting: how many rounds?

# %%
# 150 shallow trees, each fit to the residuals of the sum so far, each seeing
# a random half of the training tickets (subsample = 0.5).
boost_params = {
    "n_estimators": 150,
    "learning_rate": 0.1,
    "max_depth": 5,
    "subsample": 0.5,
    "random_state": 0,
}
boost = GradientBoostingRegressor(**boost_params).fit(X_tree["train"], log_y_train)

boost_valid_curve = np.array(
    [
        mean_absolute_error(y["valid"], np.exp(stage))
        for stage in boost.staged_predict(X_tree["valid"])
    ]
)
boost_train_curve = np.array(
    [
        mean_absolute_error(y["train"], np.exp(stage))
        for stage in boost.staged_predict(X_tree["train"])
    ]
)
best_rounds = int(np.argmin(boost_valid_curve)) + 1


def boosted_dollars(
    model: GradientBoostingRegressor, features: np.ndarray, rounds: int
) -> np.ndarray:
    """Prediction in dollars using only the first `rounds` boosting stages."""
    return np.exp(next(islice(model.staged_predict(features), rounds - 1, None)))


valid_pred["Gradient boosting"] = boosted_dollars(boost, X_tree["valid"], best_rounds)

rounds_axis = np.arange(1, len(boost_valid_curve) + 1)
fig, ax = plt.subplots()
ax.plot(rounds_axis, boost_train_curve, color=role_color("train"), label="Train")
ax.plot(rounds_axis, boost_valid_curve, color=role_color("valid"), label="Validation")
ax.axvline(
    best_rounds,
    color="black",
    linestyle=":",
    linewidth=1,
    label=f"Lowest validation MAE: round {best_rounds}",
)
ax.set(
    xlabel="Boosting round",
    ylabel="Mean absolute error (USD)",
    title="Gradient boosting: error by round",
)
ax.set_ylim(bottom=0)
ax.legend()
plt.show()
print(
    f"Validation MAE after 10 / 50 / 100 / 150 rounds: {boost_valid_curve[9]:.1f} / {boost_valid_curve[49]:.1f} / {boost_valid_curve[99]:.1f} / {boost_valid_curve[149]:.1f} USD"
)
print(f"Lowest validation MAE {boost_valid_curve.min():.1f} USD at round {best_rounds}")

# %% [markdown]
# Boosting improves quickly in the first few dozen rounds (validation MAE
# 88.1 at round 10, 67.5 at round 50), then levels off. The lowest validation
# MAE is **66.4 dollars at round 93**; later rounds inch upward as the model
# chases training noise (train MAE keeps falling while validation flattens).
# Section 7 uses **93 rounds**, not the full 150 fit, so test scores reflect
# validation-chosen early stopping.

# %% [markdown]
# ### 6.6 Validation summary

# %%
valid_table = pd.DataFrame(
    {name: score(y["valid"], pred) for name, pred in valid_pred.items()}
).T
valid_table = valid_table.sort_values("MAE (USD)", ascending=False)
best_name = valid_table["MAE (USD)"].idxmin()
print(f"Lowest validation MAE: {best_name}")
valid_table

# %% [markdown]
# **Gradient boosting** edges the random forest on validation (66.4 vs 66.6
# dollars MAE). Both beat linear regression (73.6) and the tuned tree (72.9).
# KNN beats the previous trip median on validation (79.2 versus 83.1
# dollars), but falls behind the linear model. The 13-cent gap between
# ensembles gives little reason to expect the same ordering next month.

# %% [markdown]
# ### 6.7 Check against a trusted library
#
# scikit-learn is used here only as a measuring instrument: a reference
# implementation fitted to the same data, to confirm that this project's own
# tree and forest behave like a mature library's.

# %%
# Reference implementation (NOT part of the package; comparison only).
from sklearn.ensemble import RandomForestRegressor as SklearnForest  # noqa: E402
from sklearn.tree import DecisionTreeRegressor as SklearnTree  # noqa: E402

reference_tree = SklearnTree(**tree_params, random_state=0).fit(
    X_tree["train"], log_y_train
)
reference_forest = SklearnForest(
    n_estimators=25,
    max_depth=14,
    min_samples_leaf=3,
    max_features=1 / 3,
    random_state=0,
).fit(X_tree["train"], log_y_train)
pd.DataFrame(
    {
        "this package": {
            "tree leaves": tree.get_n_leaves(),
            "tree valid MAE (USD)": mean_absolute_error(
                y["valid"], valid_pred["Decision tree"]
            ),
            "forest valid MAE (USD)": mean_absolute_error(
                y["valid"], valid_pred["Random forest"]
            ),
        },
        "scikit-learn reference": {
            "tree leaves": reference_tree.get_n_leaves(),
            "tree valid MAE (USD)": mean_absolute_error(
                y["valid"], dollars(reference_tree, X_tree["valid"])
            ),
            "forest valid MAE (USD)": mean_absolute_error(
                y["valid"], dollars(reference_forest, X_tree["valid"])
            ),
        },
    }
)

# %% [markdown]
# On the same August rows, this package's tuned tree matches scikit-learn's
# leaf count (245) and validation MAE within a few tenths of a dollar; the
# random forest matches sklearn within 0.2 dollars MAE. Differences in tie
# breaking can still diverge for fully grown trees, but the tuned models used
# in the report align with the reference implementation.

# %% [markdown]
# ## 7. Evaluation on the test flights
#
# September–November flights are scored **once**, with hyperparameters frozen
# from section 6. Metrics are in **dollars** on `totalFare`. Cluster bootstrap
# by itinerary (`legId`, `flightDate`) respects near-duplicate rows.

# %%
test_pred = {
    "Baseline: route median": predict_route_median(test),
    "Baseline: the previous trip median": test["market_median_fare"].to_numpy(),
    "Linear regression": dollars(linear, X[MAIN, "linear"]["test"]),
    "KNN": dollars(knn, X_knn["test"]),
    "Decision tree": dollars(tree, X_tree["test"]),
    "Random forest": dollars(forest, X_tree["test"]),
    "Gradient boosting": boosted_dollars(boost, X_tree["test"], best_rounds),
}
test_table = pd.DataFrame(
    {name: score(y["test"], pred) for name, pred in test_pred.items()}
).T
test_table["within 20% of listed fare"] = [
    np.mean(np.abs(pred - y["test"]) / y["test"] <= 0.20) for pred in test_pred.values()
]
test_table

# %%
# 95% intervals for the test MAE. Whole itineraries are resampled (cluster
# bootstrap), because rows of one itinerary are near-copies.
itinerary_id = (test["legId"] + test["flightDate"].astype(str)).to_numpy()
models = [
    "Linear regression",
    "KNN",
    "Decision tree",
    "Random forest",
    "Gradient boosting",
]
for name in ["Baseline: the previous trip median", *models]:
    interval = bootstrap_metric(
        mean_absolute_error,
        y["test"],
        test_pred[name],
        groups=itinerary_id,
        n_resamples=300,
        random_state=0,
    )
    print(f"{name:>34} test MAE: {interval}")


def mae_gap(y_true: np.ndarray, pair: np.ndarray) -> float:
    """MAE of column 0 minus MAE of column 1 (negative: column 0 is better)."""
    return mean_absolute_error(y_true, pair[:, 0]) - mean_absolute_error(
        y_true, pair[:, 1]
    )


# Paired comparison: the same resampled itineraries score both models.
print()
for name in models[1:]:
    pair = np.column_stack([test_pred[name], test_pred["Linear regression"]])
    gap = bootstrap_metric(
        mae_gap, y["test"], pair, groups=itinerary_id, n_resamples=300, random_state=0
    )
    print(f"{name:>18} minus linear regression, test MAE: {gap}")

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
order = test_table["MAE (USD)"].sort_values(ascending=False).index
colors = [
    model_color("Baseline") if name.startswith("Baseline") else model_color(name)
    for name in order
]
ax.barh(list(order), test_table.loc[order, "MAE (USD)"], color=colors)
for position, name in enumerate(order):
    ax.text(
        test_table.loc[name, "MAE (USD)"] + 1.5,
        position,
        f"{test_table.loc[name, 'MAE (USD)']:.1f}",
        va="center",
        fontsize=8,
    )
ax.set(
    xlabel="Test MAE (USD), lower is better",
    title="Test flights: typical error of each fare estimate",
)
ax.set_xlim(0, test_table["MAE (USD)"].max() * 1.1)
plt.show()

# %% [markdown]
# On test flights, **gradient boosting** has the lowest MAE (**67.3 dollars**),
# followed by the random forest (67.9), linear regression (70.9), and
# decision tree (71.0). KNN's 87.7 dollars exceeds even the previous
# trip median's 82.4. In a paired bootstrap against linear regression,
# boosting reduces MAE by **3.6 dollars** (95% interval 2.6 to 4.6) and
# the forest by **3.0 dollars** (2.0 to 4.0). The tree's interval includes
# zero and KNN increases error by 16.9 dollars. Flexibility helps most when
# combined with averaging or boosting. About 55% of boosting predictions
# land within 20% of the listed fare, versus 51% for linear regression.

# %% [markdown]
# ### 7.1 How much of this needs the market fares?


# %%
# Refit the model with the lowest VALIDATION error on the ticket-only
# features (no market fares) and score it on the same test flights.
def fit_family(name: str, features: np.ndarray):
    """Refit one of the tuned configurations on another feature matrix."""
    if name == "Random forest":
        return RandomForestRegressor(**forest_params).fit(features, log_y_train)
    if name == "Gradient boosting":
        params = {**boost_params, "n_estimators": best_rounds}
        return GradientBoostingRegressor(**params).fit(features, log_y_train)
    if name == "Decision tree":
        return DecisionTreeRegressor(**tree_params).fit(features, log_y_train)
    return KNeighborsRegressor(
        n_neighbors=int(best_knn["k"]), weights=best_knn["weights"]
    ).fit(features, log_y_train)


ticket_family = "knn" if best_name == "KNN" else "tree"
ticket_model = fit_family(best_name, X["ticket only", ticket_family]["train"])
ticket_pred = dollars(ticket_model, X["ticket only", ticket_family]["test"])

previous = {(r["model"], r["features"]): r for r in load_records("01_fare_models")}
feature_rows = {
    ("Linear regression (notebook 01)", "ticket only"): {
        k: previous["Linear regression", "ticket only"][k]
        for k in ["mae", "rmse", "r2"]
    },
    ("Linear regression (notebook 01)", "ticket + market"): {
        k: previous["Linear regression", "ticket + market"][k]
        for k in ["mae", "rmse", "r2"]
    },
    (best_name, "ticket only"): dict(
        zip(["mae", "rmse", "r2"], score(y["test"], ticket_pred).values(), strict=True)
    ),
    (best_name, "ticket + market"): dict(
        zip(
            ["mae", "rmse", "r2"],
            score(y["test"], test_pred[best_name]).values(),
            strict=True,
        )
    ),
}
refit_gap = abs(
    previous["Linear regression", "ticket + market"]["mae"]
    - test_table.loc["Linear regression", "MAE (USD)"]
)
assert refit_gap < 0.005, (
    "Check the ridge penalty, preprocessing and split against notebook 01."
)
print(f"Difference from notebook 01 in linear test MAE: {refit_gap:.4f} USD")
pd.DataFrame(feature_rows).T

# %% [markdown]
# The refit reproduces notebook 01's linear test MAE to the cent. For the validation winner (**gradient boosting**), ticket
# only scores 102.2 dollars test MAE vs **67.3** with market fares—the same
# pattern as linear regression (105.3 vs 70.9 in notebook 01). The nonlinear
# bends matter, but **the trip’s recent price level** still carries most of
# the predictive power.

# %% [markdown]
# ### 7.2 Which features do the tree ensembles use?


# %%
def grouped_importance(model, names: list[str]) -> pd.Series:
    """Sum impurity importances over the indicator columns of each feature."""
    raw = pd.Series(model.feature_importances_, index=names)
    return raw.groupby(lambda name: name.split("=")[0]).sum().sort_values()


importance = pd.DataFrame(
    {
        "Random forest": grouped_importance(forest, tree_names),
        "Gradient boosting": grouped_importance(boost, tree_names),
    }
).sort_values("Random forest")

fig, ax = plt.subplots(figsize=(7, 4.2))
positions = np.arange(len(importance))
ax.barh(
    positions - 0.2,
    importance["Random forest"],
    height=0.4,
    color=model_color("Random forest"),
    label="Random forest",
)
ax.barh(
    positions + 0.2,
    importance["Gradient boosting"],
    height=0.4,
    color=model_color("Gradient boosting"),
    label="Gradient boosting",
)
ax.set_yticks(positions, importance.index)
ax.set(
    xlabel="Share of total impurity decrease",
    title="Impurity-based feature importance",
    xlim=(0, 1),
)
ax.legend(loc="lower right")
plt.show()
importance.sort_values("Random forest", ascending=False).round(3).T

# %% [markdown]
# **Log market median fare** accounts for 28% of the forest's impurity
# decrease and 15% of boosting's. Distance ranks second for the forest.
# Duration ranks second for boosting, which also gives more weight to the
# airports and lead time. These shares describe the fitted splits. They
# cannot establish what causes an airline to change its prices.

# %% [markdown]
# ### 7.3 Is the error the same for every kind of ticket?

# %%
LOW_COST = {"NK", "F9", "SY", "B6"}  # Spirit, Frontier, Sun Country, JetBlue
group_columns = {
    "lead time": pd.cut(
        test["days_to_departure"],
        [0, 7, 21, 60],
        labels=["1-7 days", "8-21 days", "22-60 days"],
    ).astype(str),
    "itinerary": np.where(test["n_segments"] == 1, "nonstop", "with connections"),
    "carrier": np.where(
        test["first_airline"].isin(LOW_COST), "low-cost", "legacy / other"
    ),
}
subgroup_rows = []
for column, labels in group_columns.items():
    for level in pd.unique(labels):
        member = np.asarray(labels == level)
        row = {
            "group": f"{column}: {level}",
            "tickets": int(member.sum()),
            "median fare (USD)": float(np.median(y["test"][member])),
        }
        for name in ["Linear regression", best_name]:
            error = test_pred[name][member] - y["test"][member]
            row[f"MAE, {name}"] = float(np.abs(error).mean())
            row[f"bias, {name}"] = float(error.mean())
        subgroup_rows.append(row)
subgroups = pd.DataFrame(subgroup_rows).set_index("group").sort_index()
subgroups

# %%
# Mean residual (listed minus estimated) by lead time: the close-in markup
# that the straight line missed in notebook 01.
fig, ax = plt.subplots()
ax.axhline(0, color="black", linewidth=0.8)
for name in ["Linear regression", best_name]:
    residual = (
        pd.Series(y["test"] - test_pred[name])
        .groupby(test["days_to_departure"].to_numpy())
        .mean()
    )
    ax.plot(
        residual.index,
        residual.to_numpy(),
        marker="o",
        markersize=3,
        color=model_color(name),
        label=name,
    )
ax.set(
    xlabel="Days from search to departure",
    ylabel="Mean listed minus estimated fare (USD)",
    title="Systematic error by lead time (test flights)",
)
ax.legend()
plt.show()

# %% [markdown]
# Tickets within a week of departure have the highest MAE in the lead-time
# groups. The linear model misses by 85.3 dollars on average and boosting by
# 75.9. Both tend to underestimate those fares. The table reports bias as
# estimate minus listed fare, so a negative entry corresponds to a positive
# residual in the plot.
#
# For boosting, MAE is 50.5 dollars on nonstop trips and 73.1 on connecting
# trips. On low-cost carriers, both models overestimate fares on average,
# by 1.1 dollars for linear regression and 7.4 for boosting. The model with
# the lowest overall MAE can still introduce a larger bias for one group.

# %% [markdown]
# ### 7.4 Is the comparison sensitive to overlapping search dates?
#
# Repeat the scoring on searches made after the last validation departure.
# This also changes which lead times are represented. No model is refitted
# or reselected using these rows.

# %%
later = test["searchDate"].ge("2022-09-01").to_numpy()
assert test.loc[later, "searchDate"].min() > valid["searchDate"].max()
print(f"Searches after August: {later.sum():,} of {len(test):,} test observations")
pd.DataFrame(
    {name: score(y["test"][later], pred[later]) for name, pred in test_pred.items()}
).T

# %% [markdown]
# On the 8,370 searches after August, boosting again has the lowest MAE
# (67.98 dollars versus 72.38 for linear regression). The forest has the
# lowest RMSE (122.66 versus 124.62 for boosting). A larger penalty for
# unusually large mistakes can change which ensemble looks preferable.
#
# ## 8. Limits and failure modes
#
# ### 8.1 A random row split can reward memorization
#
# Repeat the split diagnostic from notebook 01 on the development data
# only. Both experiments use 40,000 training and 15,000 validation rows.
# The random split allows repeated observations of an itinerary across
# partitions, while the date split holds out every August departure.

# %%
pooled = pd.concat([train, valid], ignore_index=True)
shuffled = pooled.sample(frac=1.0, random_state=0).reset_index(drop=True)
rand_train, rand_valid = shuffled.iloc[: len(train)], shuffled.iloc[len(train) :]
keys = ["legId", "flightDate"]
seen = set(rand_train[keys].itertuples(index=False, name=None))
held = set(rand_valid[keys].itertuples(index=False, name=None))
print(
    f"Random validation itineraries also seen in training: {len(seen & held):,} of {len(held):,} ({len(seen & held) / len(held):.1%})"
)

# KNN is scored on fixed 2,000-row subsets of each validation set to bound its cost.
rand_sub = np.sort(
    np.random.default_rng(1).choice(len(rand_valid), size=2000, replace=False)
)
date_sub = np.sort(
    np.random.default_rng(2).choice(len(valid), size=2000, replace=False)
)
rand_log_y = np.log(rand_train["totalFare"].to_numpy())
rand_y_valid = rand_valid["totalFare"].to_numpy()

configs = {
    "Linear regression": ("linear", lambda: LinearRegression(alpha=0.001)),
    "KNN, k = 1 (pure memory)": ("knn", lambda: KNeighborsRegressor(n_neighbors=1)),
    "KNN, tuned": (
        "knn",
        lambda: KNeighborsRegressor(
            n_neighbors=int(best_knn["k"]), weights=best_knn["weights"]
        ),
    ),
    "Decision tree, unlimited depth": ("tree", lambda: DecisionTreeRegressor()),
    "Decision tree, tuned": ("tree", lambda: DecisionTreeRegressor(**tree_params)),
}
split_rows = []
for name, (family, make) in configs.items():
    rand_prep = make_preprocessor(feature_sets[MAIN], family).fit(rand_train)
    rand_model = make().fit(rand_prep.transform(rand_train), rand_log_y)
    date_model = make().fit(X[MAIN, family]["train"], log_y_train)
    use_rand = rand_sub if family == "knn" else slice(None)
    use_date = date_sub if family == "knn" else slice(None)
    rand_mae = mean_absolute_error(
        rand_y_valid[use_rand],
        dollars(rand_model, rand_prep.transform(rand_valid.iloc[use_rand])),
    )
    date_mae = mean_absolute_error(
        y["valid"][use_date], dollars(date_model, X[MAIN, family]["valid"][use_date])
    )
    split_rows.append(
        {
            "model": name,
            "random row split MAE (USD)": rand_mae,
            "flight-date split MAE (USD)": date_mae,
            "random / date": rand_mae / date_mae,
        }
    )
split_table = pd.DataFrame(split_rows).set_index("model")
split_table

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
positions = np.arange(len(split_table))
ax.barh(
    positions - 0.2,
    split_table["random row split MAE (USD)"],
    height=0.4,
    color=role_color("reference"),
    label="Random row split",
)
ax.barh(
    positions + 0.2,
    split_table["flight-date split MAE (USD)"],
    height=0.4,
    color=role_color("valid"),
    label="August validation",
)
ax.set_yticks(positions, split_table.index)
ax.invert_yaxis()
ax.set(
    xlabel="Validation MAE (USD)",
    title="How the split changes validation error",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
plt.show()

# %% [markdown]
# In the random split, 85.5% of validation itineraries also appear in
# training. One-neighbor MAE falls from 103.51 to 44.19 dollars and
# tuned KNN from 78.46 to 58.79. Linear error rises from 73.56 to 78.48.
# The split changes which model looks best. Because shuffling also
# mixes months, the comparison combines repeated itineraries and seasonal
# change. It cannot assign the entire difference to memorization.

# %% [markdown]
# ### 8.2 Do the errors drift with the flight month?

# %%
# Mean error (estimate minus listed) and MAE of each frozen model by flight
# month. Training months show in-sample fit; later months are new flights.
drift_models = {
    "Linear regression": (linear, "linear", None),
    "Random forest": (forest, "tree", None),
    "Gradient boosting": (boost, "tree", best_rounds),
}
monthly = []
for part_name, frame in parts.items():
    block = pd.DataFrame(
        {
            "split": part_name,
            "month": frame["flightDate"].dt.strftime("%Y-%m"),
            "fare": y[part_name],
        }
    )
    for name, (model, family, rounds) in drift_models.items():
        features = X[MAIN, family][part_name]
        pred = (
            dollars(model, features)
            if rounds is None
            else boosted_dollars(model, features, rounds)
        )
        block[f"bias, {name}"] = pred - y[part_name]
        block[f"MAE, {name}"] = np.abs(pred - y[part_name])
    monthly.append(block)
monthly = pd.concat(monthly)
drift = monthly.groupby(["split", "month"]).agg(
    tickets=("fare", "size"),
    median_fare=("fare", "median"),
    **{
        column: (column, "mean")
        for column in monthly.columns
        if column.startswith(("bias", "MAE"))
    },
)
drift = drift.loc[["train", "valid", "test"]]
drift = drift[drift["tickets"] >= 200]  # months with too few flights are not summarized
drift

# %%
labels = [month for _, month in drift.index]
positions = np.arange(len(labels))
n_train_months = len(drift.loc["train"])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for name in drift_models:
    axes[0].plot(
        positions,
        drift[f"bias, {name}"],
        marker="o",
        color=model_color(name),
        label=name,
    )
    axes[1].plot(
        positions,
        drift[f"MAE, {name}"],
        marker="o",
        color=model_color(name),
        label=name,
    )
axes[0].axhline(0, color="black", linewidth=0.8)
for ax in axes:
    ax.axvline(n_train_months - 0.5, color="black", linestyle=":", linewidth=1)
    ax.set_xticks(positions, labels, rotation=30)
    ax.set_xlabel("Flight month (dotted line: end of training period)")
axes[0].set(
    ylabel="Mean estimate minus listed fare (USD)", title="Bias by flight month"
)
axes[1].set(ylabel="Mean absolute error (USD)", title="Error by flight month")
axes[1].set_ylim(bottom=0)
axes[0].legend()
plt.show()

# %% [markdown]
# The models move in different directions as autumn fares fall. In October,
# the linear model underestimates by 18.9 dollars on average. In November
# it still underestimates by 14.4 dollars, while the forest overestimates by
# 6.0 dollars. The forest's November MAE is lower than its October MAE
# even though the sign of the bias changes.
#
# November contributes only 1,102 tickets, compared with 8,463 in September.
# A month-by-month check on another season would help separate persistent
# drift from changes in the mix of tickets.

# %%
# Save the headline test numbers for the project summary and the README.
record_rows = [
    (
        "Baseline: the previous trip median",
        "market",
        test_pred["Baseline: the previous trip median"],
    ),
    ("Linear regression", MAIN, test_pred["Linear regression"]),
    ("KNN", MAIN, test_pred["KNN"]),
    ("Decision tree", MAIN, test_pred["Decision tree"]),
    ("Random forest", MAIN, test_pred["Random forest"]),
    ("Gradient boosting", MAIN, test_pred["Gradient boosting"]),
    (best_name, "ticket only", ticket_pred),
]
records = [
    {
        "model": name,
        "notebook": "02",
        "features": features,
        "n_test": len(y["test"]),
        "mae": mean_absolute_error(y["test"], pred),
        "rmse": root_mean_squared_error(y["test"], pred),
        "r2": r2_score(y["test"], pred),
    }
    for name, features, pred in record_rows
]
print("Saved:", save_records("02_fare_models", records).name)

# %% [markdown]
# ## 9. Which model helps a traveler decide whether a fare looks high?
#
# On autumn departures, **gradient boosting** reduced the typical absolute
# error from 70.9 to 67.3 dollars. The **random forest** had the lowest
# RMSE, which gives more weight to unusually large errors. An unlimited
# tree or a single nearest neighbor looked attractive under a shuffled
# split, but much less so on later departures.
#
# For a traveler, the larger gain comes from having recent prices for the
# same trip. Adding them cut boosting MAE by about 35 dollars. A small gap
# between today's fare and a model estimate is weak evidence of a bargain,
# especially close to departure or on connecting trips. Notebook 03 asks
# whether the lowest fare will rise over the next week.
