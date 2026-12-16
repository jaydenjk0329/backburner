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
# # 04 · Buy now or wait: trees and ensembles
#
# **Method:** classification trees and ensembles from
# `backburner.trees.DecisionTreeClassifier` and
# `backburner.ensembles` (random forest, AdaBoost, gradient boosting).
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. Notebook 03 asked the same booking question with logistic
# regression. This notebook keeps the identical rows, splits, metrics and
# dollar scoring so the models can be compared directly.

# %% [markdown]
# ## 1. The question
#
# - **User:** a traveler looking at the cheapest one-way fare for a specific
#   route and flight day, at least eight days before departure.
# - **Decision supported:** book today, or wait seven days and book at
#   whatever the cheapest fare is then.
# - **Prediction:** the probability that the cheapest fare will be **higher**
#   in seven days.
# - **Question for this notebook:** do trees and ensembles read the fare-rise
#   signal better than a linear model, and does any improvement show up as
#   money saved?
# - **What a useful answer looks like:** the same validation-chosen threshold
#   rule as notebook 03, scored in dollars on the held-out test month.
# - **What this notebook does not answer:** the best day to book, trips less
#   than eight days out, or other years or sellers.

# %%
# %matplotlib inline
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from backburner.datasets import (
    WAIT_CATEGORICAL_FEATURES,
    WAIT_NUMERIC_FEATURES,
    load_wait_splits,
)
from backburner.decisions import (
    compare_booking_policies,
    evaluate_booking_policy,
    threshold_policy,
)
from backburner.ensembles import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from backburner.linear_models import LogisticRegression
from backburner.metrics import (
    accuracy_score,
    bootstrap_metric,
    brier_score,
    calibration_curve,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from backburner.plotting import model_color, role_color, use_style
from backburner.preprocessing import TabularPreprocessor
from backburner.reporting import save_records
from backburner.trees import DecisionTreeClassifier, entropy_impurity, gini_impurity

use_style()
pd.set_option("display.float_format", "{:,.3f}".format)

# %% [markdown]
# ## 2. Data
#
# Dillon Wong’s [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices)
# (CC BY 4.0) records one-way Expedia listings between 16 US airports in
# April–October 2022. For a given route and flight date, the unit here is
# one search day. The builder aggregates all tickets observed on that day.
# `fare_rises` is 1 if the cheapest fare exactly seven days later exceeds
# today's minimum, and 0 for a tie or fall. We need observations on days
# −7, −1, 0 and +7. Trips that disappear before the follow-up are missing,
# so the results cannot describe the risk of losing the last available seat.
#
# **Features**, all known on the search day:
#
# | Feature | Meaning |
# | --- | --- |
# | `min_fare` | Cheapest fare on offer today (USD) |
# | `median_fare` | Median fare across today's tickets for the trip (USD) |
# | `fare_spread` | `median_fare / min_fare - 1`: how far the cheapest ticket sits below the typical one |
# | `days_to_departure` | Flight date minus search date |
# | `n_itineraries` | Number of tickets offered |
# | `share_nonstop` | Fraction of those tickets that are nonstop |
# | `mean_seats_remaining` | Mean "seats remaining" across tickets |
# | `seats_at_min_fare` | "Seats remaining" on the cheapest ticket |
# | `share_basic_economy` | Fraction of tickets that are basic economy |
# | `distance_miles` | Median distance of the tickets |
# | `fare_change_1d`, `fare_change_7d` | Relative change of the cheapest fare since yesterday and since a week ago |
# | `is_weekend_flight` | 1 if the flight is on Saturday or Sunday |
# | `search_day_of_week` | 0 = Monday ... 6 = Sunday |
# | `startingAirport`, `destinationAirport` | Route endpoints (categorical) |
#
# The future fare and relative change are outcomes used for scoring.
# The chronological gaps in section 5 keep future outcomes from crossing
# into the next period, although a trip may be searched in several periods.

# %%
splits = load_wait_splits()
train, valid, test = splits.train, splits.valid, splits.test
PARTS = {"train": train, "valid": valid, "test": test}
print(splits.description)
print({name: len(part) for name, part in PARTS.items()})
train.head()

# %% [markdown]
# ## 3. Exploration
#
# Training rows only. Notebook 03 explored single-feature patterns; here the
# focus is on what tree models are built to capture.
#
# ### 3.1 Class balance and lead time

# %%
y_train = train["fare_rises"].to_numpy()
print(f"Training rise rate: {y_train.mean():.3f}")
by_lead = train.groupby("days_to_departure")["fare_rises"].agg(["mean", "size"])

fig, ax = plt.subplots()
ax.plot(
    by_lead.index, by_lead["mean"], marker="o", markersize=3, color=role_color("rises")
)
ax.axhline(y_train.mean(), color=role_color("neutral"), linestyle="--", linewidth=1)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Share of trips whose fare rose",
    title="Fare rises by lead time (training rows)",
    ylim=(0, 1),
)
plt.show()

# %% [markdown]
# The training rise rate is 45.5%, so the two classes are not rare. Lead time
# still drives most of the variation: trips searched 8 days before departure
# rose about four times as often as trips searched 50 days out. That staircase
# is exactly the shape logistic regression cannot fit with one coefficient per
# feature; trees can approximate it with repeated threshold splits on
# `days_to_departure`.

# %% [markdown]
# ## 4. Method: trees and ensembles
#
# ### 4.1 Impurity and a hand-worked split
#
# A classification tree partitions the feature space with nested
# **if** $x_j \le s$ **else** rules. At each node the training labels have
# weighted class counts $n_k$; let $p_k = n_k / \sum_k n_k$.
#
# **Gini impurity** (the package default, `criterion="gini"`):
#
# $$I_{\mathrm{gini}} = 1 - \sum_k p_k^2.$$
#
# **Entropy impurity** (`criterion="entropy"`):
#
# $$I_{\mathrm{ent}} = -\sum_k p_k \log_2 p_k.$$
#
# For a candidate split into left and right children with total weights $W_L,
# W_R$, CART keeps the split that **maximizes the weighted impurity decrease**
#
# $$\Delta = \frac{W}{W}\Bigl(I_{\mathrm{parent}}
#   - \frac{W_L}{W} I_L - \frac{W_R}{W} I_R\Bigr).$$
#
# The tree grows **greedily** depth-first: pick the best split at the current
# node, recurse, and **stop** when a leaf is pure, `max_depth` is reached,
# too few rows remain (`min_samples_split`, `min_samples_leaf`), or
# $\Delta$ is below `min_impurity_decrease`.
#
# A leaf's `predict_proba` is the class proportion among training rows that
# reach it. Ties between equally good splits go to the **lowest feature index**
# (then lowest threshold), as in `src/backburner/trees/_cart.py`.
#
# ### 4.2 Bagging and random forests
#
# **Bagging:** fit many trees on bootstrap samples of the rows and **average**
# their probability outputs. Variance drops when individual trees are
# correlated but not identical.
#
# **Random forests** add **feature subsampling:** each split considers only
# `max_features` columns (for example `sqrt` of $d$), which decorrelates
# trees. With `oob_score=True`, each training row collects predictions only
# from trees that did not include it in their bootstrap sample (**out-of-bag**
# estimate).
#
# ### 4.3 AdaBoost (SAMME)
#
# AdaBoost reweights rows each round. With class count $K$, weighted error
# $\varepsilon_m$, and learning rate $\eta$, the package sets the vote
#
# $$\alpha_m = \eta\Bigl(\log\frac{1-\varepsilon_m}{\varepsilon_m}
#            + \log(K-1)\Bigr)$$
#
# and updates $w_i \leftarrow w_i \exp(\alpha_m \cdot \mathbf{1}[h_m(x_i)\ne y_i])$
# before renormalizing. For each round, the predicted class receives
# $+\alpha_m$ and every other class receives $-\alpha_m/(K-1)$. Dividing
# the summed scores by $\sum_m \alpha_m$ gives a vector $f$ with zero
# sum for each row. `predict_proba` computes $\mathrm{softmax}(f/(K-1))$.
#
# ### 4.4 Gradient boosting for log-loss
#
# `GradientBoostingClassifier` fits regression trees to the **negative gradient**
# of log-loss. With log-odds $F$ and $p=\sigma(F)$, the negative gradient
# is $y-p$. The initial score is the logit of the training base rate.
# A tree partitions the residuals. For each leaf $L$, the update adds
# `learning_rate` times $\sum_{i\in L}(y_i-p_i)/\sum_{i\in L}p_i(1-p_i)$
# to its log-odds, a Newton step using the curvature of log-loss.

# %%
# Hand-worked impurity on six toy trips: one numeric feature, binary label.
toy = pd.DataFrame(
    {
        "days_to_departure": [10, 12, 14, 20, 35, 40],
        "fare_rises": [1, 1, 1, 0, 0, 0],
    }
)
parent_counts = np.bincount(toy["fare_rises"], minlength=2)
print("Parent class counts [not rise, rise]:", parent_counts.tolist())
print(f"  Gini parent:    {gini_impurity(parent_counts):.4f}")
print(f"  Entropy parent: {entropy_impurity(parent_counts):.4f}")

# Split at the midpoint between 14 and 20 days (threshold 17).
left = toy[toy["days_to_departure"] <= 17]["fare_rises"]
right = toy[toy["days_to_departure"] > 17]["fare_rises"]
left_c = np.bincount(left, minlength=2)
right_c = np.bincount(right, minlength=2)
w_l, w_r = left_c.sum(), right_c.sum()
w = w_l + w_r
delta_gini = gini_impurity(parent_counts) - (
    w_l / w * gini_impurity(left_c) + w_r / w * gini_impurity(right_c)
)
delta_ent = entropy_impurity(parent_counts) - (
    w_l / w * entropy_impurity(left_c) + w_r / w * entropy_impurity(right_c)
)
hand_work = pd.DataFrame(
    {
        "node": ["parent", "left (<=17 days)", "right (>17 days)"],
        "n": [w, w_l, w_r],
        "rise rate": [parent_counts[1] / w, left_c[1] / w_l, right_c[1] / w_r],
        "Gini": [
            gini_impurity(parent_counts),
            gini_impurity(left_c),
            gini_impurity(right_c),
        ],
        "entropy (bits)": [
            entropy_impurity(parent_counts),
            entropy_impurity(left_c),
            entropy_impurity(right_c),
        ],
    }
)
print(f"Weighted Gini decrease for split at 17 days: {delta_gini:.4f}")
print(f"Weighted entropy decrease:                   {delta_ent:.4f}")
hand_work

# %% [markdown]
# The parent node is maximally mixed (Gini 0.5, entropy 1 bit). Splitting at
# 17 days sends the three short-lead trips to a pure "rise" leaf and the three
# long-lead trips to a pure "not rise" leaf, so both impurity measures drop to
# zero in the children and the weighted decrease equals the parent impurity.
# Real data are noisier, but the same rule applies: each split reduces
# impurity until stopping rules say otherwise.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Chronological split:** training searches through 2022-07-24, validation
# August 2022, test September 2022, with **seven-day gaps** so no label uses
# fares from the next period.
#
# **Two preprocessors**, both fitted on training rows only:
#
# - **Logistic regression** (notebook 03 comparator): standardized numerics,
#   `drop_reference=True` → 44 columns.
# - **Tree models:** `scale=False` (splits are rank-based; scaling changes
#   nothing), `drop_reference=False` so every airport indicator can be split
#   on alone.

# %%
FLAGS = ["is_weekend_flight"]
NUMERIC = [name for name in WAIT_NUMERIC_FEATURES if name not in FLAGS]

prep_logistic = TabularPreprocessor(
    numeric=NUMERIC,
    passthrough=FLAGS,
    categorical=WAIT_CATEGORICAL_FEATURES,
    drop_reference=True,
).fit(train)
prep_tree = TabularPreprocessor(
    numeric=NUMERIC,
    passthrough=FLAGS,
    categorical=WAIT_CATEGORICAL_FEATURES,
    scale=False,
    drop_reference=False,
).fit(train)

X_log = {name: prep_logistic.transform(part) for name, part in PARTS.items()}
X_tree = {name: prep_tree.transform(part) for name, part in PARTS.items()}
y = {name: part["fare_rises"].to_numpy() for name, part in PARTS.items()}
tree_names = prep_tree.feature_names_
print(
    f"Logistic design matrix: {X_log['train'].shape[1]} columns; "
    f"tree matrix: {X_tree['train'].shape[1]} columns"
)

split_summary = pd.DataFrame(
    {
        name: {
            "first search day": part["searchDate"].min().date(),
            "last search day": part["searchDate"].max().date(),
            "trips": len(part),
            "share rises": part["fare_rises"].mean(),
            "mean fare today (USD)": part["min_fare"].mean(),
        }
        for name, part in PARTS.items()
    }
).T
split_summary

# %% [markdown]
# The three periods differ in both price level and label mix. Fares rose on
# 45.5% of training trips, 53.3% of validation trips and 57.6% of test trips,
# while mean cheapest fares fell from \$171 in training to about \$120 later.
# Any model trained on the first months learns a lower "typical" rise rate than
# it meets in August and September, which matters for both calibration and
# dollar thresholds.

# %% [markdown]
# ## 6. Models
#
# Shared helpers match notebook 03: probability metrics on test, threshold on
# validation that maximizes `mean_saving_vs_book_now`, cluster bootstrap on
# test trips.

# %%
base_rate = float(y["train"].mean())
THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)


def probability_metrics(
    y_true: np.ndarray, probability: np.ndarray
) -> dict[str, float]:
    constant = np.ptp(probability) == 0
    prob = np.clip(probability, 1e-15, 1 - 1e-15)
    return {
        "ROC AUC": 0.5 if constant else roc_auc_score(y_true, probability),
        "log-loss": log_loss(y_true, prob, labels=[0, 1]),
        "Brier": brier_score(y_true, probability, pos_label=1),
        "accuracy at 0.5": accuracy_score(y_true, (probability >= 0.5).astype(int)),
    }


def saving_curve(part: pd.DataFrame, rise_probability: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        wait = threshold_policy(rise_probability, threshold)
        result = evaluate_booking_policy(
            part["min_fare"], part["future_min_fare"], wait
        )
        rows.append(
            {
                "threshold": threshold,
                "saving": result.mean_saving_vs_book_now,
                "share_waiting": result.share_waiting,
            }
        )
    return pd.DataFrame(rows).set_index("threshold")


def choose_threshold(curve: pd.DataFrame) -> float:
    return float(curve["saving"].idxmax())


# %% [markdown]
# ### 6.1 Baselines and logistic regression comparator

# %%
constant = {name: np.full(len(y[name]), base_rate) for name in PARTS}
baseline_threshold = choose_threshold(saving_curve(valid, constant["valid"]))

logistic = LogisticRegression(
    alpha=1e-3, learning_rate=2.0, max_iter=600, tol=1e-7
).fit(X_log["train"], y["train"])
p_logistic = {name: logistic.predict_proba(X_log[name])[:, 1] for name in PARTS}
log_threshold = choose_threshold(saving_curve(valid, p_logistic["valid"]))

print(f"Logistic validation threshold: {log_threshold:.2f}")
pd.DataFrame(
    {
        "Baseline: training base rate": probability_metrics(
            y["valid"], constant["valid"]
        ),
        "Logistic regression": probability_metrics(y["valid"], p_logistic["valid"]),
    }
).T

# %% [markdown]
# Logistic regression on the notebook 03 recipe reproduces the same validation
# threshold (0.38) and August ROC AUC (0.746). It is the linear comparator
# for the ensembles in the rest of this notebook.

# %% [markdown]
# ### 6.2 Decision tree depth


# %%
def print_tree_clf(
    tree: DecisionTreeClassifier,
    names: list[str],
    positive_index: int,
    node: int = 0,
    indent: str = "",
) -> None:
    """Print a fitted tree as nested rules (rise probability in leaves)."""
    if tree.children_left_[node] == -1:
        prob = tree.value_[node, positive_index]
        print(
            f"{indent}predict P(rise) = {prob:.3f}  "
            f"({tree.n_node_samples_[node]:,} training trips)"
        )
        return
    feat = names[tree.feature_[node]]
    thr = tree.threshold_[node]
    print(f"{indent}if {feat} <= {thr:.4g}:")
    print_tree_clf(
        tree, names, positive_index, tree.children_left_[node], indent + "    "
    )
    print(f"{indent}else:")
    print_tree_clf(
        tree, names, positive_index, tree.children_right_[node], indent + "    "
    )


demo_tree = DecisionTreeClassifier(max_depth=3).fit(X_tree["train"], y["train"])
pos_index = int(np.where(demo_tree.classes_ == 1)[0][0])
print("Readable tree (max_depth = 3):")
print_tree_clf(demo_tree, tree_names, pos_index)

depth_rows = []
for depth in [4, 6, 8, 10, 12]:
    model = DecisionTreeClassifier(max_depth=depth).fit(X_tree["train"], y["train"])
    p_tr = model.predict_proba(X_tree["train"])[:, pos_index]
    p_va = model.predict_proba(X_tree["valid"])[:, pos_index]
    depth_rows.append(
        {
            "max_depth": depth,
            "leaves": model.get_n_leaves(),
            "train log-loss": log_loss(y["train"], np.clip(p_tr, 1e-15, 1 - 1e-15)),
            "valid log-loss": log_loss(y["valid"], np.clip(p_va, 1e-15, 1 - 1e-15)),
            "valid ROC AUC": roc_auc_score(y["valid"], p_va),
        }
    )
depth_search = pd.DataFrame(depth_rows)
chosen_depth = int(
    depth_search.loc[depth_search["valid log-loss"].idxmin(), "max_depth"]
)
tree = DecisionTreeClassifier(max_depth=chosen_depth).fit(X_tree["train"], y["train"])
p_tree = {name: tree.predict_proba(X_tree[name])[:, pos_index] for name in PARTS}
tree_threshold = choose_threshold(saving_curve(valid, p_tree["valid"]))
depth_search

# %%
fig, ax = plt.subplots()
ax.plot(
    depth_search["leaves"],
    depth_search["train log-loss"],
    marker="o",
    color=role_color("train"),
    label="Train",
)
ax.plot(
    depth_search["leaves"],
    depth_search["valid log-loss"],
    marker="o",
    color=role_color("valid"),
    label="Validation",
)
ax.set(
    xscale="log",
    xlabel="Number of leaves (log scale)",
    ylabel="Log-loss",
    title="Classification tree: log-loss vs tree size",
)
ax.legend()
plt.show()
print(f"Chosen max_depth: {chosen_depth}")

# %% [markdown]
# The readable depth-3 tree already encodes the lead-time staircase: leaves
# below 12.5 days show rise probabilities from 0.57 to 0.82, while the
# farthest bucket (>27 days, recent fares not down sharply) shows 0.24.
#
# Validation log-loss is lowest for a **shallow** tree (`max_depth = 4`,
# 16 leaves). Deeper trees drive training log-loss down but validation
# log-loss turns up sharply (0.71 at depth 8, above 2.8 at depth 12), classic
# overfitting to the training months' noise.

# %% [markdown]
# ### 6.3 Random forest

# %%
forest_params = {
    "n_estimators": 28,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "oob_score": True,
    "random_state": 0,
}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    forest = RandomForestClassifier(**forest_params).fit(X_tree["train"], y["train"])
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}")

tree_probs = np.array(
    [
        member.predict_proba(X_tree["valid"])[:, pos_index]
        for member in forest.estimators_
    ]
)
running_forest = (
    np.cumsum(tree_probs, axis=0) / np.arange(1, len(tree_probs) + 1)[:, None]
)
forest_curve = np.array(
    [log_loss(y["valid"], np.clip(row, 1e-15, 1 - 1e-15)) for row in running_forest]
)

fig, ax = plt.subplots()
ax.plot(
    np.arange(1, len(forest_curve) + 1),
    forest_curve,
    marker="o",
    markersize=3,
    color=model_color("Random forest"),
    label="Validation log-loss, first m trees",
)
ax.set(
    xlabel="Number of trees m",
    ylabel="Validation log-loss",
    title="Random forest: averaging more trees",
)
ax.legend()
plt.show()

p_forest = {name: forest.predict_proba(X_tree[name])[:, pos_index] for name in PARTS}
forest_threshold = choose_threshold(saving_curve(valid, p_forest["valid"]))
print(f"Forest OOB accuracy (training period): {forest.oob_score_:.3f}")
print(
    f"Forest validation log-loss: 1 tree {forest_curve[0]:.4f}, "
    f"{len(forest_curve)} trees {forest_curve[-1]:.4f}"
)

# %%
oob_proba = forest.oob_decision_function_[:, pos_index]
has_oob = np.isfinite(oob_proba)
oob_ll = log_loss(
    y["train"][has_oob],
    np.clip(oob_proba[has_oob], 1e-15, 1 - 1e-15),
    labels=[0, 1],
)
in_ll = log_loss(
    y["train"],
    np.clip(p_forest["train"], 1e-15, 1 - 1e-15),
    labels=[0, 1],
)
valid_ll = log_loss(
    y["valid"],
    np.clip(p_forest["valid"], 1e-15, 1 - 1e-15),
    labels=[0, 1],
)
oob_compare = pd.DataFrame(
    {
        "log-loss": [oob_ll, in_ll, valid_ll],
        "ROC AUC": [
            roc_auc_score(y["train"][has_oob], oob_proba[has_oob]),
            roc_auc_score(y["train"], p_forest["train"]),
            roc_auc_score(y["valid"], p_forest["valid"]),
        ],
    },
    index=[
        "out-of-bag (training searches)",
        "in-sample (training searches)",
        "validation (August)",
    ],
)
print(f"Training rows with OOB prediction: {has_oob.mean():.2%}")
oob_compare

# %% [markdown]
# Averaging trees helps quickly: validation log-loss falls from 1.14 for one
# tree to 0.59 for all 28. Out-of-bag accuracy on the training searches is
# 0.712, but OOB log-loss (0.578) is **better** than August validation log-loss
# (0.591) even though the true rise rate is higher in August (53.3% against
# 45.5%). The forest's mean predicted rise on validation (0.462) sits below
# the observed 0.533, so the OOB curve is partly optimistic about how the
# model will score on later months.

# %% [markdown]
# ### 6.4 Gradient boosting rounds

# %%
boost_params = {
    "n_estimators": 120,
    "learning_rate": 0.1,
    "max_depth": 5,
    "subsample": 0.5,
    "random_state": 0,
}
boost = GradientBoostingClassifier(**boost_params).fit(X_tree["train"], y["train"])


boost_valid_curve = np.array(
    [
        log_loss(y["valid"], stage[:, 1])
        for stage in boost.staged_predict_proba(X_tree["valid"])
    ]
)
best_rounds = int(np.argmin(boost_valid_curve)) + 1


def boosted_proba(
    model: GradientBoostingClassifier, features: np.ndarray, rounds: int
) -> np.ndarray:
    """Stop at the validation-selected round without evaluating later trees."""
    return next(
        proba[:, 1]
        for i, proba in enumerate(model.staged_predict_proba(features), start=1)
        if i == rounds
    )


p_boost = {name: boosted_proba(boost, X_tree[name], best_rounds) for name in PARTS}
boost_threshold = choose_threshold(saving_curve(valid, p_boost["valid"]))

rounds_axis = np.arange(1, len(boost_valid_curve) + 1)
fig, ax = plt.subplots()
ax.plot(
    rounds_axis, boost.train_score_, color=role_color("train"), label="Train log-loss"
)
ax.plot(
    rounds_axis,
    boost_valid_curve,
    color=role_color("valid"),
    label="Validation log-loss",
)
ax.axvline(
    best_rounds, color="black", linestyle=":", label=f"Chosen round {best_rounds}"
)
ax.set(
    xlabel="Boosting round",
    ylabel="Log-loss",
    title="Gradient boosting: log-loss by round",
)
ax.legend()
plt.show()
print(
    f"Lowest validation log-loss {boost_valid_curve.min():.4f} at round {best_rounds}"
)

# %% [markdown]
# Gradient boosting achieves the best validation probability scores in this
# notebook (log-loss 0.566 at round 51 of 120). Training log-loss from
# `train_score_` keeps improving after that point, so the early stopping
# round is a deliberate bias-variance trade.

# %% [markdown]
# ### 6.5 AdaBoost

# %%
# Stumps on a deterministic 20,000-row subset keep the notebook under four
# minutes; the full wait table is used for the other models.
rng = np.random.default_rng(0)
ada_rows = np.sort(rng.choice(len(y["train"]), size=20_000, replace=False))
X_ada = X_tree["train"][ada_rows]
y_ada = y["train"][ada_rows]
ada = AdaBoostClassifier(n_estimators=100, max_depth=1, learning_rate=1.0).fit(
    X_ada, y_ada
)
p_ada = {name: ada.predict_proba(X_tree[name])[:, pos_index] for name in PARTS}
ada_threshold = choose_threshold(saving_curve(valid, p_ada["valid"]))

ada_acc_curve = []
for stage_labels in ada.staged_predict(X_tree["valid"]):
    ada_acc_curve.append(accuracy_score(y["valid"], stage_labels))
print(f"AdaBoost fit on {len(ada_rows):,} training rows (deterministic subsample).")
print(f"Validation accuracy by round (last): {ada_acc_curve[-1]:.3f}")

# %% [markdown]
# AdaBoost stumps are fit on a **deterministic 20,000-row subsample** of
# training to keep runtime under budget; other models use all 40,000 rows.
# Validation accuracy reaches 0.702 after 100 rounds. Its `predict_proba`
# applies a softmax to vote scores that are not calibrated probabilities
# (section 7.2).

# %% [markdown]
# ### 6.6 Validation summary

# %%
valid_summary = pd.DataFrame(
    {
        "Logistic regression": probability_metrics(y["valid"], p_logistic["valid"]),
        "Decision tree": probability_metrics(y["valid"], p_tree["valid"]),
        "Random forest": probability_metrics(y["valid"], p_forest["valid"]),
        "Gradient boosting": probability_metrics(y["valid"], p_boost["valid"]),
        "AdaBoost": probability_metrics(y["valid"], p_ada["valid"]),
    }
).T
valid_summary

# %% [markdown]
# On validation searches, every tree-based model beats logistic regression on
# ROC AUC and most beat it on log-loss. Gradient boosting leads on both
# (AUC 0.785, log-loss 0.566). AdaBoost trails on log-loss (0.625) despite
# competitive AUC, consistent with its uncalibrated probability map.

# %% [markdown]
# ### 6.7 Reference comparison against scikit-learn
#
# **This cell is a reference comparison only.** No number reported elsewhere
# in the notebook comes from scikit-learn. It checks that a shallow tree and a
# small forest from `backburner` land near scikit-learn on the same rows.

# %%
# REFERENCE COMPARISON (scikit-learn). Not used for any reported result.
from sklearn.ensemble import RandomForestClassifier as SklearnForest
from sklearn.tree import DecisionTreeClassifier as SklearnTree

tree_params = dict(
    max_depth=int(tree.get_depth()),
    min_samples_leaf=tree.min_samples_leaf,
    random_state=0,
)
forest_params = dict(
    n_estimators=50,
    max_depth=12,
    min_samples_leaf=20,
    max_features="sqrt",
    random_state=0,
)
ours_tree = DecisionTreeClassifier(**tree_params).fit(X_tree["train"], y["train"])
sk_tree = SklearnTree(**tree_params).fit(X_tree["train"], y["train"])
ours_forest = RandomForestClassifier(**forest_params).fit(X_tree["train"], y["train"])
sk_forest = SklearnForest(**forest_params, n_jobs=1).fit(X_tree["train"], y["train"])

ref_tree_forest = pd.DataFrame(
    {
        "Decision tree": {
            "max |P(rise) difference| (valid)": float(
                np.abs(
                    ours_tree.predict_proba(X_tree["valid"])[:, 1]
                    - sk_tree.predict_proba(X_tree["valid"])[:, 1]
                ).max()
            ),
            "our leaves": int(ours_tree.get_n_leaves()),
            "sklearn leaves": int(sk_tree.get_n_leaves()),
        },
        "Random forest (50 trees)": {
            "max |P(rise) difference| (valid)": float(
                np.abs(
                    ours_forest.predict_proba(X_tree["valid"])[:, 1]
                    - sk_forest.predict_proba(X_tree["valid"])[:, 1]
                ).max()
            ),
            "our valid ROC AUC": roc_auc_score(
                y["valid"], ours_forest.predict_proba(X_tree["valid"])[:, 1]
            ),
            "sklearn valid ROC AUC": roc_auc_score(
                y["valid"], sk_forest.predict_proba(X_tree["valid"])[:, 1]
            ),
        },
    }
).T
with pd.option_context("display.float_format", "{:.4f}".format):
    display(ref_tree_forest)

# %% [markdown]
# The shallow tree matches scikit-learn exactly on this run (**16** leaves,
# max $|P(\mathrm{rise})|$ gap **0** on validation). A 50-tree forest with
# shared hyperparameters stays close on ranking (validation ROC AUC **0.787**
# ours vs **0.785** sklearn) while pointwise probabilities can still differ
# (max gap **0.15**) from bootstrap sampling and tie-breaking. None of these
# reference numbers feed a reported threshold or dollar figure above.

# %% [markdown]
# ## 7. Evaluation
#
# Fixed models and validation thresholds; test September searches used once.

# %%
MODEL_PROB = {
    "Logistic regression": p_logistic,
    "Decision tree": p_tree,
    "Random forest": p_forest,
    "Gradient boosting": p_boost,
    "AdaBoost": p_ada,
}
THRESHOLDS_CHOSEN = {
    "Logistic regression": log_threshold,
    "Decision tree": tree_threshold,
    "Random forest": forest_threshold,
    "Gradient boosting": boost_threshold,
    "AdaBoost": ada_threshold,
}

test_metrics = pd.DataFrame(
    {
        name: probability_metrics(y["test"], prob["test"])
        for name, prob in MODEL_PROB.items()
    }
).T
test_metrics

# %%
wait_test = {
    name: threshold_policy(prob["test"], THRESHOLDS_CHOSEN[name])
    for name, prob in MODEL_PROB.items()
}
wait_test["Baseline: training base rate"] = threshold_policy(
    constant["test"], baseline_threshold
)
test_policies = compare_booking_policies(
    test["min_fare"],
    test["future_min_fare"],
    wait_test,
)
test_policies

# %%
trip_id = (
    test["startingAirport"]
    + test["destinationAirport"]
    + test["flightDate"].astype(str)
).to_numpy()


def mean_saving(current_fare: np.ndarray, future_and_wait: np.ndarray) -> float:
    return evaluate_booking_policy(
        current_fare, future_and_wait[:, 0], future_and_wait[:, 1].astype(bool)
    ).mean_saving_vs_book_now


headline = "Random forest"
auc_interval = bootstrap_metric(
    roc_auc_score,
    y["test"],
    p_forest["test"],
    groups=trip_id,
    n_resamples=300,
    random_state=0,
)
# Compare all fixed rules using the same trip-level bootstrap draws.
saving_by_rule = {
    name: bootstrap_metric(
        mean_saving,
        test["min_fare"].to_numpy(),
        np.column_stack([test["future_min_fare"].to_numpy(), wait]),
        groups=trip_id,
        n_resamples=300,
        random_state=0,
    )
    for name, wait in wait_test.items()
}
saving_interval = saving_by_rule[headline]
print(f"Test ROC AUC ({headline}): {auc_interval}")
print(f"Test mean saving ({headline}): {saving_interval}")

# %% [markdown]
# **Classification:** test ROC AUC improves from 0.762 (logistic) to 0.789
# (gradient boosting). Boosting also improves on logistic regression in both
# log-loss and Brier score.
#
# **Dollars:** no model beats "always book now" on the test month. Logistic
# regression loses \$0.10 per trip; the random forest loses \$0.16 (95%
# interval -\$0.34 to +\$0.02); gradient boosting loses \$0.17; the tuned
# single tree loses \$0.84 because its validation threshold waits too often.
# Better ranking did not translate into savings once the September base rate
# shifted.
#
# Cluster bootstrap resamples whole trips (8,747 distinct trips behind
# 15,000 rows).

# %% [markdown]
# ### 7.1 ROC and feature importances

# %%
fig, ax = plt.subplots(figsize=(5, 4))
for name in ["Logistic regression", "Random forest", "Gradient boosting"]:
    fpr, tpr, _ = roc_curve(y["test"], MODEL_PROB[name]["test"])
    auc = test_metrics.loc[name, "ROC AUC"]
    ax.plot(fpr, tpr, color=model_color(name), label=f"{name} (AUC {auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color=model_color("Baseline"), label="Chance")
ax.set(
    xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test)"
)
ax.legend(loc="lower right")
plt.show()

imp = pd.Series(forest.feature_importances_, index=tree_names).sort_values(
    ascending=False
)
fig, ax = plt.subplots(figsize=(7, 4))
imp.head(12).iloc[::-1].plot.barh(ax=ax, color=model_color("Random forest"))
ax.set(
    xlabel="Mean impurity decrease (normalized)", title="Random forest: top importances"
)
plt.show()
print("Importances rank features within this fit; they do not prove causation.")

# %% [markdown]
# ROC curves confirm the ranking gain: gradient boosting and the random forest
# dominate logistic regression across false-positive rates. Impurity-based
# importances put `days_to_departure` first (about 43% of the total), then
# recent fare moves and price level features. That matches section 3, but
# importances are **not causal**; they describe which splits the forest found
# useful in one summer of listings.

# %% [markdown]
# ### 7.2 Calibration

# %%
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([0, 1], [0, 1], linestyle="--", color=role_color("reference"), label="Perfect")
for name, prob in [
    ("Random forest", p_forest["test"]),
    ("AdaBoost", p_ada["test"]),
]:
    observed, predicted = calibration_curve(
        y["test"], prob, n_bins=10, strategy="quantile"
    )
    ax.plot(
        predicted,
        observed,
        marker="o",
        color=model_color(name),
        label=name,
    )
ax.set(
    xlabel="Mean predicted probability in band",
    ylabel="Observed rise rate",
    title="Calibration on test searches",
)
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# Random-forest leaf proportions are biased but roughly monotone in bands.
# AdaBoost probabilities sit further from the diagonal because `predict_proba`
# is a monotone transform of vote totals, not a frequency estimate. Both
# models under-predict the September rise rate on average (forest mean
# prediction 0.469 versus observed 0.576), the same level shift notebook 03
# reported for logistic regression.

# %% [markdown]
# ### 7.3 Subgroup by lead time

# %%
lead_bucket = pd.cut(
    test["days_to_departure"],
    [7, 14, 21, 35, 60],
    labels=["8-14 days", "15-21 days", "22-35 days", "36+ days"],
)
subgroup_rows = []
for bucket in lead_bucket.cat.categories:
    mask = (lead_bucket == bucket).to_numpy()
    subgroup_rows.append(
        {
            "lead time": bucket,
            "trips": int(mask.sum()),
            "observed rise rate": y["test"][mask].mean(),
            "forest AUC": roc_auc_score(y["test"][mask], p_forest["test"][mask]),
            "logistic AUC": roc_auc_score(y["test"][mask], p_logistic["test"][mask]),
            "forest saving (USD)": evaluate_booking_policy(
                test.loc[mask, "min_fare"],
                test.loc[mask, "future_min_fare"],
                wait_test["Random forest"][mask],
            ).mean_saving_vs_book_now,
        }
    )
pd.DataFrame(subgroup_rows).set_index("lead time")

# %% [markdown]
# Within lead-time buckets, forest AUC stays near 0.60 to 0.69, below the
# 0.780 measured overall, because much of the global ranking is "near versus
# far" rather than fine separation at fixed lead time. Dollar outcomes are
# mixed: small gains close to departure, a large loss (-\$0.47 per trip) for
# 22–35 day trips where the forest tells many travelers to wait.

# %% [markdown]
# ## 8. Limits and failure modes

# %% [markdown]
# ### 8.1 An unpruned tree memorizes training

# %%
memorize = DecisionTreeClassifier(max_depth=None, min_samples_leaf=1).fit(
    X_tree["train"], y["train"]
)
p_mem = memorize.predict_proba(X_tree["test"])[:, pos_index]
mem_metrics = probability_metrics(y["test"], p_mem)
train_acc = accuracy_score(y["train"], memorize.predict(X_tree["train"]))
print(
    f"Unlimited tree: {memorize.get_n_leaves():,} leaves, "
    f"train accuracy {train_acc:.3f}"
)
pd.DataFrame(
    {
        "Tuned decision tree": probability_metrics(y["test"], p_tree["test"]),
        "Unpruned decision tree": mem_metrics,
        "Random forest": probability_metrics(y["test"], p_forest["test"]),
    }
).T

# %% [markdown]
# **Failure 1: memorization.** An unlimited tree grows 7,355 leaves, achieves
# **100% training accuracy**, and collapses on test (ROC AUC 0.609, log-loss
# 13.6 from hard 0/1 leaf probabilities). The tuned depth-4 tree and the
# forest avoid that path.

# %% [markdown]
# ### 8.2 Base-rate shift and optimistic OOB

# %%
print(
    "Rise rates — train {:.1%}, valid {:.1%}, test {:.1%}".format(
        y["train"].mean(), y["valid"].mean(), y["test"].mean()
    )
)
print(
    f"Mean predicted rise (forest) — valid {p_forest['valid'].mean():.3f}, "
    f"test {p_forest['test'].mean():.3f}"
)
period_table = pd.DataFrame(
    {
        "observed rise rate": [y["train"].mean(), y["valid"].mean(), y["test"].mean()],
        "forest mean prediction": [
            p_forest["train"].mean(),
            p_forest["valid"].mean(),
            p_forest["test"].mean(),
        ],
        "gap (observed - predicted)": [
            y["train"].mean() - p_forest["train"].mean(),
            y["valid"].mean() - p_forest["valid"].mean(),
            y["test"].mean() - p_forest["test"].mean(),
        ],
    },
    index=["train", "valid", "test"],
)
print(
    f"Forest log-loss: out-of-bag {oob_ll:.3f}, in-sample training {in_ll:.3f}, "
    f"validation {valid_ll:.3f}"
)
period_table

# %% [markdown]
# **Failure 2: distribution shift.** The forest tracks the training rise rate
# (predicted 0.454 versus observed 0.455) but under-shoots validation by 7.1
# percentage points and test by 10.7 points. Out-of-bag log-loss on the
# training period (0.578) looks slightly better than August validation
# (0.591) even though August fares rose more often, so OOB is not a safe
# substitute for a chronological validation month.

# %% [markdown]
# ## 9. What this lets the user decide
#
# **Question:** should I book now or wait seven days, and can trees or
# ensembles answer that better than logistic regression?
#
# **What the results support.**
#
# - Ensembles rank September trips better than logistic regression in
#   this sample. Gradient boosting reaches 0.789 ROC AUC, logistic
#   regression 0.762, and the individual decision tree 0.761.
# - Ensembles capture lead-time steps and interaction effects the linear model
#   must smooth over; `days_to_departure` dominates forest importances.
# - **Immediate booking** costs less on average than any fitted rule in
#   this comparison. The extra cost ranges from \$0.10 per search for
#   logistic regression to \$0.84 for a single tree. Always waiting costs
#   an extra \$21.50. The forest's interval includes zero, so its observed
#   loss alone cannot establish that it would cost more in another sample.
#
# **What they do not support.**
#
# - Treating predicted probabilities as calibrated frequencies, especially for
#   AdaBoost vote scores.
# - Expecting better classification to pay for itself without re-tuning when
#   the share of rising fares drifts after training.
#
# **What to try next.** Notebook 05 tests a neural network on the same rows.
# Combining an ensemble ranker with a weekly intercept update (notebook 03,
# section 8.2) is another path not evaluated here.

# %%
NOTEBOOK = "04_fare_rise_trees_ensembles"


def record(
    model: str,
    metrics: dict[str, float] | None,
    threshold: float | None,
    policy_row: pd.Series,
) -> dict[str, object]:
    interval = saving_by_rule.get(policy_row.name)
    return {
        "model": model,
        "notebook": NOTEBOOK,
        "n_test": int(len(test)),
        "roc_auc": None if metrics is None else float(metrics["ROC AUC"]),
        "log_loss": None if metrics is None else float(metrics["log-loss"]),
        "brier": None if metrics is None else float(metrics["Brier"]),
        "accuracy": None if metrics is None else float(metrics["accuracy at 0.5"]),
        "threshold": threshold,
        "mean_price_paid": float(policy_row["mean_price_paid"]),
        "mean_saving_vs_book_now": float(policy_row["mean_saving_vs_book_now"]),
        "share_waiting": float(policy_row["share_waiting"]),
        "saving_ci_low": None if interval is None else interval.low,
        "saving_ci_high": None if interval is None else interval.high,
    }


records = [
    record("Always book now", None, None, test_policies.loc["Always book now"]),
    record("Always wait", None, None, test_policies.loc["Always wait"]),
    record(
        "Baseline: training base rate",
        probability_metrics(y["test"], constant["test"]),
        baseline_threshold,
        test_policies.loc["Baseline: training base rate"],
    ),
    record(
        "Logistic regression",
        test_metrics.loc["Logistic regression"].to_dict(),
        log_threshold,
        test_policies.loc["Logistic regression"],
    ),
    record(
        "Decision tree",
        test_metrics.loc["Decision tree"].to_dict(),
        tree_threshold,
        test_policies.loc["Decision tree"],
    ),
    record(
        "Random forest",
        test_metrics.loc["Random forest"].to_dict(),
        forest_threshold,
        test_policies.loc["Random forest"],
    ),
    record(
        "Gradient boosting",
        test_metrics.loc["Gradient boosting"].to_dict(),
        boost_threshold,
        test_policies.loc["Gradient boosting"],
    ),
    record(
        "AdaBoost",
        test_metrics.loc["AdaBoost"].to_dict(),
        ada_threshold,
        test_policies.loc["AdaBoost"],
    ),
]
path = save_records("04_wait_models", records)
print(f"Wrote {path.name}")
pd.DataFrame(records).drop(columns="notebook")
