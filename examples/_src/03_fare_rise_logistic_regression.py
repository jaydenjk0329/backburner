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
# # 03 · Will the fare be higher in a week?
#
# **Method:** logistic regression trained by gradient descent, from
# `backburner.linear_models.LogisticRegression`.
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. Notebooks 01 and 02 estimated what a ticket should cost today.
# This notebook asks the follow-up question a traveler actually faces: book
# now, or put it on the back burner for a week? Notebooks 04 and 05 answer
# the same question with tree ensembles and a neural network, on the same
# rows and with the same scoring, so the three can be compared directly.

# %% [markdown]
# ## 1. The question
#
# A student has found the cheapest ticket for a trip that is a few weeks
# away. They could book it today, or wait a week and hope it gets cheaper.
#
# - **User:** a traveler looking at the cheapest one-way fare for a specific
#   route and flight day, at least eight days before departure.
# - **Decision supported:** book today, or wait seven days and book at
#   whatever the cheapest fare is then.
# - **Prediction:** the probability that the cheapest fare will be **higher**
#   in seven days.
# - **What a useful answer looks like:** a rule that leaves the traveler
#   paying less, on average, than the two rules that need no model: "always
#   book now" and "always wait". The scoring is therefore in dollars, not
#   only in classification metrics. If the model cannot beat "always book
#   now" by a clear margin, the honest advice is to book.
# - **What this notebook does not answer:** the best day to book. The
#   traveler here decides once and waits exactly seven days; a real traveler
#   can look again every day. It also says nothing about trips less than
#   eight days out, other years, or other sellers.

# %%
# %matplotlib inline
# Standard scientific stack for tables and plots.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

# Everything model-related comes from this project's own package (src/backburner).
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
from backburner.linear_models import LogisticRegression
from backburner.metrics import (
    accuracy_score,
    bootstrap_metric,
    brier_score,
    calibration_curve,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from backburner.plotting import model_color, role_color, use_style
from backburner.preprocessing import TabularPreprocessor
from backburner.reporting import save_records

use_style()  # one shared look for every notebook in the project
pd.set_option("display.float_format", "{:,.3f}".format)

# %% [markdown]
# ## 2. Data
#
# **Source.** "Flight Prices" by Dillon Wong
# ([Kaggle](https://www.kaggle.com/datasets/dilwong/flightprices), CC BY 4.0):
# every one-way ticket Expedia listed between 16 large US airports, captured
# daily from 2022-04-16 to 2022-10-05. `data/README.md` documents the build
# and the dataset's limits.
#
# **What one row is.** One *trip* (a route and a flight day) as it looked on
# one search day. `scripts/build_flight_tables.py` reduced all 82 million raw
# tickets to this route-day panel, so every ticket contributes; nothing was
# sampled at that stage.
#
# **Target.** `fare_rises` is 1 when the cheapest fare for the same trip
# seven days later (`future_min_fare`) is strictly higher than today's
# cheapest fare (`min_fare`), and 0 when it is the same or lower. The label is
# *measured*: it uses the fare that was actually listed a week later.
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
# **Deliberately excluded.** `future_min_fare` and `fare_change` describe the
# outcome and are used only for the label and for scoring decisions in
# dollars. Calendar dates are not features: a model that learned "July"
# could not be used in any other month.
#
# **Who is missing.** A row needs a fare seven days later and fares one and
# seven days earlier. Trips within seven days of departure, trips first
# listed less than a week ago, and searches in the last week of collection
# are therefore absent. The trip has to appear on each of the four
# required dates. A listing on every intervening day is not required.

# %%
# The loader builds the labels, applies the split rule (explained in section
# 5) and thins each split to a size the NumPy models handle quickly:
# 40,000 training rows and 15,000 each for validation and test, drawn
# uniformly at random with a fixed seed.
splits = load_wait_splits()
train, valid, test = splits.train, splits.valid, splits.test
PARTS = {"train": train, "valid": valid, "test": test}
print(splits.description)
print({name: len(part) for name, part in PARTS.items()})
train.head()

# %% [markdown]
# ## 3. Exploration
#
# All exploration uses the **training rows only**.
#
# ### 3.1 How often does the fare rise, and by how much does it move?

# %%
# Question: is "rises" a rare event, and is waiting a fair bet in dollars?
outcome = pd.cut(
    train["fare_change"],
    [-np.inf, -1e-12, 1e-12, np.inf],
    labels=["falls", "unchanged", "rises"],
)
dollar_move = train["future_min_fare"] - train["min_fare"]
balance = pd.DataFrame(
    {
        "share of trips": outcome.value_counts(normalize=True).reindex(
            ["falls", "unchanged", "rises"]
        ),
        "median move (USD)": dollar_move.groupby(outcome, observed=True).median(),
        "mean move (USD)": dollar_move.groupby(outcome, observed=True).mean(),
    }
)
print(
    f"Mean fare today: ${train['min_fare'].mean():.2f}; a week later: ${train['future_min_fare'].mean():.2f}; mean move: ${dollar_move.mean():+.2f}"
)
balance

# %%
fig, ax = plt.subplots()
clipped = train["fare_change"].clip(-0.6, 1.0) * 100
bins = np.linspace(-60, 100, 65)
ax.hist(
    clipped[train["fare_rises"] == 0],
    bins=bins,
    color=role_color("not_rises"),
    label="Same or lower (fare_rises = 0)",
)
ax.hist(
    clipped[train["fare_rises"] == 1],
    bins=bins,
    color=role_color("rises"),
    label="Higher (fare_rises = 1)",
)
ax.set(
    xlabel="Change in cheapest fare after 7 days (%), clipped to [-60, 100]",
    ylabel="Training trips",
    title="Seven-day fare changes (training rows)",
)
ax.legend()
plt.show()

# %% [markdown]
# In the training months the cheapest fare was higher a week later for 45.5%
# of trips, lower for 34.3% and exactly unchanged for 20.2% (the tall bar at
# zero). The two classes are close to balanced, so accuracy is not
# meaningless here, but "not rises" mixes two different outcomes: a fall,
# where waiting pays, and no change, where waiting neither helps nor hurts.
#
# The moves are not symmetric. A rise is a little more common than a fall
# and a little larger (median +\$30 against -\$25), so the average trip cost
# \$5.85 more a week later. Waiting blindly is a losing bet on average even
# before any model is involved. The histogram does not say *which* trips
# fall; that is the model's job.
#
# ### 3.2 Does the chance of a rise depend on how far away the flight is?

# %%
# Share of trips whose fare rose, at each lead time.
by_lead = train.groupby("days_to_departure")["fare_rises"].agg(["mean", "size"])

fig, ax = plt.subplots()
ax.plot(
    by_lead.index, by_lead["mean"], marker="o", markersize=3, color=role_color("rises")
)
ax.axhline(
    train["fare_rises"].mean(), color=role_color("neutral"), linestyle="--", linewidth=1
)
ax.text(
    by_lead.index.max(),
    train["fare_rises"].mean() + 0.02,
    "training base rate",
    ha="right",
    fontsize=8,
)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Share of trips whose fare rose",
    title="Fare rises by lead time (training rows)",
    ylim=(0, 1),
)
plt.show()
print(
    f"Smallest group: {by_lead['size'].min()} trips; largest: {by_lead['size'].max()}"
)

# %% [markdown]
# Lead time matters a great deal. About 83% of fares looked up 8 days before
# departure were higher a week later, against roughly a quarter of those
# looked up 50 days out. The decline is not smooth: the rate sits on
# plateaus (about 0.75 up to 12 days, 0.62 to 19 days, 0.45 to 27 days, 0.3
# beyond) with drops between them. Steps like these would fit fare rules
# tied to advance-purchase deadlines, but this dataset records prices, not
# fare rules, so that explanation is not established here.
#
# Two consequences for the model. Lead time alone already separates trips
# quite well, so part of any score will simply be "how far away is the
# flight". And a staircase is not a straight line in log-odds, which is the
# only shape logistic regression can give a single feature.
#
# ### 3.3 Does the recent price history say anything?

# %%
# Rise rate in ten equal-count bands of two features that describe where
# today's fare sits: against last week, and against today's typical ticket.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, column, label in [
    (axes[0], "fare_change_7d", "Change in cheapest fare over the past 7 days (%)"),
    (axes[1], "fare_spread", "Median fare above cheapest fare (%)"),
]:
    bands = pd.qcut(train[column], 10, duplicates="drop")
    rate = train.groupby(bands, observed=True)["fare_rises"].mean()
    centers = train.groupby(bands, observed=True)[column].median() * 100
    ax.plot(centers, rate, marker="o", color=role_color("rises"))
    ax.axhline(
        train["fare_rises"].mean(),
        color=role_color("neutral"),
        linestyle="--",
        linewidth=1,
    )
    ax.set(xlabel=f"{label}, band median", title=f"Rise rate by {column}", ylim=(0, 1))
axes[0].set_ylabel("Share of trips whose fare rose")
plt.show()

# %% [markdown]
# *Left.* Fares that dropped about 30% over the past week were the most
# likely to rise in the next one (0.64), fares that had not moved were the
# least likely (0.37), and fares that had already risen sat in between
# (0.45 to 0.51). The relationship is V-shaped: a big recent move in either
# direction goes with a higher chance of a rise than no move at all. A
# linear term in log-odds can only tilt one way, so logistic regression will
# capture the left arm or the right arm, not both.
#
# *Right.* When the typical ticket costs much more than the cheapest one,
# a rise is somewhat more likely (about 0.5 above a 130% spread, about 0.4
# below 60%). The effect is modest.
#
# These are one-feature-at-a-time views. They do not account for lead time,
# which is related to both features.
#
# ### 3.4 Is the rise rate stable over the training months?

# %%
# The model will be used on months after the ones it was trained on, so it
# matters whether the thing it predicts is stable in time.
by_month = train.groupby(train["searchDate"].dt.strftime("%Y-%m")).agg(
    trips=("fare_rises", "size"),
    rise_rate=("fare_rises", "mean"),
    mean_fare_today=("min_fare", "mean"),
    mean_days_to_departure=("days_to_departure", "mean"),
)
by_month

# %% [markdown]
# The rise rate is **not stable** even inside the training period. It falls
# from 0.58 in late April to 0.41 in July, while the average cheapest fare
# drops from \$198 in May to \$150 in July. The mix of trips changes too: the
# July rows are searched further ahead on average (30 days against 24 to 26
# earlier), and section 3.2 showed that longer lead times rise less often,
# so part of the decline is composition. The table cannot separate that from
# a change in the market itself.
#
# Either way this is a warning. A model fitted to these months learns one
# overall level of "how often fares rise", and that level was moving while
# the data was being collected. Section 5 measures the level in the
# validation and test periods, and section 8 measures what the movement
# does to the model.

# %% [markdown]
# ## 4. Method: logistic regression
#
# **Intuition.** Linear regression (notebook 01) outputs any real number. A
# probability has to stay between 0 and 1. Logistic regression keeps the
# weighted sum, but treats it as the **log-odds** of the event and squashes
# it into a probability.
#
# **Model.** For a trip with features $x \in \mathbb{R}^d$,
#
# $$z = w^\top x + b, \qquad
#   p = P(\text{fare rises} \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}} .$$
#
# $\sigma$ is the **sigmoid**. Inverting it shows what $z$ means:
#
# $$z = \log\frac{p}{1 - p},$$
#
# the logarithm of the odds. So each weight $w_j$ is the change in log-odds
# when feature $j$ goes up by one unit with the others fixed, and $e^{w_j}$
# is the factor by which the **odds** are multiplied (the *odds ratio*).
#
# **Objective.** With labels $y_i \in \{0, 1\}$, the likelihood of the
# training labels is $\prod_i p_i^{y_i}(1 - p_i)^{1 - y_i}$. Taking the
# negative log, averaging, and adding an L2 penalty gives what the package
# minimizes:
#
# $$J(w, b) = \frac{1}{n}\sum_{i=1}^{n}
#   \bigl[\log(1 + e^{z_i}) - y_i z_i\bigr]
#   + \frac{\alpha}{2}\lVert w\rVert_2^2 .$$
#
# The bracket is the **log-loss** $-[y_i\log p_i + (1 - y_i)\log(1 - p_i)]$
# rewritten in terms of $z_i$. It punishes confident mistakes heavily:
# predicting $p = 0.01$ for a fare that rises costs $\log 100 \approx 4.6$,
# while $p = 0.5$ costs $\log 2 \approx 0.69$.
#
# **Regularization.** $\alpha > 0$ shrinks the weights toward zero, which
# limits how extreme the probabilities can get and makes the minimizer
# unique. The intercept $b$ is not penalized, so the model can always match
# the overall rise rate.
#
# **Gradient.** Using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, the
# derivatives collapse to "prediction minus label":
#
# $$\nabla_w J = \frac{1}{n} X^\top (p - y) + \alpha w, \qquad
#   \frac{\partial J}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i) .$$
#
# **Optimizer.** There is no closed-form solution, so the package uses
# full-batch **gradient descent** from $w = 0, b = 0$:
#
# $$w \leftarrow w - \eta\,\nabla_w J, \qquad
#   b \leftarrow b - \eta\,\frac{\partial J}{\partial b},$$
#
# stopping when one step improves $J$ by less than `tol`, or after
# `max_iter` steps. $J$ is convex, so there are no bad local minima; for a
# small enough step size $\eta$ the loss decreases at every step.
#
# **Numerical care.** $e^{z}$ overflows for large $z$. The package evaluates
# $\log(1 + e^{z})$ with `numpy.logaddexp(0, z)` and the sigmoid in a form
# that only exponentiates non-positive numbers.
#
# **Fitted quantities:** `coef_` ($w$), `intercept_` ($b$), `loss_history_`
# ($J$ before every step). **Hyperparameters:** `alpha`, `learning_rate`
# ($\eta$), `max_iter`, `tol`.
#
# **Assumptions worth checking.** The log-odds are linear and additive in
# the features; rows are independent; and the relationship between features
# and outcome is the same in the months where the model is used as in the
# months where it was trained. Section 3 already casts doubt on the last
# one, and section 8 measures the damage.
#
# **From probability to decision.** The traveler books now when
# $p \ge t$ and waits when $p < t$. The threshold $t$ is not 0.5 by default:
# it is chosen on validation data to maximize dollars saved, because a
# wrong "wait" and a wrong "book now" do not cost the same.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Split rule.** Searches up to 2022-07-24 are training data, searches from
# 2022-08-01 to 2022-08-24 are validation data, and searches from 2022-09-01
# to 2022-09-28 are test data. The split is **chronological** because that is
# how the model would be used: trained on the past, applied to later
# searches. A random split would also place the same trip's Monday search in
# training and its Tuesday search in test, two rows with nearly identical
# features and overlapping outcomes.
#
# **Why the seven-day gaps.** A label looks seven days ahead. A training row
# from July 24 is labeled with the fare on July 31. Without a gap, training
# labels would be computed from fares inside the validation period. The gaps
# keep every training label strictly before the first validation search, and
# every validation label before the first test search.
#
# **Roles.** Training rows fit the preprocessing statistics and the model.
# Validation rows choose `alpha` and the decision threshold. Test rows are
# scored with those choices frozen in section 7. Section 8 uses September
# outcomes for retrospective diagnostics only. A trip can recur across
# periods, so this estimates performance on future searches, including
# familiar trips. We resample whole trips to keep their searches together.
#
# **Preprocessing**, fitted on training rows only:
#
# - Numeric features are standardized with training means and standard
#   deviations. Gradient descent needs this: with fares in the hundreds and
#   shares below one, a single step size cannot suit every weight. It also
#   makes weights comparable (each is "per one standard deviation").
# - `is_weekend_flight` is already 0/1 and is passed through unchanged, so
#   its weight reads as the effect of a weekend flight.
# - The two airport columns are one-hot encoded. The most frequent airport
#   in each column is the reference level and gets no indicator, which
#   avoids exact collinearity with the intercept.
# - `distance_miles` is missing for some rows; the loader fills it with the
#   training median of the same route.

# %%
FLAGS = ["is_weekend_flight"]
NUMERIC = [name for name in WAIT_NUMERIC_FEATURES if name not in FLAGS]

# Scaling statistics and category lists come from TRAIN ONLY and are then
# reused unchanged on validation and test rows.
prep = TabularPreprocessor(
    numeric=NUMERIC,
    passthrough=FLAGS,
    categorical=WAIT_CATEGORICAL_FEATURES,
    drop_reference=True,
).fit(train)
X = {name: prep.transform(part) for name, part in PARTS.items()}
y = {name: part["fare_rises"].to_numpy() for name, part in PARTS.items()}
print(
    f"Design matrix: {X['train'].shape[0]:,} training rows x {X['train'].shape[1]} columns"
)
print(f"Reference airports (no indicator): {prep.reference_levels_}")

# Class balance and fare level of each split, measured rather than assumed.
split_summary = pd.DataFrame(
    {
        name: {
            "first search day": part["searchDate"].min().date(),
            "last search day": part["searchDate"].max().date(),
            "trips": len(part),
            "share rises": part["fare_rises"].mean(),
            "share unchanged": (part["fare_change"] == 0).mean(),
            "share falls": (part["fare_change"] < 0).mean(),
            "mean fare today (USD)": part["min_fare"].mean(),
            "mean fare in 7 days (USD)": part["future_min_fare"].mean(),
        }
        for name, part in PARTS.items()
    }
).T
split_summary

# %% [markdown]
# **The three periods differ.** Fares rose for 45.5% of training trips,
# 53.3% of validation trips and 57.6% of test trips, a shift of 12
# percentage points from training to test. Falls became rarer (34.3%, then
# 22.7%, then 17.1%). The cheapest fares were also about 30% lower in August
# and September (\$119 and \$122 on average) than in the training months
# (\$171), and the average rise over the following week was larger (\$15 and
# \$21 against \$6).
#
# This is what a chronological split is for: it exposes the model to the
# kind of change it would meet in use. It also sets expectations. The
# training base rate will be a poor constant prediction for the later
# periods, and waiting was a worse bet in the test month than in any earlier
# one, so there is less money for any wait rule to find.

# %% [markdown]
# ## 6. Models
#
# ### 6.1 Baselines
#
# - **Training base rate:** predict the same probability for every trip, the
#   share of training trips whose fare rose. Any model must beat its
#   log-loss and Brier score to have learned something about *which* trips
#   rise.
# - **Always book now** and **Always wait:** the two decision rules a
#   traveler can follow with no model at all. These are the bar for the
#   dollar outcome.
#
# **Metrics.**
#
# - *ROC AUC*: the probability that a trip whose fare rose gets a higher
#   score than one whose fare did not. It measures ranking only (0.5 is
#   random) and ignores whether the probabilities are the right size.
# - *Log-loss* and *Brier score* (mean squared error of the probability):
#   both reward probabilities that are the right size, lower is better.
# - *Accuracy at 0.5*: the share of trips classified correctly when
#   "rises" means $p \ge 0.5$.
# - *Mean saving versus booking now*: the dollars per trip a rule saves
#   relative to always booking today. This is the number the user cares
#   about.

# %%
base_rate = float(y["train"].mean())
print(f"Training base rate: {base_rate:.3f}")


def probability_metrics(
    y_true: np.ndarray, probability: np.ndarray
) -> dict[str, float]:
    """The four classification metrics reported throughout notebooks 03 to 05."""
    constant = np.ptp(probability) == 0  # a constant score ranks nothing
    return {
        "ROC AUC": 0.5 if constant else roc_auc_score(y_true, probability),
        "log-loss": log_loss(y_true, probability, labels=[0, 1]),
        "Brier": brier_score(y_true, probability, pos_label=1),
        "accuracy at 0.5": accuracy_score(y_true, (probability >= 0.5).astype(int)),
    }


# %% [markdown]
# ### 6.2 Watching gradient descent work

# %%
# Fit one model and keep the loss after every step. learning_rate=2.0 is
# large for gradient descent in general but safe here: the features are
# standardized, so the curvature of the loss is modest.
demo = LogisticRegression(alpha=1e-3, learning_rate=2.0, max_iter=600, tol=1e-7).fit(
    X["train"], y["train"]
)
slow = LogisticRegression(alpha=1e-3, learning_rate=0.2, max_iter=600, tol=1e-7).fit(
    X["train"], y["train"]
)

fig, ax = plt.subplots()
# loss_history_[0] is the loss at the starting point w = 0, where every trip
# gets p = 0.5 and J = log 2. Entry k is the loss after step k.
for model, color, name in [
    (slow, role_color("neutral"), "learning_rate = 0.2"),
    (demo, model_color("Logistic regression"), "learning_rate = 2.0"),
]:
    steps = np.arange(1, model.n_iter_ + 1)
    ax.plot(
        steps,
        model.loss_history_[1:],
        color=color,
        label=f"{name} ({model.n_iter_} steps)",
    )
ax.axhline(np.log(2), color=role_color("reference"), linestyle=":", linewidth=1)
ax.text(
    600,
    np.log(2) - 0.003,
    "starting value log 2 (every trip at p = 0.5)",
    ha="right",
    va="top",
    fontsize=8,
)
ax.set(
    xlabel="Gradient-descent step (log scale)",
    ylabel="Training objective J after the step",
    title="Loss curve of logistic regression (alpha = 0.001)",
    xscale="log",
)
ax.legend(loc="center right")
plt.show()

for name, model in [("learning_rate = 0.2", slow), ("learning_rate = 2.0", demo)]:
    print(
        f"{name}: steps = {model.n_iter_}, converged = {model.converged_}, "
        f"first loss = {model.loss_history_[0]:.4f}, final loss = {model.loss_history_[-1]:.5f}, "
        f"loss never increased = {bool(np.all(np.diff(model.loss_history_) <= 0))}"
    )

# %% [markdown]
# Both runs start at $\log 2 = 0.6931$, the loss of saying 0.5 for every
# trip, and the loss never increases in either. The larger step gets most of
# the way in about ten steps and meets the stopping tolerance after 552. The
# smaller step is still creeping down when it hits the 600-step limit, at a
# slightly higher loss (0.60843 against 0.60772). The whole descent covers
# less than 0.09 in log-loss: the features move the probability away from
# 0.5, but not far.
#
# **The step size has a ceiling.** Gradient descent is stable only when
# $\eta < 2 / (L + \alpha)$, where $L$ is the largest curvature of the data
# term. The penalty adds $\alpha$ to the curvature, so a step that is safe
# for a small $\alpha$ can be unstable for a large one. The next cell shows
# what happens past the ceiling.

# %%
# The same step size with a 1000 times larger penalty: each step multiplies
# the weights by about (1 - learning_rate * alpha) = -1 and they grow without
# bound. The package detects that the loss has risen above its starting
# value and raises, instead of returning a useless model.
try:
    LogisticRegression(alpha=1.0, learning_rate=2.0, max_iter=600).fit(
        X["train"], y["train"]
    )
except FloatingPointError as error:
    print(f"FloatingPointError: {error}")

# %% [markdown]
# ### 6.3 Choosing the penalty `alpha` on validation data

# %%
# Fit one model per penalty strength and score each on the validation rows.
# Selection rule, fixed before looking: take the LARGEST alpha whose
# validation log-loss is within 0.001 of the best one. Among models that are
# indistinguishable on validation data, this prefers the smaller weights.
ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]  # all stable at learning_rate = 2.0
TOLERANCE = 0.001
fits, alpha_rows = {}, []
for alpha in ALPHAS:
    model = LogisticRegression(
        alpha=alpha, learning_rate=2.0, max_iter=600, tol=1e-7
    ).fit(X["train"], y["train"])
    fits[alpha] = model
    p_train = model.predict_proba(X["train"])[:, 1]
    p_valid = model.predict_proba(X["valid"])[:, 1]
    alpha_rows.append(
        {
            "alpha": alpha,
            "steps": model.n_iter_,
            "converged": model.converged_,
            "weight norm": float(np.linalg.norm(model.coef_)),
            "train log-loss": log_loss(y["train"], p_train),
            "valid log-loss": log_loss(y["valid"], p_valid),
            "valid ROC AUC": roc_auc_score(y["valid"], p_valid),
        }
    )
alpha_table = pd.DataFrame(alpha_rows).set_index("alpha")
best_valid = alpha_table["valid log-loss"].min()
chosen_alpha = float(
    alpha_table.index[alpha_table["valid log-loss"] <= best_valid + TOLERANCE].max()
)
print(f"Best validation log-loss: {best_valid:.5f}. Chosen alpha: {chosen_alpha}")
with pd.option_context("display.float_format", "{:.5f}".format):
    display(alpha_table)

# %% [markdown]
# The penalty barely matters for prediction. Validation log-loss is 0.6081
# to 0.6084 for every `alpha` up to 0.001 and validation AUC stays between
# 0.7455 and 0.7472 across the whole grid. Only `alpha = 0.1` is clearly
# worse (0.630): there the weights are shrunk to a third of their
# unpenalized size and the model is too timid. With 40,000 rows and 44
# columns there is little overfitting for a penalty to cure, which the
# near-identical training and validation losses confirm.
#
# The pre-stated rule picks `alpha = 0.001`. Its validation log-loss is
# 0.0003 above the best, far inside the 0.001 tolerance, and it is the only
# one of the three near-tied models whose gradient descent met the stopping
# tolerance within 600 steps. The two smaller penalties were still moving
# when they hit the limit.

# %%
final = fits[chosen_alpha]
probability = {name: final.predict_proba(X[name])[:, 1] for name in PARTS}
constant = {name: np.full(len(y[name]), base_rate) for name in PARTS}

valid_metrics = pd.DataFrame(
    {
        "Baseline: training base rate": probability_metrics(
            y["valid"], constant["valid"]
        ),
        "Logistic regression": probability_metrics(y["valid"], probability["valid"]),
    }
).T
valid_metrics

# %% [markdown]
# On the validation searches the model ranks trips well above chance (AUC
# 0.746) and cuts log-loss from 0.703 to 0.608 and the Brier score from
# 0.255 to 0.209. Note that the baseline's log-loss of 0.703 is *worse*
# than the 0.693 of always saying 0.5: the training base rate (0.455) sits
# on the wrong side of one half for a period in which 53% of fares rose.
# Its accuracy of 0.467 is below one half for the same reason.
#
# ### 6.4 Choosing the decision threshold on validation data

# %%
# For each threshold t, the rule is: book now if p >= t, wait if p < t.
# t = 0 always books; t = 1 always waits (no probability reaches 1).
THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)


def saving_curve(part: pd.DataFrame, rise_probability: np.ndarray) -> pd.DataFrame:
    """Dollar outcome of the threshold rule at every threshold in the grid."""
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
    """Threshold with the largest mean saving (lowest such threshold on ties)."""
    return float(curve["saving"].idxmax())


valid_curve = saving_curve(valid, probability["valid"])
chosen_threshold = choose_threshold(valid_curve)
# The constant baseline goes through the same procedure, for a like-for-like row.
baseline_threshold = choose_threshold(saving_curve(valid, constant["valid"]))

fig, ax = plt.subplots()
ax.axhline(0, color="black", linewidth=0.8)
ax.plot(
    valid_curve.index, valid_curve["saving"], color=model_color("Logistic regression")
)
ax.axvline(chosen_threshold, color=role_color("valid"), linestyle="--", linewidth=1.2)
ax.annotate(
    f"chosen t = {chosen_threshold:.2f}\n${valid_curve.loc[chosen_threshold, 'saving']:+.2f} per trip",
    xy=(chosen_threshold, valid_curve.loc[chosen_threshold, "saving"]),
    xytext=(0.08, -6.0),
    arrowprops={"arrowstyle": "->", "color": "black"},
    fontsize=9,
)
ax.text(0.01, -1.0, "always book now", fontsize=8, va="top")
ax.text(
    0.99, valid_curve["saving"].iloc[-1] + 0.6, "always wait", fontsize=8, ha="right"
)
ax.set(
    xlabel="Threshold t (wait when predicted probability of a rise is below t)",
    ylabel="Mean saving vs booking now (USD per trip)",
    title="Validation searches: dollars saved by threshold",
)
plt.show()

print(
    f"Chosen threshold: {chosen_threshold:.2f} (baseline procedure gives {baseline_threshold:.2f})"
)
valid_policies = compare_booking_policies(
    valid["min_fare"],
    valid["future_min_fare"],
    {
        "Baseline: training base rate": threshold_policy(
            constant["valid"], baseline_threshold
        ),
        "Logistic regression": threshold_policy(probability["valid"], chosen_threshold),
    },
)
valid_policies

# %% [markdown]
# The curve is lopsided. Thresholds from 0 up to about 0.47 give a small
# positive saving, and beyond that the saving collapses toward the -\$15.30
# of always waiting. Waiting too often is expensive; waiting too rarely
# costs almost nothing, because it is the same as booking.
#
# The best validation threshold is **0.38**: wait only when the model puts
# the chance of a rise below 38%. That rule waits on 28.4% of validation
# trips and saves **\$0.70 per trip** against always booking now. Two
# cautions before testing it:
#
# - The gain is small. Perfect foresight would save \$5.21 per trip, so the
#   rule captures about 13% of what is available, and among the trips it
#   told to wait the fare actually fell for only 33.7%.
# - The peak is flat and the threshold was picked as the maximum of a noisy
#   curve, so the validation saving is an optimistic estimate of what the
#   rule will do on new data.
#
# The constant baseline assigns the same probability to every trip, so its
# rule can only be "always book" or "always wait". The same procedure picks
# "always book" (threshold 0), which is why its dollar row equals the
# reference rule.
#
# ### 6.5 Reference check against scikit-learn
#
# **This cell is a reference comparison only.** No number reported elsewhere
# in the notebook comes from scikit-learn. It checks that the package's
# gradient descent reaches the same minimizer as a trusted solver.
# scikit-learn minimizes $\sum_i \text{loss}_i + \lVert w\rVert^2 / (2C)$, so
# the two objectives match when $C = 1 / (n\alpha)$.

# %%
# REFERENCE COMPARISON (scikit-learn). Not used for any reported result.
import warnings

from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)  # newer releases rename C
    reference = SklearnLogisticRegression(
        C=1.0 / (len(y["train"]) * chosen_alpha), tol=1e-10, max_iter=5000
    ).fit(X["train"], y["train"])

# The same model as `final`, but run much longer with a far stricter tolerance.
long_run = LogisticRegression(
    alpha=chosen_alpha, learning_rate=2.0, max_iter=3000, tol=1e-12
).fit(X["train"], y["train"])

reference_probability = reference.predict_proba(X["valid"])[:, 1]
check_rows = {}
for name, model in [
    (f"Reported model ({final.n_iter_} steps)", final),
    (f"Long run ({long_run.n_iter_} steps)", long_run),
]:
    check_rows[name] = {
        "max |coefficient difference|": float(
            np.abs(model.coef_ - reference.coef_).max()
        ),
        "|intercept difference|": float(
            abs(model.intercept_[0] - reference.intercept_[0])
        ),
        "max |probability difference| (valid)": float(
            np.abs(model.predict_proba(X["valid"])[:, 1] - reference_probability).max()
        ),
        "objective J": float(model.loss_history_[-1]),
    }
with pd.option_context("display.float_format", "{:.6f}".format):
    display(pd.DataFrame(check_rows).T)

fig, ax = plt.subplots(figsize=(4.8, 4.6))
span = [float(reference.coef_.min()) - 0.05, float(reference.coef_.max()) + 0.05]
ax.plot(span, span, color=role_color("reference"), linestyle="--", label="Equal")
ax.scatter(
    reference.coef_[0],
    final.coef_[0],
    s=22,
    color=model_color("Logistic regression"),
    label=f"Reported model ({final.n_iter_} steps)",
)
ax.scatter(
    reference.coef_[0],
    long_run.coef_[0],
    s=22,
    facecolors="none",
    edgecolors="black",
    label=f"Long run ({long_run.n_iter_} steps)",
)
ax.set(
    xlabel="scikit-learn coefficient",
    ylabel="backburner coefficient",
    title="Reference check: coefficients",
)
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# Run long enough (2,183 steps), the package's gradient descent lands on
# scikit-learn's solution: coefficients agree to 0.0001 and validation
# probabilities to 0.00003. The implementation minimizes the objective it
# claims to.
#
# The **reported** model stopped earlier, after 552 steps, when one step
# improved the loss by less than `tol = 1e-7`. Its objective is only
# 0.000014 above the long run's, but some coefficients are still up to
# 0.035 from their final values (the filled points just below the diagonal),
# and validation probabilities differ by at most 0.009. This is a real
# property of plain gradient descent: the loss flattens long before the
# weights along weakly determined directions stop moving. It is too small
# to change any conclusion below, but it means the coefficients in section
# 7.3 are accurate to about two decimal places, not four.

# %% [markdown]
# ## 7. Evaluation
#
# The model, `alpha` and the threshold are now fixed. The test searches
# (September 2022) are used here for the first time.

# %%
test_metrics = pd.DataFrame(
    {
        "Baseline: training base rate": probability_metrics(
            y["test"], constant["test"]
        ),
        "Logistic regression": probability_metrics(y["test"], probability["test"]),
    }
).T
test_metrics

# %%
# Dollar outcome of each rule on the test searches, thresholds frozen.
wait_test = {
    "Baseline: training base rate": threshold_policy(
        constant["test"], baseline_threshold
    ),
    "Logistic regression": threshold_policy(probability["test"], chosen_threshold),
}
test_policies = compare_booking_policies(
    test["min_fare"], test["future_min_fare"], wait_test
)
test_policies

# %%
# Uncertainty. The same trip (route and flight day) appears on several
# search days, and those rows share most of their outcome, so whole trips are
# resampled (cluster bootstrap) instead of single rows.
trip_id = (
    test["startingAirport"]
    + test["destinationAirport"]
    + test["flightDate"].astype(str)
).to_numpy()
print(f"Test rows: {len(test):,}; distinct trips: {len(np.unique(trip_id)):,}")


def mean_saving(current_fare: np.ndarray, future_and_wait: np.ndarray) -> float:
    """Mean saving vs booking now; columns are (future fare, wait decision)."""
    return evaluate_booking_policy(
        current_fare, future_and_wait[:, 0], future_and_wait[:, 1].astype(bool)
    ).mean_saving_vs_book_now


model_wait = wait_test["Logistic regression"]
auc_interval = bootstrap_metric(
    roc_auc_score,
    y["test"],
    probability["test"],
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
saving_interval = saving_by_rule["Logistic regression"]
print(f"Test ROC AUC:                        {auc_interval}")
print(f"Test mean saving vs book now (USD):  {saving_interval}")

# %% [markdown]
# **As a classifier, the model holds up.** Test ROC AUC is 0.762 (95%
# interval 0.754 to 0.769), slightly higher than on validation. Log-loss is
# 0.601 against 0.711 for the training base rate, the Brier score 0.206
# against 0.259, and accuracy at 0.5 is 0.698 against 0.424.
#
# **As a booking rule, it does not beat booking now.** With the threshold
# frozen at 0.38, the rule waits on 24.5% of test trips and the traveler
# pays \$122.51 on average, against \$122.41 for always booking today. That
# is a *loss* of \$0.10 per trip, with a 95% interval from -\$0.27 to
# +\$0.09. The interval includes zero, so the fair summary is that the rule
# is indistinguishable from "always book now" on the test month, and the
# \$0.70 it saved on validation did not carry over.
#
# For scale: always waiting costs \$21.50 per trip, and perfect foresight
# would save \$3.54. The model avoids the expensive mistake but finds none
# of the available saving.
#
# The intervals come from resampling whole trips (8,747 distinct trips
# behind the 15,000 rows). They describe sampling variation within
# September 2022 only, not how the rule would do in another month.
#
# ### 7.1 How well does the score separate the two outcomes?

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
fpr, tpr, _ = roc_curve(y["test"], probability["test"])
axes[0].plot(
    fpr,
    tpr,
    color=model_color("Logistic regression"),
    label=f"Logistic regression (AUC {test_metrics.loc['Logistic regression', 'ROC AUC']:.3f})",
)
axes[0].plot(
    [0, 1],
    [0, 1],
    color=model_color("Baseline"),
    linestyle="--",
    label="Constant score (AUC 0.500)",
)
axes[0].set(
    xlabel="False positive rate",
    ylabel="True positive rate",
    title="ROC curve (test searches)",
    xlim=(0, 1),
    ylim=(0, 1),
)
axes[0].legend(loc="lower right")

bins = np.linspace(0, 1, 41)
axes[1].hist(
    probability["test"][y["test"] == 0],
    bins=bins,
    alpha=0.75,
    color=role_color("not_rises"),
    label="Fare stayed or fell",
)
axes[1].hist(
    probability["test"][y["test"] == 1],
    bins=bins,
    alpha=0.75,
    color=role_color("rises"),
    label="Fare rose",
)
axes[1].axvline(
    chosen_threshold,
    color="black",
    linestyle="--",
    linewidth=1.2,
    label=f"Threshold t = {chosen_threshold:.2f}",
)
axes[1].set(
    xlabel="Predicted probability of a rise",
    ylabel="Test trips",
    title="Predicted probabilities by outcome",
    xlim=(0, 1),
)
axes[1].set_ylim(top=axes[1].get_ylim()[1] * 1.3)  # headroom for the legend
axes[1].legend(loc="upper right")
plt.show()

# %%
# Confusion matrix at the chosen threshold. "Predicted rise" means p >= t,
# which is the "book now" advice.
predicted_rise = (probability["test"] >= chosen_threshold).astype(int)
matrix = confusion_matrix(y["test"], predicted_rise, labels=[0, 1])
confusion = pd.DataFrame(
    matrix,
    index=["actual: stayed or fell", "actual: rose"],
    columns=[
        f"advice: wait (p < {chosen_threshold:.2f})",
        f"advice: book now (p >= {chosen_threshold:.2f})",
    ],
)
waited = predicted_rise == 0
move = (test["future_min_fare"] - test["min_fare"]).to_numpy()
print(f"Trips told to wait: {waited.sum():,} of {len(test):,} ({waited.mean():.1%})")
print(
    f"  fare fell for {np.mean(move[waited] < 0):.1%}, was unchanged for {np.mean(move[waited] == 0):.1%}, rose for {np.mean(move[waited] > 0):.1%}"
)
print(
    f"  mean move when it fell: ${move[waited][move[waited] < 0].mean():.2f}; when it rose: ${move[waited][move[waited] > 0].mean():+.2f}"
)
confusion

# %% [markdown]
# The two histograms are shifted apart but overlap heavily: most trips get a
# probability between 0.3 and 0.7 whichever way the fare went. That is what
# an AUC of 0.76 looks like, a useful tilt and no clean separation.
#
# The confusion matrix shows why the tilt did not turn into money. Of the
# 3,681 trips told to wait, the fare rose for 1,037 (28.2%), fell for 27.1%
# and did not move for 44.7%. Rises and falls were almost equally common
# among them and almost the same size (+\$23.81 and -\$23.30), so the wins
# and losses cancel to within a dime per trip. Nearly half of the "wait"
# advice landed on trips where waiting made no difference at all.
#
# The advice to book was right more often: the fare rose for 7,601 of the
# 11,319 trips told to book (67%). But booking is also what the traveler
# would have done without a model.
#
# ### 7.2 Are the probabilities the right size?

# %%
# Calibration: within each band of predicted probability, how often did the
# fare actually rise? Ten equal-count bands per split.
fig, ax = plt.subplots(figsize=(5.4, 5))
ax.plot(
    [0, 1],
    [0, 1],
    color=role_color("reference"),
    linestyle="--",
    label="Perfectly calibrated",
)
calibration_rows = {}
for name, marker in [("train", "o"), ("valid", "s"), ("test", "^")]:
    observed, predicted = calibration_curve(
        y[name], probability[name], n_bins=10, strategy="quantile"
    )
    ax.plot(
        predicted,
        observed,
        marker=marker,
        markersize=4,
        color=role_color(name),
        label=name,
    )
    calibration_rows[name] = {
        "mean predicted probability": probability[name].mean(),
        "observed rise rate": y[name].mean(),
        "gap (observed - predicted)": y[name].mean() - probability[name].mean(),
    }
ax.set(
    xlabel="Mean predicted probability in band",
    ylabel="Observed share of rises in band",
    title="Calibration by split",
    xlim=(0, 1),
    ylim=(0, 1),
)
ax.legend(loc="upper left")
plt.show()
pd.DataFrame(calibration_rows).T

# %% [markdown]
# Two different calibration problems are visible.
#
# - **Shape, already on training data.** The training curve matches the
#   observed rate on average (0.455 both), as the unpenalized intercept
#   guarantees, but it is S-shaped around the diagonal: where the model says
#   about 0.43 the fare rose 33% of the time, and where it says 0.67 it rose
#   74% of the time. A model that is linear in log-odds cannot follow the
#   staircase in lead time from section 3.2, so it is too high in the middle
#   and too low at the top.
# - **Level, after the training period.** The validation and test curves
#   sit above the training curve over most of the range. On average the
#   model predicts 0.486 on validation where 0.533 was observed, and 0.501
#   on test where 0.576 was observed, a shortfall of 7.5 percentage points.
#   In the top test bands it says 0.68 to 0.76 and the fare rose 85% to 90%
#   of the time.
#
# Below about 0.35 all three curves are close to the diagonal. That is the
# region where the wait decisions are made, which is one reason the damage
# to the dollar outcome is small in absolute terms.
#
# ### 7.3 What did the model learn?

# %%
# Odds ratios exp(w). For a standardized feature this is the factor applied
# to the odds of a rise when the feature goes up by one training standard
# deviation; for the weekend flag and the airport indicators it compares
# with a weekday flight or the reference airport.
odds_ratio = pd.Series(np.exp(final.coef_[0]), index=prep.feature_names_)
main = odds_ratio[[*NUMERIC, *FLAGS]].sort_values()

fig, ax = plt.subplots(figsize=(7, 4.4))
ax.barh(
    main.index, main.values - 1.0, left=1.0, color=model_color("Logistic regression")
)
ax.axvline(1.0, color="black", linewidth=0.8)
ax.set_xscale("log")
ticks = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]
ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
ax.minorticks_off()
ax.set(
    xlabel="Odds ratio per +1 standard deviation (log scale; 1 = no effect)",
    title="Odds ratios of the numeric features",
)
plt.show()

airports = odds_ratio.drop(index=main.index).sort_values()
print("Odds ratios, numeric features and weekend flag:")
print(main.round(3).to_string())
print(
    f"\nAirport indicators: {len(airports)} odds ratios between {airports.min():.2f} ({airports.idxmin()}) and {airports.max():.2f} ({airports.idxmax()})"
)
print(
    f"Intercept {final.intercept_[0]:+.3f} -> probability {1 / (1 + np.exp(-final.intercept_[0])):.3f} for an average weekday trip between the reference airports"
)

# %% [markdown]
# Reading the odds ratios:
#
# - **`days_to_departure` (0.43).** One standard deviation further from
#   departure (about 13 days) multiplies the odds of a rise by 0.43. This is
#   the strongest single effect and matches section 3.2.
# - **`min_fare` (0.51) and `median_fare` (1.48).** With the typical fare
#   held fixed, a higher cheapest fare lowers the odds of a rise; with the
#   cheapest fare held fixed, a higher typical fare raises them. These two
#   features and `fare_spread` are built from the same two prices, so their
#   weights share one effect between them and should be read together, not
#   one at a time.
# - **`fare_change_1d` (0.81) and `fare_change_7d` (0.89).** A fare that has
#   just gone up is less likely to go up again. For the 7-day change this is
#   the left arm of the V in section 3.3; the model has no way to express
#   the right arm.
# - Everything else is within about 8% of 1. The airport indicators range
#   from 0.67 to 1.39 relative to the reference airports.
#
# An odds ratio is not a change in probability. Odds of 1 (p = 0.5)
# multiplied by 0.43 give p = 0.30, but odds of 0.11 (p = 0.10) multiplied
# by 0.43 give p = 0.045. And these are associations in one summer of
# listed fares: they describe which trips rose, not what would happen if a
# traveler could change a feature.
#
# ### 7.4 Does it work equally well at every lead time?

# %%
# Break the test results down by how far away the flight is.
lead_bucket = pd.cut(
    test["days_to_departure"],
    [7, 14, 21, 35, 60],
    labels=["8-14 days", "15-21 days", "22-35 days", "36+ days"],
)
subgroup_rows = []
for bucket in lead_bucket.cat.categories:
    mask = (lead_bucket == bucket).to_numpy()
    part = test[mask]
    outcome_now = evaluate_booking_policy(
        part["min_fare"], part["future_min_fare"], model_wait[mask]
    )
    always_wait = evaluate_booking_policy(
        part["min_fare"], part["future_min_fare"], np.ones(mask.sum(), dtype=bool)
    )
    subgroup_rows.append(
        {
            "lead time": bucket,
            "trips": int(mask.sum()),
            "observed rise rate": y["test"][mask].mean(),
            "mean predicted": probability["test"][mask].mean(),
            "ROC AUC": roc_auc_score(y["test"][mask], probability["test"][mask]),
            "share told to wait": outcome_now.share_waiting,
            "saving vs book now (USD)": outcome_now.mean_saving_vs_book_now,
            "always-wait saving (USD)": always_wait.mean_saving_vs_book_now,
        }
    )
subgroups = pd.DataFrame(subgroup_rows).set_index("lead time")
subgroups

# %% [markdown]
# The breakdown changes the picture in three ways.
#
# - **Most of the ranking is lead time.** Within a lead-time bucket the AUC
#   is 0.60 to 0.66, well below the 0.762 measured across all trips. The
#   model is much better at telling a trip 10 days out from one 40 days out
#   than at telling apart two trips at the same distance from departure.
# - **Close to departure it underestimates badly but harmlessly.** For
#   trips 8 to 14 days out the fare rose 84% of the time and the model said
#   65% on average. It still tells almost everyone in the two nearest
#   buckets to book (2% to 4% wait), which is right: always waiting there
#   costs \$52 and \$28 per trip.
# - **The loss comes from far-out trips.** For flights 36 or more days away
#   the model tells 89% of travelers to wait and that advice loses \$1.08
#   per trip. Its probabilities are about right on average there (0.285
#   predicted, 0.276 observed), but a fare that rises 28% of the time is
#   still not worth waiting for when the rises cost as much as the falls
#   save. Only the 22 to 35 day bucket shows a gain (\$0.33 per trip).
#
# A threshold on the probability of a rise ignores the *size* of the move,
# and this table is where that shows.

# %% [markdown]
# ## 8. Limits and failure modes
#
# ### 8.1 The base rate moved after the training period

# %%
# Observed rise rate and mean predicted probability by search week, across
# all three periods. A model whose probabilities stay the right size would
# track the observed line.
weekly_parts = []
for name, part in PARTS.items():
    weekly_parts.append(
        pd.DataFrame(
            {
                "split": name,
                "week": part["searchDate"].dt.to_period("W").dt.start_time,
                "rose": y[name],
                "predicted": probability[name],
                "fare": part["min_fare"].to_numpy(),
            }
        )
    )
weekly = (
    pd.concat(weekly_parts)
    .groupby(["split", "week"])
    .agg(
        trips=("rose", "size"),
        observed=("rose", "mean"),
        predicted=("predicted", "mean"),
        mean_fare=("fare", "mean"),
    )
    .reset_index()
)
weekly = weekly[weekly["trips"] >= 200].sort_values(
    "week"
)  # drop partial weeks at period edges

fig, ax = plt.subplots(figsize=(8, 4.2))
for name in PARTS:
    rows = weekly[weekly["split"] == name]
    ax.plot(
        rows["week"],
        rows["observed"],
        marker="o",
        markersize=4,
        color=role_color("actual"),
        label="Observed share of rises" if name == "train" else None,
    )
    ax.plot(
        rows["week"],
        rows["predicted"],
        marker="s",
        markersize=4,
        color=role_color("predicted"),
        label="Mean predicted probability" if name == "train" else None,
    )
for name in ["valid", "test"]:
    start = PARTS[name]["searchDate"].min()
    ax.axvline(start - pd.Timedelta(days=4), color="black", linestyle=":", linewidth=1)
    ax.text(start - pd.Timedelta(days=3), 0.04, name, fontsize=9)
ax.text(PARTS["train"]["searchDate"].min(), 0.04, "train", fontsize=9)
ax.set(
    xlabel="Search week (2022)",
    ylabel="Share of trips",
    title="Observed rise rate vs mean prediction, by search week",
    ylim=(0, 1),
)
ax.legend(loc="upper left")
fig.autofmt_xdate()
plt.show()

period_drift = (
    weekly.groupby("split")
    .apply(
        lambda g: pd.Series(
            {
                "observed": np.average(g["observed"], weights=g["trips"]),
                "predicted": np.average(g["predicted"], weights=g["trips"]),
                "mean fare (USD)": np.average(g["mean_fare"], weights=g["trips"]),
            }
        ),
        include_groups=False,
    )
    .loc[list(PARTS)]
)
period_drift["gap"] = period_drift["observed"] - period_drift["predicted"]
period_drift

# %% [markdown]
# **Failure 1: the model's sense of "how often fares rise" is stuck in the
# training months.** Across the training weeks the two lines cross and
# average out (0.455 each), which is all the fit guarantees. The observed
# rate itself moves a lot from week to week, from 0.69 in late April to
# 0.39 in mid May. After training, the observed rate sits above the
# prediction in **every** validation and test week: by 4.8 points on
# average in August and 7.5 points in September, and by more than 10 points
# in the third September week.
#
# The model's weekly average barely moves (0.47 to 0.52 after training)
# because nothing in its features tells it what month it is or how the
# market as a whole is behaving. It reacts to the mix of trips, not to the
# level of the market. The features changed too: average fares were about
# \$50 lower after July than in training, so the model is also working
# outside the fare range it mostly saw.
#
# ### 8.2 How much would correcting the base rate help, and can the user do it?

# %%
# Diagnostic only: shift the intercept so the mean prediction matches the
# test period's own rise rate. That rate is not known when the advice is
# given (it needs fares from a week later), so this is NOT a usable model.
# It separates two sources of error: wrong level versus weak ranking.
logit = final.decision_function(X["test"])
low, high = -5.0, 5.0
for _ in range(60):  # bisection on the intercept shift
    shift = (low + high) / 2
    if (1 / (1 + np.exp(-(logit + shift)))).mean() < y["test"].mean():
        low = shift
    else:
        high = shift
recentered = 1 / (1 + np.exp(-(logit + shift)))
print(f"Intercept shift that matches the test rise rate: {shift:+.3f} log-odds")
pd.DataFrame(
    {
        "Baseline: training base rate": probability_metrics(
            y["test"], constant["test"]
        ),
        "Baseline: TEST base rate (not available in use)": probability_metrics(
            y["test"], np.full(len(y["test"]), y["test"].mean())
        ),
        "Logistic regression (as deployed)": probability_metrics(
            y["test"], probability["test"]
        ),
        "Logistic regression, intercept re-centered on test (diagnostic)": probability_metrics(
            y["test"], recentered
        ),
    }
).T

# %% [markdown]
# Moving the intercept by +0.336 log-odds, enough to match the September
# rise rate, lowers test log-loss from 0.601 to 0.588 and the Brier score
# from 0.206 to 0.201. AUC is 0.762 either way, because adding a constant to
# every score cannot change their order. So the level error accounts for
# about 0.013 of log-loss, and the rest of the gap to a perfect forecast is
# the weak separation seen in section 7.1.
#
# The corrected model is **not available to the user**: the September rise
# rate is only known once the fares a week later have been observed. What a
# deployed system could do is re-estimate the intercept every week from the
# most recent searches whose seven-day outcome is already known. That is
# not tested in this notebook.
#
# The second row is a reminder of how much the period matters by itself.
# Knowing nothing but the test month's own base rate would already give a
# log-loss of 0.682, against 0.711 for the training base rate.
#
# ### 8.3 What did changing months cost the threshold rule?
#
# A September optimum requires hindsight. It cannot set a usable
# threshold and does not replace the August choice in any reported model.

# %%
# The validation curve chose the threshold. The test curve is drawn here
# only to show how well that choice transferred; it was not used to choose.
test_curve = saving_curve(test, probability["test"])
test_best = choose_threshold(test_curve)

fig, ax = plt.subplots()
ax.axhline(0, color="black", linewidth=0.8)
ax.plot(
    valid_curve.index,
    valid_curve["saving"],
    color=role_color("valid"),
    label="Validation (August), used to choose t",
)
ax.plot(
    test_curve.index,
    test_curve["saving"],
    color=role_color("test"),
    label="Test (September), shown after the fact",
)
ax.axvline(chosen_threshold, color="black", linestyle="--", linewidth=1)
ax.set(
    xlabel="Threshold t (wait when predicted probability of a rise is below t)",
    ylabel="Mean saving vs booking now (USD per trip)",
    title="Threshold curves: validation vs test",
    xlim=(0, 0.6),
    ylim=(-3, 1.5),
)
ax.legend(loc="lower left")
plt.show()

oracle_test = test_policies.loc["Perfect foresight", "mean_saving_vs_book_now"]
print(
    f"Chosen on validation: t = {chosen_threshold:.2f} -> validation ${valid_curve.loc[chosen_threshold, 'saving']:+.3f}, test ${test_curve.loc[chosen_threshold, 'saving']:+.3f} per trip"
)
print(
    f"Best possible on test in hindsight: t = {test_best:.2f} -> ${test_curve.loc[test_best, 'saving']:+.3f} per trip"
)
print(
    f"Perfect foresight on test: ${oracle_test:+.3f} per trip; the frozen rule captures {test_curve.loc[chosen_threshold, 'saving'] / oracle_test:.1%} of it"
)
print(
    f"Mean test fare today: ${test['min_fare'].mean():.2f}, so the frozen rule's saving is {test_curve.loc[chosen_threshold, 'saving'] / test['min_fare'].mean():.2%} of the fare"
)

# %% [markdown]
# **Failure 2: the decision rule did not transfer.** The test curve lies
# below the validation curve at every threshold and peaks earlier. At the
# frozen threshold of 0.38 it has just crossed below zero (-\$0.10 per
# trip), where validation showed its maximum (+\$0.70). Even the best
# threshold chosen with hindsight on the test month, 0.30, would have saved
# only \$0.24 per trip, 0.2% of a \$122 fare and about 7% of what perfect
# foresight would save.
#
# This is consistent with failure 1. In September a trip scored below 0.38
# was more likely to rise than a trip with the same score in August, so the
# same threshold let through more losing waits. A threshold tuned on one
# month is a statement about that month's base rate as much as about the
# model.
#
# **Other limits, not measured here.**
#
# - *One-step decision.* The rule waits exactly seven days. Checking the
#   fare daily and booking on a dip is a different policy, and these numbers
#   say nothing about it.
# - *Size of the move.* The model predicts whether the fare rises, not by
#   how much, and section 7.4 showed that the size is what decided the
#   dollar outcome for far-out trips.
# - *Selection.* Only trips that stayed listed for two weeks have labels.
#   A flight that sold out or was withdrawn within the week is absent, and
#   for the traveler that is the worst outcome of waiting.
# - *One summer, one seller.* All fares are Expedia listings from April to
#   October 2022, between 16 large US airports.

# %% [markdown]
# ## 9. What this lets the user decide
#
# **The question was:** will the cheapest fare for my trip be higher in
# seven days, and should I therefore book now or wait?
#
# **What the results support.**
#
# - Logistic regression ranks trips by their chance of a rise clearly better
#   than chance on a later month (test ROC AUC 0.762, 95% interval 0.754 to
#   0.769), and improves log-loss and the Brier score over a constant
#   prediction. Most of that ranking is lead time: closer to departure,
#   fares rise more often.
# - "Always wait" is a bad rule in this data. It cost \$21.50 per trip on
#   the test month.
# - **The model did not establish a saving over immediate booking.**
#   Its threshold rule saved \$0.70 per trip on the
#   validation month and lost \$0.10 per trip on the test month (95% interval
#   -\$0.27 to +\$0.09). That interval includes zero.
#
# **What they do not support.**
#
# - Using the model's probabilities at face value. They ran 7.5 percentage
#   points low in the test month, because the share of rising fares moved
#   from 45.5% in training to 57.6%.
# - Any claim about savings from waiting. A good classification score did
#   not become money, because the trips the model told to wait rose and fell
#   about equally often and by about the same amount.
# - Conclusions beyond one-way fares between 16 US airports in the summer of
#   2022, for trips at least eight days out that stayed listed.
#
# **What to try next.**
#
# - Notebook 04 (trees and ensembles) and notebook 05 (a neural network) can
#   represent the staircase in lead time and the V-shape in recent fare
#   changes that a linear log-odds model cannot. They use the same rows and
#   the same scoring, so their dollar outcome is directly comparable with
#   the \$0.10 loss here.
# - Predict the expected change in dollars instead of the chance of a rise,
#   so the decision can weigh the size of the move.
# - Re-estimate the intercept each week from the latest searches with known
#   outcomes, to follow the base rate.

# %%
# Save the headline test numbers for the project-level comparison. The same
# keys are written by notebooks 04 and 05.
NOTEBOOK = "03_fare_rise_logistic_regression"


def record(
    model: str,
    metrics: dict[str, float] | None,
    threshold: float | None,
    policy_row: pd.Series,
) -> dict[str, object]:
    """One flat result row; None marks a field that does not apply."""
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
        test_metrics.loc["Baseline: training base rate"].to_dict(),
        baseline_threshold,
        test_policies.loc["Baseline: training base rate"],
    ),
    record(
        "Logistic regression",
        test_metrics.loc["Logistic regression"].to_dict(),
        chosen_threshold,
        test_policies.loc["Logistic regression"],
    ),
]
path = save_records("03_wait_models", records)
print(f"Wrote {path.name}")
pd.DataFrame(records).drop(columns="notebook")
