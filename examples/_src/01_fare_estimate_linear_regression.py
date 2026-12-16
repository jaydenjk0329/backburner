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
# # 01 · What should this flight cost?
#
# **Method:** linear regression (ordinary and ridge least squares), from
# `backburner.linear_models.LinearRegression`.
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. This notebook builds the first piece: a reference price for a
# flight ticket. Notebook 02 asks whether nonlinear models price tickets
# better, and notebooks 03 to 05 ask the follow-up question of whether the
# price is about to go up.

# %% [markdown]
# ## 1. The question
#
# A student has a trip in mind and a search page full of tickets. Before
# deciding whether to book, they want to know one thing about the ticket in
# front of them: **is this price normal for a ticket like this?**
#
# - **User:** a traveler comparing one-way US domestic tickets.
# - **Decision supported:** whether a listed fare is unusually high or low for
#   its route, airline, lead time and itinerary shape, so that an outlier gets
#   a second look.
# - **What a useful answer looks like:** a fare estimate in dollars with an
#   honest error band. If the typical error is larger than the gaps the user
#   cares about, the estimate cannot support the decision, and the notebook
#   must say so.
# - **What this notebook does not answer:** whether the fare will change. A
#   ticket can be fairly priced today and still cost more next week. That is
#   notebook 03.

# %%
# %matplotlib inline
# Standard scientific stack for tables and plots.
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
from backburner.linear_models import LinearRegression
from backburner.metrics import (
    bootstrap_metric,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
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
# daily from 2022-04-16 to 2022-10-05, about 82 million rows.
#
# **What one row is.** One ticket (an *itinerary*: a specific sequence of
# flights on a specific day) as it was listed on one search day. The same
# itinerary appears again on later search days, often at a different price.
#
# **The sample used here.** `scripts/build_flight_tables.py` keeps the
# itineraries whose identifier starts with `00`, a deterministic 1-in-256
# sample of itineraries with all of their search-day rows. `data/README.md`
# documents the build and the dataset's limits.
#
# **Target.** `totalFare`: the listed price in US dollars, taxes and fees
# included.
#
# **Ticket features**, all visible on the search page before buying:
#
# | Feature | Meaning |
# | --- | --- |
# | `days_to_departure` | Flight date minus search date |
# | `distance_miles` | Total distance flown |
# | `duration_minutes` | Total travel time including layovers |
# | `n_segments` | Number of flights in the itinerary (1 = nonstop) |
# | `seatsRemaining` | Seats Expedia reported as left at this fare |
# | `departure_hour` | Local hour of the first departure |
# | `is_basic_economy` | 1 for a basic-economy fare |
# | `is_weekend_flight` | 1 if the flight is on Saturday or Sunday |
# | `first_airline` | Carrier of the first flight (categorical) |
# | `startingAirport`, `destinationAirport` | Route endpoints (categorical) |
#
# **Market-context features**, from the full dataset rather than the sample:
#
# | Feature | Meaning |
# | --- | --- |
# | `market_median_fare` | Median fare of all tickets for the same route and flight date on the most recent **earlier** search day (at most 7 days back) |
# | `market_min_fare` | Cheapest fare for the same trip on that earlier day |
#
# These describe what the trip cost recently. They come from an earlier day
# on purpose: the same-day median would be computed from tickets that include
# the one being priced.
#
# **Deliberately excluded.** `baseFare` is the same price before taxes. Using
# it would let the model read the answer, so the loader drops it.

# %%
# The loader applies the split rule (explained in section 5) and returns three
# disjoint tables. Each split is thinned to a size the NumPy models handle fast.
splits = load_fare_splits()
train, valid, test = splits.train, splits.valid, splits.test
print(splits.description)
print(
    {
        name: len(part)
        for name, part in [("train", train), ("valid", valid), ("test", test)]
    }
)
train.head()

# %% [markdown]
# ## 3. Exploration
#
# All exploration uses the **training rows only**. Looking at validation or
# test rows while choosing features and transforms would quietly tune the
# analysis to the data it is later judged on.
#
# ### 3.1 How are fares distributed?

# %%
# Question: is the target roughly symmetric (good for squared error) or skewed?
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].hist(train["totalFare"], bins=60, color=role_color("train"))
axes[0].set(xlabel="Total fare (USD)", ylabel="Tickets", title="Fares are right-skewed")
axes[1].hist(np.log(train["totalFare"]), bins=60, color=role_color("train"))
axes[1].set(
    xlabel="log(total fare in USD)",
    ylabel="Tickets",
    title="Log fares are closer to symmetric",
)
plt.show()

fare_summary = train["totalFare"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
fare_summary.round(1).to_frame().T

# %% [markdown]
# Raw fares have a long right tail: most tickets cost a few hundred dollars
# and a few cost several times that. Squared error would let those few
# tickets dominate the fit. The logarithm pulls the tail in, and it also
# matches how fares behave: a basic-economy discount or a last-minute markup
# is closer to "20% off" than to "50 dollars off". Section 6 tests both
# targets instead of assuming the log is better.
#
# ### 3.2 Does the fare depend on how far ahead you search?

# %%
# Two views of the same question.
# Left: all tickets pooled, median and interquartile range at each lead time.
by_lead = (
    train.groupby("days_to_departure")["totalFare"]
    .quantile([0.25, 0.5, 0.75])
    .unstack()
)

# Right: each ticket's fare divided by the median fare of ITS OWN itinerary,
# for itineraries seen on at least 5 search days. This follows the same
# ticket through time instead of comparing different tickets.
own = train.groupby(["legId", "flightDate"])["totalFare"]
followed = train[own.transform("size") >= 5]
relative = followed["totalFare"] / own.transform("median")[followed.index]
path = relative.groupby(followed["days_to_departure"]).agg(["mean", "median"])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].fill_between(
    by_lead.index,
    by_lead[0.25],
    by_lead[0.75],
    color=role_color("train"),
    alpha=0.3,
    label="Middle 50% of fares",
)
axes[0].plot(
    by_lead.index, by_lead[0.5], color=role_color("actual"), label="Median fare"
)
axes[0].set(
    xlabel="Days from search to departure",
    ylabel="Total fare (USD)",
    title="All tickets pooled",
)
axes[0].set_ylim(bottom=0)
axes[0].legend(loc="lower right")
axes[1].axhline(1.0, color="black", linewidth=0.8)
axes[1].plot(path.index, path["mean"], color=role_color("actual"), label="Mean")
axes[1].plot(
    path.index,
    path["median"],
    color=role_color("actual"),
    linestyle="--",
    label="Median",
)
axes[1].set(
    xlabel="Days from search to departure",
    ylabel="Fare / itinerary's own median fare",
    title="Same itinerary followed over time",
)
axes[1].legend(loc="upper right")
plt.show()

print(
    f"Itineraries followed in the right panel: {followed.groupby(['legId', 'flightDate']).ngroups:,}"
)
path.loc[[1, 2, 3, 5, 7, 14, 21, 35, 50]].round(3).T

# %% [markdown]
# Pooled across tickets (left), the median fare is nearly flat in lead time.
# That does not mean lead time is irrelevant, because the tickets on sale 50
# days out are not the same tickets as those on sale 2 days out. The right
# panel follows each itinerary against its own median. More than a week out,
# both lines sit near 1.0. In the final week the median stays within about
# 3% of 1.0 until the last day (about 10% up), while the mean climbs to 12%
# and then 21% above. A gap between mean and median like that means most
# tickets hold their price and a minority jump sharply close to departure.
#
# Two consequences. A single linear slope on `days_to_departure` cannot
# represent "flat, then a late jump for some tickets". And whether *this*
# trip's price is about to jump is a separate prediction problem, taken up in
# notebook 03.
#
# ### 3.3 Distance, stops and airline

# %%
# A random subset keeps the scatter readable; color separates nonstop tickets.
shown = train.sample(4000, random_state=0)
nonstop = shown["n_segments"] == 1

fig, ax = plt.subplots()
ax.scatter(
    shown.loc[~nonstop, "distance_miles"],
    shown.loc[~nonstop, "totalFare"],
    s=6,
    alpha=0.35,
    color=role_color("neutral"),
    label="With connections",
)
ax.scatter(
    shown.loc[nonstop, "distance_miles"],
    shown.loc[nonstop, "totalFare"],
    s=6,
    alpha=0.5,
    color=role_color("test"),
    label="Nonstop",
)
ax.set(
    xlabel="Distance flown (miles)",
    ylabel="Total fare (USD)",
    title="Longer trips cost more, with wide spread",
)
ax.set_ylim(0, shown["totalFare"].quantile(0.995))
ax.legend()
plt.show()

# %%
# Median fare and ticket count per airline, sorted so the bars read top-down.
by_airline = (
    train.groupby("first_airline")
    .agg(
        median_fare=("totalFare", "median"),
        tickets=("totalFare", "size"),
        median_distance_miles=("distance_miles", "median"),
    )
    .sort_values("median_fare")
)
rare_airlines = by_airline[by_airline["tickets"] < 100]
by_airline = by_airline[by_airline["tickets"] >= 100]  # too few rows to summarize

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(by_airline.index, by_airline["median_fare"], color=role_color("train"))
for y_pos, (fare, count) in enumerate(
    zip(by_airline["median_fare"], by_airline["tickets"], strict=True)
):
    ax.text(fare + 5, y_pos, f"n={count:,}", va="center", fontsize=8)
ax.set(
    xlabel="Median total fare (USD)",
    ylabel="Airline code",
    title="Median fare by first airline",
)
ax.set_xlim(0, by_airline["median_fare"].max() * 1.18)
plt.show()

print(
    "Airlines with fewer than 100 training tickets (not plotted):",
    rare_airlines["tickets"].to_dict(),
)
by_airline.sort_values("median_fare", ascending=False).round(0).T

# %% [markdown]
# Fare rises with distance, but tickets of the same distance differ by
# hundreds of dollars, so distance alone will not price a ticket. Nonstop
# tickets sit lower than connecting tickets at the same distance.
#
# Median fares differ a lot by airline: Spirit (`NK`) and Frontier (`F9`)
# are the cheapest and Alaska (`AS`) the most expensive. Airline is a
# categorical feature with no natural order, so it is one-hot encoded in
# section 5. Some carriers have very few tickets, which matters for the
# encoding and is handled there.
#
# These are associations in listed fares. They do not show that switching
# airline *causes* a lower price for the same seat: airlines fly different
# routes at different times. Alaska's high median, for example, partly
# reflects the long routes it flies among these 16 airports.
#
# ### 3.4 How does a ticket compare with earlier prices for the same trip?

# %%
# Each ticket against the median fare of its trip on the earlier search day.
fig, ax = plt.subplots(figsize=(5.2, 5))
limit = float(shown["totalFare"].quantile(0.995))
ax.scatter(
    shown["market_median_fare"],
    shown["totalFare"],
    s=6,
    alpha=0.3,
    color=role_color("train"),
)
ax.plot(
    [0, limit],
    [0, limit],
    color=role_color("reference"),
    linestyle="--",
    label="Ticket = trip median",
)
ax.set(
    xlabel="Median fare for the same trip, earlier day (USD)",
    ylabel="This ticket's fare (USD)",
    title="Tickets track their trip's recent price level",
    xlim=(0, limit),
    ylim=(0, limit),
)
ax.legend(loc="upper left")
plt.show()

log_corr = np.corrcoef(np.log(train["market_median_fare"]), np.log(train["totalFare"]))[
    0, 1
]
print(f"Correlation of log fare with log trip median (training rows): {log_corr:.2f}")

# %% [markdown]
# A ticket's fare follows the recent price level of its trip, with scatter
# above and below the diagonal for the tickets that are dearer or cheaper
# than the trip's typical offer. In logs the correlation is 0.74 on the
# training rows, and the cloud is roughly straight, which suits a linear
# model.
#
# ### 3.5 The same itinerary appears many times

# %%
# How many search-day rows does one itinerary contribute, and how much does
# its fare move across those rows?
per_itinerary = train.groupby(["legId", "flightDate"])["totalFare"].agg(
    rows="size", low="min", high="max"
)
print(f"Itineraries in the training split: {len(per_itinerary):,}")
print(f"Median rows per itinerary: {per_itinerary['rows'].median():.0f}")
print(f"Itineraries with more than one row: {(per_itinerary['rows'] > 1).mean():.1%}")
repeat = per_itinerary[per_itinerary["rows"] > 1]
print(
    f"Among those, median (highest fare / lowest fare): {(repeat['high'] / repeat['low']).median():.2f}"
)

# %% [markdown]
# Rows are not independent: most itineraries appear on several search days,
# with identical route, airline, distance and duration. If rows were split at
# random, copies of one itinerary would land in both training and test data,
# and the test score would partly measure memory of tickets already seen.
# Section 5 uses a split that prevents this, and section 8 measures what a
# random split would have reported instead.

# %% [markdown]
# ## 4. Method: linear regression
#
# **Model.** Each ticket has a feature vector $x \in \mathbb{R}^d$. The model
# predicts
#
# $$\hat y = w^\top x + b,$$
#
# a weighted sum of the features plus an intercept. Each weight $w_j$ is the
# change in the prediction when feature $j$ increases by one unit and the
# others stay fixed.
#
# **Objective.** With $n$ training tickets stacked in a matrix $X$ and targets
# $y$, the weights minimize the mean squared error plus an optional penalty on
# large weights:
#
# $$J(w, b) = \frac{1}{2n}\lVert y - Xw - b\mathbf{1}\rVert_2^2
#   + \frac{\alpha}{2}\lVert w\rVert_2^2 .$$
#
# $\alpha = 0$ is ordinary least squares. $\alpha > 0$ is **ridge regression**:
# it shrinks the weights toward zero, which stabilizes the solution when
# features are nearly redundant. The intercept is never penalized.
#
# **Solving it directly.** Setting the gradient to zero gives the normal
# equations $(X_c^\top X_c + n\alpha I)\,w = X_c^\top y_c$, where $X_c$ and
# $y_c$ are centered, and then $b = \bar y - \bar x^\top w$. The package
# solves the equivalent least-squares problem with an SVD-based routine
# instead of inverting $X^\top X$, which stays accurate when columns are
# collinear.
#
# **Solving it iteratively.** Gradient descent starts from $w = 0$ and
# repeats
#
# $$w \leftarrow w - \eta\left(-\tfrac{1}{n}X^\top r + \alpha w\right),
#   \qquad b \leftarrow b + \eta\,\bar r, \qquad r = y - Xw - b,$$
#
# with step size $\eta$. Both solvers minimize the same convex objective, so
# they must agree; section 6 checks that they do. Gradient descent matters
# here because every iterative model later in the project (logistic
# regression, the neural network) is trained the same way.
#
# **Assumptions worth checking.** The prediction is linear and additive in
# the features; errors have similar spread everywhere; rows are independent.
# Section 3 already suggests the first is only approximately true (the
# lead-time curve) and the third is false (repeated itineraries). The model
# can still be useful, but the error analysis has to look for the damage.
#
# **With a log target.** Fitting $\log(\text{fare})$ makes effects
# multiplicative: a weight of 0.10 means "about 10.5% more expensive"
# ($e^{0.10} - 1$). Exponentiating a conditional mean of log fare gives a
# geometric mean in dollars. It also gives a conditional median when the
# log errors are symmetric about zero. Skew can break that interpretation.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Split rule.** Flights departing on or before 2022-07-31 are training
# data, August flights are validation data, and flights from September on are
# test data. Splitting on the **flight date** does two things:
#
# 1. Every search-day row of one itinerary stays on one side, so the model is
#    never scored on a ticket it already saw at a different lead time.
# 2. We evaluate later departures. Search dates can overlap because a traveler
#    can shop for a September flight in July. This measures performance on
#    unseen departures. Section 8.4 also checks searches made after August.
#
# **Roles.** Training rows fit the model and the preprocessing statistics.
# Validation rows choose between modeling options (feature set, target
# transform, ridge strength). Test rows are used once, at the end, for the
# reported numbers.
#
# **Preprocessing**, fitted on training rows only:
#
# - Continuous features are standardized, $z = (x - \mu_{\text{train}}) /
#   \sigma_{\text{train}}$. This puts weights on a comparable scale and lets
#   gradient descent converge.
# - The two 0/1 flags are passed through unscaled, so their weight reads as
#   the effect of switching the flag on.
# - Categorical features are one-hot encoded. The most frequent category of
#   each feature gets no column and becomes the **reference level** that the
#   others are measured against. Without dropping one level, the indicator
#   columns would sum to the intercept column and the weights would not be
#   unique.
# - Airlines with fewer than 100 training tickets are merged into one level
#   called `other`. An indicator that is 1 for a few dozen rows out of 40,000
#   is almost a column of zeros: its weight is poorly determined, and section
#   6.4 shows what such columns do to gradient descent.
# - The two market fares enter as logarithms, matching the log target.
# - 7% of tickets lack `distance_miles`. The loader fills these with the
#   median distance of the same route in the training rows (a route's
#   distance is a physical constant).
#
# **Two feature sets** are compared, to see what each kind of information
# buys:
#
# - **Ticket only:** the ticket features.
# - **Ticket + market:** the ticket features plus the two market fares.

# %%
LOG_MARKET = [f"log_{name}" for name in FARE_MARKET_FEATURES]


def add_log_market(frame: pd.DataFrame) -> pd.DataFrame:
    """Add log market fares (a fixed transform; nothing is learned here)."""
    return frame.assign(
        **{f"log_{name}": np.log(frame[name]) for name in FARE_MARKET_FEATURES}
    )


train, valid, test = add_log_market(train), add_log_market(valid), add_log_market(test)

CONTINUOUS = [f for f in FARE_NUMERIC_FEATURES if f not in FARE_BINARY_FEATURES]
feature_sets = {
    "ticket only": CONTINUOUS,
    "ticket + market": [*CONTINUOUS, *LOG_MARKET],
}


def make_preprocessor(
    continuous: list[str], min_category_count: int = 100
) -> TabularPreprocessor:
    """The preprocessing recipe described above, for one list of continuous features."""
    return TabularPreprocessor(
        numeric=continuous,  # standardized with training mean and std
        passthrough=FARE_BINARY_FEATURES,  # 0/1 flags stay 0/1
        categorical=FARE_CATEGORICAL_FEATURES,
        drop_reference=True,  # most frequent level becomes the reference
        min_category_count=min_category_count,  # rarer levels merge into "other"
    )


# One preprocessor per feature set. Scaling statistics, category lists and
# reference levels are learned from TRAIN ONLY and reused on validation and test.
preps, X = {}, {}
for name, continuous in feature_sets.items():
    preps[name] = make_preprocessor(continuous).fit(train)
    X[name] = {
        part: preps[name].transform(frame)
        for part, frame in [("train", train), ("valid", valid), ("test", test)]
    }
    print(
        f"{name}: {X[name]['train'].shape[0]:,} training rows x {X[name]['train'].shape[1]} columns"
    )
print("Reference levels:", preps["ticket only"].reference_levels_)
print(
    "Airlines with their own column:",
    preps["ticket only"].kept_categories_["first_airline"],
)

y_train = train["totalFare"].to_numpy()
y_valid = valid["totalFare"].to_numpy()
y_test = test["totalFare"].to_numpy()

# %% [markdown]
# ## 6. Models
#
# ### 6.1 Baselines
#
# A model is only worth having if it beats what the user could do without
# it. Three baselines, in increasing order of difficulty:
#
# - **Overall median:** predict the same fare for every ticket.
# - **Route median:** predict the median training fare of the ticket's route,
#   roughly "what does this trip usually cost".
# - **Previous trip median:** predict `market_median_fare`, the median
#   fare for the same trip on the earlier search day. This needs no model at
#   all and already knows the current price level, so it is the bar the
#   market-aware model has to clear.

# %%
# Baseline 1: one number for everything.
overall_median = float(np.median(y_train))

# Baseline 2: a lookup table from route to its median training fare. Routes
# missing from training fall back to the overall median.
route_cols = ["startingAirport", "destinationAirport"]
route_median = train.groupby(route_cols)["totalFare"].median().rename("route_median")


def predict_route_median(frame: pd.DataFrame) -> np.ndarray:
    """Look up each row's route median, learned from training rows."""
    joined = frame.merge(route_median, left_on=route_cols, right_index=True, how="left")
    return joined["route_median"].fillna(overall_median).to_numpy()


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """The three metrics reported throughout this notebook."""
    return {
        "MAE (USD)": mean_absolute_error(y_true, y_pred),
        "RMSE (USD)": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def baseline_scores(
    frame: pd.DataFrame, y_true: np.ndarray
) -> dict[str, dict[str, float]]:
    """Score the three no-model baselines on one split."""
    return {
        "Baseline: overall median": score(y_true, np.full_like(y_true, overall_median)),
        "Baseline: route median": score(y_true, predict_route_median(frame)),
        "Baseline: the previous trip median": score(
            y_true, frame["market_median_fare"].to_numpy()
        ),
    }


# %% [markdown]
# **Metrics.** Mean absolute error (MAE) is the headline number because it
# reads directly as "the estimate is off by this many dollars on a typical
# ticket", which is what the user needs to know before trusting a flag. RMSE
# is reported next to it because it punishes large misses more, and $R^2$
# gives the share of fare variance explained relative to predicting the mean.
#
# ### 6.2 Which features, and raw fare or log fare?

# %%
# Fit ordinary least squares for each feature set and each target. A log
# model is mapped back to dollars with exp, so everything is compared in the
# same units on the validation flights.
candidates = {}
valid_rows = baseline_scores(valid, y_valid)
for set_name in feature_sets:
    for target_name in ["raw fare", "log fare"]:
        target = np.log(y_train) if target_name == "log fare" else y_train
        model = LinearRegression().fit(X[set_name]["train"], target)
        prediction = model.predict(X[set_name]["valid"])
        prediction = np.exp(prediction) if target_name == "log fare" else prediction
        candidates[(set_name, target_name)] = model
        valid_rows[f"Linear regression, {set_name}, {target_name}"] = score(
            y_valid, prediction
        )

valid_scores = pd.DataFrame(valid_rows).T
valid_scores

# %% [markdown]
# Reading the validation table from the top:
#
# - The overall median has an $R^2$ just below zero, as a constant must on
#   later data. Knowing the route cuts the error by about a sixth.
# - **Previous trip median is a strong baseline.** With no model at all it
#   is off by about 83 dollars, better than the ticket-only regression (about
#   99 dollars). The ticket features describe what kind of ticket this is,
#   but they do not say what flights cost this month.
# - Adding the market context to the regression brings the error to about 74
#   dollars, below both. The two kinds of information are complementary: the
#   market fares set the level and the ticket features adjust for the ticket.
# - The log target beats the raw target for both feature sets (by about 8 and
#   11 dollars of MAE), as the skew in section 3.1 suggested.
#
# ### 6.3 Does a ridge penalty help?

# %%
# For each feature set, keep the target with the lower validation MAE, then
# try a range of penalty strengths. alpha = 0 is ordinary least squares.
alphas = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
chosen = {}
ridge_rows = []
for set_name in feature_sets:
    use_log = (
        valid_scores.loc[f"Linear regression, {set_name}, log fare", "MAE (USD)"]
        < valid_scores.loc[f"Linear regression, {set_name}, raw fare", "MAE (USD)"]
    )
    target = np.log(y_train) if use_log else y_train
    best = None
    for alpha in alphas:
        model = LinearRegression(alpha=alpha).fit(X[set_name]["train"], target)
        prediction = model.predict(X[set_name]["valid"])
        mae = mean_absolute_error(
            y_valid, np.exp(prediction) if use_log else prediction
        )
        ridge_rows.append(
            {
                "features": set_name,
                "alpha": f"{alpha:g}",
                "valid MAE (USD)": mae,
                "weight norm": float(np.linalg.norm(model.coef_)),
            }
        )
        if best is None or mae < best[0]:
            best = (mae, alpha, model)
    chosen[set_name] = {"alpha": best[1], "model": best[2], "log": use_log}
    print(
        f"{set_name}: target = {'log fare' if use_log else 'raw fare'}, best alpha = {best[1]:g}"
    )

pd.DataFrame(ridge_rows).pivot(
    index="alpha", columns="features", values="valid MAE (USD)"
).loc[[f"{a:g}" for a in alphas]]


# %%
def predict_dollars(set_name: str, part: str) -> np.ndarray:
    """Predict fares in dollars with the chosen model of one feature set."""
    spec = chosen[set_name]
    prediction = spec["model"].predict(X[set_name][part])
    return np.exp(prediction) if spec["log"] else prediction


# The final model is the feature set with the lower validation MAE.
final_set = min(
    feature_sets,
    key=lambda s: mean_absolute_error(y_valid, predict_dollars(s, "valid")),
)
final = chosen[final_set]
print(
    f"Final model: linear regression, {final_set}, {'log' if final['log'] else 'raw'} target, alpha = {final['alpha']:g}"
)

# %% [markdown]
# The ridge penalty makes almost no difference here. For penalties up to
# 0.001 the validation error changes by a cent or two, and larger penalties
# make it worse. That is what one should expect with 40,000 training rows and
# fewer than 50 columns: the weights are already well determined, so
# shrinking them only adds bias. The smallest-error value is kept, but the
# honest reading is that ordinary least squares would have done as well.
#
# ### 6.4 Do the two solvers agree?
#
# The direct solver and gradient descent minimize the same objective, so
# their answers should match. This is a check on the implementation, and it
# also shows why the rare-airline merge in section 5 matters.
#
# Near its minimum the objective is a bowl whose steepness along each
# direction is an eigenvalue $\lambda$ of its Hessian
# $H = \tfrac{1}{n}X_c^\top X_c + \alpha I$. Gradient descent with step
# $\eta = 1/\lambda_{\max}$ shrinks the error along a direction by the factor
# $1 - \lambda/\lambda_{\max}$ per step. Along the flattest direction that
# factor is $1 - 1/\kappa$ with $\kappa = \lambda_{\max}/\lambda_{\min}$, the
# **condition number**, so the number of steps needed grows in proportion to
# $\kappa$.

# %%
X_final = X[final_set]["train"]
target_final = np.log(y_train) if final["log"] else y_train


def curvature(design: np.ndarray, alpha: float) -> np.ndarray:
    """Eigenvalues of the objective's Hessian, (Xc^T Xc)/n + alpha*I, ascending."""
    centered = design - design.mean(axis=0)
    return np.linalg.eigvalsh(centered.T @ centered / len(design)) + alpha


# Curvature of the problem actually solved, and of the same problem WITHOUT
# merging rare airlines (alpha = 0 in both, to isolate the effect of the
# columns themselves).
eig_merged = curvature(X_final, 0.0)
X_ungrouped = make_preprocessor(
    feature_sets[final_set], min_category_count=1
).fit_transform(train)
eig_ungrouped = curvature(X_ungrouped, 0.0)
conditioning = pd.DataFrame(
    {
        "columns": [X_final.shape[1], X_ungrouped.shape[1]],
        "smallest eigenvalue": [f"{eig_merged[0]:.2e}", f"{eig_ungrouped[0]:.2e}"],
        "largest eigenvalue": [f"{eig_merged[-1]:.2f}", f"{eig_ungrouped[-1]:.2f}"],
        "condition number": [
            f"{eig_merged[-1] / eig_merged[0]:,.0f}",
            f"{eig_ungrouped[-1] / eig_ungrouped[0]:,.0f}",
        ],
    },
    index=["rare airlines merged (used)", "every airline its own column"],
)
print(
    f"Merging rare airlines changes the condition number by a factor of {(eig_ungrouped[-1] / eig_ungrouped[0]) / (eig_merged[-1] / eig_merged[0]):.1f}"
)
conditioning

# %%
# Gradient descent on the same objective, with step 1 / (largest eigenvalue
# of the Hessian, including the ridge term) and a budget of 5,000 steps.
step_size = float(1.0 / (eig_merged[-1] + final["alpha"]))
gd_model = LinearRegression(
    alpha=final["alpha"], solver="gd", learning_rate=step_size, max_iter=5000, tol=1e-13
)
gd_model.fit(X_final, target_final)

# Objective value at the direct solution, computed from its definition.
direct = final["model"]
direct_resid = target_final - direct.predict(X_final)
direct_loss = 0.5 * np.mean(direct_resid**2) + 0.5 * final["alpha"] * np.sum(
    direct.coef_**2
)
weight_gap = np.abs(gd_model.coef_ - direct.coef_)
fare_gap = (
    np.abs(np.exp(gd_model.predict(X_final) - direct.predict(X_final)) - 1.0)
    if final["log"]
    else None
)
print(
    f"Step size: {step_size:.3f}; steps taken: {gd_model.n_iter_} (stopped by tolerance: {gd_model.converged_})"
)
print(
    f"Objective gap to the direct solution: {gd_model.loss_history_[-1] - direct_loss:.2e}"
)
print(
    f"Largest weight difference: {weight_gap.max():.2e} (feature: {preps[final_set].feature_names_[int(weight_gap.argmax())]})"
)
if fare_gap is not None:
    print(
        f"Difference in predicted fare: median {np.median(fare_gap):.4%}, largest {fare_gap.max():.3%}"
    )

fig, ax = plt.subplots()
gap = np.maximum(gd_model.loss_history_ - direct_loss, 1e-16)  # floor for the log axis
ax.plot(gap, color=model_color("Linear regression"))
ax.set(
    xlabel="Gradient descent step",
    ylabel="Objective minus direct-solver optimum",
    title="Gradient descent: distance from the direct solution",
    yscale="log",
)
plt.show()

# %% [markdown]
# After a fast start, the gap to the direct solution falls along a straight
# line on the log axis: a constant factor per step, set by the flattest
# direction. Within the 5,000-step budget the run does not reach the stopping
# tolerance, and it does not need to for the purpose here. The two solvers'
# predicted fares differ by less than 0.2% on every training ticket, and the
# largest remaining weight difference belongs to the rarest airline that
# kept its own column. The solvers agree wherever the data pin the answer
# down, and gradient descent is slowest exactly where they pin it down least.
#
# The conditioning table explains the rare-airline merge. An indicator that
# is 1 for $k$ of $n$ rows contributes an eigenvalue of roughly $k/n$, so
# each very rare category adds a nearly flat direction. Giving all four rare
# airlines their own column would raise the condition number from about
# 1,100 to about 18,700, and gradient descent would need about 17 times as
# many steps for the same accuracy. The direct solver is unaffected by this,
# which is why it is the default.
#
# ### 6.5 Check against a trusted library
#
# scikit-learn is used here only as a measuring instrument. The model above
# is this project's own implementation; the cell below confirms it lands on
# the same weights as a mature library fitted to the same data.

# %%
# Reference implementation (NOT part of the package; comparison only).
from sklearn.linear_model import Ridge as SklearnRidge  # noqa: E402

# scikit-learn's Ridge minimizes ||y - Xw||^2 + a*||w||^2, so a = n * alpha.
# With alpha = 0 this is ordinary least squares in both libraries.
reference = SklearnRidge(alpha=final["alpha"] * len(X_final)).fit(X_final, target_final)
print(
    f"Largest weight difference vs scikit-learn: {np.max(np.abs(reference.coef_ - direct.coef_)):.2e}"
)
print(
    f"Intercept difference vs scikit-learn: {abs(reference.intercept_ - direct.intercept_):.2e}"
)

# %% [markdown]
# The weights match scikit-learn's to within floating-point rounding, so the
# results that follow are properties of the method and the data, not of this
# implementation.
#
# ## 7. Evaluation on the test flights
#
# The modeling choices are now fixed. The test flights (September onward) are
# used once. Both feature sets are reported so the value of the market
# context is visible on unseen data.
#
# **Uncertainty.** A test score is itself an estimate. The intervals below
# come from a bootstrap that resamples whole **itineraries**, not rows,
# because several rows of one itinerary are near-copies and should not count
# as independent evidence.

# %%
test_pred = {name: predict_dollars(name, "test") for name in feature_sets}
test_rows = baseline_scores(test, y_test)
for name in feature_sets:
    test_rows[f"Linear regression, {name}"] = score(y_test, test_pred[name])
test_table = pd.DataFrame(test_rows).T
test_table

# %%
# 95% intervals for the test MAE, resampling itineraries (cluster bootstrap).
itinerary_id = (test["legId"] + test["flightDate"].astype(str)).to_numpy()
compared = {
    "Previous trip median": test["market_median_fare"].to_numpy(),
    **{f"Linear regression, {name}": pred for name, pred in test_pred.items()},
}
for name, pred in compared.items():
    interval = bootstrap_metric(
        mean_absolute_error,
        y_test,
        pred,
        groups=itinerary_id,
        n_resamples=300,
        random_state=0,
    )
    print(f"{name:>34} test MAE: {interval}")

# How often does each estimate land within 20% of the listed fare?
for name, pred in compared.items():
    print(
        f"{name:>34} within 20% of the listed fare: {np.mean(np.abs(pred - y_test) / y_test <= 0.20):.1%}"
    )

# An empirical error band for the final model: how far off is it at worst
# for 50%, 80% and 90% of test tickets, in dollars and relative to the estimate?
final_abs_error = np.abs(test_pred[final_set] - y_test)
final_rel_error = final_abs_error / test_pred[final_set]
print(
    f"\nMedian listed test fare: {np.median(y_test):.0f} USD; test MAE / median fare: {mean_absolute_error(y_test, test_pred[final_set]) / np.median(y_test):.1%}"
)
for coverage in [0.5, 0.8, 0.9]:
    print(
        f"{coverage:.0%} of test tickets are within {np.quantile(final_abs_error, coverage):.0f} USD, or {np.quantile(final_rel_error, coverage):.0%} of the estimate"
    )

# %%
# Estimated vs listed fare for the final model, on a readable test subset.
final_pred = test_pred[final_set]
rng = np.random.default_rng(0)
shown_idx = rng.choice(len(y_test), size=4000, replace=False)
limit = float(np.quantile(y_test, 0.995))

fig, ax = plt.subplots(figsize=(5.2, 5))
ax.scatter(
    y_test[shown_idx],
    final_pred[shown_idx],
    s=6,
    alpha=0.3,
    color=model_color("Linear regression"),
)
ax.plot(
    [0, limit],
    [0, limit],
    color=role_color("reference"),
    linestyle="--",
    label="Perfect estimate",
)
ax.set(
    xlabel="Listed fare (USD)",
    ylabel="Estimated fare (USD)",
    title=f"Test flights: estimate vs listed fare ({final_set})",
    xlim=(0, limit),
    ylim=(0, limit),
)
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# **What the test flights show.**
#
# - The final model is off by about 71 dollars on a typical test ticket
#   (95% interval roughly 68 to 74), against about 82 for the previous trip
#   median (79 to 86) and about 105 for the ticket-only regression. The
#   intervals of the final model and the market baseline do not overlap.
# - $R^2$ is about 0.57: the model explains a little over half of the
#   variance in test fares.
# - Only about half of the estimates (51%) land within 20% of the listed
#   fare, and the previous trip median does just as well on that measure. The
#   regression's advantage comes from shrinking the large misses, not from
#   making more estimates precise.
# - As an empirical error band: half of the test tickets are within 48
#   dollars of the estimate, 80% within 103 dollars, and 90% within 148
#   dollars (56% of the estimate).
# - The scatter shows the remaining error clearly: a wide band around the
#   diagonal, and the most expensive listed tickets (right edge) estimated
#   far too low.
#
# ### 7.1 What did the model learn?

# %%
# Weights of the final model. With a log target, exp(w) - 1 is the relative
# fare change for a one-standard-deviation increase (numeric features) or for
# the category versus its reference level (indicators).
weights = pd.Series(final["model"].coef_, index=preps[final_set].feature_names_)
effect = (np.exp(weights) - 1.0) if final["log"] else weights
continuous_effects = effect[feature_sets[final_set]].sort_values()
flag_effects = effect[FARE_BINARY_FEATURES]
airline_effects = effect[
    [n for n in effect.index if n.startswith("first_airline=")]
].sort_values()

unit = "% change in fare" if final["log"] else "USD"
scale = 100.0 if final["log"] else 1.0
reference_airline = preps[final_set].reference_levels_["first_airline"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), width_ratios=[1.3, 0.8, 1])
axes[0].barh(
    continuous_effects.index,
    continuous_effects * scale,
    color=model_color("Linear regression"),
)
axes[0].set(xlabel=f"{unit} per +1 standard deviation", title="Continuous features")
axes[1].barh(
    flag_effects.index, flag_effects * scale, color=model_color("Linear regression")
)
axes[1].set(xlabel=f"{unit} when the flag is on", title="0/1 flags")
axes[2].barh(
    [n.split("=")[1] for n in airline_effects.index],
    airline_effects * scale,
    color=model_color("Linear regression"),
)
axes[2].set(
    xlabel=f"{unit} vs airline {reference_airline}",
    title="Airline (other features fixed)",
)
for ax in axes:
    ax.axvline(0, color="black", linewidth=0.8)
plt.show()

pd.concat([continuous_effects, flag_effects, airline_effects]).mul(scale).round(
    1
).to_frame(unit).T

# %% [markdown]
# Each bar is a multiplicative effect with the other features held fixed.
#
# - The recent median fare of the trip dominates: one standard deviation
#   higher goes with a fare about 26% higher. The trip's recent cheapest
#   fare adds about 7% on top.
# - More flight segments, longer distance and more seats remaining go with
#   higher fares (about 9%, 7% and 3% per standard deviation). Days to
#   departure and departure hour have effects under 1% per standard deviation
#   once the market level is known.
# - A basic-economy ticket is estimated about 41% cheaper than a comparable
#   regular ticket.
# - Relative to American (`AA`, the reference), Frontier and Spirit tickets
#   are about 30% cheaper and Alaska and Sun Country about 26 to 29% dearer.
#
# These are descriptions of how listed fares vary together. They are not
# causal: a positive weight on seats remaining does not mean that an airline
# raises a fare because seats are available. With a linear model, a weight
# also absorbs whatever correlated features leave unexplained, so the weights
# should be read as a summary of this dataset.
#
# ### 7.2 Is the error the same for every kind of ticket?
#
# An average hides subgroups. The table breaks the final model's test error
# down by lead time, itinerary shape and carrier type. "Bias" is the mean of
# estimate minus listed fare: positive means the model overestimates that
# group.

# %%
LOW_COST = {"NK", "F9", "SY", "B6"}  # Spirit, Frontier, Sun Country, JetBlue
groups = pd.DataFrame(
    {
        "lead time": pd.cut(
            test["days_to_departure"],
            [0, 7, 21, 60],
            labels=["1-7 days", "8-21 days", "22-60 days"],
        ),
        "itinerary": np.where(test["n_segments"] == 1, "nonstop", "with connections"),
        "carrier": np.where(
            test["first_airline"].isin(LOW_COST), "low-cost", "legacy / other"
        ),
        "abs_error": np.abs(final_pred - y_test),
        "error": final_pred - y_test,
        "fare": y_test,
    }
)
subgroup_rows = []
for column in ["lead time", "itinerary", "carrier"]:
    for level, part in groups.groupby(column, observed=True):
        subgroup_rows.append(
            {
                "group": f"{column}: {level}",
                "tickets": len(part),
                "median fare (USD)": part["fare"].median(),
                "MAE (USD)": part["abs_error"].mean(),
                "MAE / median fare": part["abs_error"].mean() / part["fare"].median(),
                "bias (USD)": part["error"].mean(),
            }
        )
pd.DataFrame(subgroup_rows).set_index("group")

# %% [markdown]
# The error is not spread evenly.
#
# - **Last-week tickets** have the largest dollar error (about 85 dollars)
#   and the largest bias: the model underestimates them by about 31 dollars
#   on average. Section 3.2 showed that some fares jump close to departure,
#   and a single linear slope on lead time cannot follow that.
# - **Low-cost carriers** have a dollar error similar to the others, but
#   their fares are lower, so the error is about 37% of their median fare
#   against about 26% for the rest. The estimate is least useful, in
#   relative terms, for the cheapest tickets.
# - The bias is negative in every group but one: the model tends to
#   underestimate. Part of that is built in. Mapping a log-scale prediction
#   back with $\exp$ estimates the median of a right-skewed fare
#   distribution, and the median sits below the mean.
#
# ## 8. Limits and failure modes
#
# ### 8.1 The world moved between training and test

# %%
# Listed fares by flight month, and the mean error (estimate minus listed) of
# each frozen model. A model that tracks the price level stays near zero.
monthly = pd.concat(
    [
        pd.DataFrame(
            {
                "split": part_name,
                "month": frame["flightDate"].dt.strftime("%Y-%m"),
                "fare": frame["totalFare"].to_numpy(),
                **{
                    f"bias, {s} (USD)": predict_dollars(s, part_name)
                    - frame["totalFare"].to_numpy()
                    for s in feature_sets
                },
            }
        )
        for part_name, frame in [("train", train), ("valid", valid), ("test", test)]
    ]
)
drift = monthly.groupby(["split", "month"]).agg(
    tickets=("fare", "size"),
    median_fare=("fare", "median"),
    **{f"bias, {s} (USD)": (f"bias, {s} (USD)", "mean") for s in feature_sets},
)
drift = drift.loc[["train", "valid", "test"]]
drift

# %%
labels = [month for _, month in drift.index]
positions = np.arange(len(labels))
fig, ax = plt.subplots()
ax.axhline(0, color="black", linewidth=0.8)
ax.plot(
    positions,
    drift["bias, ticket only (USD)"],
    marker="o",
    color=role_color("neutral"),
    label="Ticket only",
)
ax.plot(
    positions,
    drift["bias, ticket + market (USD)"],
    marker="s",
    color=model_color("Linear regression"),
    label="Ticket + market",
)
ax.axvline(len(drift.loc["train"]) - 0.5, color="black", linestyle=":", linewidth=1)
ax.text(
    len(drift.loc["train"]) - 0.45,
    ax.get_ylim()[1] * 0.9,
    "after training period",
    fontsize=8,
)
ax.set_xticks(positions, labels)
ax.set(
    xlabel="Flight month",
    ylabel="Mean estimate minus listed fare (USD)",
    title="Model bias by flight month",
)
ax.legend(loc="lower left")
plt.show()

# %% [markdown]
# Median listed fares fell from about 350 to 370 dollars for June and July
# flights to about 260 for September and October. The ticket-only model has
# no way to know that. It learned summer prices, and on later flights it
# overestimates by 34 to 60 dollars on average. Nothing about the model
# changed; the price level did.
#
# The market-aware model sees a recent price for the same trip, so its bias
# stays between about -3 and -19 dollars after the training period, the same
# range as during it. This is the main lesson of the notebook: for a price
# that moves with the season, a feature that carries the current level
# matters more than any refinement of the model.
#
# The limit that remains: the market feature only exists when the trip was
# listed on an earlier day in the past week, and this model has only been
# tested on the five months after its training period, within one year.
#
# ### 8.2 The model underestimates close-in tickets

# %%
# Mean residual (listed minus estimated) by lead time on the test flights.
# A model with the right shape would hover around zero everywhere.
residual = y_test - final_pred
by_lead_resid = (
    pd.DataFrame({"lead": test["days_to_departure"], "residual": residual})
    .groupby("lead")["residual"]
    .mean()
)

fig, ax = plt.subplots()
ax.axhline(0, color="black", linewidth=0.8)
ax.plot(
    by_lead_resid.index,
    by_lead_resid.values,
    color=model_color("Linear regression"),
    marker="o",
    markersize=3,
)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Mean listed minus estimated fare (USD)",
    title="Systematic error by lead time (test flights)",
)
plt.show()

# %% [markdown]
# If the model had the right shape, this line would wander around zero. It
# does not: listed fares exceed the estimate at almost every lead time under
# 50 days, by roughly 10 dollars a month or more out and by 20 to 40 dollars
# in the last two weeks. A linear term in `days_to_departure` gives one
# slope for the whole range and cannot represent a markup that appears only
# near departure. Notebook 02 tests models that can.
#
# ### 8.3 Errors grow with the fare

# %%
# Spread of the residuals in ten equal-sized bands of the estimated fare.
bands = pd.qcut(final_pred, 10)
spread = (
    pd.DataFrame({"band": bands, "residual": residual})
    .groupby("band", observed=True)["residual"]
    .agg(["mean", "std"])
)
# Place each band at its mean estimate (the top band has a long upper tail,
# so its midpoint would sit far to the right of where its tickets are).
centers = pd.Series(final_pred).groupby(bands, observed=True).mean().to_numpy()

fig, ax = plt.subplots()
ax.axhline(0, color="black", linewidth=0.8)
ax.errorbar(
    centers,
    spread["mean"],
    yerr=spread["std"],
    fmt="o",
    color=model_color("Linear regression"),
    capsize=3,
)
ax.set(
    xlabel="Estimated fare (USD), ten equal-count bands",
    ylabel="Listed minus estimated (USD): mean ± 1 SD",
    title="Residual spread widens for expensive tickets",
)
plt.show()
spread.assign(mean_estimate=centers).round(0).T

# %% [markdown]
# A constant error spread would make a single dollar band useful at every
# price. Instead the standard deviation of the dollar residual grows from about 47
# dollars in the cheapest band of estimates to about 217 in the most
# expensive. One consequence for the
# user is that a single error band in dollars would be too wide for cheap
# tickets and too narrow for expensive ones. A band expressed as a
# percentage of the estimate fits better, which is another reason the model
# is trained on log fares.
#
# ### 8.4 Do the results hold for strictly later searches?
#
# Some September departures were already on sale in July. For a traveler
# asking about a new search, a stronger check uses only tickets seen after
# both the training and validation periods. Keep the fitted models and the
# September 1 cutoff fixed. This is a sensitivity check on a subset of the
# original test rows, so it supplies no independent second test.

# %%
later = test["searchDate"].ge("2022-09-01").to_numpy()
assert test.loc[later, "searchDate"].min() > valid["searchDate"].max()
print(f"Searches after August: {later.sum():,} of {len(test):,} test observations")
pd.DataFrame(
    {name: score(y_test[later], pred[later]) for name, pred in compared.items()}
).T

# %% [markdown]
# For the 8,370 searches made after August, including market data still
# cuts MAE from 102.02 to 72.38 dollars, below the prior median's 82.16.
# Restricting by search day changes the lead-time mix too. Fares for
# September flights in this subset are closer to departure, so any change in
# error combines calendar effects and a different set of tickets.
#
# ### 8.5 What would a random split have reported?
#
# To isolate the effect of holding out rows instead of departure months,
# compare two splits of the same 55,000 development rows. Use the same
# number of training rows in both. The published test set stays separate.

# %%
pooled = pd.concat([train, valid], ignore_index=True)
shuffled = pooled.sample(frac=1.0, random_state=0).reset_index(drop=True)
rand_train, rand_valid = shuffled.iloc[: len(train)], shuffled.iloc[len(train) :]

random_rows = {}
for name, continuous in feature_sets.items():
    rand_prep = make_preprocessor(continuous)
    spec = chosen[name]
    rand_target = rand_train["totalFare"].to_numpy()
    if spec["log"]:
        rand_target = np.log(rand_target)
    rand_model = LinearRegression(alpha=spec["alpha"]).fit(
        rand_prep.fit_transform(rand_train), rand_target
    )
    rand_pred = rand_model.predict(rand_prep.transform(rand_valid))
    rand_pred = np.exp(rand_pred) if spec["log"] else rand_pred
    random_rows[(name, "random validation")] = score(
        rand_valid["totalFare"].to_numpy(), rand_pred
    )
    random_rows[(name, "August validation")] = score(
        y_valid, predict_dollars(name, "valid")
    )

shared = set(zip(rand_train["legId"], rand_train["flightDate"], strict=True)) & set(
    zip(rand_valid["legId"], rand_valid["flightDate"], strict=True)
)
print(f"Itineraries present on both sides of the random split: {len(shared):,}")
pd.DataFrame(random_rows).T

# %%
# Save the headline test results so the README and later notebooks quote the
# same measured numbers.
records = [
    {
        "model": name,
        "notebook": "01",
        "features": features,
        "n_test": len(y_test),
        "mae": row["MAE (USD)"],
        "rmse": row["RMSE (USD)"],
        "r2": row["R2"],
    }
    for name, features, row in [
        (
            "Baseline: overall median",
            "none",
            test_table.loc["Baseline: overall median"],
        ),
        ("Baseline: route median", "route", test_table.loc["Baseline: route median"]),
        (
            "Baseline: the previous trip median",
            "market",
            test_table.loc["Baseline: the previous trip median"],
        ),
        (
            "Linear regression",
            "ticket only",
            test_table.loc["Linear regression, ticket only"],
        ),
        (
            "Linear regression",
            "ticket + market",
            test_table.loc["Linear regression, ticket + market"],
        ),
    ]
]
print("Saved:", save_records("01_fare_models", records).name)

# %% [markdown]
# Shuffling put 5,719 itineraries on both sides. Ticket-only MAE fell from
# 98.51 to 95.44 dollars, while MAE with market prices rose from 73.56 to
# 78.48. Mixing months can move the estimate either way. Holding out
# August departures better reflects the
# question about new departures. Notebook 02 tests whether flexible models
# are more sensitive to this choice.
#
# ## 9. What this lets the user decide
#
# **The question was:** is the price on this ticket normal for a ticket like
# it?
#
# **What the result supports.**
#
# - A linear model that knows the ticket's attributes and the trip's recent
#   price level estimates the listed fare with a typical error of about 71
#   dollars on later flights, 27.5% of the median test fare of 258 dollars.
#   That is about 11 dollars better than the no-model rule "assume it costs
#   the last observed median for this trip".
# - That is enough to flag a clear outlier. Nine in ten test tickets were
#   within 148 dollars of the estimate, so a listed fare further from it than
#   that is unusual and worth a second look.
# - The model also gives a readable account of what moves a fare: the trip's
#   price level first, then fare class, stops and airline.
#
# **What it does not support.**
#
# - It cannot call a fare 10% or 20% too high. Only about half of the
#   estimates are within 20% of the listed fare, and the simple baseline does
#   as well on that measure.
# - It is least reliable in the cases a hurried traveler cares most about:
#   tickets in the last week before departure, which it underestimates by
#   about 31 dollars on average, and low-cost carriers, where the error is a
#   larger share of the fare.
# - It says what a ticket costs now. It does not say whether to wait.
# - The data are one-way tickets between 16 large US airports on one website
#   in mid-2022. Nothing here has been tested on other routes, sellers or
#   years.
#
# **What to try next.** Notebook 02 asks whether models that can bend (k-nearest
# neighbors, regression trees, random forests) capture the close-in markup
# that the straight line misses. Notebook 03 takes up the decision the user
# actually faces: will the cheapest fare for this trip be higher in a week?
