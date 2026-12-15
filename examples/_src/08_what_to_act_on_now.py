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
# # 08. What to act on now, and what can wait
#
# **Backburner case study 8 of 8.** The earlier notebooks built the parts: a
# fare estimate (01, 02), a fare-rise probability (03, 04, 05), a page-type
# classifier (06) and clusters of related pages (07). This notebook puts two
# of them together into the thing the product is for: an ordered list of
# saved items, with the ones that cost something to postpone at the top.

# %% [markdown]
# ## 1. The question
#
# **The user.** A student with dozens of open tabs: some flight searches for
# trips not yet booked, and many saved pages of every kind.
#
# **The decision.** There is time to deal with a few items today. Which ones?
#
# **What a useful answer looks like.** An ordering of the backlog such that
# acting on the top of the list avoids most of the cost of postponing. For
# flights that cost can be measured in dollars: what the cheapest fare does
# over the next week. So this notebook asks a question that has a checkable
# answer:
#
# > If the student only acts on the top 20% of their flight searches, how
# > much of the total cost of waiting a week do they avoid?
#
# A ranking is useful when that share is well above 20%, and a model is
# useful when it beats the ranking anyone could write down without one
# ("deal with the soonest departure first").
#
# **What this notebook does not answer.** Whether a saved *page* is urgent
# for a particular person. No public dataset records that, and none is used
# here. Pages are sorted by their predicted type, and which types count as
# time-sensitive is a stated choice of the user, not something a model
# learned. Section 7.3 measures how much that choice matters.

# %%
# %matplotlib inline
# Standard scientific stack for tables and plots.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Everything model-related comes from this project's own package.
from backburner.datasets import (
    WAIT_CATEGORICAL_FEATURES,
    WAIT_NUMERIC_FEATURES,
    data_dir,
    load_wait_splits,
    load_website_pages,
)
from backburner.decisions import (
    attention_curve,
    compare_booking_policies,
    threshold_policy,
)
from backburner.linear_models import LogisticRegression
from backburner.metrics import accuracy_score, bootstrap_metric, roc_auc_score
from backburner.model_selection import train_test_split
from backburner.plotting import model_color, role_color, use_style
from backburner.preprocessing import TabularPreprocessor, TfidfVectorizer
from backburner.reporting import load_records, save_records

use_style()
pd.set_option("display.float_format", "{:,.3f}".format)
pd.set_option("display.max_colwidth", 60)
SEED = 0  # every random choice in this notebook derives from this
TOP_SHARE = 0.20  # "the student acts on the top 20% of the list"

# %% [markdown]
# ## 2. Data
#
# Two public tables, described in full in `data/README.md`.
#
# **Flight searches** (Kaggle `dilwong/flightprices`, CC BY 4.0; Expedia
# search results for one-way economy trips between 16 US airports, searched
# April to October 2022). One row is one *trip on one search day*: a route
# and a flight date, as it looked on that day. The features are those of
# notebook 03 (cheapest fare today, lead time, how many options are listed,
# recent fare moves, airports). Two columns describe what happened next and
# are **never model inputs**:
#
# - `future_min_fare`: the cheapest fare for the same trip seven days later.
# - `fare_rises`: 1 when that later fare is higher than today's.
#
# The **cost of waiting** used throughout is `future_min_fare - min_fare`, in
# dollars. It is negative when the fare fell.
#
# **Saved pages** (Kaggle `hetulmehta/website-classification`, CC0). One row
# is one website with its cleaned text and one of 15 type labels such as
# "Travel" or "News". The labels describe what kind of site it is.
#
# **No personal data.** The backlog in this notebook is assembled from
# held-out rows of these two public tables. It stands in for a real
# browsing history, which this project does not have. Section 8 says what
# that means for the conclusions.

# %%
splits = load_wait_splits()
PARTS = {"train": splits.train, "valid": splits.valid, "test": splits.test}
print(splits.description)
print({name: len(part) for name, part in PARTS.items()})

pages = load_website_pages()
print(f"{len(pages):,} websites, {pages['category'].nunique()} types")


def waiting_cost(frame: pd.DataFrame) -> np.ndarray:
    """Dollars lost by waiting a week: later cheapest fare minus today's."""
    return (frame["future_min_fare"] - frame["min_fare"]).to_numpy()


# %% [markdown]
# ## 3. Exploration
#
# Training rows only. Two questions decide whether a ranking can help at all.
#
# ### 3.1 Is the cost of waiting concentrated in a few trips?
#
# If every trip lost about the same amount, the order would not matter.

# %%
train = PARTS["train"]
train_cost = waiting_cost(train)

# Sort training trips from the most to the least costly to postpone, and
# accumulate. This is the best ordering possible with hindsight.
hindsight_fraction, hindsight_share = attention_curve(train_cost, train_cost)
top_cut = int(TOP_SHARE * len(train_cost))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(np.clip(train_cost, -200, 300), bins=60, color=role_color("train"))
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set(
    xlabel="Cost of waiting a week (USD, clipped to -200..300)",
    ylabel="Training trips",
    title="Cost of waiting a week (training trips)",
)
axes[1].plot(
    hindsight_fraction,
    hindsight_share,
    color=role_color("actual"),
    label="Ordered with hindsight",
)
axes[1].plot(
    [0, 1], [0, 1], color=role_color("neutral"), linestyle="--", label="Random order"
)
axes[1].set(
    xlabel="Fraction of trips acted on",
    ylabel="Share of total waiting cost avoided",
    title="How concentrated the cost is (training trips)",
)
axes[1].legend(loc="lower right")
plt.show()

print(
    f"Mean cost of waiting: {train_cost.mean():+.2f} USD per trip; median {np.median(train_cost):+.2f}"
)
print(
    f"Share of trips whose fare rose: {np.mean(train_cost > 0):.1%}; fell: {np.mean(train_cost < 0):.1%}"
)
print(
    f"With hindsight, the top {TOP_SHARE:.0%} of trips hold {hindsight_share[top_cut]:.0%} of the total cost of waiting"
)

# %% [markdown]
# ### 3.2 Does lead time alone say which trips are costly to postpone?
#
# "Deal with the soonest departure first" needs no model. If the cost of
# waiting depends strongly on lead time, that rule is the baseline to beat.

# %%
lead_bands = [7, 14, 21, 28, 35, 42, 60]
by_lead = (
    pd.DataFrame(
        {
            "band": pd.cut(train["days_to_departure"], lead_bands),
            "cost": train_cost,
            "rises": train["fare_rises"].to_numpy(),
        }
    )
    .groupby("band", observed=True)
    .agg(
        trips=("cost", "size"), mean_cost=("cost", "mean"), rise_rate=("rises", "mean")
    )
)

fig, ax = plt.subplots()
ax.bar(
    [str(band) for band in by_lead.index],
    by_lead["mean_cost"],
    color=role_color("train"),
)
ax.axhline(0, color="black", linewidth=0.8)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Mean cost of waiting a week (USD)",
    title="Cost of waiting by lead time (training trips)",
)
plt.show()
by_lead

# %% [markdown]
# ## 4. Method
#
# ### 4.1 Flights: a probability, a priority, and a curve
#
# **Model.** Logistic regression (notebook 03) estimates, for trip $i$ with
# standardized features $x_i$,
#
# $$p_i = P(\text{fare rises within 7 days} \mid x_i) = \sigma(w^\top x_i + b),
# \qquad \sigma(z) = \frac{1}{1 + e^{-z}},$$
#
# with $w, b$ minimizing the mean log-loss plus an L2 penalty
# $\tfrac{\alpha}{2}\lVert w \rVert^2$ by gradient descent. Nothing about the
# model is new here; the settings are the ones notebook 03 selected on
# validation data.
#
# **Priority.** A ranking needs one number per item, higher meaning "act
# sooner". Three candidates are compared:
#
# | Ranking | Priority of trip $i$ | Needs a model? |
# | --- | --- | --- |
# | Soonest departure first | $-(\text{days to departure})_i$ | no |
# | Rise probability | $p_i$ | yes |
# | Dollars at risk | $p_i \times (\text{cheapest fare today})_i$ | yes |
#
# The third is a rough expected loss: a rise matters more on an expensive
# trip.
#
# **Score.** Let $c_i$ be the realized cost of waiting. Sort trips by
# priority, act on the top fraction $f$, and measure the share of the total
# cost avoided:
#
# $$G(f) = \frac{\sum_{i \in \text{top } f} c_i}{\sum_i c_i}.$$
#
# A random order gives $G(f) = f$ on average. The headline number is
# $G(0.2)$. This is `backburner.decisions.attention_curve`. Because some
# $c_i$ are negative, $G$ can exceed 1: acting on the right trips *and*
# leaving the falling fares alone does better than acting on everything.
#
# ### 4.2 Pages: a predicted type and a stated policy
#
# **Model.** Each page becomes a TF-IDF vector (a weight per vocabulary
# word, large when the word is frequent in the page and rare elsewhere,
# rows scaled to unit length). Multinomial logistic regression (notebook 06)
# maps the vector to one of the 15 types with a softmax,
# $P(y = k \mid x) = e^{w_k^\top x + b_k} / \sum_j e^{w_j^\top x + b_j}$.
#
# **Policy.** The step from "type" to "act now" is *not* learned. It is a
# table the user fills in, and the default below is one reasonable guess:
# types where the content or the price expires are treated as
# time-sensitive.
#
# **Assumptions to keep in view.** The fare model assumes log-odds linear in
# the features and that autumn behaves like spring and summer. The page
# policy assumes urgency is a property of the page type, which is at best a
# coarse approximation.

# %%
# The user's policy: which page types are time-sensitive. This is a choice,
# not a model output. Edit it to taste; section 7.3 shows what changes.
TIME_SENSITIVE_TYPES = {"Travel", "E-Commerce", "News", "Sports"}
assert set(pages["category"]) >= TIME_SENSITIVE_TYPES, (
    "Unknown page type in the policy."
)

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Flights** use the split protocol of notebook 03, from
# `backburner.datasets.load_wait_splits`: searches up to 24 July 2022 train,
# 1 to 24 August validate, 1 to 28 September test, with seven-day gaps so a
# training label (which looks a week ahead) never reaches into a later
# period. A chronological split matches how the tool would be used: fitted
# on the past, applied to later searches. Numeric features are standardized
# and airports one-hot encoded with statistics from training rows only.
#
# **Pages** use the stratified 60 / 20 / 20 split of notebook 06 with the
# same seed, so the test pages here are test pages there. The vocabulary and
# the inverse document frequencies are learned from training pages only.
#
# The validation parts choose the page model's penalty. The flight model's
# penalty, step size and decision threshold are taken from notebook 03,
# where they were chosen on the same validation rows. The test parts are
# used once, in section 7.

# %%
# Flight features: identical preparation to notebook 03.
FLAGS = ["is_weekend_flight"]
NUMERIC = [name for name in WAIT_NUMERIC_FEATURES if name not in FLAGS]
flight_prep = TabularPreprocessor(
    numeric=NUMERIC,
    passthrough=FLAGS,
    categorical=WAIT_CATEGORICAL_FEATURES,
    drop_reference=True,
).fit(train)
X_flight = {name: flight_prep.transform(part) for name, part in PARTS.items()}
y_flight = {name: part["fare_rises"].to_numpy() for name, part in PARTS.items()}
print(
    f"Flight design matrix: {X_flight['train'].shape[0]:,} training rows x {X_flight['train'].shape[1]} columns"
)

# Page split: the same two stratified cuts and seed as notebook 06.
page_labels = pages["category"].to_numpy()
all_rows = np.arange(len(pages))
rest_rows, page_test_rows = train_test_split(
    all_rows, test_size=0.20, stratify=page_labels, random_state=SEED
)
page_train_rows, page_valid_rows = train_test_split(
    rest_rows, test_size=0.25, stratify=page_labels[rest_rows], random_state=SEED
)
page_parts = {
    "train": pages.iloc[page_train_rows],
    "valid": pages.iloc[page_valid_rows],
    "test": pages.iloc[page_test_rows],
}

vectorizer = TfidfVectorizer(
    stop_words="english", min_df=3, max_features=2000, sublinear_tf=True
)
X_page = {
    "train": vectorizer.fit_transform(page_parts["train"]["text"].tolist()).astype(
        np.float64
    )
}
for name in ["valid", "test"]:
    X_page[name] = vectorizer.transform(page_parts[name]["text"].tolist()).astype(
        np.float64
    )
y_page = {name: part["category"].to_numpy() for name, part in page_parts.items()}
print({name: X_page[name].shape for name in X_page})

# %% [markdown]
# ## 6. Models
#
# ### 6.1 Flight baselines and the fare-rise model

# %%
# The settings notebook 03 selected on validation data, read from its saved
# results where they are recorded (the decision threshold) and repeated here
# where they are not (penalty and step size).
nb03 = {record["model"]: record for record in load_records("03_wait_models")}
THRESHOLD = float(nb03["Logistic regression"]["threshold"])
rise_model = LogisticRegression(
    alpha=1e-3, learning_rate=2.0, max_iter=600, tol=1e-7
).fit(X_flight["train"], y_flight["train"])
p_rise = {name: rise_model.predict_proba(X_flight[name])[:, 1] for name in PARTS}
print(
    f"Gradient descent steps: {rise_model.n_iter_}; converged: {rise_model.converged_}"
)
print(
    f"Validation ROC AUC: {roc_auc_score(y_flight['valid'], p_rise['valid']):.3f}; decision threshold from notebook 03: {THRESHOLD:.2f}"
)


def flight_priorities(
    frame: pd.DataFrame, probability: np.ndarray
) -> dict[str, np.ndarray]:
    """The three candidate rankings of section 4.1 (higher = act sooner)."""
    return {
        "Soonest departure first": -frame["days_to_departure"].to_numpy(dtype=float),
        "Rise probability": probability,
        "Dollars at risk": probability * frame["min_fare"].to_numpy(),
    }


def share_at_top(
    priority: np.ndarray, cost: np.ndarray, top: float = TOP_SHARE
) -> float:
    """Share of the total waiting cost held by the top `top` fraction of a ranking."""
    _, share = attention_curve(priority, cost)
    return float(share[int(round(top * len(cost)))])


def mean_cost_at_top(
    priority: np.ndarray, cost: np.ndarray, top: float = TOP_SHARE
) -> float:
    """Mean waiting cost (USD) of the trips in the top `top` fraction of a ranking.

    Unlike the share, this stays meaningful when rises and falls nearly
    cancel and the total cost is close to zero.
    """
    order = np.argsort(-priority, kind="stable")
    return float(cost[order[: int(round(top * len(cost)))]].mean())


# Compare the rankings on VALIDATION trips and fix the choice before the test.
valid_cost = waiting_cost(PARTS["valid"])
valid_ranking = pd.Series(
    {
        name: share_at_top(priority, valid_cost)
        for name, priority in flight_priorities(PARTS["valid"], p_rise["valid"]).items()
    },
    name=f"share of waiting cost in top {TOP_SHARE:.0%} (validation)",
)
chosen_ranking = valid_ranking.idxmax()
print(f"Ranking chosen on validation: {chosen_ranking}")
valid_ranking.to_frame()

# %% [markdown]
# ### 6.2 Page-type model

# %%
# Baseline: always predict the most common training type.
majority_type = pd.Series(y_page["train"]).mode().iloc[0]

# Multinomial logistic regression on TF-IDF rows; penalty chosen on validation.
page_rows, page_fits = [], {}
for alpha in [1e-5, 1e-4, 1e-3]:
    model = LogisticRegression(alpha=alpha, learning_rate=5.0, max_iter=300).fit(
        X_page["train"], y_page["train"]
    )
    page_fits[alpha] = model
    page_rows.append(
        {
            "alpha": f"{alpha:g}",
            "valid accuracy": accuracy_score(
                y_page["valid"], model.predict(X_page["valid"])
            ),
            "final training loss": model.loss_history_[-1],
        }
    )
page_table = pd.DataFrame(page_rows).set_index("alpha")
# Among penalties tied on validation accuracy, the first in the list is kept.
page_alpha = float(page_table["valid accuracy"].idxmax())
page_model = page_fits[page_alpha]
print(
    f"Majority type: {majority_type!r}; validation accuracy of always predicting it: {np.mean(y_page['valid'] == majority_type):.3f}"
)
print(f"Chosen alpha: {page_alpha:g}")
page_table

# %% [markdown]
# ## 7. Evaluation
#
# The choices are fixed: the flight ranking chosen on validation, the
# decision threshold from notebook 03, the page model's penalty, and the
# policy table of section 4.2. The test rows are used once.
#
# ### 7.1 Flights: does the ranking put costly trips first?

# %%
test = PARTS["test"]
test_cost = waiting_cost(test)
test_priorities = flight_priorities(test, p_rise["test"])
# Trips searched on several days are near-copies, so resample whole trips.
trip_id = (
    test["startingAirport"]
    + test["destinationAirport"]
    + test["flightDate"].astype(str)
).to_numpy()

fig, ax = plt.subplots(figsize=(6.4, 4.8))
ranking_colors = {
    "Soonest departure first": model_color("Baseline"),
    "Rise probability": model_color("Logistic regression"),
    "Dollars at risk": model_color("KNN"),
}
for name, priority in test_priorities.items():
    fraction, share = attention_curve(priority, test_cost)
    ax.plot(fraction, share, color=ranking_colors[name], label=name)
best_fraction, best_share = attention_curve(test_cost, test_cost)
ax.plot(
    best_fraction,
    best_share,
    color=role_color("actual"),
    linestyle=":",
    label="Perfect foresight",
)
ax.plot(
    [0, 1], [0, 1], color=role_color("neutral"), linestyle="--", label="Random order"
)
ax.axvline(TOP_SHARE, color="black", linewidth=0.6)
ax.set(
    xlabel="Fraction of flight searches acted on",
    ylabel="Share of total waiting cost avoided",
    title="Test trips: what the top of each ranking covers",
)
ax.legend(loc="lower right", fontsize=8)
plt.show()

ranking_rows = {}
for name, priority in test_priorities.items():
    interval = bootstrap_metric(
        lambda cost, score: share_at_top(score, cost),
        test_cost,
        priority,
        groups=trip_id,
        n_resamples=300,
        random_state=SEED,
    )
    ranking_rows[name] = {
        "share in top 20%": interval.estimate,
        "95% low": interval.low,
        "95% high": interval.high,
        "mean cost of waiting in top 20% (USD)": mean_cost_at_top(priority, test_cost),
    }
ranking_rows["Random order (expected)"] = {
    "share in top 20%": TOP_SHARE,
    "95% low": np.nan,
    "95% high": np.nan,
    "mean cost of waiting in top 20% (USD)": test_cost.mean(),
}
ranking_rows["Perfect foresight"] = {
    "share in top 20%": share_at_top(test_cost, test_cost),
    "95% low": np.nan,
    "95% high": np.nan,
    "mean cost of waiting in top 20% (USD)": mean_cost_at_top(test_cost, test_cost),
}
ranking_table = pd.DataFrame(ranking_rows).T
print(
    f"Test trips: {len(test):,}; mean cost of waiting {test_cost.mean():+.2f} USD; fare rose for {np.mean(test_cost > 0):.1%}"
)
print(f"Ranking fixed on validation: {chosen_ranking}")
ranking_table

# %%
# Is the difference between the chosen ranking and the no-model ranking
# larger than resampling noise? Bootstrap the paired difference over trips.
baseline_name = "Soonest departure first"
other_name = chosen_ranking if chosen_ranking != baseline_name else "Rise probability"
paired = np.column_stack([test_priorities[other_name], test_priorities[baseline_name]])
difference = bootstrap_metric(
    lambda cost, scores: (
        share_at_top(scores[:, 0], cost) - share_at_top(scores[:, 1], cost)
    ),
    test_cost,
    paired,
    groups=trip_id,
    n_resamples=300,
    random_state=SEED,
)
print(f"Top-20% share, '{other_name}' minus '{baseline_name}': {difference}")

# %% [markdown]
# ### 7.2 Flights: the act-or-wait rule in dollars
#
# The ranking says where to look first. The threshold rule of notebook 03
# says what to do about each trip: book now unless the predicted rise
# probability is below the threshold.

# %%
wait_advice = threshold_policy(p_rise["test"], THRESHOLD)
dollars = compare_booking_policies(
    test["min_fare"], test["future_min_fare"], {"Fare-rise model": wait_advice}
)
dollars[
    [
        "mean_price_paid",
        "mean_saving_vs_book_now",
        "share_waiting",
        "wait_win_rate",
        "mean_regret_vs_oracle",
    ]
]

# %% [markdown]
# ### 7.3 Pages: type accuracy, and what the policy does to it

# %%
page_pred = page_model.predict(X_page["test"])
true_bucket = np.isin(y_page["test"], list(TIME_SENSITIVE_TYPES))
pred_bucket = np.isin(page_pred, list(TIME_SENSITIVE_TYPES))
page_summary = pd.DataFrame(
    {
        "type accuracy (15 types)": [
            np.mean(y_page["test"] == majority_type),
            accuracy_score(y_page["test"], page_pred),
        ],
        "bucket agreement (act now / can wait)": [
            np.mean(
                true_bucket == np.isin([majority_type], list(TIME_SENSITIVE_TYPES))[0]
            ),
            np.mean(true_bucket == pred_bucket),
        ],
    },
    index=["Baseline: most common type", "Logistic regression on TF-IDF"],
)
page_interval = bootstrap_metric(
    accuracy_score, y_page["test"], page_pred, n_resamples=500, random_state=SEED
)
print(f"Test pages: {len(page_pred)}; type accuracy {page_interval}")
print(f"Pages the policy marks time-sensitive (by true type): {true_bucket.mean():.1%}")
print(
    f"Time-sensitive pages the model sends to 'can wait': {np.mean(~pred_bucket[true_bucket]):.1%}; other pages it sends to 'act now': {np.mean(pred_bucket[~true_bucket]):.1%}"
)
page_summary

# %%
# The policy is a choice. How much does bucket agreement depend on it? Draw
# many other policies with the same number of time-sensitive types and
# recompute. Nothing is refit: only the type-to-bucket table changes.
rng = np.random.default_rng(SEED)
all_types = np.array(sorted(set(y_page["train"])))
alternative_agreement = []
for _ in range(500):
    alternative = rng.choice(all_types, size=len(TIME_SENSITIVE_TYPES), replace=False)
    alternative_agreement.append(
        np.mean(np.isin(y_page["test"], alternative) == np.isin(page_pred, alternative))
    )
alternative_agreement = np.array(alternative_agreement)

fig, ax = plt.subplots()
ax.hist(alternative_agreement, bins=25, color=role_color("neutral"))
ax.axvline(
    np.mean(true_bucket == pred_bucket),
    color=model_color("Logistic regression"),
    linewidth=2,
    label="Policy used here",
)
ax.axvline(
    accuracy_score(y_page["test"], page_pred),
    color="black",
    linestyle=":",
    label="15-type accuracy",
)
ax.set(
    xlabel="Bucket agreement on test pages",
    ylabel="Random policies (of 500)",
    title="Bucket agreement under 500 alternative policies",
)
ax.legend(loc="upper left", fontsize=8)
plt.show()
print(
    f"Bucket agreement across alternative policies: min {alternative_agreement.min():.3f}, median {np.median(alternative_agreement):.3f}, max {alternative_agreement.max():.3f}"
)

# %% [markdown]
# ### 7.4 One backlog, sorted
#
# A small mixed backlog drawn at random from the held-out rows, sorted the
# way the product would show it. Flights come first because their priority
# is in measured units; pages follow, time-sensitive types first. The last
# column shows what actually happened and is, of course, not available when
# the list is made.

# %%
demo_rng = np.random.default_rng(SEED)
flight_pick = demo_rng.choice(len(test), size=6, replace=False)
page_pick = demo_rng.choice(len(page_pred), size=6, replace=False)

flight_items = pd.DataFrame(
    {
        "item": [
            f"Flight {row.startingAirport} to {row.destinationAirport}, departs in {int(row.days_to_departure)} days, from ${row.min_fare:,.0f}"
            for row in test.iloc[flight_pick].itertuples()
        ],
        "advice": np.where(wait_advice[flight_pick], "can wait", "act now"),
        "why": [
            f"P(fare rises in a week) = {p:.2f}" for p in p_rise["test"][flight_pick]
        ],
        "priority": test_priorities[chosen_ranking][flight_pick],
        "what happened": [
            f"fare moved {cost:+,.0f} USD" for cost in test_cost[flight_pick]
        ],
    }
).sort_values("priority", ascending=False)

page_confidence = page_model.predict_proba(X_page["test"]).max(axis=1)
page_items = pd.DataFrame(
    {
        "item": [
            "Page: " + url[:48] for url in page_parts["test"]["url"].iloc[page_pick]
        ],
        "advice": np.where(pred_bucket[page_pick], "act now", "can wait"),
        "why": [
            f"looks like {kind} ({conf:.2f})"
            for kind, conf in zip(
                page_pred[page_pick], page_confidence[page_pick], strict=True
            )
        ],
        "priority": pred_bucket[page_pick].astype(float)
        + page_confidence[page_pick] / 10,
        "what happened": ["true type: " + kind for kind in y_page["test"][page_pick]],
    }
).sort_values("priority", ascending=False)

backlog = pd.concat([flight_items, page_items], ignore_index=True).drop(
    columns="priority"
)
backlog

# %% [markdown]
# ## 8. Limits and failure modes
#
# ### 8.1 Is the model ranking anything beyond lead time?
#
# If the ranking only re-discovers "soon departures are risky", it adds
# nothing inside a group of trips with similar lead time. Within each
# lead-time band, the table compares the mean cost of waiting among the 20%
# of trips the model ranks highest with the mean over the whole band, which
# is what a random pick from the band would give.
#
# **How this check was arrived at.** It is a diagnostic on the test trips,
# not the pre-declared headline of section 7.1, and its metric was changed
# once after looking at test output. The first version reused the top-20%
# *share* inside each band, for both model rankings. That gave values such
# as 0.89 in the 35 to 42 day band, where the mean cost of waiting is under
# 2 dollars: rises and falls nearly cancel there, so a share of a near-zero
# total says little. The version below reports dollars instead, for the
# rise-probability ranking only. Six bands are examined and the intervals
# are not adjusted for looking at six of them.

# %%
within_rows = []
test_bands = pd.cut(test["days_to_departure"], lead_bands)
for band in test_bands.cat.categories:
    mask = (test_bands == band).to_numpy()
    band_cost, band_priority = (
        test_cost[mask],
        test_priorities["Rise probability"][mask],
    )
    # Extra dollars of waiting cost found by the model's top 20% over a random
    # pick from the same band, with a trip-level bootstrap interval.
    lift = bootstrap_metric(
        lambda cost, score: mean_cost_at_top(score, cost) - float(np.mean(cost)),
        band_cost,
        band_priority,
        groups=trip_id[mask],
        n_resamples=300,
        random_state=SEED,
    )
    within_rows.append(
        {
            "lead time (days)": str(band),
            "trips": int(mask.sum()),
            "band mean (USD)": band_cost.mean(),
            "model's top 20% (USD)": mean_cost_at_top(band_priority, band_cost),
            "difference (USD)": lift.estimate,
            "95% low": lift.low,
            "95% high": lift.high,
        }
    )
within = pd.DataFrame(within_rows).set_index("lead time (days)")

fig, ax = plt.subplots()
positions = np.arange(len(within))
ax.bar(
    positions - 0.2,
    within["band mean (USD)"],
    width=0.4,
    color=role_color("neutral"),
    label="All trips in the band (random pick)",
)
ax.bar(
    positions + 0.2,
    within["model's top 20% (USD)"],
    width=0.4,
    color=model_color("Logistic regression"),
    label="Top 20% by rise probability",
)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(positions, within.index)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Mean cost of waiting a week (USD)",
    title="Within a lead-time band: model's top picks vs the band (test trips)",
)
ax.legend(fontsize=8)
plt.show()
within

# %% [markdown]
# ### 8.2 The fare level moved between training and test

# %%
drift = pd.DataFrame(
    {
        name: {
            "trips": len(part),
            "mean fare today (USD)": part["min_fare"].mean(),
            "mean cost of waiting (USD)": waiting_cost(part).mean(),
            "observed rise rate": part["fare_rises"].mean(),
            "mean predicted rise probability": p_rise[name].mean(),
        }
        for name, part in PARTS.items()
    }
).T
drift

# %%
# Save the headline numbers for the README.
records = [
    {
        "task": "flight ranking",
        "model": name,
        "notebook": "08",
        "n_test": len(test),
        "metric": "share of waiting cost in top 20%",
        "value": float(row["share in top 20%"]),
        "ci_low": float(row["95% low"]),
        "ci_high": float(row["95% high"]),
    }
    for name, row in ranking_table.iterrows()
] + [
    {
        "task": "page bucket",
        "model": name,
        "notebook": "08",
        "n_test": len(page_pred),
        "metric": "bucket agreement",
        "value": float(row["bucket agreement (act now / can wait)"]),
        "ci_low": None,
        "ci_high": None,
    }
    for name, row in page_summary.iterrows()
]
print("Saved:", save_records("08_backlog", records).name)

# %% [markdown]
# ### 8.3 Using your own saved pages (optional)
#
# The project has no personal browsing data, and none is needed to run it.
# To try the page model on your own list, put a file named
# `saved_pages.csv` with columns `title` and `text` in `data/local/` (that
# folder is ignored by git, so nothing personal is committed). The cell below
# does nothing when the file is absent.

# %%
local_file = data_dir() / "local" / "saved_pages.csv"
if local_file.is_file():
    local_pages = pd.read_csv(local_file)
    local_X = vectorizer.transform(
        local_pages["text"].fillna("").astype(str).tolist()
    ).astype(np.float64)
    local_pages["predicted type"] = page_model.predict(local_X)
    local_pages["advice"] = np.where(
        local_pages["predicted type"].isin(TIME_SENSITIVE_TYPES), "act now", "can wait"
    )
    print(local_pages[["title", "predicted type", "advice"]].to_string(index=False))
else:
    print("No data/local/saved_pages.csv found; skipping (this is the normal case).")

# %% [markdown]
# ## 9. What this lets the user decide
#
# On the held-out flight searches, ranking by **rise probability** put about
# **52%** of the measurable waiting cost into the top 20% of the list
# (95% interval roughly 51% to 54%). That is well above a random 20% cut, and
# it edges out the no-model rule "soonest departure first" (~51%). Ranking by
# "dollars at risk" did **worse** (~43%): multiplying probability by today's
# fare over-weights expensive trips that are not especially likely to rise.
# Perfect foresight would capture ~80%, so the model ranking helps, but it
# does not close most of the gap to an oracle.
#
# The same fare-rise probability, used as a book-now / wait threshold from
# notebook 03, still does **not** beat "always book now" in average dollars
# on the test period. So the honest product advice is split:
#
# - **If the student can only clear a few flight searches today**, sort by
#   rise probability and start at the top. That is where most of the
#   measurable cost of waiting sits.
# - **If the question is whether to wait a week on a specific trip**, the
#   learned rule has not earned the right to overrule "book now" on this
#   data. Use the probability as context, not as a guarantee of savings.
#
# For saved pages, predicting the type and applying a **stated**
# time-sensitive policy reached about **97%** agreement with the same
# policy applied to the true type, versus ~71% for always picking the most
# common type. That only says the type model is good enough for a coarse
# act-now / can-wait bucket. It does **not** say which pages matter to a
# particular person; urgency is the user's table, not a learned label.
#
# **What this does not support.** It does not recommend a booking day, a
# seller, or a personal reading order. It does not claim that nonlinear
# fare-rise models (notebooks 04–05) change the ranking story here; this
# notebook uses the logistic model of notebook 03 so the dollars and the
# ranking share one probability. Clusters from notebook 07 can make a long
# reading list scannable, but they do not tell the user what to open first.
#
# **What to try next.** Re-fit the ranking after a base-rate shift between
# seasons; try a calibrated probability before multiplying by dollars; and
# let the user edit the page-type policy while keeping the type model fixed.
# Until those checks land, treat the backlog as a triage aid: act on the
# top of the flight list first, book when unsure, and keep page urgency as
# an explicit choice.
