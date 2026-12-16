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
# # 07 · Which saved reads belong together?
#
# **Methods:** k-means (`backburner.clustering.KMeans`) and DBSCAN
# (`backburner.clustering.DBSCAN`) on TF-IDF headline features reduced with
# PCA.
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. Notebook 06 sorted pages into fixed categories using labeled
# examples. This notebook has no labels to learn from: it asks whether items
# can be grouped by what they are about, using only their text.

# %% [markdown]
# ## 1. The question
#
# A Backburner user saves articles to read later. After a week the list is
# several hundred headlines long, in the order they were saved, and ten
# articles about the same event are scattered through it.
# **Which saved items are about the same thing?**
#
# - **User:** someone with a long, flat read-later list.
# - **Decision supported:** which items to look at together, so that a
#   group can be skimmed, kept or cleared as one.
# - **What a useful answer looks like:** groups that a person would agree
#   are about one subject, plus an honest "these did not fit anywhere" pile.
#   A grouping that hides ten unrelated items inside a tidy-looking cluster
#   is worse than one that admits it could not place them.
# - **What this notebook does not answer:** which group matters, or which
#   item to read first. Grouping is about similarity, not priority.
#
# There is no target column and so no accuracy to maximize. The notebook
# therefore has to be careful about what counts as evidence that a grouping
# is good; section 5 sets the rules before any clustering is run.

# %%
# %matplotlib inline
# Standard scientific stack for tables and plots.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

# Everything model-related comes from this project's own package (src/backburner).
from backburner.clustering import DBSCAN, KMeans, k_distance
from backburner.datasets import load_news_headlines
from backburner.decomposition import PCA
from backburner.metrics import (
    adjusted_rand_score,
    bootstrap_metric,
    homogeneity_completeness_v_measure,
    silhouette_samples,
    silhouette_score,
)
from backburner.plotting import CATEGORICAL, role_color, use_style
from backburner.preprocessing import TfidfVectorizer
from backburner.reporting import save_records

use_style()  # one shared look for every notebook in the project
pd.set_option("display.float_format", "{:,.3f}".format)
pd.set_option("display.max_colwidth", 120)

SEED = 0  # every random choice in this notebook derives from this

# %% [markdown]
# ## 2. Data
#
# **Source.** Fabio Gasparetti’s [News Aggregator](https://doi.org/10.24432/C5F61C)
# (UCI Machine Learning Repository, 2017, CC BY 4.0) covers headlines from
# March through August 2014. The [Kaggle mirror](https://www.kaggle.com/datasets/uciml/news-aggregator-dataset)
# lists CC0 and has 422,419 rows. We credit the upstream collection and
# document our changes under its CC BY 4.0 terms. `scripts/build_text_tables.py`
# keeps 18,821 headlines from 286 stories. See `data/README.md` for the
# sampling rule and consequences for the range of stories represented.
#
# **What one row is.** One published article, represented by its headline.
#
# | Column | Meaning | Used as |
# | --- | --- | --- |
# | `title` | The headline | **The only model input** |
# | `published_at` | Publication time | Choosing which rows to work on |
# | `publisher`, `hostname` | Who published it | Description only |
# | `story_id` | Identifier the aggregator gave to articles it judged to be about the same event | **Outside reference, never an input** |
# | `topic` | business, science and technology, entertainment, or health | **Outside reference, never an input** |
#
# **About the outside reference.** `story_id` and `topic` are one
# aggregator's editorial grouping. They are useful because they were made
# independently of this notebook, so agreement with them is evidence that a
# clustering found something real. They are **not ground truth** for what a
# reader would file together: a reader might reasonably keep every headline
# about one company in a single pile even though the aggregator split them
# into three events, or separate a product review from a lawsuit that the
# aggregator merged. Where a clustering disagrees with `story_id`, either
# may be the one a reader prefers.
#
# **Limits.** English-language news from six months of 2014, four topics.
# Headlines are short. Nothing here is a personal reading list.

# %%
headlines = load_news_headlines()
print(
    f"{len(headlines):,} headlines, {headlines['story_id'].nunique()} stories, {headlines['topic'].nunique()} topics"
)
print(
    f"Published from {headlines['published_at'].min():%Y-%m-%d} to {headlines['published_at'].max():%Y-%m-%d}"
)
headlines[["title", "publisher", "topic", "story_id", "published_at"]].head(4)

# %% [markdown]
# ### The working samples
#
# Clustering all 18,821 headlines at once would not resemble the user's
# situation, and DBSCAN's cost grows with the square of the number of
# points. A read-later list is a few hundred to a thousand items saved over
# a short period, so the notebook works on **every headline published in
# one calendar week**:
#
# - **Sample A:** Monday 2014-03-24 to Sunday 2014-03-30. All exploration
#   and every choice of parameter uses this sample.
# - **Sample B:** Monday 2014-04-14 to Sunday 2014-04-20, three weeks
#   later, sharing no headline with sample A. It is touched once, in
#   section 7.4, to check whether the same recipe behaves the same way on
#   different news.
#
# The samples are drawn by date alone. That is deterministic (no random
# numbers) and does not use `story_id` or `topic`, so the reference columns
# play no part in deciding which headlines the methods see.


# %%
def week_sample(start: str) -> pd.DataFrame:
    """All headlines published in the seven days starting at `start` (a Monday)."""
    begin = pd.Timestamp(start)
    in_week = (headlines["published_at"] >= begin) & (
        headlines["published_at"] < begin + pd.Timedelta(days=7)
    )
    return headlines[in_week].reset_index(drop=True)


sample_a = week_sample("2014-03-24")
sample_b = week_sample("2014-04-14")
assert not set(sample_a["article_id"]) & set(sample_b["article_id"])  # disjoint
pd.DataFrame(
    {
        name: {
            "headlines": len(part),
            "stories (reference)": part["story_id"].nunique(),
            "topics (reference)": part["topic"].nunique(),
            "publishers": part["publisher"].nunique(),
        }
        for name, part in [("sample A", sample_a), ("sample B", sample_b)]
    }
).T

# %% [markdown]
# ## 3. Exploration
#
# There is no train/test split in this notebook (section 5 explains why),
# so "training rows only" becomes **sample A only**: sample B is not looked
# at until section 7.4.
#
# ### 3.1 How long is a headline?

# %%
words_a = sample_a["title"].str.split().str.len()

fig, ax = plt.subplots()
ax.hist(words_a, bins=np.arange(0.5, words_a.max() + 1.5, 1), color=role_color("train"))
ax.set(
    xlabel="Words in the headline",
    ylabel="Headlines",
    title="Headline length in sample A",
)
plt.show()

print(
    words_a.describe(percentiles=[0.05, 0.5, 0.95])
    .round(1)
    .to_frame("words per headline")
    .T.to_string()
)
print(f"Exact duplicate headlines in sample A: {sample_a['title'].duplicated().sum()}")

# %% [markdown]
# Headlines are short and fairly uniform: the median is nine words and the
# middle half runs from about five to fourteen. The histogram is roughly
# bell-shaped with a tail out to eighteen words. Only four exact duplicate
# titles appear in the week.
#
# Short text limits how much vocabulary any one headline shares with
# others. That does not by itself say whether clustering will work; section
# 3.2 checks nearest-neighbor similarity directly.

# %% [markdown]
# ### 3.2 Do two headlines about the same thing share words?
#
# Clustering by text can only work if related headlines share vocabulary.
# The plot shows, for every headline, the largest cosine similarity it has
# with any other headline in the sample (1 means the same bag of words, 0
# means no word in common). The features are the TF-IDF vectors built in
# section 5; they are computed here only to describe the data.

# %%
# A quick TF-IDF of sample A, just for this description.
explore_tfidf = (
    TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    .fit_transform(sample_a["title"].tolist())
    .astype(np.float64)
)
similarity = (
    explore_tfidf @ explore_tfidf.T
)  # rows have unit length, so this is cosine similarity
np.fill_diagonal(similarity, -1.0)  # ignore each headline's similarity to itself
best_match = similarity.max(axis=1)

fig, ax = plt.subplots()
ax.hist(best_match, bins=40, range=(0, 1), color=role_color("train"))
ax.set(
    xlabel="Cosine similarity to the most similar other headline",
    ylabel="Headlines",
    title="How close is each headline's nearest neighbor? (sample A)",
    xlim=(0, 1),
)
plt.show()

print(f"Median best similarity: {np.median(best_match):.2f}")
print(f"Headlines whose best match is below 0.3: {(best_match < 0.3).mean():.1%}")
print(f"Headlines whose best match is above 0.7: {(best_match > 0.7).mean():.1%}")
low = np.argsort(best_match)[:5]
pd.DataFrame(
    {"headline": sample_a["title"].to_numpy()[low], "best similarity": best_match[low]}
)

# %% [markdown]
# For most headlines, some other headline in the week is fairly similar:
# the median best cosine similarity is 0.71, and 51% of headlines have a
# neighbor above 0.7. Only 1% sit below 0.3. The weakest matches are short
# or unusual lines with little word overlap to anything else in the sample
# (the table shows zeros for "Dragon taming" and the al-Qaida trial).
#
# Shared vocabulary is common enough that text-based grouping is worth
# trying. High similarity does not prove two headlines belong to the same
# *story*; section 7 compares clusters to `story_id` only after the methods
# are chosen, and that column was never an input.

# %% [markdown]
# ### 3.3 Which words are most common?

# %%
word_counts = pd.Series(
    [word for title in sample_a["title"].str.lower() for word in title.split()]
).value_counts()
print(f"Distinct lower-cased words in sample A: {len(word_counts):,}")
print(f"Words that occur exactly once: {(word_counts == 1).mean():.1%}")
print(
    "Most frequent words:",
    ", ".join(f"{word} ({count})" for word, count in word_counts.head(25).items()),
)

# %% [markdown]
# The week has 2,822 distinct lower-cased words, and 58.5% of them appear
# in exactly one headline, so most tokens are rare. The most frequent words
# are the usual English function words plus names and topics dominating this
# particular week: L'Wren Scott and Mick Jagger, gas prices, Gwyneth
# Paltrow and Chris Martin, *Captain America*, and MH370/Boeing.
#
# That concentration is useful for clustering major threads but it also
# means a few big stories can drown out smaller ones in TF-IDF space. The
# list describes sample A only, not vocabulary in general.

# %% [markdown]
# ## 4. Method
#
# Both methods receive the same input: one vector $x_i \in \mathbb{R}^d$ per
# headline (built in section 5). Neither is given a label.
#
# ### 4.1 k-means
#
# **Intuition.** Pick $k$ centers. Give every point to its nearest center.
# Move every center to the middle of the points it was given. Repeat until
# nothing changes.
#
# **Objective.** With cluster assignments $c_i \in \{1, \dots, k\}$ and
# centers $\mu_1, \dots, \mu_k$, k-means minimizes the **within-cluster sum
# of squares**, also called the inertia:
#
# $$J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert_2^2 .$$
#
# **Lloyd's algorithm** alternates two steps:
#
# 1. **Assignment.** With the centers fixed,
#    $c_i \leftarrow \arg\min_j \lVert x_i - \mu_j \rVert_2^2$.
# 2. **Update.** With the assignments fixed,
#    $\mu_j \leftarrow \frac{1}{|C_j|}\sum_{i \in C_j} x_i$, the mean of the
#    points in cluster $j$.
#
# **Why the inertia never increases.** Step 1 moves each point to a center
# that is at least as close as its current one, so no term of $J$ grows.
# Step 2 replaces each center by the mean of its points, and the mean is
# the point that minimizes the sum of squared distances to a set. Each step
# lowers $J$ or leaves it unchanged, $J$ is bounded below by zero, and
# there are finitely many assignments, so the algorithm stops. Section 6.1
# plots $J$ step by step.
#
# **It stops at a local minimum, not the best one.** The result depends on
# the starting centers. Two remedies are used together:
#
# - **k-means++ seeding.** The first center is a random data point. Each
#   later center is a data point drawn with probability proportional to
#   $D(x)^2$, its squared distance to the nearest center already chosen.
#   Far-away points are likely to be picked, so the starting centers are
#   spread out.
# - **Restarts.** The algorithm runs `n_init` times from different seeds
#   and keeps the run with the lowest inertia.
#
# **Hyperparameter.** $k$ must be given in advance.
#
# **Assumptions.** Every point belongs to exactly one cluster, including
# points that resemble nothing else. Squared Euclidean distance to a single
# center favors compact, roughly ball-shaped clusters of similar size.
#
# ### 4.2 DBSCAN
#
# **Intuition.** A cluster is a crowded region. Start from a point with
# many close neighbors, add those neighbors, then add *their* neighbors if
# they are crowded too, and keep spreading until the crowd thins out.
# Points in no crowd are left out.
#
# **Definitions**, for a radius `eps` ($\varepsilon$) and a count
# `min_samples`:
#
# - The **ε-neighborhood** of a point $p$ is
#   $N_\varepsilon(p) = \{q : d(p, q) \le \varepsilon\}$. It contains $p$.
# - $p$ is a **core point** if $|N_\varepsilon(p)| \ge$ `min_samples`.
# - $q$ is **directly density-reachable** from a core point $p$ if
#   $q \in N_\varepsilon(p)$, and **density-reachable** if a chain of such
#   steps through core points leads from $p$ to $q$.
# - A **cluster** is a core point together with everything
#   density-reachable from it.
# - A **border point** belongs to a cluster without being core: it is near
#   a core point but not crowded itself, so the cluster does not spread
#   through it.
# - A **noise point** is reachable from no core point. It gets the label
#   $-1$.
#
# **Why no k is needed.** The number of clusters is however many separate
# crowded regions exist at the chosen density. The two parameters describe
# what "crowded" means, and the count of clusters follows.
#
# **Hyperparameters.** `eps` and `min_samples`. The result can be very
# sensitive to `eps`, which section 6.2 and section 8.2 examine.
#
# **Assumptions.** One density threshold suits the whole dataset. A sample
# with one tight group and one loose group has no single `eps` that
# recovers both.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# ### Why there is no train / validation / test split
#
# A supervised model is scored against a target it did not see. Clustering
# has no target, so there is no held-out score to compute and nothing to
# leak. The two things a split normally protects against still need a
# substitute:
#
# - **Choices tuned to one dataset.** Every parameter is chosen on
#   sample A. Sample B, a different week, then gets the identical recipe
#   with no adjustment (section 7.4).
# - **Scoring against the answer.** `story_id` and `topic` are never model
#   inputs and are **not used to choose any parameter**. $k$ is chosen from
#   inertia and silhouette; `eps` from the k-distance plot. The reference
#   columns are opened only afterwards, in section 7.
#
# ### From headlines to vectors
#
# 1. **TF-IDF** on the headline text: the package's English stop-word list,
#    words kept if they occur in at least 2 headlines of the sample,
#    sublinear term frequency, rows scaled to unit length. Fitted on the
#    sample being clustered.
# 2. **Headlines with no vocabulary word are set aside.** Their vector is
#    all zero, so there is nothing to compare. They are counted and
#    reported as unplaceable; they are not silently dropped from the
#    totals.
# 3. **PCA to 20 dimensions.** Raw TF-IDF has about a thousand columns, and
#    section 3.2 showed what that does to distances: most headlines are far
#    from everything. Projecting onto the leading principal components
#    merges words that occur together into shared directions, so two
#    headlines about the same event can be close without using the same
#    words. Twenty is a judgment made before clustering: it is the order of
#    magnitude of the number of subjects one would expect in a week of
#    news, and the explained-variance curve below shows no natural cut-off
#    to use instead. Section 8.4 shows how the results move when it is 10,
#    50 or 100.
# 4. **Rescaling each row to unit length.** After this, the squared
#    Euclidean distance between two headlines is $2 - 2\cos\theta$, where
#    $\theta$ is the angle between them.
#
# ### Which distance, and why
#
# **Cosine distance** ($1 - \cos\theta$) is the right notion for text: a
# headline with four vocabulary words and one with twelve can be about the
# same thing, and what matters is the direction of the vector, not its
# length. DBSCAN uses `metric="cosine"` directly. k-means needs Euclidean
# geometry, because its update step takes means, so it runs on the
# unit-length rows of step 4, where Euclidean and cosine distance order
# every pair of points identically.

# %%
N_COMPONENTS = 20


def vectorize(sample: pd.DataFrame) -> dict:
    """TF-IDF -> drop empty rows -> PCA -> unit-length rows, fitted on `sample` alone."""
    vectorizer = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    tfidf = vectorizer.fit_transform(sample["title"].tolist()).astype(np.float64)
    has_terms = tfidf.any(axis=1)
    kept = sample[has_terms].reset_index(drop=True)
    tfidf = tfidf[has_terms]
    pca = PCA(n_components=N_COMPONENTS).fit(tfidf)
    scores = pca.transform(tfidf)
    unit = scores / np.linalg.norm(
        scores, axis=1, keepdims=True
    )  # fixed rescaling; nothing is learned
    terms = np.array(sorted(vectorizer.vocabulary_, key=vectorizer.vocabulary_.get))
    return {
        "frame": kept,
        "tfidf": tfidf,
        "scores": scores,
        "unit": unit,
        "pca": pca,
        "terms": terms,
        "n_set_aside": int((~has_terms).sum()),
    }


A = vectorize(sample_a)
frame_a, X_a = A["frame"], A["unit"]
print(
    f"Sample A: {len(sample_a)} headlines, {A['n_set_aside']} set aside with no vocabulary word, {len(frame_a)} clustered"
)
print(
    f"Vocabulary: {len(A['terms']):,} words; TF-IDF entries that are zero: {(A['tfidf'] == 0).mean():.1%}"
)
print(
    f"Median vocabulary words per headline: {np.median((A['tfidf'] > 0).sum(axis=1)):.0f}"
)
print(
    f"Variance explained by {N_COMPONENTS} components: {A['pca'].explained_variance_ratio_.sum():.1%}"
)

# %%
# Explained variance of a PCA with more components, to show the shape of the curve.
wide_pca = PCA(n_components=200).fit(A["tfidf"])
cumulative = np.cumsum(wide_pca.explained_variance_ratio_)

fig, ax = plt.subplots()
ax.plot(np.arange(1, 201), cumulative * 100, color=role_color("actual"))
ax.axvline(
    N_COMPONENTS,
    color=role_color("reference"),
    linestyle="--",
    label=f"{N_COMPONENTS} components used ({cumulative[N_COMPONENTS - 1]:.0%})",
)
ax.set(
    xlabel="Number of principal components",
    ylabel="Cumulative variance explained (%)",
    title="PCA of headline TF-IDF (sample A)",
    ylim=(0, 100),
)
ax.legend(loc="lower right")
plt.show()

# The same nearest-neighbor similarity as in section 3.2, now in the reduced space.
reduced_similarity = X_a @ X_a.T
np.fill_diagonal(reduced_similarity, -1.0)
print(
    f"Median similarity to the nearest other headline: TF-IDF {np.median(best_match):.2f}, after PCA {np.median(reduced_similarity.max(axis=1)):.2f}"
)

# %% [markdown]
# Two of 1,240 headlines had no word that passed the `min_df=2` filter; they
# are set aside rather than clustered. The rest use 995 vocabulary words,
# with a median of six active words per headline and 99.4% of the TF-IDF
# matrix equal to zero.
#
# Twenty principal components capture 24.4% of variance. The cumulative
# curve rises smoothly with no sharp elbow (the dashed line marks the
# choice made before clustering). Projecting to twenty dimensions raises the
# median nearest-neighbor cosine similarity from 0.71 in raw TF-IDF to 1.00
# in the unit-length PCA space used for clustering, so many headlines become
# almost identical to their closest neighbor after reduction. That
# compression is intentional (section 4 assumed cosine geometry), but
# section 8.4 shows how sensitive the story scores are to this dimension
# count.

# %% [markdown]
# ## 6. Models
#
# Clustering has no "predict the most common class" baseline. The simple
# reference points used here are the two trivial groupings, everything in
# one cluster and every headline alone, which section 7 scores beside the
# real results.
#
# ### 6.1 k-means: choosing k
#
# For each candidate $k$, k-means runs with k-means++ seeding and 10
# restarts. Two curves are examined:
#
# - **Inertia** always falls as $k$ grows (more centers can only be
#   closer), so its minimum is useless. What can be informative is an
#   "elbow" where the fall slows.
# - **Silhouette.** For headline $i$, let $a_i$ be its mean distance to the
#   other members of its cluster and $b_i$ its mean distance to the members
#   of the nearest other cluster. The silhouette
#   $s_i = (b_i - a_i) / \max(a_i, b_i)$ is near 1 when the headline sits
#   well inside its cluster, near 0 on a boundary and negative when it is
#   closer to another cluster. The score is the mean over headlines.
#
# **Rule, fixed before looking:** choose the $k$ with the highest mean
# silhouette on sample A.

# %%
K_GRID = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60]
N_INIT = 10

k_rows = []
kmeans_by_k = {}
for k in K_GRID:
    model = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X_a)
    kmeans_by_k[k] = model
    k_rows.append(
        {
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X_a, model.labels_),
            "smallest cluster": int(np.bincount(model.labels_).min()),
            "largest cluster": int(np.bincount(model.labels_).max()),
        }
    )
k_table = pd.DataFrame(k_rows).set_index("k")
best_k = int(k_table["silhouette"].idxmax())

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(k_table.index, k_table["inertia"], marker="o", color=CATEGORICAL[0])
axes[0].set(
    xlabel="Number of clusters k",
    ylabel="Inertia (within-cluster sum of squares)",
    title="Inertia against k",
)
axes[0].set_ylim(bottom=0)
axes[1].plot(k_table.index, k_table["silhouette"], marker="o", color=CATEGORICAL[0])
axes[1].axvline(
    best_k,
    color=role_color("reference"),
    linestyle="--",
    label=f"Highest silhouette: k={best_k}",
)
axes[1].set(
    xlabel="Number of clusters k",
    ylabel="Mean silhouette",
    title="Silhouette against k",
    ylim=(0, 1),
)
axes[1].legend()
plt.show()

print(f"Chosen k = {best_k}")
k_table

# %% [markdown]
# Inertia falls steeply through $k=20$ and more slowly after $k=25$. Mean
# silhouette rises with $k$, peaks at **$k=25$** (0.644), then drops for
# larger $k$ where some clusters shrink to a handful of points (the table
# shows a smallest cluster of 2 at $k=35$). Following the rule fixed in
# section 6.1, **$k=25$** is kept. It is in the same range as the inertia
# elbow and the order of magnitude of distinct subjects one might expect in
# a busy news week, but neither curve names 25 uniquely; another analyst
# might reasonably pick $k=20$ from the elbow alone.

# %%
# One k-means run at the chosen k, to watch Lloyd's algorithm work, and ten
# single runs from different seeds to see how much the starting point matters.
kmeans = kmeans_by_k[best_k]
single_runs = [
    KMeans(n_clusters=best_k, n_init=1, random_state=seed).fit(X_a)
    for seed in range(10)
]
random_runs = [
    KMeans(n_clusters=best_k, init="random", n_init=1, random_state=seed).fit(X_a)
    for seed in range(10)
]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for run in single_runs:
    axes[0].plot(
        np.arange(len(run.inertia_history_)),
        run.inertia_history_,
        color=CATEGORICAL[0],
        alpha=0.6,
        marker=".",
    )
axes[0].set(
    xlabel="Lloyd iteration (0 = starting centers)",
    ylabel="Inertia",
    title=f"Inertia per iteration, 10 k-means++ starts (k={best_k})",
)
axes[0].set_ylim(bottom=0)
axes[1].plot(
    range(10),
    [run.inertia_ for run in single_runs],
    "o",
    color=CATEGORICAL[0],
    label="k-means++ start",
)
axes[1].plot(
    range(10),
    [run.inertia_ for run in random_runs],
    "s",
    color=CATEGORICAL[1],
    label="Random start",
)
axes[1].axhline(
    kmeans.inertia_,
    color=role_color("reference"),
    linestyle="--",
    label=f"Best of {N_INIT} restarts (used)",
)
axes[1].set_xticks(range(10))
axes[1].set(
    xlabel="Seed of a single run",
    ylabel="Final inertia",
    title="Final inertia depends on the start",
)
axes[1].set_ylim(bottom=0)
axes[1].legend(fontsize=8)
plt.show()

never_increases = all(
    np.all(np.diff(run.inertia_history_) <= 1e-9) for run in single_runs + random_runs
)
print(
    f"Inertia never increased from one iteration to the next in any of the 20 runs: {never_increases}"
)
print(
    f"Final inertia, single k-means++ runs: min {min(r.inertia_ for r in single_runs):.1f}, max {max(r.inertia_ for r in single_runs):.1f}"
)
print(
    f"Final inertia, single random-start runs: min {min(r.inertia_ for r in random_runs):.1f}, max {max(r.inertia_ for r in random_runs):.1f}"
)
print(
    f"Best of {N_INIT} restarts: {kmeans.inertia_:.1f}; iterations in that run: {kmeans.n_iter_}"
)

# %% [markdown]
# Every traced run confirms that inertia never increases from one Lloyd step
# to the next. A single k-means++ start can finish anywhere from 115 to 195
# in final inertia; random starts do worse (122 to 215). The clustering
# used here is the best of ten k-means++ restarts at 114.2, reached in seven
# iterations. Restarts matter: without them, section 7.2 shows ARI against
# `story_id` can move by several points depending only on the seed.

# %% [markdown]
# ### 6.2 DBSCAN: choosing min_samples and eps
#
# **`min_samples` = 5**, set from the use case before looking at any
# result: a group is worth showing as a group when it has about five items;
# two or three similar headlines can simply sit next to each other in the
# list. DBSCAN counts the point itself, so a core headline has at least
# four others within `eps`.
#
# **`eps` from the k-distance plot.** For each headline, compute the cosine
# distance to its 4th nearest other headline (4 = `min_samples` − 1): that
# is the smallest `eps` at which the headline would be a core point. Sort
# these distances. Headlines inside crowds have small values and form the
# flat part of the curve; isolated headlines form the steep part. A good
# `eps` sits at the **knee** between them.
#
# **Rule, fixed before looking:** reading a knee by eye is subjective, so
# the knee is located by a formula. Rescale both axes of the sorted curve
# to $[0, 1]$, draw the straight line from its first point to its last, and
# take the point of the curve that lies farthest below that line.

# %%
MIN_SAMPLES = 5
kdist = k_distance(X_a, MIN_SAMPLES - 1, metric="cosine")  # sorted ascending

# Knee: the point farthest below the chord, on axes rescaled to [0, 1].
rank = np.linspace(0.0, 1.0, len(kdist))
height = (kdist - kdist[0]) / (kdist[-1] - kdist[0])
knee = int(np.argmax(rank - height))
eps = float(kdist[knee])

fig, ax = plt.subplots()
ax.plot(np.arange(len(kdist)), kdist, color=role_color("actual"))
ax.plot(
    [0, len(kdist) - 1],
    [kdist[0], kdist[-1]],
    color=role_color("neutral"),
    linestyle=":",
    label="Chord from first to last point",
)
ax.plot(
    [knee], [eps], "o", color=role_color("reference"), label=f"Knee: eps = {eps:.3f}"
)
ax.axhline(eps, color=role_color("reference"), linestyle="--", linewidth=1)
ax.set(
    xlabel="Headlines, sorted by distance to their 4th nearest neighbor",
    ylabel="Cosine distance to the 4th nearest neighbor",
    title="k-distance plot (sample A)",
)
ax.set_ylim(bottom=0)
ax.legend(loc="upper left")
plt.show()

print(f"Knee at position {knee} of {len(kdist)}: eps = {eps:.3f}")
print(
    f"Headlines whose 4th neighbor is within eps (these become core points): {(kdist <= eps).mean():.1%}"
)
print(
    "4th-neighbor distance quantiles:",
    {
        f"{q:.0%}": round(float(np.quantile(kdist, q)), 3)
        for q in (0.25, 0.5, 0.75, 0.9, 0.95)
    },
)

# %% [markdown]
# The sorted 4th-neighbor distances are tiny for most headlines (median
# 0.005) and stretch out in a long tail; the knee finder picks index 1007 of
# 1238, **`eps = 0.041`**. At that radius, 81.4% of headlines qualify as
# core points. The plot is not a textbook L-shaped elbow — the flat region is
# very flat because most distances are near zero — so the chord method is
# doing real work rather than merely rubber-stamping an obvious bend.
#
# **How do the results change around that value?** The grid below varies
# `eps` on both sides of the knee and also tries `min_samples` of 3 and 10.

# %%
EPS_GRID = sorted(
    {round(eps * factor, 3) for factor in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)}
)

grid_rows = []
for min_samples in (3, MIN_SAMPLES, 10):
    for candidate in EPS_GRID:
        labels = DBSCAN(
            eps=candidate, min_samples=min_samples, metric="cosine"
        ).fit_predict(X_a)
        clustered = labels >= 0
        grid_rows.append(
            {
                "min_samples": min_samples,
                "eps": candidate,
                "clusters": int(labels.max() + 1),
                "noise share": float(np.mean(~clustered)),
                "largest cluster share": float(
                    np.bincount(labels[clustered]).max() / len(labels)
                )
                if clustered.any()
                else 0.0,
            }
        )
eps_grid = pd.DataFrame(grid_rows)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for position, min_samples in enumerate((3, MIN_SAMPLES, 10)):
    part = eps_grid[eps_grid["min_samples"] == min_samples]
    for ax, column, label in zip(
        axes,
        ["clusters", "noise share", "largest cluster share"],
        [
            "Number of clusters",
            "Share of headlines labeled noise",
            "Share of headlines in the largest cluster",
        ],
        strict=True,
    ):
        ax.plot(
            part["eps"],
            part[column],
            marker="o",
            color=CATEGORICAL[position],
            label=f"min_samples={min_samples}",
        )
        ax.set(xlabel="eps (cosine distance)", ylabel=label, title=label)
for ax in axes:
    ax.axvline(eps, color=role_color("reference"), linestyle="--", linewidth=1)
    ax.set_ylim(bottom=0)
axes[1].set_ylim(0, 1)
axes[2].set_ylim(0, 1)
axes[0].legend(fontsize=8)
plt.show()

eps_grid[eps_grid["min_samples"] == MIN_SAMPLES].drop(columns="min_samples").set_index(
    "eps"
)

# %% [markdown]
# For `min_samples=5`, smaller `eps` fragments the data: at 0.010 there are
# 33 clusters but 36% noise; at the knee 0.041 there are 30 clusters, 14%
# noise, and the largest cluster holds about 8% of headlines. Larger `eps`
# quickly merges everything — at 0.163, half of all headlines sit in one
# cluster. The three panels show the same trade-off when `min_samples` is 3
# or 10: looser density rules mean fewer noise points and fewer, fatter
# clusters. The knee value is a compromise, not a unique optimum; section
# 8.2 scores the grid against `story_id`.

# %%
dbscan = DBSCAN(eps=eps, min_samples=MIN_SAMPLES, metric="cosine").fit(X_a)
db_labels = dbscan.labels_
km_labels = kmeans.labels_
is_noise = db_labels == -1
is_core = np.zeros(len(db_labels), dtype=bool)
is_core[dbscan.core_sample_indices_] = True
print(
    f"DBSCAN(eps={eps:.3f}, min_samples={MIN_SAMPLES}): {dbscan.n_clusters_} clusters"
)
print(
    f"Core points: {is_core.mean():.1%}, border points: {(~is_core & ~is_noise).mean():.1%}, noise points: {is_noise.mean():.1%} ({is_noise.sum()} headlines)"
)
print(f"k-means(k={best_k}): {best_k} clusters, no noise by construction")

# %% [markdown]
# ### 6.3 What the clusters look like
#
# **A 2-D picture.** The first two principal components of the headline
# vectors, colored by cluster. Eight colors repeat across clusters, so two
# clusters with the same color far apart in the picture are different
# clusters. DBSCAN noise points are drawn in light grey.

# %%
plane = A["scores"][:, :2]
explained_2d = A["pca"].explained_variance_ratio_[:2].sum()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
for cluster in range(best_k):
    members = km_labels == cluster
    axes[0].scatter(
        plane[members, 0],
        plane[members, 1],
        s=9,
        color=CATEGORICAL[cluster % 8],
        marker="os^"[(cluster // 8) % 3],
    )
axes[0].set(
    xlabel="Principal component 1",
    ylabel="Principal component 2",
    title=f"k-means, k={best_k}: every headline is assigned",
)
axes[1].scatter(
    plane[is_noise, 0],
    plane[is_noise, 1],
    s=9,
    color=role_color("noise"),
    label=f"Noise ({is_noise.mean():.0%} of headlines)",
)
for cluster in range(dbscan.n_clusters_):
    members = db_labels == cluster
    axes[1].scatter(
        plane[members, 0],
        plane[members, 1],
        s=9,
        color=CATEGORICAL[cluster % 8],
        marker="os^"[(cluster // 8) % 3],
    )
axes[1].set(
    xlabel="Principal component 1",
    title=f"DBSCAN, eps={eps:.3f}: {dbscan.n_clusters_} clusters plus noise",
)
axes[1].legend(loc="upper right", fontsize=8)
plt.show()
print(
    f"These two components hold {explained_2d:.1%} of the TF-IDF variance; the clustering used {N_COMPONENTS} components."
)

# %% [markdown]
# The scatter uses only the first two principal components (5.2% of TF-IDF
# variance), so overlap in the picture is expected even when clusters are
# tighter in the full 20-D space. k-means assigns every point a color;
# DBSCAN leaves 14% in grey as noise. Dense blobs for the L'Wren Scott,
# gas-price, and celebrity-split threads are visible in both panels, while
# DBSCAN's grey points often sit between blobs or on the fringes — the
# behaviour the method is designed for.
#
# **How big are the clusters?**

# %%
km_sizes = np.sort(np.bincount(km_labels))[::-1]
db_sizes = np.sort(np.bincount(db_labels[~is_noise]))[::-1]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
axes[0].bar(np.arange(1, len(km_sizes) + 1), km_sizes, color=CATEGORICAL[0])
axes[0].set(
    xlabel="k-means clusters, largest first",
    ylabel="Headlines",
    title=f"k-means cluster sizes (k={best_k})",
)
axes[1].bar(
    np.arange(1, len(db_sizes) + 1), db_sizes, color=CATEGORICAL[1], label="Clusters"
)
axes[1].bar(
    [len(db_sizes) + 2],
    [is_noise.sum()],
    color=role_color("noise"),
    label="Noise (not a cluster)",
)
axes[1].set(
    xlabel="DBSCAN clusters, largest first",
    title=f"DBSCAN cluster sizes ({dbscan.n_clusters_} clusters)",
)
axes[1].legend(fontsize=8)
plt.show()

pd.DataFrame(
    {
        "k-means": pd.Series(km_sizes).describe()[["count", "min", "50%", "max"]],
        "DBSCAN (noise excluded)": pd.Series(db_sizes).describe()[
            ["count", "min", "50%", "max"]
        ],
    }
).T.rename(
    columns={"count": "clusters", "min": "smallest", "50%": "median", "max": "largest"}
)

# %% [markdown]
# k-means with $k=25$ produces clusters from 19 to 142 headlines (median
# 41). DBSCAN finds 31 placed clusters sized 5 to 99 (median 26) plus
# **174 noise headlines** (14%) shown separately. k-means has no "left out"
# pile by design; DBSCAN's smallest groups sit at the `min_samples=5`
# floor. The largest k-means cluster (142) is already a warning sign of a
# forced merge; section 8.1 names it.
#
# **What is each cluster about?** For the eight largest clusters of each
# method: the words with the highest mean TF-IDF weight in the cluster, and
# the three headlines nearest the cluster's center.


# %%
def describe_clusters(labels: np.ndarray, data: dict, top: int = 8) -> pd.DataFrame:
    """Size, top terms and central headlines of the `top` largest clusters (noise excluded)."""
    rows = []
    sizes = pd.Series(labels[labels >= 0]).value_counts()
    for cluster in sizes.index[:top]:
        members = np.flatnonzero(labels == cluster)
        mean_weight = data["tfidf"][members].mean(axis=0)
        center = data["unit"][members].mean(axis=0)
        closest = members[np.argsort(-(data["unit"][members] @ center))[:3]]
        rows.append(
            {
                "cluster": int(cluster),
                "headlines": len(members),
                "top terms": ", ".join(data["terms"][np.argsort(-mean_weight)[:6]]),
                "central headlines": " | ".join(
                    data["frame"]["title"].to_numpy()[closest]
                ),
            }
        )
    return pd.DataFrame(rows).set_index("cluster")


print("k-means, eight largest clusters")
display(describe_clusters(km_labels, A))
print("DBSCAN, eight largest clusters")
display(describe_clusters(db_labels, A))
print("A sample of DBSCAN noise headlines")
display(
    pd.DataFrame(
        {
            "noise headline": frame_a["title"].to_numpy()[is_noise][
                :: max(1, is_noise.sum() // 8)
            ][:8]
        }
    )
)

# %% [markdown]
# The largest clusters are readable: L'Wren Scott / Mick Jagger, gas prices,
# the Paltrow–Martin split, *Captain America*, Scarlett Johansson, MH370,
# iPhone launch rumours. DBSCAN splits some threads k-means merged (for
# example stocks-vs-Yellen in separate DBSCAN groups) and isolates clearer
# Scott and gas clusters.
#
# k-means cluster 3 is the failure visible here: top terms mix Kingfisher,
# Yellen, marijuana and other business headlines, and 142 items share it.
# DBSCAN noise is not "empty" text — the sample includes rate-hike worry,
# Kingfisher cash, *Winter Soldier* opinion, and MH370 litigation lines that
# sit on the edge of larger groups. Those are candidates for a user's
# "could not place" pile rather than wrong vocabulary.

# %% [markdown]
# ### 6.4 Reference comparison against scikit-learn
#
# **This cell is a reference comparison only.** No number reported elsewhere
# in the notebook comes from scikit-learn. It checks that k-means inertia and
# DBSCAN cluster/noise counts from `backburner` agree with scikit-learn on
# the same sample-A vectors and parameters.

# %%
# REFERENCE COMPARISON (scikit-learn). Not used for any reported result.
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.cluster import KMeans as SklearnKMeans

sk_kmeans = SklearnKMeans(
    n_clusters=best_k, n_init=N_INIT, random_state=SEED, algorithm="lloyd"
).fit(X_a)
sk_dbscan = SklearnDBSCAN(eps=eps, min_samples=MIN_SAMPLES, metric="cosine").fit(X_a)
ours_db = DBSCAN(eps=eps, min_samples=MIN_SAMPLES, metric="cosine").fit(X_a)

cluster_ref = pd.DataFrame(
    {
        "k-means": {
            "|inertia difference| / ours": float(
                abs(kmeans.inertia_ - sk_kmeans.inertia_) / max(kmeans.inertia_, 1e-12)
            ),
            "ARI (ours vs sklearn labels)": adjusted_rand_score(
                kmeans.labels_, sk_kmeans.labels_
            ),
        },
        "DBSCAN": {
            "our clusters": int(ours_db.n_clusters_),
            "sklearn clusters": int(sk_dbscan.labels_.max() + 1)
            if (sk_dbscan.labels_ >= 0).any()
            else 0,
            "our noise share": float(np.mean(ours_db.labels_ < 0)),
            "sklearn noise share": float(np.mean(sk_dbscan.labels_ < 0)),
            "ARI (ours vs sklearn labels)": adjusted_rand_score(
                ours_db.labels_, sk_dbscan.labels_
            ),
        },
    }
).T
with pd.option_context("display.float_format", "{:.4f}".format):
    display(cluster_ref)

# %% [markdown]
# On sample A with the chosen $k$ and knee `eps`, k-means inertia differs from
# scikit-learn by about **2.4%** relative and the labelings agree at ARI
# **0.93** (IDs may still be permuted). DBSCAN matches exactly on this run:
# **31** clusters, **14.1%** noise, ARI **1.0** vs scikit-learn. Remaining
# k-means differences can arise from initialization and ties. Only the
# package predictions enter the evaluation below.

# %% [markdown]
# ## 7. Evaluation
#
# Nothing in section 6 used `story_id` or `topic`. They are opened now.
#
# ### 7.1 Internal quality and agreement with the outside reference
#
# - **Silhouette** (section 6.1) uses only the vectors. For DBSCAN it is
#   computed on the clustered headlines only; noise points belong to no
#   cluster and have no silhouette.
# - **Adjusted Rand index (ARI)** compares two groupings pair by pair: of
#   all pairs of headlines, how often do both groupings agree on "together"
#   or "apart", corrected so that random labels score about 0 and identical
#   groupings score 1.
# - **Homogeneity** is 1 when every cluster contains headlines of a single
#   story. **Completeness** is 1 when every story's headlines are in a
#   single cluster. They pull in opposite directions: many tiny clusters
#   are homogeneous but incomplete, one giant cluster is complete but not
#   homogeneous.
#
# For DBSCAN the reference scores are given two ways. "All headlines"
# treats noise as one extra group, so leaving a headline out counts against
# the method. "Clustered only" scores just the headlines it chose to place.

# %%
story_a = frame_a["story_id"].to_numpy()
topic_a = frame_a["topic"].to_numpy()


def reference_scores(
    labels: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """ARI, homogeneity and completeness of `labels` against a reference grouping."""
    if mask is not None:
        labels, reference = labels[mask], reference[mask]
    homogeneity, completeness, _ = homogeneity_completeness_v_measure(reference, labels)
    return {
        "ARI": adjusted_rand_score(reference, labels),
        "homogeneity": homogeneity,
        "completeness": completeness,
    }


def evaluate(
    name: str,
    labels: np.ndarray,
    vectors: np.ndarray,
    story: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """One evaluation row: sizes, silhouette on the placed points, and scores against story_id."""
    placed = labels >= 0 if mask is None else mask
    n_clusters = len(np.unique(labels[placed]))
    silhouette = (
        silhouette_score(vectors[placed], labels[placed])
        if 2 <= n_clusters < placed.sum()
        else np.nan
    )
    return {
        "grouping": name,
        "headlines scored": int(placed.sum() if mask is not None else len(labels)),
        "clusters": n_clusters,
        "noise share": float(np.mean(labels < 0)),
        "silhouette": silhouette,
        **reference_scores(labels, story, mask),
    }


evaluation = pd.DataFrame(
    [
        evaluate(
            "Trivial: one cluster", np.zeros(len(story_a), dtype=int), X_a, story_a
        ),
        evaluate(
            "Trivial: every headline alone", np.arange(len(story_a)), X_a, story_a
        ),
        evaluate(f"k-means (k={best_k})", km_labels, X_a, story_a),
        evaluate("DBSCAN, all headlines (noise as one group)", db_labels, X_a, story_a),
        evaluate(
            "k-means, same subset as DBSCAN", km_labels, X_a, story_a, mask=~is_noise
        ),
        evaluate(
            "DBSCAN, clustered headlines only", db_labels, X_a, story_a, mask=~is_noise
        ),
    ]
).set_index("grouping")
print(
    f"Reference: {len(np.unique(story_a))} stories and {len(np.unique(topic_a))} topics among the {len(story_a)} clustered headlines of sample A"
)
evaluation

# %%
# The same comparison against the four broad topics instead of the stories.
pd.DataFrame(
    {
        f"k-means (k={best_k})": reference_scores(km_labels, topic_a),
        "DBSCAN, all headlines (noise as one group)": reference_scores(
            db_labels, topic_a
        ),
        "DBSCAN, clustered headlines only": reference_scores(
            db_labels, topic_a, ~is_noise
        ),
    }
).T

# %% [markdown]
# On all 1,238 headlines the adjusted Rand index is **0.659 for k-means**
# and **0.555 for DBSCAN** when its 174 unassigned headlines form one
# group. Combining those unrelated items counts many extra pairs as being
# in the same story. That choice affects the score.
#
# On the 1,064 headlines DBSCAN placed, its ARI rises to **0.774**.
# The matching k-means row uses those exact headlines, with both sets of
# assignments fixed. This comparison asks how well the methods group
# the items DBSCAN accepts. It leaves out the cost of an unsorted pile.
#
# Both methods align more closely with individual stories than with the
# four broad topics. Two headlines can both be about entertainment while
# covering entirely different events.

# %% [markdown]
# ### 7.2 How certain are these numbers?
#
# The first check resamples headlines with both sets of assignments fixed.
# Each resample uses the same headlines for both algorithms, so their
# difference is paired. Headlines about one event can be near duplicates.
# To check how much a single event matters, also remove each reference
# story in turn and recompute the difference on the remaining headlines.
#
# A second check repeats k-means with ten seeds, using ten restarts per
# seed. DBSCAN has no random step for a fixed input order. Reordering
# points can change how a border point shared by two clusters is assigned.

# %%
km_interval = bootstrap_metric(
    adjusted_rand_score, story_a, km_labels, n_resamples=500, random_state=SEED
)
db_interval = bootstrap_metric(
    adjusted_rand_score, story_a, db_labels, n_resamples=500, random_state=SEED
)
db_placed_interval = bootstrap_metric(
    adjusted_rand_score,
    story_a[~is_noise],
    db_labels[~is_noise],
    n_resamples=500,
    random_state=SEED,
)
print(f"ARI vs story, k-means:                     {km_interval}")
print(f"ARI vs story, DBSCAN all headlines:        {db_interval}")
print(f"ARI vs story, DBSCAN clustered headlines:  {db_placed_interval}")


# Keep both predictions for each headline together when resampling.
def ari_difference(reference: np.ndarray, predictions: np.ndarray) -> float:
    """ARI of k-means minus ARI of DBSCAN for the same headlines."""
    return adjusted_rand_score(reference, predictions[:, 0]) - adjusted_rand_score(
        reference, predictions[:, 1]
    )


paired_labels = np.column_stack([km_labels, db_labels])
for label, keep in [
    ("all headlines", np.ones(len(story_a), dtype=bool)),
    ("DBSCAN subset", ~is_noise),
]:
    gap = bootstrap_metric(
        ari_difference,
        story_a[keep],
        paired_labels[keep],
        n_resamples=500,
        random_state=SEED,
    )
    print(f"Paired ARI difference, {label}: {gap}")

without_one = []
for story in np.unique(story_a):
    keep = story_a != story
    without_one.append(ari_difference(story_a[keep], paired_labels[keep]))
print(
    f"Range after omitting one story at a time: {min(without_one):.3f} to {max(without_one):.3f}"
)

seed_fits = [
    KMeans(n_clusters=best_k, n_init=N_INIT, random_state=seed).fit(X_a)
    for seed in range(10)
]
seed_table = pd.DataFrame(
    {
        "inertia": [fit.inertia_ for fit in seed_fits],
        "silhouette": [silhouette_score(X_a, fit.labels_) for fit in seed_fits],
        "ARI vs story": [
            adjusted_rand_score(story_a, fit.labels_) for fit in seed_fits
        ],
        "ARI vs the seed-0 clustering": [
            adjusted_rand_score(seed_fits[0].labels_, fit.labels_) for fit in seed_fits
        ],
    },
    index=pd.Index(range(10), name="seed"),
)
display(seed_table)
seed_table.agg(["min", "max", "mean", "std"])

# %% [markdown]
# Counting every headline, k-means leads by **0.103 ARI** (paired 95%
# interval 0.067 to 0.135). Removing one story at a time leaves a gap
# between 0.090 and 0.113. No single story explains the result.
#
# On the same 1,064 headlines that DBSCAN assigned, the scores are
# **0.777 versus 0.774**. The paired gap of 0.003 has an interval from
# −0.007 to 0.013. Most of the full-sample difference comes from how the
# methods handle the remaining 174 headlines. These intervals apply to
# the fitted labels. Dependence within events can make a headline
# bootstrap too narrow, and a new week can have a different mix of stories.
#
# Across ten seeds, k-means ARI against the reference ranges from 0.631
# to 0.677. Agreement with the seed-0 labels stays at or above 0.89.
# The choice of how to count unassigned headlines matters more here than
# this change of seed.

# %% [markdown]
# ### 7.3 Are large and small stories recovered equally well?
#
# A subgroup view. For each reference story, find the cluster that holds
# most of its headlines and record what share of the story that cluster
# holds ("share kept together"). Stories are grouped by size.


# %%
def story_recovery(labels: np.ndarray, story: np.ndarray) -> pd.DataFrame:
    """Per story: size, share of its headlines in its main cluster, share labeled noise."""
    rows = []
    for story_id in np.unique(story):
        member_labels = labels[story == story_id]
        placed = member_labels[member_labels >= 0]
        main_share = (
            np.bincount(placed).max() / len(member_labels) if len(placed) else 0.0
        )
        rows.append(
            {
                "story_id": story_id,
                "headlines": len(member_labels),
                "share kept together": main_share,
                "share noise": float(np.mean(member_labels < 0)),
                "clusters touched": len(np.unique(placed)),
            }
        )
    return pd.DataFrame(rows)


recovery = story_recovery(km_labels, story_a).merge(
    story_recovery(db_labels, story_a),
    on=["story_id", "headlines"],
    suffixes=(" (k-means)", " (DBSCAN)"),
)
recovery["story size"] = pd.cut(
    recovery["headlines"],
    [0, 15, 40, 1000],
    labels=["15 or fewer headlines", "16 to 40", "more than 40"],
)
recovery.groupby("story size", observed=True).agg(
    stories=("headlines", "size"),
    headlines=("headlines", "sum"),
    **{
        column: (column, "mean")
        for column in [
            "share kept together (k-means)",
            "clusters touched (k-means)",
            "share kept together (DBSCAN)",
            "share noise (DBSCAN)",
            "clusters touched (DBSCAN)",
        ]
    },
)

# %% [markdown]
# Each story carries equal weight in these averages. For medium-sized
# stories (16–40 headlines), the largest matching cluster contains 87% of
# each story on average for k-means and 83% for DBSCAN. For large stories
# these numbers fall to 78% and 73%. A large story touches about four
# k-means clusters on average.
#
# The nine short stories are where DBSCAN loses the most coverage.
# On average 36% of a short story's headlines are marked as noise.
# A reader looking for a small thread might miss it entirely if the
# interface hides unassigned items.

# %% [markdown]
# ### 7.4 Does the recipe hold on a different week?
#
# Sample B is used here for the first time. The recipe is applied without
# any adjustment: the same vectorization, $k$ chosen by the highest
# silhouette over the same grid, `min_samples` = 5 and `eps` at the knee of
# sample B's own k-distance curve.

# %%
B = vectorize(sample_b)
frame_b, X_b = B["frame"], B["unit"]
story_b = frame_b["story_id"].to_numpy()

b_silhouette = {
    k: silhouette_score(
        X_b, KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X_b).labels_
    )
    for k in K_GRID
}
best_k_b = max(b_silhouette, key=b_silhouette.get)
kmeans_b = KMeans(n_clusters=best_k_b, n_init=N_INIT, random_state=SEED).fit(X_b)

kdist_b = k_distance(X_b, MIN_SAMPLES - 1, metric="cosine")
knee_b = int(
    np.argmax(
        np.linspace(0.0, 1.0, len(kdist_b))
        - (kdist_b - kdist_b[0]) / (kdist_b[-1] - kdist_b[0])
    )
)
eps_b = float(kdist_b[knee_b])
dbscan_b = DBSCAN(eps=eps_b, min_samples=MIN_SAMPLES, metric="cosine").fit(X_b)
noise_b = dbscan_b.labels_ == -1

print(
    f"Sample B: {len(sample_b)} headlines, {B['n_set_aside']} set aside, {len(frame_b)} clustered, {len(np.unique(story_b))} reference stories"
)
print(
    f"Rules gave k = {best_k_b} (sample A: {best_k}) and eps = {eps_b:.3f} (sample A: {eps:.3f})"
)
comparison = pd.DataFrame(
    [
        {"sample": "A", **evaluate(f"k-means (k={best_k})", km_labels, X_a, story_a)},
        {
            "sample": "B",
            **evaluate(f"k-means (k={best_k_b})", kmeans_b.labels_, X_b, story_b),
        },
        {"sample": "A", **evaluate("DBSCAN, all headlines", db_labels, X_a, story_a)},
        {
            "sample": "B",
            **evaluate("DBSCAN, all headlines", dbscan_b.labels_, X_b, story_b),
        },
        {
            "sample": "A",
            **evaluate(
                "DBSCAN, clustered only", db_labels, X_a, story_a, mask=~is_noise
            ),
        },
        {
            "sample": "B",
            **evaluate(
                "DBSCAN, clustered only", dbscan_b.labels_, X_b, story_b, mask=~noise_b
            ),
        },
    ]
).set_index(["grouping", "sample"])
comparison

# %% [markdown]
# On sample B the same rules pick **$k=20$** (not 25) and **`eps=0.033`** (not
# 0.041). k-means ARI vs `story_id` is **0.620**, close to sample A's 0.659;
# silhouette is 0.633 vs 0.644. DBSCAN on all headlines drops more: **ARI
# 0.468** on B against 0.555 on A, though placed-only ARI on B is 0.621,
# nearer A's 0.774. Noise share stays near 13–14% both weeks.
#
# The recipe transfers qualitatively — still far above chance, still many
# clusters in the twenties — but the reference score is not stable to the
# calendar week. That fits news shifting threads between weeks; it does not
# prove the methods are useless on a personal list, only that this fixed
# parameter grid is not a universal constant.

# %% [markdown]
# ## 8. Limits and failure modes
#
# ### 8.1 k-means must put every headline somewhere, and it splits and merges stories

# %%
# Cross-tabulate k-means clusters against reference stories.
cross = pd.crosstab(
    pd.Series(km_labels, name="cluster"), pd.Series(story_a, name="story")
)
cluster_purity = cross.max(axis=1) / cross.sum(
    axis=1
)  # share of a cluster from its main story
stories_per_cluster = (cross >= 5).sum(
    axis=1
)  # stories contributing at least 5 headlines
clusters_per_story = (cross >= 5).sum(axis=0)

print(
    f"k-means clusters whose main story supplies under half of their headlines: {(cluster_purity < 0.5).sum()} of {best_k}"
)
print(
    f"k-means clusters holding 5+ headlines from two or more stories (merges): {(stories_per_cluster >= 2).sum()} of {best_k}"
)
print(
    f"Stories with 5+ headlines in two or more clusters (splits): {(clusters_per_story >= 2).sum()} of {cross.shape[1]}"
)

# The least pure cluster, with a headline from each story mixed into it.
worst = int(cluster_purity.idxmin())
worst_members = np.flatnonzero(km_labels == worst)
print(
    f"\nLeast pure cluster: {worst} ({len(worst_members)} headlines from {len(np.unique(story_a[worst_members]))} stories, main story share {cluster_purity[worst]:.0%})"
)
mixed = (
    frame_a.iloc[worst_members]
    .groupby("story_id")
    .agg(
        headlines=("title", "size"),
        topic=("topic", "first"),
        example=("title", "first"),
    )
    .sort_values("headlines", ascending=False)
    .head(8)
)
display(mixed.reset_index(drop=True))

# Per-headline silhouette: how many headlines sit closer to another cluster than to their own?
km_silhouettes = silhouette_samples(X_a, km_labels)
fig, ax = plt.subplots()
ax.hist(km_silhouettes, bins=40, range=(-1, 1), color=CATEGORICAL[0])
ax.axvline(0, color="black", linewidth=0.8)
ax.set(
    xlabel="Silhouette of one headline in its k-means cluster",
    ylabel="Headlines",
    title="k-means: most headlines fit well, a minority are forced in",
    xlim=(-1, 1),
)
plt.show()
print(
    f"Headlines with a negative silhouette (closer on average to another cluster): {(km_silhouettes < 0).mean():.1%}"
)
print(f"Headlines with silhouette below 0.25: {(km_silhouettes < 0.25).mean():.1%}")
print(
    f"Mean k-means silhouette of headlines DBSCAN called noise: {km_silhouettes[is_noise].mean():.2f}; of the others: {km_silhouettes[~is_noise].mean():.2f}"
)

# %% [markdown]
# k-means must assign every headline. **Cluster 3** is the clearest failure:
# 142 headlines from **28** reference stories, with only 16% from the
# dominant story; the table shows Kingfisher retail, Fed commentary, Elton
# John, health research and more in one bin. Seven clusters merge at least
# five headlines from two or more stories; ten stories with five or more
# headlines are split across multiple clusters.
#
# Only 1.2% of headlines have negative silhouette in k-means, but 10.3% sit
# below 0.25 — borderline fits. Headlines DBSCAN called noise average
# silhouette **0.26** in k-means against **0.71** for the rest, so the
# methods largely agree on which items are awkward; k-means hides them inside
# overfull clusters instead of flagging them.

# %% [markdown]
# ### 8.2 DBSCAN is sensitive to eps

# %%
# The min_samples=5 row of the grid from section 6.2, now scored against the reference.
sensitivity_rows = []
for candidate in EPS_GRID:
    labels = DBSCAN(
        eps=candidate, min_samples=MIN_SAMPLES, metric="cosine"
    ).fit_predict(X_a)
    placed = labels >= 0
    sensitivity_rows.append(
        {
            "eps": candidate,
            "eps / knee": candidate / eps,
            "clusters": int(labels.max() + 1),
            "noise share": float(np.mean(~placed)),
            "largest cluster share": float(
                np.bincount(labels[placed]).max() / len(labels)
            )
            if placed.any()
            else 0.0,
            "stories in largest cluster": len(
                np.unique(story_a[labels == np.bincount(labels[placed]).argmax()])
            )
            if placed.any()
            else 0,
            "ARI vs story (all)": adjusted_rand_score(story_a, labels),
        }
    )
sensitivity = pd.DataFrame(sensitivity_rows).set_index("eps")

fig, ax = plt.subplots()
ax.plot(
    sensitivity.index,
    sensitivity["noise share"],
    marker="o",
    color=role_color("noise"),
    label="Noise share",
)
ax.plot(
    sensitivity.index,
    sensitivity["largest cluster share"],
    marker="s",
    color=CATEGORICAL[1],
    label="Share in the largest cluster",
)
ax.plot(
    sensitivity.index,
    sensitivity["ARI vs story (all)"],
    marker="^",
    color=CATEGORICAL[0],
    label="ARI vs story (reference, all headlines)",
)
ax.axvline(
    eps, color=role_color("reference"), linestyle="--", label=f"Knee, eps = {eps:.3f}"
)
ax.set(
    xlabel="eps (cosine distance)",
    ylabel="Share or score",
    ylim=(0, 1),
    title="DBSCAN on sample A as eps varies (min_samples=5)",
)
ax.legend(fontsize=8)
plt.show()
sensitivity

# %% [markdown]
# The plot makes the sensitivity concrete. Below the knee (`eps` 0.010–0.031)
# noise is at least 17% and ARI stays under 0.51. At the rounded grid
# point **0.041**, ARI is
# **0.560** with 14% noise. **`eps = 0.061` (1.5× the knee)** pushes ARI to a
# grid high of **0.593** but the largest cluster then holds headlines from
# **five** stories and 10% of the sample. Above 0.082, ARI falls again as
# one blob absorbs dozens of stories (28 in the largest cluster at 0.122).
# No single `eps` maximizes internal and reference scores together; the knee
# rule was fixed before the reference labels were used. The grid rounds
# distances to three decimals. Using the full-precision knee in the main
# comparison gives 0.555 instead of 0.560 because some neighbors are
# close enough to cross this boundary.

# %% [markdown]
# ### 8.3 Short headlines and disagreement between the methods

# %%
# Do the headlines DBSCAN leaves out have less text to go on?
vocab_words = np.asarray((A["tfidf"] > 0).sum(axis=1))
print(
    f"Vocabulary words per headline: noise median {np.median(vocab_words[is_noise]):.0f}, clustered median {np.median(vocab_words[~is_noise]):.0f}"
)
print(
    pd.DataFrame(
        {
            "vocabulary words": pd.cut(
                vocab_words, [0, 3, 5, 7, 30], labels=["1-3", "4-5", "6-7", "8 or more"]
            ),
            "noise": is_noise,
        }
    )
    .groupby("vocabulary words", observed=True)["noise"]
    .agg(headlines="size", noise_share="mean")
    .to_string()
)

# How far do the two methods agree with each other?
print(
    f"\nARI between k-means and DBSCAN labels, all headlines (noise as one group): {adjusted_rand_score(km_labels, db_labels):.3f}"
)
print(
    f"ARI between k-means and DBSCAN labels, on headlines DBSCAN clustered:       {adjusted_rand_score(km_labels[~is_noise], db_labels[~is_noise]):.3f}"
)
noise_homes = pd.Series(km_labels[is_noise]).value_counts()
print(
    f"The {is_noise.sum()} DBSCAN noise headlines are spread over {len(noise_homes)} of the {best_k} k-means clusters; the most any one cluster receives is {noise_homes.iloc[0]}."
)
noise_share_by_cluster = (
    pd.Series(is_noise).groupby(km_labels).mean().sort_values(ascending=False)
)
print(
    "k-means clusters with the highest share of DBSCAN-noise members:",
    {int(c): f"{share:.0%}" for c, share in noise_share_by_cluster.head(5).items()},
)

# %% [markdown]
# DBSCAN noise is not simply "too few words": median vocabulary size is six
# for both noise and clustered headlines, and noise share varies only from
# 12% to 18% across length bins. Noise headlines are often short takes on
# busy threads (the sample lists Fed-rate worry beside Scott and MH370
# items).
#
# The methods agree strongly where DBSCAN commits: ARI **0.952** between
# k-means and DBSCAN labels on placed points (0.681 counting noise as one
# group). k-means spreads the 174 noise headlines across 24 of 25 clusters,
# with up to **58%** noise in the worst cluster — another form of forced
# assignment section 8.1 illustrated.

# %% [markdown]
# ### 8.4 The PCA dimension was a judgment call
#
# The whole recipe is rerun on sample A with 10, 20, 50 and 100 components,
# applying the same rules for $k$ and `eps` each time. Silhouette values
# are **not comparable across rows**, because distances mean different
# things in spaces of different dimension; they are shown to make that
# point. The reference columns are comparable.


# %%
def run_recipe(sample: pd.DataFrame, n_components: int) -> dict:
    """Vectorize with `n_components`, pick k and eps by the notebook's rules, score against story_id."""
    vectorizer = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    tfidf = vectorizer.fit_transform(sample["title"].tolist()).astype(np.float64)
    has_terms = tfidf.any(axis=1)
    scores = PCA(n_components=n_components).fit_transform(tfidf[has_terms])
    unit = scores / np.linalg.norm(scores, axis=1, keepdims=True)
    story = sample["story_id"].to_numpy()[has_terms]
    fits = {
        k: KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(unit)
        for k in K_GRID
    }
    silhouettes = {k: silhouette_score(unit, fit.labels_) for k, fit in fits.items()}
    k = max(silhouettes, key=silhouettes.get)
    distances = k_distance(unit, MIN_SAMPLES - 1, metric="cosine")
    position = int(
        np.argmax(
            np.linspace(0.0, 1.0, len(distances))
            - (distances - distances[0]) / (distances[-1] - distances[0])
        )
    )
    labels = DBSCAN(
        eps=float(distances[position]), min_samples=MIN_SAMPLES, metric="cosine"
    ).fit_predict(unit)
    return {
        "components": n_components,
        "k chosen": k,
        "k-means silhouette": silhouettes[k],
        "k-means ARI vs story": adjusted_rand_score(story, fits[k].labels_),
        "eps at knee": float(distances[position]),
        "DBSCAN clusters": int(labels.max() + 1),
        "DBSCAN noise share": float(np.mean(labels < 0)),
        "DBSCAN ARI vs story (all)": adjusted_rand_score(story, labels),
    }


dimension_table = pd.DataFrame(
    [run_recipe(sample_a, n) for n in (10, 20, 50, 100)]
).set_index("components")
# At the original dimension this must reproduce the main experiment.
assert dimension_table.loc[N_COMPONENTS, "k chosen"] == best_k
assert np.isclose(
    dimension_table.loc[N_COMPONENTS, "k-means ARI vs story"],
    adjusted_rand_score(story_a, kmeans.labels_),
)
dimension_table

# %% [markdown]
# With ten k-means restarts throughout, the 20-component run reproduces
# the original 25 clusters and an adjusted Rand index of 0.659. This score
# drops to 0.314 with 10 components, 0.529 with 50 and 0.429 with 100.
# DBSCAN reaches 0.555 with 20 and 0.551 with 100, despite assigning
# different numbers of clusters. The original projection was chosen
# before using the reference labels. This sensitivity check shows that
# the conclusion depends on the representation.

# %% [markdown]
# ### 8.5 Other limits
#
# - **`story_id` is not ground truth.** It is one aggregator's event grouping
#   from March–August 2014. A reader's piles can legitimately differ.
# - **Headlines only.** Bodies, images and URLs are absent; two sites can use
#   the same words for different angles.
# - **English news from 2014**, four topics, not a personal read-later list.
#   Publishers and recurring wire phrases shape TF-IDF more than they might on
#   saved blogs or PDFs.
# - **One week per analysis.** Sample B shows scores move when the news
#   changes; a list saved over months will mix eras and vocabularies.
# - **Parameters are internal heuristics** (silhouette max, k-distance knee),
#   not tuned to `story_id`. Agreement with the reference is reported
#   afterward only.
# - **Duplicate titles** (four in sample A) receive the same vector and can
#   inflate cluster density without adding distinct reading.


# %%
# Save results for the offline report and the README summary. Scores
# against story_id are an outside reference, not ground truth. For DBSCAN the
# silhouette covers clustered headlines only and the reference scores cover
# all headlines with noise counted as one group.
def record(
    method: str, params: str, labels: np.ndarray, vectors: np.ndarray, story: np.ndarray
) -> dict:
    """One flat result record for save_records."""
    placed = labels >= 0
    scores = reference_scores(labels, story)
    return {
        "method": method,
        "notebook": "07_saved_reads_kmeans_dbscan",
        "params": params,
        "n_points": int(len(labels)),
        "n_clusters": int(len(np.unique(labels[placed]))),
        "noise_share": float(np.mean(~placed)) if method == "DBSCAN" else None,
        "silhouette": float(silhouette_score(vectors[placed], labels[placed])),
        "adjusted_rand_vs_story": float(scores["ARI"]),
        "homogeneity_vs_story": float(scores["homogeneity"]),
        "completeness_vs_story": float(scores["completeness"]),
    }


records = [
    record(
        "k-means",
        f"sample A (week of 2014-03-24); k={best_k}, k-means++, n_init={N_INIT}; PCA {N_COMPONENTS}",
        km_labels,
        X_a,
        story_a,
    ),
    record(
        "DBSCAN",
        f"sample A (week of 2014-03-24); eps={eps!r}, min_samples={MIN_SAMPLES}, cosine; PCA {N_COMPONENTS}",
        db_labels,
        X_a,
        story_a,
    ),
    record(
        "k-means",
        f"sample B (week of 2014-04-14); k={best_k_b}, k-means++, n_init={N_INIT}; PCA {N_COMPONENTS}",
        kmeans_b.labels_,
        X_b,
        story_b,
    ),
    record(
        "DBSCAN",
        f"sample B (week of 2014-04-14); eps={eps_b!r}, min_samples={MIN_SAMPLES}, cosine; PCA {N_COMPONENTS}",
        dbscan_b.labels_,
        X_b,
        story_b,
    ),
]
print(save_records("07_clusterings", records).name)
pd.DataFrame(records).drop(columns="notebook")

# %% [markdown]
# ## 9. Can grouping help a reader decide what to read together?
#
# **Yes, with a way to correct the groups.** On the first week's 1,238
# headlines, k-means assigns every item and reaches ARI 0.659 against the
# aggregator's stories. Some groups give a reader a useful shortcut, such
# as a cluster about gas prices. Another contains 142 headlines from
# 28 different stories. Automatically clearing a whole cluster could
# discard unrelated articles.
#
# DBSCAN leaves 14% of headlines unassigned. A reader could scan that
# pile separately, especially for stories with few headlines. Its
# all-headline ARI drops from 0.555 in the first week to 0.468 in the
# second, so coverage and agreement deserve a fresh check on another list.
#
# These groups suggest which headlines cover a common event. They say
# little about what matters to a particular reader. Notebook 08 examines
# what a priority rule would have to specify.
