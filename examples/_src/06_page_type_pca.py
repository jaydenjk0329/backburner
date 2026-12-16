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
# # 06 · What kind of page is this?
#
# **Methods:** principal component analysis (`backburner.decomposition.PCA`)
# on TF-IDF text features, followed by k-nearest-neighbor and multinomial
# logistic-regression classifiers.
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. Notebooks 01 to 05 worked on flight prices. This one turns to the
# other thing that piles up while a person waits: open browser tabs.

# %% [markdown]
# ## 1. The question
#
# A Backburner user has dozens of tabs open. Before anything can be said
# about which of them matter, the tabs need sorting into kinds: the travel
# pages together, the shopping pages together, the news together.
# **Given the text of a page, what kind of site is it?**
#
# - **User:** someone with many open tabs who wants them grouped by type.
# - **Decision supported:** which pile a page goes in.
# - **What a useful answer looks like:** a category for each page that is
#   right most of the time, with a clear account of which categories get
#   mixed up, because a sorter that silently misfiles one kind of page is
#   worse than one that is known to be unsure about it.
# - **What this notebook does not answer:** whether a page is urgent or
#   important to the person. A category is a property of the site. Urgency is
#   a property of the person and the moment, and no public dataset labels it.
#   Section 9 returns to this.
#
# The notebook is also where the project teaches **PCA**: text features have
# thousands of columns, and the question is how much of that can be squeezed
# into a few dozen numbers before a classifier starts to suffer.

# %%
# %matplotlib inline
# Standard scientific stack for tables and plots.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

# Everything model-related comes from this project's own package (src/backburner).
from backburner.datasets import load_website_pages, split_website_pages, website_hosts
from backburner.decomposition import PCA
from backburner.linear_models import LogisticRegression
from backburner.metrics import (
    accuracy_score,
    bootstrap_metric,
    confusion_matrix,
    f1_score,
)
from backburner.neighbors import KNeighborsClassifier
from backburner.plotting import CATEGORICAL, model_color, role_color, use_style
from backburner.preprocessing import StandardScaler, TfidfVectorizer
from backburner.reporting import save_records

use_style()  # one shared look for every notebook in the project
pd.set_option("display.float_format", "{:,.3f}".format)
pd.set_option("display.max_colwidth", 110)

SEED = 0  # every random choice in this notebook derives from this

# %% [markdown]
# ## 2. Data
#
# **Source.** "Website Classification" by Hetul Mehta
# ([Kaggle](https://www.kaggle.com/datasets/hetulmehta/website-classification),
# CC0 public domain). `data/README.md` documents how the table was built.
#
# **What one row is.** One page with its URL, text scraped from that
# page (already lower-cased and stripped of punctuation by the dataset
# author), and a category assigned by the author.
#
# | Column | Meaning |
# | --- | --- |
# | `url` | Address of the site. Not used as a feature. |
# | `text` | Cleaned page text, truncated to the first 600 words. The only model input. |
# | `category` | The **target**: one of 15 site types. |
# | `n_words_original` | Word count before truncation. Used only for description. |
#
# **Deliberately excluded.** The source has a 16th category, "Adult", which
# the build script leaves out. The URL is not a feature: a domain name such
# as `tripadvisor` would often give the answer away without the model
# learning anything about page content.
#
# **Limits of this table** (they bound every conclusion below):
#
# - 1,359 pages is small, and one category has only 16.
# - The author chose and labeled the sites. No sampling frame is documented,
#   so the table is not a random sample of the web or of anyone's tabs.
# - Each page has exactly one label, although a real page can be both
#   "News" and "Sports".

# %%
pages = load_website_pages()
print(f"{len(pages):,} pages, {pages['category'].nunique()} categories")
pages.head(3)

# %% [markdown]
# ## 3. Exploration
#
# The split comes first, so that everything in this section looks at
# **training rows only**. The rule is explained in section 5; here it is
# enough that 60% of the sites are for training, 20% for validation and 20%
# for the final test, with every category represented in each part.

# %%
# Assign whole hosts to one partition, including repeated URLs.
hosts = website_hosts(pages)
parts = split_website_pages(pages, test_seed=SEED, validation_seed=SEED)
train, valid, test = parts.train, parts.valid, parts.test
y_train, y_valid, y_test = (
    part["category"].to_numpy() for part in (train, valid, test)
)
train_hosts, valid_hosts, test_hosts = (
    website_hosts(part) for part in (train, valid, test)
)
assert set(train_hosts).isdisjoint(valid_hosts)
assert set(test_hosts).isdisjoint(set(train_hosts) | set(valid_hosts))
print(parts.description)
print(
    "Unique hosts:",
    hosts.nunique(),
    "Mixed-label hosts:",
    int((pages.groupby(hosts)["category"].nunique() > 1).sum()),
)
print(
    "Train / validation / test hosts:",
    train_hosts.nunique(),
    valid_hosts.nunique(),
    test_hosts.nunique(),
)

split_counts = pd.DataFrame(
    {
        name: part["category"].value_counts()
        for name, part in [("train", train), ("valid", valid), ("test", test)]
    }
)
split_counts.loc["TOTAL"] = split_counts.sum()
split_counts

# %% [markdown]
# ### 3.1 How many training pages does each category have?

# %%
train_counts = train["category"].value_counts().sort_values()

fig, ax = plt.subplots(figsize=(7, 4.4))
ax.barh(train_counts.index, train_counts.to_numpy(), color=role_color("train"))
for position, count in enumerate(train_counts.to_numpy()):
    ax.text(count + 0.8, position, str(count), va="center", fontsize=8)
ax.set(xlabel="Training pages", ylabel="Category", title="Training pages per category")
plt.show()

print(
    f"Largest category share of the training set: {train_counts.max() / train_counts.sum():.1%}"
)

# %% [markdown]
# Education is the largest class, with 70 of 815 training pages (8.6%).
# Fourteen classes have at least 47 examples each. **Forums has only 10.**
# A model could miss every forum and lose little accuracy, so we also
# report macro-F1, which weights each category equally.

# %% [markdown]
# ### 3.2 How much text does a page have?

# %%
train_words = train["text"].str.split().str.len()

fig, ax = plt.subplots()
ax.hist(train_words, bins=np.arange(0, 625, 25), color=role_color("train"))
ax.set(
    xlabel="Words kept per page (truncated at 600)",
    ylabel="Training pages",
    title="Page length in the training set",
)
plt.show()

print(
    train_words.describe(percentiles=[0.05, 0.25, 0.5, 0.75])
    .round(0)
    .to_frame("words per page")
    .T.to_string()
)
print(f"Training pages with fewer than 20 words: {(train_words < 20).sum()}")
train.loc[train_words < 20, ["url", "text", "category"]].head(6)

# %% [markdown]
# The median training page has 461 words. A quarter have at most 200,
# and 21 contain fewer than 20. Several short extracts include little
# more than navigation text or a redirect. At the other end, the spike
# at 600 words is the processing limit. It hides the original lengths
# of the longest pages. Section 7.2 checks how mistakes vary with length.

# %% [markdown]
# ### 3.3 Do categories use different words?
#
# For each of four categories the table lists the words that appear in the
# largest share of that category's training pages, compared with their share
# across all training pages.

# %%
# Document frequency of each word within a category versus overall.
word_sets = train["text"].str.split().map(set)
overall_df = pd.Series([w for words in word_sets for w in words]).value_counts() / len(
    train
)

rows = []
for category in ["Travel", "E-Commerce", "News", "Forums"]:
    member_sets = word_sets[(train["category"] == category).to_numpy()]
    within = pd.Series(
        [w for words in member_sets for w in words]
    ).value_counts() / len(member_sets)
    # Rank by how much more common the word is inside the category.
    lift = (
        (within - overall_df.reindex(within.index)).sort_values(ascending=False).head(8)
    )
    rows.append(
        {
            "category": category,
            "pages": len(member_sets),
            "most over-represented words (share in category)": ", ".join(
                f"{w} ({within[w]:.0%})" for w in lift.index
            ),
        }
    )
pd.DataFrame(rows).set_index("category")

# %% [markdown]
# The words separate some categories quite clearly. “Travel” appears
# on 80% of Travel pages and “shop” on 72% of E-Commerce pages. The
# Forums examples share words such as “discussion” and “user”, yet
# each occurs in only five training examples. A single new page would
# move either percentage substantially.
#
# The News vocabulary includes “coronavirus” and “trump”. A classifier
# that relies on the events in this sample could age quickly.

# %% [markdown]
# ## 4. Method
#
# ### 4.1 From text to numbers: TF-IDF
#
# A page becomes a vector with one coordinate per vocabulary word. For word
# $t$ in page $d$,
#
# $$w(t, d) = \underbrace{\bigl(1 + \ln \text{count}(t, d)\bigr)}_{\text{term frequency}}
#   \cdot \underbrace{\Bigl(\ln\frac{1 + n}{1 + \text{df}(t)} + 1\Bigr)}_{\text{inverse document frequency}},$$
#
# where $n$ is the number of training pages and $\text{df}(t)$ is how many of
# them contain $t$. A word counts for more when it is frequent in the page
# and for less when it is common everywhere. Each page vector is then scaled
# to unit length, so a long page and a short page about the same thing point
# in the same direction.
#
# The result is a matrix $X$ with one row per page and $p$ columns, where
# $p$ is in the thousands and most entries are zero.
#
# ### 4.2 Principal component analysis
#
# **Intuition.** Words do not vary independently. Pages that say "hotel"
# also tend to say "booking" and "flight". PCA looks for a small number of
# directions in word space along which pages differ the most, and describes
# every page by its coordinates along those directions instead of by
# thousands of word weights.
#
# **Centering.** Let $\mu$ be the mean training row and
# $X_c = X - \mathbf{1}\mu^\top$. PCA describes variation *around the
# average page*, so the average is removed first.
#
# **Covariance and its eigenvectors.** The sample covariance matrix is
#
# $$C = \frac{1}{n - 1} X_c^\top X_c \in \mathbb{R}^{p \times p}.$$
#
# For a unit direction $v$, the variance of the pages projected onto it is
# $v^\top C v$. The direction that maximizes this is the eigenvector of $C$
# with the largest eigenvalue $\lambda_1$, and the variance it captures is
# $\lambda_1$ itself. The second principal direction maximizes variance
# among directions orthogonal to the first, and so on:
# $C v_j = \lambda_j v_j$ with $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$.
#
# **Computed through the SVD.** The package never forms $C$. It takes the
# thin singular value decomposition of the centered data,
#
# $$X_c = U \Sigma V^\top,$$
#
# and then $C = V \frac{\Sigma^2}{n-1} V^\top$: the rows of $V^\top$ are the
# principal directions and $\lambda_j = \sigma_j^2 / (n - 1)$. This avoids
# building a $p \times p$ matrix and is numerically more accurate, because
# forming $X_c^\top X_c$ squares the condition number.
#
# **Explained variance.** The total variance is
# $\sum_j \lambda_j = \operatorname{trace}(C)$, the sum of the per-word
# variances. Component $j$ explains the fraction
# $\lambda_j / \sum_i \lambda_i$.
#
# **Projection and reconstruction.** Keeping the first $k$ directions
# $V_k \in \mathbb{R}^{p \times k}$,
#
# $$z = V_k^\top (x - \mu) \in \mathbb{R}^k
#   \qquad\text{and}\qquad \hat x = \mu + V_k z .$$
#
# $z$ is the compressed page; $\hat x$ is the best approximation of the page
# that can be rebuilt from it.
#
# **The reconstruction-error identity.** On the data PCA was fitted to, the
# squared error of that approximation is exactly the variance that was
# thrown away:
#
# $$\frac{1}{n-1}\sum_{i=1}^{n} \lVert x_i - \hat x_i \rVert^2 = \sum_{j > k} \lambda_j .$$
#
# No other $k$-dimensional linear projection has a smaller error
# (Eckart-Young theorem). Section 6 checks the identity numerically.
#
# **Signs are arbitrary.** If $v$ is an eigenvector then so is $-v$: both
# span the same line and capture the same variance. A component therefore
# has no natural "positive" end. The package fixes the sign by making the
# largest-magnitude weight of each component positive, so results are
# reproducible, but a reader must not attach meaning to which end of a
# component is positive.
#
# **Hyperparameter.** The number of components $k$. It is chosen on the
# validation split in section 6.
#
# **Assumptions and limits.** PCA is linear and unsupervised. It keeps the
# directions of largest variance without looking at the categories, so
# nothing guarantees that those are the directions that separate
# categories. That is an empirical question, answered in sections 6 to 8.
#
# ### 4.3 The classifiers
#
# **k-nearest neighbors.** To classify a page, find the $k$ training pages
# closest to it and let them vote, each with weight $1/\text{distance}$.
# TF-IDF rows have unit length, so the Euclidean distance between two pages
# satisfies $\lVert a - b \rVert^2 = 2 - 2\cos(a, b)$: nearest in Euclidean
# distance is the same as most similar in cosine similarity. There is no
# training step; the hyperparameter is $k$.
#
# **Multinomial logistic regression.** One weight vector $w_c$ and intercept
# $b_c$ per category, with
# $P(y = c \mid z) = \operatorname{softmax}(Wz + b)_c$. The weights minimize
# the mean log-loss plus an L2 penalty $\frac{\alpha}{2}\lVert W\rVert_F^2$
# by full-batch gradient descent (notebook 03 covers the method in detail).
# The hyperparameter is $\alpha$.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Split rule.** The 1,359 pages include 1,318 distinct hostnames after
# lowercasing and stripping `www.`. We set aside 20% of hosts for testing,
# then 25% of the remainder for validation. Training gets the other 60%.
# Splitting rows would allow pages from the same site in both sets.
#
# Stratification uses the most common label on each host (alphabetically
# first in a tie). Six hosts span multiple categories. Each page retains
# its own target. This balances rare labels approximately while keeping
# hosts together. Other subdomains can still share content or templates.
#
# **Roles.** Training rows fit the vocabulary, the idf weights, PCA, the
# scaler and the classifiers. Validation rows choose the number of
# components, $k$ and $\alpha$. Test rows are scored once in section 7.
#
# **Preprocessing**, every step fitted on training rows only:
#
# 1. **TF-IDF** with the package's English stop-word list, words kept only
#    if they occur in at least 3 training pages, the 2,000 most frequent of
#    those, and sublinear term frequency. These settings were fixed before
#    looking at validation scores; 2,000 words keeps the SVD fast.
# 2. **Empty pages.** A training page with no vocabulary word has an
#    all-zero vector and carries no information about any category. Such
#    rows are removed **from the training set only**. Validation and test
#    pages are never removed: a page with no usable text still has to be
#    sorted, and the model's answer for it counts. Section 8.1 shows why
#    this step is needed.
# 3. **PCA** fitted once with all components. Because components are
#    ordered and orthogonal, the first $k$ columns of the full projection
#    are exactly what a PCA fitted with `n_components=k` would return, so
#    one fit serves every $k$ tried in section 6.
# 4. **Standardization of PCA coordinates** for logistic regression only,
#    so gradient descent sees features on one scale. k-NN uses the
#    coordinates as they are, since rescaling them would change which pages
#    count as near.

# %%
vectorizer = TfidfVectorizer(
    stop_words="english", min_df=3, max_features=2000, sublinear_tf=True
)
# float64 for the linear algebra that follows (the vectorizer returns float32).
X_train_all = vectorizer.fit_transform(train["text"].tolist()).astype(np.float64)
X_valid = vectorizer.transform(valid["text"].tolist()).astype(np.float64)
X_test = vectorizer.transform(test["text"].tolist()).astype(np.float64)
terms = np.array(sorted(vectorizer.vocabulary_, key=vectorizer.vocabulary_.get))

# Step 2: drop training pages whose vector is all zero.
has_terms = X_train_all.any(axis=1)
X_train, y_fit = X_train_all[has_terms], y_train[has_terms]

print(f"Vocabulary: {len(terms):,} words")
print(
    f"Training pages removed because they contain no vocabulary word: {(~has_terms).sum()} of {len(has_terms)}"
)
print(
    f"Validation / test pages with no vocabulary word (kept): {(~X_valid.any(axis=1)).sum()} / {(~X_test.any(axis=1)).sum()}"
)
print(f"Share of zero entries in the training matrix: {(X_train == 0).mean():.1%}")
print(f"Shapes: train {X_train.shape}, valid {X_valid.shape}, test {X_test.shape}")

# %%
# Step 3: one PCA with every component (at most min(n_samples, n_features)).
pca = PCA().fit(X_train)
Z_train, Z_valid, Z_test = (
    pca.transform(X_train),
    pca.transform(X_valid),
    pca.transform(X_test),
)
print(f"Components available: {pca.n_components_}")
print(
    f"Total variance (sum of per-word variances): {X_train.var(axis=0, ddof=1).sum():.4f}"
)
print(
    f"Sum of all explained variances:             {pca.explained_variance_.sum():.4f}"
)

# %% [markdown]
# ## 6. Models
#
# ### 6.1 What PCA found
#
# **How much variance does each component explain?**

# %%
ratio = pca.explained_variance_ratio_
cumulative = np.cumsum(ratio)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].bar(np.arange(1, 31), ratio[:30] * 100, color=role_color("train"))
axes[0].set(
    xlabel="Component",
    ylabel="Variance explained (%)",
    title="First 30 components, one by one",
)
axes[1].plot(
    np.arange(1, len(cumulative) + 1), cumulative * 100, color=role_color("actual")
)
for share in (0.5, 0.8, 0.95):
    needed = int(np.searchsorted(cumulative, share) + 1)
    axes[1].plot([needed], [share * 100], "o", color=role_color("reference"))
    axes[1].annotate(
        f"{share:.0%} at k={needed}",
        (needed, share * 100),
        textcoords="offset points",
        xytext=(8, -12),
        fontsize=8,
    )
axes[1].set(
    xlabel="Number of components k",
    ylabel="Cumulative variance explained (%)",
    title="Cumulative explained variance",
    ylim=(0, 100),
)
plt.show()

for k in (1, 2, 10, 30, 100, 300):
    print(f"first {k:>3} components explain {cumulative[k - 1]:.1%} of the variance")

# %% [markdown]
# **Two dimensions lose most of the variation.** The first component
# explains 1.5% and the first two together explain 2.8%. Even 100
# components capture only 39.6%. Many words each account for a small
# amount of variation. A two-dimensional scatter plot will leave out
# much of that structure. Whether the missing variation matters for
# predicting categories is a separate question for sections 6.3 and 6.4.

# %% [markdown]
# **Reference check (scikit-learn).** The cell below is the only use of
# scikit-learn in this notebook. It fits scikit-learn's PCA on the same
# training matrix and compares explained variances and directions. Nothing
# reported elsewhere depends on it.

# %%
# REFERENCE COMPARISON ONLY: scikit-learn is used here to check the package.
from sklearn.decomposition import PCA as SklearnPCA

reference = SklearnPCA(n_components=50, svd_solver="full").fit(X_train)
variance_gap = np.max(
    np.abs(reference.explained_variance_ - pca.explained_variance_[:50])
)
# Directions may differ by sign, so compare absolute cosines.
cosines = np.abs(np.sum(reference.components_ * pca.components_[:50], axis=1))
print(
    f"Largest absolute difference in explained variance, first 50 components: {variance_gap:.2e}"
)
print(
    f"Smallest |cosine| between matching directions, first 50 components:     {cosines.min():.8f}"
)
print(
    f"Components whose sign differs from scikit-learn's: {(np.sum(reference.components_ * pca.components_[:50], axis=1) < 0).sum()} of 50"
)

# %% [markdown]
# The explained variances agree to numerical precision, and the smallest
# absolute cosine between corresponding directions rounds to 1. A sign
# flip would reflect the coordinates without changing any distance or
# reconstruction. The absolute cosine makes the comparison independent
# of how each implementation chooses the signs.
#
# **What do the first components mean?** Examine the words with the
# largest positive and negative weights in each component.

# %%
component_rows = []
for j in range(5):
    weights = pca.components_[j]
    order = np.argsort(weights)
    component_rows.append(
        {
            "component": j + 1,
            "variance explained": f"{ratio[j]:.1%}",
            "largest positive weights": ", ".join(terms[order[::-1][:8]]),
            "largest negative weights": ", ".join(terms[order[:8]]),
        }
    )
pd.DataFrame(component_rows).set_index("component")

# %% [markdown]
# The first axis separates institutional words such as “research” and
# “government” from terms including “recipe” and “shop”. The second
# separates “chat”, “room” and “download” from “news” and “football”.
# Component four puts “hotel” and “travel” at the opposite end from
# “photography” and “game”. PCA has found patterns of words occurring
# together without seeing the categories.
#
# **What does a 2-D view show?**

# %%
categories = np.unique(y_train)
fig, ax = plt.subplots(figsize=(9.5, 6))
for position, category in enumerate(categories):
    members = y_fit == category
    # 8 colors x 2 marker shapes distinguish the 15 categories.
    ax.scatter(
        Z_train[members, 0],
        Z_train[members, 1],
        s=16,
        alpha=0.75,
        color=CATEGORICAL[position % 8],
        marker="o" if position < 8 else "^",
        label=category,
    )
ax.set(
    xlabel=f"Component 1 ({ratio[0]:.1%} of variance)",
    ylabel=f"Component 2 ({ratio[1]:.1%} of variance)",
    title="Training pages on the first two principal components",
)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, title="Category")
plt.show()

# %% [markdown]
# Some pages with distinctive vocabularies extend away from the dense
# center. Many labels overlap there. The plot retains 2.8% of the
# training variance, so two nearby points can still be far apart in
# other directions. We can test the cost of throwing away directions
# by projecting the pages back to the original vocabulary.
#
# **Does the reconstruction error match the discarded variance?**

# %%
ks = np.array([1, 2, 5, 10, 20, 30, 50, 100, 200, 300, 500, pca.n_components_])


def reconstruction_error(X: np.ndarray, Z: np.ndarray, k: int) -> float:
    """Sum of squared reconstruction errors from the first k components, divided by n_train - 1."""
    X_hat = Z[:, :k] @ pca.components_[:k] + pca.mean_
    return float(np.sum((X - X_hat) ** 2) / (len(X_train) - 1))


identity_table = pd.DataFrame(
    {
        "k": ks,
        "measured error (train)": [
            reconstruction_error(X_train, Z_train, k) for k in ks
        ],
        "discarded variance": [pca.explained_variance_[k:].sum() for k in ks],
    }
)
identity_table["difference"] = (
    identity_table["measured error (train)"] - identity_table["discarded variance"]
)
# Validation pages were not used to fit PCA; scale their error to a per-page mean to compare.
train_per_page = np.array(
    [
        np.mean(
            np.sum(
                (X_train - (Z_train[:, :k] @ pca.components_[:k] + pca.mean_)) ** 2,
                axis=1,
            )
        )
        for k in ks
    ]
)
valid_per_page = np.array(
    [
        np.mean(
            np.sum(
                (X_valid - (Z_valid[:, :k] @ pca.components_[:k] + pca.mean_)) ** 2,
                axis=1,
            )
        )
        for k in ks
    ]
)

fig, ax = plt.subplots()
ax.plot(
    ks,
    train_per_page,
    marker="o",
    color=role_color("train"),
    label="Training pages (PCA was fitted on these)",
)
ax.plot(
    ks,
    valid_per_page,
    marker="s",
    color=role_color("valid"),
    label="Validation pages (unseen by PCA)",
)
ax.set_xscale("log")
ax.set(
    xlabel="Number of components k (log scale)",
    ylabel="Mean squared reconstruction error per page",
    title="Reconstruction error against the number of components",
)
ax.set_ylim(bottom=0)
ax.legend()
plt.show()

pd.set_option("display.float_format", "{:,.6f}".format)
display(identity_table.set_index("k"))
pd.set_option("display.float_format", "{:,.3f}".format)
print(
    f"Per-page error at k={ks[-1]}: train {train_per_page[-1]:.4f}, validation {valid_per_page[-1]:.4f}"
)

# %% [markdown]
# **The identity holds on the training pages.** For each $k$, measured
# reconstruction error and the sum of discarded eigenvalues agree to
# six decimal places. This checks that `explained_variance_`,
# `transform` and `components_` describe the same projection.
#
# The 813 centered training pages span at most 812 independent
# directions. Keeping the full basis reconstructs those training rows
# to numerical precision. Validation error is still 0.4179 per page.
# Some word combinations on unseen hosts fall outside that fitted
# subspace, even when all available components are retained.

# %% [markdown]
# ### 6.2 Baselines
#
# Two reference points before any tuning:
#
# - **Most frequent class:** always answer with the largest training
#   category. Any real model must beat this.
# - **No PCA:** the same classifiers on the full 2,000-column TF-IDF matrix.
#   This shows what PCA costs or buys.
#
# Two metrics are used throughout. **Accuracy** is the share of pages filed
# correctly. **Macro-F1** computes the F1 score (harmonic mean of precision
# and recall) for each category separately and averages them with equal
# weight, so the 16-page category counts as much as the 114-page one. A
# model that ignores a small category can keep a high accuracy but not a
# high macro-F1.


# %%
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy and macro-F1 of one set of predictions."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


majority_class = pd.Series(y_fit).value_counts().idxmax()
print(f"Most frequent training category: {majority_class}")
validation_rows = {
    "Most frequent class": score(y_valid, np.full(len(y_valid), majority_class))
}
pd.DataFrame(validation_rows).T

# %% [markdown]
# ### 6.3 k-nearest neighbors: choosing the number of components and k
#
# Every combination below is fitted on the training pages and scored on the
# validation pages. The selection rule, fixed in advance: **highest
# validation macro-F1; ties go to fewer components, then to smaller k.**

# %%
K_GRID = [1, 3, 5, 10, 15, 20, 30]
DIM_GRID = [2, 5, 10, 20, 30, 50, 100, 200, 300]

knn_rows = []
for k in K_GRID:  # no PCA: neighbors in the full TF-IDF space
    model = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_train, y_fit)
    knn_rows.append(
        {
            "representation": "TF-IDF",
            "dims": X_train.shape[1],
            "k": k,
            **score(y_valid, model.predict(X_valid)),
        }
    )
for dims in DIM_GRID:  # neighbors in the space of the first `dims` components
    for k in K_GRID:
        model = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(
            Z_train[:, :dims], y_fit
        )
        knn_rows.append(
            {
                "representation": "PCA",
                "dims": dims,
                "k": k,
                **score(y_valid, model.predict(Z_valid[:, :dims])),
            }
        )
knn_grid = pd.DataFrame(knn_rows)


def pick(grid: pd.DataFrame, order: list[str]) -> pd.Series:
    """Best validation macro-F1; ties broken by the columns in `order`, ascending."""
    return grid.sort_values(
        ["macro_f1", *order], ascending=[False, *[True] * len(order)]
    ).iloc[0]


best_knn_pca = pick(knn_grid[knn_grid["representation"] == "PCA"], ["dims", "k"])
best_knn_tfidf = pick(knn_grid[knn_grid["representation"] == "TF-IDF"], ["k"])
print(
    f"Chosen k-NN on PCA:    {int(best_knn_pca['dims'])} components, k={int(best_knn_pca['k'])}, validation macro-F1 {best_knn_pca['macro_f1']:.3f}, accuracy {best_knn_pca['accuracy']:.3f}"
)
print(
    f"Chosen k-NN on TF-IDF: k={int(best_knn_tfidf['k'])}, validation macro-F1 {best_knn_tfidf['macro_f1']:.3f}, accuracy {best_knn_tfidf['accuracy']:.3f}"
)

# Validation macro-F1 for every (components, k) pair, as a table.
knn_grid[knn_grid["representation"] == "PCA"].pivot(
    index="dims", columns="k", values="macro_f1"
)

# %%
# Best validation macro-F1 over k, for each number of components.
best_per_dim = (
    knn_grid[knn_grid["representation"] == "PCA"].groupby("dims")["macro_f1"].max()
)

fig, ax = plt.subplots()
ax.plot(
    best_per_dim.index,
    best_per_dim.to_numpy(),
    marker="o",
    color=model_color("KNN"),
    label="k-NN on PCA components (best k)",
)
ax.axhline(
    best_knn_tfidf["macro_f1"],
    color=role_color("neutral"),
    linestyle="--",
    label="k-NN on all 2,000 TF-IDF columns (best k)",
)
ax.axhline(
    validation_rows["Most frequent class"]["macro_f1"],
    color=model_color("Baseline"),
    linestyle=":",
    label="Most frequent class",
)
ax.set_xscale("log")
ax.set(
    xlabel="Number of principal components (log scale)",
    ylabel="Validation macro-F1",
    title="k-NN: validation macro-F1 against the number of components",
    ylim=(0, 1),
)
ax.legend(loc="lower right")
plt.show()

print(
    knn_grid[knn_grid["representation"] == "TF-IDF"][["k", "accuracy", "macro_f1"]]
    .set_index("k")
    .T.to_string()
)

# %% [markdown]
# With two components the best validation macro-F1 is only 0.436.
# At ten it reaches 0.801. The selected model uses **200 components
# and five neighbors**, scoring 0.903. Five neighbors on the full
# vocabulary score 0.907. Removing 90% of the columns barely changes
# the best validation score.
#
# At 200 components, changing $k$ from five to three drops the score
# to 0.864. Selecting a maximum over many combinations can favor a
# lucky split. We will check the selected settings on unseen hosts.

# %% [markdown]
# ### 6.4 Multinomial logistic regression: choosing components and α
#
# The same rule applies: highest validation macro-F1, ties to fewer
# components, then to the larger (more regularized) α. Each fit runs a
# fixed budget of 300 gradient steps; the table reports whether the
# stopping tolerance was reached within it.

# %%
ALPHA_GRID = [0.001, 0.01, 0.1]
LR_DIM_GRID = [10, 30, 100]
LR_STEPS = 300

lr_rows = []
for dims in LR_DIM_GRID:
    scaler = StandardScaler().fit(Z_train[:, :dims])  # training statistics only
    for alpha in ALPHA_GRID:
        model = LogisticRegression(
            alpha=alpha, learning_rate=0.5, max_iter=LR_STEPS
        ).fit(scaler.transform(Z_train[:, :dims]), y_fit)
        lr_rows.append(
            {
                "representation": "PCA",
                "dims": dims,
                "alpha": alpha,
                **score(y_valid, model.predict(scaler.transform(Z_valid[:, :dims]))),
                "final loss": model.loss_history_[-1],
                "converged": model.converged_,
            }
        )
# No PCA: logistic regression on the unit-length TF-IDF rows. They are not
# standardized (that would destroy the sparsity pattern TF-IDF relies on),
# so a larger step and smaller penalties suit their small scale.
TFIDF_ALPHA_GRID = [0.00001, 0.0001, 0.001]
for alpha in TFIDF_ALPHA_GRID:
    model = LogisticRegression(alpha=alpha, learning_rate=5.0, max_iter=LR_STEPS).fit(
        X_train, y_fit
    )
    lr_rows.append(
        {
            "representation": "TF-IDF",
            "dims": X_train.shape[1],
            "alpha": alpha,
            **score(y_valid, model.predict(X_valid)),
            "final loss": model.loss_history_[-1],
            "converged": model.converged_,
        }
    )
lr_grid = pd.DataFrame(lr_rows)

# Negating alpha makes "ascending" prefer the larger penalty on ties.
lr_grid["neg_alpha"] = -lr_grid["alpha"]
best_lr_pca = pick(lr_grid[lr_grid["representation"] == "PCA"], ["dims", "neg_alpha"])
best_lr_tfidf = pick(lr_grid[lr_grid["representation"] == "TF-IDF"], ["neg_alpha"])
print(
    f"Chosen logistic regression on PCA:    {int(best_lr_pca['dims'])} components, alpha={best_lr_pca['alpha']:g}"
)
print(f"Chosen logistic regression on TF-IDF: alpha={best_lr_tfidf['alpha']:g}")
pd.set_option("display.float_format", "{:,.5g}".format)
display(lr_grid.drop(columns="neg_alpha"))
pd.set_option("display.float_format", "{:,.3f}".format)

# %% [markdown]
# The highest validation macro-F1 for logistic regression is **0.885**
# with 100 components and an L2 penalty of 0.1. With that same penalty,
# ten components score 0.788. The full vocabulary scores 0.857 with each
# of the two smaller penalties, so the tie rule selects 0.0001.
#
# None of these runs reached the stopping tolerance in 300 steps. The
# comparison holds the optimization budget fixed. More steps could
# change the ranking.

# %% [markdown]
# ### 6.5 Validation summary

# %%
validation_rows["k-NN on TF-IDF"] = {
    "accuracy": best_knn_tfidf["accuracy"],
    "macro_f1": best_knn_tfidf["macro_f1"],
}
validation_rows["k-NN on PCA"] = {
    "accuracy": best_knn_pca["accuracy"],
    "macro_f1": best_knn_pca["macro_f1"],
}
validation_rows["Logistic regression on TF-IDF"] = {
    "accuracy": best_lr_tfidf["accuracy"],
    "macro_f1": best_lr_tfidf["macro_f1"],
}
validation_rows["Logistic regression on PCA"] = {
    "accuracy": best_lr_pca["accuracy"],
    "macro_f1": best_lr_pca["macro_f1"],
}
validation_table = pd.DataFrame(validation_rows).T
validation_table

# %% [markdown]
# All four models beat the Education baseline (0.074 accuracy and 0.009
# macro-F1). Their accuracies lie between 0.911 and 0.914, while the
# best macro-F1 is 0.907 for k-NN on the full vocabulary. Among the two
# PCA models, k-NN leads 0.903 to 0.885. We will use that selection for
# the detailed error analysis.

# %% [markdown]
# ## 7. Evaluation on the test pages
#
# With preprocessing and hyperparameters fixed, score the four models
# on 275 pages from the 264 test hosts. Every test page counts, including
# the one with no terms in the training vocabulary.

# %%
knn_dims, knn_k = int(best_knn_pca["dims"]), int(best_knn_pca["k"])
lr_dims, lr_alpha = int(best_lr_pca["dims"]), float(best_lr_pca["alpha"])
lr_scaler = StandardScaler().fit(Z_train[:, :lr_dims])

final_models = {
    "k-NN on TF-IDF": (
        KNeighborsClassifier(
            n_neighbors=int(best_knn_tfidf["k"]), weights="distance"
        ).fit(X_train, y_fit),
        X_test,
        f"TF-IDF, {X_train.shape[1]} words",
    ),
    "k-NN on PCA": (
        KNeighborsClassifier(n_neighbors=knn_k, weights="distance").fit(
            Z_train[:, :knn_dims], y_fit
        ),
        Z_test[:, :knn_dims],
        f"TF-IDF + PCA, {knn_dims} components",
    ),
    "Logistic regression on TF-IDF": (
        LogisticRegression(
            alpha=float(best_lr_tfidf["alpha"]), learning_rate=5.0, max_iter=LR_STEPS
        ).fit(X_train, y_fit),
        X_test,
        f"TF-IDF, {X_train.shape[1]} words",
    ),
    "Logistic regression on PCA": (
        LogisticRegression(alpha=lr_alpha, learning_rate=0.5, max_iter=LR_STEPS).fit(
            lr_scaler.transform(Z_train[:, :lr_dims]), y_fit
        ),
        lr_scaler.transform(Z_test[:, :lr_dims]),
        f"TF-IDF + PCA, {lr_dims} components",
    ),
}
test_pred = {"Most frequent class": np.full(len(y_test), majority_class)}
representation = {"Most frequent class": "none"}
for name, (model, features, description) in final_models.items():
    test_pred[name] = model.predict(features)
    representation[name] = description

test_table = pd.DataFrame(
    {name: score(y_test, pred) for name, pred in test_pred.items()}
).T
test_table.insert(0, "representation", pd.Series(representation))
test_table

# %% [markdown]
# **Uncertainty.** Resample whole test hosts with replacement 1,000 times.
# Every page on a selected host travels with it. This keeps related pages
# together and gives a 95% interval for a different draw from the same
# collection. It cannot tell us how representative these sites are.


# %%
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 with the bootstrap's (y_true, y_pred) signature."""
    return f1_score(y_true, y_pred, average="macro")


interval_rows = []
for name, pred in test_pred.items():
    acc = bootstrap_metric(
        accuracy_score,
        y_test,
        pred,
        groups=test_hosts.to_numpy(),
        n_resamples=1000,
        random_state=SEED,
    )
    f1 = bootstrap_metric(
        macro_f1,
        y_test,
        pred,
        groups=test_hosts.to_numpy(),
        n_resamples=1000,
        random_state=SEED,
    )
    interval_rows.append(
        {
            "model": name,
            "accuracy": acc.estimate,
            "acc low": acc.low,
            "acc high": acc.high,
            "macro-F1": f1.estimate,
            "F1 low": f1.low,
            "F1 high": f1.high,
        }
    )
intervals = pd.DataFrame(interval_rows).set_index("model")

fig, ax = plt.subplots(figsize=(7.5, 3.8))
colors = {
    "Most frequent class": model_color("Baseline"),
    "k-NN on TF-IDF": model_color("KNN"),
    "k-NN on PCA": model_color("KNN"),
    "Logistic regression on TF-IDF": model_color("Logistic regression"),
    "Logistic regression on PCA": model_color("Logistic regression"),
}
for position, (name, row) in enumerate(intervals.iloc[::-1].iterrows()):
    ax.errorbar(
        row["macro-F1"],
        position,
        xerr=[[row["macro-F1"] - row["F1 low"]], [row["F1 high"] - row["macro-F1"]]],
        fmt="o",
        color=colors[name],
        capsize=4,
    )
ax.set_yticks(range(len(intervals)), intervals.index[::-1])
ax.set(
    xlabel="Test macro-F1 with 95% bootstrap interval",
    xlim=(0, 1),
    title="Test macro-F1 by model",
)
plt.show()

intervals

# %%
# Is the gap between the two representations larger than the noise? A paired
# bootstrap resamples the same test hosts for both representations.
for with_pca, without_pca in [
    ("k-NN on PCA", "k-NN on TF-IDF"),
    ("Logistic regression on PCA", "Logistic regression on TF-IDF"),
    ("Logistic regression on PCA", "k-NN on PCA"),
]:
    paired = np.column_stack([test_pred[with_pca], test_pred[without_pca]])
    gap = bootstrap_metric(
        lambda truth, predictions: float(
            np.mean(truth == predictions[:, 0]) - np.mean(truth == predictions[:, 1])
        ),
        y_test,
        paired,
        groups=test_hosts.to_numpy(),
        n_resamples=2000,
        random_state=SEED,
    )
    print(f"accuracy({with_pca}) - accuracy({without_pca}) = {gap}")

# %% [markdown]
# **How much does compression cost?** The four classifiers reach
# 87.6–90.2% accuracy and 0.822–0.876 macro-F1. Always predicting
# Education gives 8.7% and 0.011. The validation leader on macro-F1
# was k-NN on the original vocabulary. On test pages the highest
# macro-F1 comes from logistic regression on 100 components.
#
# For k-NN the observed accuracy change from PCA is zero, with a 95%
# paired interval of −2.6 to +2.6 percentage points. For logistic
# regression it is +0.7 points (−0.7 to +2.2). Neither interval
# establishes a benefit. They also leave room for modest losses.
# The practical gain here is representing a page with 100 or 200
# coordinates during classification, after fitting the projection.

# %% [markdown]
# ### 7.1 Which categories are filed correctly?
#
# The per-category table and confusion matrix are for the model with the
# highest **validation** macro-F1 among the two PCA models (the choice does
# not look at test scores).

# %%
final_name = (
    "Logistic regression on PCA"
    if best_lr_pca["macro_f1"] >= best_knn_pca["macro_f1"]
    else "k-NN on PCA"
)
final_pred = test_pred[final_name]
print(f"Model examined: {final_name}")

matrix = confusion_matrix(y_test, final_pred, labels=categories)
support = matrix.sum(axis=1)
predicted_count = matrix.sum(axis=0)
recall = np.diag(matrix) / support
precision = np.divide(
    np.diag(matrix),
    predicted_count,
    out=np.zeros(len(categories)),
    where=predicted_count > 0,
)
f1_per_class = np.divide(
    2 * precision * recall,
    precision + recall,
    out=np.zeros(len(categories)),
    where=(precision + recall) > 0,
)
per_class = pd.DataFrame(
    {
        "test pages": support,
        "predicted as this": predicted_count,
        "precision": precision,
        "recall": recall,
        "F1": f1_per_class,
    },
    index=categories,
).sort_values("F1")
per_class

# %%
# Each row is a true category; cells show the share of that category's test
# pages given each predicted label, with the raw count printed inside.
shares = matrix / support[:, None]
fig, ax = plt.subplots(figsize=(8.6, 7.4))
image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
for i in range(len(categories)):
    for j in range(len(categories)):
        if matrix[i, j]:
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if shares[i, j] > 0.5 else "black",
            )
ax.set_xticks(range(len(categories)), categories, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(categories)), categories, fontsize=8)
ax.grid(False)
ax.set(
    xlabel="Predicted category",
    ylabel="True category",
    title=f"Test confusion matrix: {final_name}",
)
fig.colorbar(image, ax=ax, shrink=0.75, label="Share of the true category's pages")
plt.show()

# %% [markdown]
# The PCA-based neighbor classifier identifies all 21 Travel pages,
# all 18 Food pages and all 20 Sports pages. It misses **all three
# Forums pages**, and the one page labeled Forums by the model belongs
# to another category. One additional correct prediction would raise
# Forums recall by a third. The small sample makes that rate imprecise.
#
# Business/Corporate recall is also low (14 of 22). That matters even
# with more training examples. A vendor's description of a software
# product can resemble both a business page and a technology article.

# %% [markdown]
# ### 7.2 Does page length matter?
#
# A subgroup check: the same test predictions, split by how much text the
# page had.

# %%
test_words = test["text"].str.split().str.len().to_numpy()
length_band = pd.cut(
    test_words,
    [0, 50, 200, 599, 600],
    labels=["1-50 words", "51-200 words", "201-599 words", "600 words (truncated)"],
    include_lowest=True,
)
length_rows = []
for band in length_band.categories:
    members = np.asarray(length_band == band)
    length_rows.append(
        {
            "page length": band,
            "test pages": int(members.sum()),
            **{
                name: accuracy_score(y_test[members], test_pred[name][members])
                for name in [
                    "k-NN on PCA",
                    "Logistic regression on PCA",
                    "Logistic regression on TF-IDF",
                ]
            },
        }
    )
pd.DataFrame(length_rows).set_index("page length")

# %% [markdown]
# The three models are right on only 71–75% of the 28 shortest pages,
# versus 94–97% of the 108 pages at the 600-word cap. All three show
# higher accuracy with more text across these four groups. This is an
# association. Short pages can differ in category, language or how
# successfully the original scraper retrieved their content.

# %% [markdown]
# ## 8. Limits and failure modes
#
# ### 8.1 An empty page becomes everyone's nearest neighbor
#
# Section 5 removed training pages with no vocabulary word. This is what
# k-NN on TF-IDF does on the validation pages when they are left in.

# %%
hub_rows = []
for k in K_GRID:
    with_empty = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(
        X_train_all, y_train
    )
    without_empty = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(
        X_train, y_fit
    )
    _, neighbor_index = with_empty.kneighbors(X_valid)
    hub_rows.append(
        {
            "k": k,
            "accuracy, empty pages kept": accuracy_score(
                y_valid, with_empty.predict(X_valid)
            ),
            "accuracy, empty pages removed": accuracy_score(
                y_valid, without_empty.predict(X_valid)
            ),
            "validation pages with an empty page among their k neighbors": np.mean(
                np.isin(neighbor_index, np.flatnonzero(~has_terms)).any(axis=1)
            ),
        }
    )
hub_table = pd.DataFrame(hub_rows).set_index("k")

# Distance from each validation page to its nearest non-empty training page.
nearest_real, _ = (
    KNeighborsClassifier(n_neighbors=1).fit(X_train, y_fit).kneighbors(X_valid)
)
fig, ax = plt.subplots()
ax.hist(nearest_real[:, 0], bins=40, color=role_color("valid"))
ax.axvline(
    1.0,
    color=role_color("reference"),
    linestyle="--",
    label="Distance to an all-zero page (always 1)",
)
ax.set(
    xlabel="Euclidean distance to the nearest non-empty training page",
    ylabel="Validation pages",
    title="Most pages are farther from every real page than from an empty one",
)
ax.legend()
plt.show()

print(
    f"Empty training pages: {(~has_terms).sum()}, categories: {sorted(y_train[~has_terms])}"
)
print(
    f"Validation pages whose nearest real neighbor is farther than 1: {(nearest_real[:, 0] > 1).mean():.1%}"
)
hub_table

# %% [markdown]
# **Two empty training vectors have a large effect.** With them included,
# one-neighbor accuracy falls from 85.9% to 13.0%. At three neighbors
# it falls from 88.1% to 17.5%. The empty examples carry Food and
# Photography labels but contain no category evidence.
#
# For a unit-length page, the distance to zero is 1. Two unit vectors
# with cosine similarity $c$ have distance $\sqrt{2-2c}$, which exceeds
# 1 when $c<0.5$. For 93.3% of validation pages even the closest
# nonempty training example is farther than 1. That makes a zero
# vector an unusually frequent nearest neighbor.
#
# At $k=20$ the accuracy gap is below one percentage point. Looking
# only there would miss the failure at small $k$. Section 5 removes
# empty **training** rows using features alone. An empty test page
# still counts in the reported score.

# %% [markdown]
# ### 8.2 Which categories does the model mix up?

# %%
# The largest off-diagonal cells of the test confusion matrix.
confusions = [
    {
        "true category": categories[i],
        "predicted as": categories[j],
        "test pages": int(matrix[i, j]),
        "share of the true category": matrix[i, j] / support[i],
    }
    for i in range(len(categories))
    for j in range(len(categories))
    if i != j and matrix[i, j] > 0
]
confusion_table = (
    pd.DataFrame(confusions)
    .sort_values(["test pages", "share of the true category"], ascending=False)
    .head(8)
    .reset_index(drop=True)
)
display(confusion_table)

# A few of the misfiled pages themselves.
wrong = np.flatnonzero(final_pred != y_test)
print(f"{len(wrong)} of {len(y_test)} test pages misfiled by {final_name}")
pd.DataFrame(
    {
        "url": test["url"].to_numpy()[wrong],
        "true": y_test[wrong],
        "predicted": final_pred[wrong],
        "words": test_words[wrong],
        "text (start)": test["text"].str.slice(0, 70).to_numpy()[wrong],
    }
).head(8)

# %% [markdown]
# The PCA neighbor model misses 34 of 275 pages. Its most common pair
# of errors runs both ways. Four technology pages are filed under
# Business/Corporate and three business pages under Computers and
# Technology. Two Forums pages go to Travel and one to News.
#
# The short Games example contains only eight words, mostly about
# browser frames. The calculator example has 237 words but mentions
# software prominently. The first case lacks evidence. The second
# shows how a plausible description of a page can cross the boundary
# between Education and Computers and Technology.

# %% [markdown]
# ### 8.3 How much do the numbers depend on the split?
#
# Fix all 264 test hosts throughout. Repartition the remaining 1,054
# hosts five times, refitting vocabulary, PCA and classifiers with fixed
# hyperparameters. Seed 0 reproduces the development split. This measures
# sensitivity to the choice of validation hosts.


# %%
def run_split(seed: int) -> dict[str, float]:
    """Refit the two PCA models on one split of the development sites."""
    split = split_website_pages(pages, test_seed=SEED, validation_seed=seed)
    assert split.test.index.equals(test.index)
    assert set(website_hosts(split.train)).isdisjoint(website_hosts(split.valid))
    vec = TfidfVectorizer(
        stop_words="english", min_df=3, max_features=2000, sublinear_tf=True
    )
    features_train = vec.fit_transform(split.train["text"].tolist()).astype(np.float64)
    features_check = vec.transform(split.valid["text"].tolist()).astype(np.float64)
    keep = features_train.any(axis=1)
    features_train, target_train, target_check = (
        features_train[keep],
        split.train["category"].to_numpy()[keep],
        split.valid["category"].to_numpy(),
    )
    projector = PCA(n_components=max(knn_dims, lr_dims)).fit(features_train)
    scores_train, scores_check = (
        projector.transform(features_train),
        projector.transform(features_check),
    )
    knn_pred = (
        KNeighborsClassifier(n_neighbors=knn_k, weights="distance")
        .fit(scores_train[:, :knn_dims], target_train)
        .predict(scores_check[:, :knn_dims])
    )
    scale = StandardScaler().fit(scores_train[:, :lr_dims])
    lr_pred = (
        LogisticRegression(alpha=lr_alpha, learning_rate=0.5, max_iter=LR_STEPS)
        .fit(scale.transform(scores_train[:, :lr_dims]), target_train)
        .predict(scale.transform(scores_check[:, :lr_dims]))
    )
    forums = target_check == "Forums"
    return {
        "seed": seed,
        "k-NN accuracy": accuracy_score(target_check, knn_pred),
        "k-NN macro-F1": f1_score(target_check, knn_pred, average="macro"),
        "LR accuracy": accuracy_score(target_check, lr_pred),
        "LR macro-F1": f1_score(target_check, lr_pred, average="macro"),
        "Forums validation pages": int(forums.sum()),
        "Forums found by LR": int((lr_pred[forums] == "Forums").sum()),
    }


seed_table = pd.DataFrame([run_split(seed) for seed in range(5)]).set_index("seed")
spread = seed_table.iloc[:, :4].agg(["min", "max", "mean", "std"])

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(
    seed_table.index,
    seed_table["k-NN accuracy"],
    marker="o",
    color=model_color("KNN"),
    label="k-NN on PCA, accuracy",
)
ax.plot(
    seed_table.index,
    seed_table["LR accuracy"],
    marker="s",
    color=model_color("Logistic regression"),
    label="Logistic regression on PCA, accuracy",
)
ax.plot(
    seed_table.index,
    seed_table["k-NN macro-F1"],
    marker="o",
    linestyle="--",
    color=model_color("KNN"),
    label="k-NN on PCA, macro-F1",
)
ax.plot(
    seed_table.index,
    seed_table["LR macro-F1"],
    marker="s",
    linestyle="--",
    color=model_color("Logistic regression"),
    label="Logistic regression on PCA, macro-F1",
)
ax.set_xticks(seed_table.index)
ax.set(
    xlabel="Split seed",
    ylabel="Validation score",
    ylim=(0, 1),
    title="Five splits of the development sites",
)
ax.legend(loc="lower right", fontsize=8)
plt.show()

display(seed_table)
spread

# %% [markdown]
# Across five development splits, k-NN macro-F1 ranges from 0.810 to
# 0.903 and logistic regression from 0.847 to 0.885. Despite 90.8%
# mean accuracy, logistic regression recognizes at most one of the
# three Forums pages on any validation split. Overall accuracy hides
# that persistent failure.

# %% [markdown]
# ### 8.4 Other limits
#
# - **One label per page.** A page can be news about sport. The data
#   force one answer, and some "errors" in section 8.2 are disagreements
#   with that single label.
# - **No sampling frame.** The sites were picked by the dataset author. The
#   accuracy measured here describes this collection. It is not an estimate
#   for the pages in a particular person's browser, which will include
#   logged-in pages, documents, search results and other kinds of page that
#   the 15 categories do not cover at all.
# - **Front-page text only, cleaned and truncated.** The model sees the
#   first 600 cleaned words per page. A hostname can have several pages.
# - **The vocabulary dates the model.** Section 3.3 showed News recognized
#   partly through "trump" and "coronavirus". The table has no
#   dates, so this notebook cannot measure how fast such a model decays.
# - **PCA is fitted without labels.** It kept directions of large variance,
#   and section 7 showed that its accuracy effect is uncertain. On another
#   problem the discriminating directions could be low-variance ones that
#   PCA discards first.
# - **Logistic regression was stopped on a fixed budget** of 300 steps
#   before meeting its tolerance (section 6.4).

# %%
# Save the frozen test results for the offline report.
records = [
    {
        "model": name,
        "notebook": "06_page_type_pca",
        "representation": representation[name],
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
    }
    for name, pred in test_pred.items()
]
print(save_records("06_page_models", records).name)
pd.DataFrame(records)

# %% [markdown]
# ## 9. Can a classifier decide where to file a saved page?
#
# A first pass at sorting saved pages by category is feasible. The
# classifiers file about nine in ten pages correctly on previously
# unseen hosts. Logistic regression on 100 components gets 248 of
# 275 right while using 5% of the original feature dimension. Its
# 95% accuracy interval spans about 87–94%.
#
# A reader should still check short pages and underrepresented types
# such as Forums. A useful next experiment would collect more examples
# of those types and measure how often a model can defer uncertain
# cases for review. The paired intervals also leave open whether PCA
# improves accuracy. Its measured advantage here is compression.
#
# These labels describe content. A travel page might represent idle
# browsing or a reservation about to expire. Judging urgency needs
# additional information from the reader. Notebook 07 asks a related
# question about grouping saved items without category labels.
