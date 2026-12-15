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
from backburner.datasets import load_website_pages
from backburner.decomposition import PCA
from backburner.linear_models import LogisticRegression
from backburner.metrics import (
    accuracy_score,
    bootstrap_metric,
    confusion_matrix,
    f1_score,
)
from backburner.model_selection import train_test_split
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
# **What one row is.** One website: its URL, the text scraped from its front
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
# - 1,359 sites is small, and one category has only 16.
# - The author chose and labeled the sites. No sampling frame is documented,
#   so the table is not a random sample of the web or of anyone's tabs.
# - Each site has exactly one label, although a real page can be both
#   "News" and "Sports".

# %%
pages = load_website_pages()
print(f"{len(pages):,} sites, {pages['category'].nunique()} categories")
pages.head(3)

# %% [markdown]
# ## 3. Exploration
#
# The split comes first, so that everything in this section looks at
# **training rows only**. The rule is explained in section 5; here it is
# enough that 60% of the sites are for training, 20% for validation and 20%
# for the final test, with every category represented in each part.

# %%
# Two stratified cuts: first set aside 20% as the test set, then take a
# quarter of the remaining 80% (20% of the total) as the validation set.
labels = pages["category"].to_numpy()
all_rows = np.arange(len(pages))
rest_rows, test_rows = train_test_split(
    all_rows, test_size=0.20, stratify=labels, random_state=SEED
)
train_rows, valid_rows = train_test_split(
    rest_rows, test_size=0.25, stratify=labels[rest_rows], random_state=SEED
)

train, valid, test = (
    pages.iloc[train_rows],
    pages.iloc[valid_rows],
    pages.iloc[test_rows],
)
y_train, y_valid, y_test = (
    part["category"].to_numpy() for part in (train, valid, test)
)
assert (
    not set(train_rows) & set(valid_rows)
    and not set(train_rows) & set(test_rows)
    and not set(valid_rows) & set(test_rows)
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
# ### 3.1 How many training sites does each category have?

# %%
train_counts = train["category"].value_counts().sort_values()

fig, ax = plt.subplots(figsize=(7, 4.4))
ax.barh(train_counts.index, train_counts.to_numpy(), color=role_color("train"))
for position, count in enumerate(train_counts.to_numpy()):
    ax.text(count + 0.8, position, str(count), va="center", fontsize=8)
ax.set(xlabel="Training sites", ylabel="Category", title="Training sites per category")
plt.show()

print(
    f"Largest category share of the training set: {train_counts.max() / train_counts.sum():.1%}"
)

# %% [markdown]
# Fourteen categories have between 47 and 68 training sites each, so no
# category dominates: the largest, Education, is 8.3% of the training set.
# The exception is **Forums with 10 training sites** (16 in the whole table).
# Accuracy would barely notice if a model never predicted Forums, which is
# why macro-F1 is reported beside it from section 6 on.

# %% [markdown]
# ### 3.2 How much text does a page have?

# %%
train_words = train["text"].str.split().str.len()

fig, ax = plt.subplots()
ax.hist(train_words, bins=np.arange(0, 625, 25), color=role_color("train"))
ax.set(
    xlabel="Words kept per page (truncated at 600)",
    ylabel="Training sites",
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
# The tallest bar, about 350 pages, sits at the 600-word cap: those pages
# were longer and were cut. The rest are spread fairly evenly below it; a
# quarter of the training pages have 198 words or fewer and 5% have 30 or
# fewer. 22 training pages have fewer than 20 words, and the examples show
# what they are: a "coming soon" placeholder, a server error message, a
# two-word landing page. Such pages give a text model almost nothing to work
# with. Section 7.2 checks whether short pages are misfiled more often, and
# section 8.1 shows a failure they cause.
#
# The histogram describes the text that survived the dataset author's
# cleaning and this project's truncation. It does not show how much text the
# live sites have.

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
# Each category has words that most of its pages share and other pages
# mostly lack: "hotel", "travel" and "book" for Travel; "shop", "shipping"
# and "cart" for E-Commerce; "forum", "discussion" and "post" for Forums. A
# bag-of-words representation should therefore carry a usable signal.
#
# Two cautions. The News words include "trump", "coronavirus" and "vaccine":
# they mark *when* the pages were scraped as much as what a news site is, so
# a model trained on them would age. And the Forums row rests on 10 pages,
# where 60% means 6 pages.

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
# **Split rule.** Sites are split at random, **stratified by category**:
# 60% train, 20% validation, 20% test. Stratifying matters because the
# smallest category has 16 sites; an unstratified split could leave it with
# no test site at all. Each row is a different website, so there are no
# repeated entities that a random split could leak across (unlike the
# repeated itineraries of notebook 01).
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
# **The variance is spread very thinly.** The first component explains 1.5%
# of the variance and the first two together 2.9%. It takes 150 components
# to reach 50%, 379 to reach 80% and 615 to reach 95%. There is no "elbow"
# after which the remaining components are negligible: the bars on the left
# decline slowly and steadily.
#
# This is typical of sparse text and unlike the textbook picture in which
# two or three components summarize a table. With 2,000 mostly-zero columns,
# each word contributes a little variance of its own and no single direction
# gathers much of it. Whether a classifier needs most of that variance is a
# separate question, which sections 6.3 and 6.4 answer.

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
# The package's explained variances match scikit-learn's to within 6e-17 and
# the directions coincide (|cosine| = 1 to eight decimals). In this run all
# 50 signs agree as well. That agreement is a coincidence of two similar
# sign conventions and nothing depends on it: a flipped sign would describe
# the same component.
#
# **What do the first components mean?** Each component is a list of 2,000
# word weights. The words with the largest positive and negative weights
# show which pages the component pulls apart.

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
# The leading components read as contrasts between kinds of site. Component
# 1 has cooking words ("recipe", "food", "chicken") at one end and
# institutional words ("information", "research", "government") at the
# other. Component 2 sets sports words ("league", "football", "cricket")
# against commercial and software words ("product", "service", "software").
# Component 4 sets recipes and video against hotels and travel.
#
# PCA was never shown the categories. It found these contrasts because
# groups of words rise and fall together across pages. As section 4.2 said,
# which end is "positive" carries no meaning. A component is also not a
# category: component 5 mixes "chat", "hotel" and "health" at one end.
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
# Two categories stand out. Food pages stretch to the right along component
# 1 and Sports pages reach upward along component 2, with News pages to the
# upper left. These are the categories whose words dominated those two
# components in the table above. The other twelve categories overlap in one
# clump around the origin.
#
# **What this view can show:** the categories that the two strongest
# directions of variation happen to separate. **What it cannot show:**
# whether the remaining categories are separable. The plot uses 2.9% of the
# variance, so two pages that sit on top of each other here may be far apart
# along the other 811 components. Overlap in this picture is not evidence
# that a classifier will confuse two categories, and section 6.3 shows that
# a classifier restricted to these two coordinates does poorly while one
# given 20 or more does well.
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
# **The identity holds.** For every $k$ in the table the measured training
# reconstruction error equals the sum of the discarded eigenvalues to the
# six decimals shown. This is a check on the implementation: the code's
# `explained_variance_`, `transform` and `components_` are consistent with
# one another and with the mathematics of section 4.2.
#
# **The identity is a statement about the training pages only.** The plot
# shows the two curves starting together and then separating. With all 813
# components the training pages are rebuilt exactly (error 0.0000), because
# 813 centered pages span at most 813 directions. Validation pages are not:
# their error is still 0.4154 per page, a large part of the roughly 0.94
# total. The later components describe word combinations specific to
# individual training pages, which is a first hint that keeping every
# component is not automatically better for new pages.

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
# weight, so the 16-site category counts as much as the 114-site one. A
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
# **Two components are far too few; about twenty are enough to match the
# full matrix.** With 2 components the best validation macro-F1 is 0.384.
# It rises to about 0.80 with 10 components and to 0.856 with 20 components
# (k=10), which is level with the best result on all 2,000 TF-IDF columns
# (0.851 at k=20). Twenty components hold well under 20% of the variance, so
# most of the variance PCA discards is not needed to tell these categories
# apart.
#
# **Beyond twenty components the curve is flat and noisy.** From 20 to 300
# components the best score in each row stays between 0.837 and 0.865 with
# no trend, apart from one cell: 200 components with k=15 scores 0.894. The rule
# selects it, so that is the configuration carried forward. It should be
# read with suspicion, though. Its neighbors in the table (k=10 and k=20 at
# 200 components) score 0.849 and 0.860, and with 272 validation pages a
# difference of 0.03 to 0.04 is about ten pages. A single cell standing
# above an otherwise flat surface is what picking the maximum of 63 noisy
# numbers looks like. Section 7 tests whether the advantage survives on new
# pages.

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
# Logistic regression is less sensitive to the settings than k-NN: with 30
# or 100 components every α gives a validation macro-F1 between 0.847 and
# 0.864, and the three fits on the full TF-IDF matrix are between 0.852 and
# 0.855. Ten components are too few when the penalty is strong (0.788 at
# α = 0.1). The rule picks 30 components with α = 0.01 (0.863) and, without
# PCA, α = 0.0001 (0.855).
#
# None of the fits met the stopping tolerance within 300 gradient steps
# (`converged` is False in every row), so these are models stopped early
# on a fixed budget, not exact minimizers. The same budget is used for
# validation and for the final fits, so the comparison is consistent, but a
# longer run could shift the scores slightly.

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
# All four models are far above the most-frequent-class baseline (accuracy
# 0.085, macro-F1 0.010), and they are close to each other: validation
# accuracy between 0.908 and 0.923. On validation, each PCA model scores at
# least as well as its counterpart on the full TF-IDF matrix, and k-NN on
# PCA leads on macro-F1 by 0.03. These numbers were used to choose the
# settings, so they flatter the chosen models. The test set decides.

# %% [markdown]
# ## 7. Evaluation on the test pages
#
# The choices are fixed. Each model is refitted on the training pages with
# its chosen settings and scored **once** on the 272 test pages.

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
# **Uncertainty.** 272 test pages is a small sample. The bootstrap below
# resamples the test pages with replacement 1,000 times and recomputes each
# metric, giving a 95% interval for how much the score would move with a
# different draw of test pages. (Rows here are different websites, so pages
# are resampled individually.)


# %%
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 with the bootstrap's (y_true, y_pred) signature."""
    return f1_score(y_true, y_pred, average="macro")


interval_rows = []
for name, pred in test_pred.items():
    acc = bootstrap_metric(
        accuracy_score, y_test, pred, n_resamples=1000, random_state=SEED
    )
    f1 = bootstrap_metric(macro_f1, y_test, pred, n_resamples=1000, random_state=SEED)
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
# bootstrap resamples the same test pages for both models and looks at the
# difference in accuracy.
rng = np.random.default_rng(SEED)
resample = rng.integers(0, len(y_test), size=(2000, len(y_test)))
for with_pca, without_pca in [
    ("k-NN on PCA", "k-NN on TF-IDF"),
    ("Logistic regression on PCA", "Logistic regression on TF-IDF"),
    ("Logistic regression on PCA", "k-NN on PCA"),
]:
    correct_a = (test_pred[with_pca] == y_test)[resample].mean(axis=1)
    correct_b = (test_pred[without_pca] == y_test)[resample].mean(axis=1)
    low, high = np.quantile(correct_a - correct_b, [0.025, 0.975])
    observed = (test_pred[with_pca] == y_test).mean() - (
        test_pred[without_pca] == y_test
    ).mean()
    print(
        f"accuracy({with_pca}) - accuracy({without_pca}) = {observed:+.3f}  (95% interval {low:+.3f} to {high:+.3f})"
    )

# %% [markdown]
# **All four models file about nine test pages in ten correctly.** Test
# accuracy is 0.893 to 0.912 and macro-F1 is 0.838 to 0.856, against 0.085
# and 0.010 for always answering "Education". Macro-F1 is about five points
# below accuracy for every model; section 7.1 shows where that gap comes
# from.
#
# **The models cannot be ranked.** The 95% bootstrap intervals are about
# 0.07 wide for accuracy and 0.10 wide for macro-F1, and they overlap almost
# completely. The paired comparisons say the same thing directly: each
# difference in accuracy is 0.018, which is five test pages, and every
# interval includes zero. That width is the honest resolution of a 272-page
# test set: it can tell a 0.90 model from a 0.80 model, and it cannot tell
# 0.91 from 0.89.
#
# **The validation ranking did not carry over.** On validation, k-NN on 200
# components led on macro-F1 by 0.03 and both PCA models were ahead of their
# no-PCA counterparts. On test, k-NN on PCA (0.856) and logistic regression
# on plain TF-IDF (0.855) are level, and for logistic regression the PCA
# version is the lower of the two (0.838 against 0.855). The 0.894 cell
# flagged in section 6.3 came down to 0.856, in line with its neighbors.
#
# **What PCA bought and cost.** It did not measurably change accuracy in
# either direction. What it bought is compression: logistic regression on
# 30 numbers per page, holding 20.5% of the variance, is within two points
# of logistic regression on 2,000. If the only goal were the best
# classifier, the simple baseline without PCA does as well.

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
# - **Forums is never predicted.** None of the 3 Forums test pages is
#   found, and no test page at all is labeled Forums. With 10 training pages
#   among 813, a Forums page almost never has a majority of Forums pages
#   among its 15 nearest neighbors. This one category contributes an F1 of
#   zero to the macro average, which accounts for most of the gap between
#   accuracy (0.912) and macro-F1 (0.856).
# - **News absorbs other categories.** 23 pages are predicted as News and 16
#   of them are News (precision 0.696). The other seven come from six
#   different categories, which fits a category whose pages talk about
#   everything.
# - **Business/Corporate is missed most among the large categories:** 17 of
#   22 found (recall 0.773), with the misses going to Computers and
#   Technology, E-Commerce, Education and Games. Its precision is 1.000, so
#   the label is trustworthy when given and is given too rarely.
# - **Categories with a distinctive vocabulary are close to perfect:** Law
#   and Government (17 of 17, nothing else filed there), Travel (21 of 21)
#   and Photography (17 of 17).
#
# Each row has about 20 test pages, so a single page moves a recall by
# about five points. The ordering of the middle rows should not be read
# closely.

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
# Pages with little text are misfiled more often. Of the 14 test pages
# with at most 50 words, each model gets 11 right (0.786). Accuracy is
# highest for pages of 201 to 599 words (0.939 to 0.956). In the 51-to-200
# band logistic regression on 30 components (0.766) falls below the other
# two (0.851 and 0.872), and that band holds four of the five test pages by
# which it trails logistic regression on TF-IDF overall.
#
# The groups are small (14 and 47 pages), so these are indications. The
# direction matches section 3.2: a page with a dozen words gives the model
# little to go on.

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
# **Two empty training pages are enough to break nearest-neighbor
# classification.** With them left in, k-NN at k=1 is right on 12.5% of
# validation pages instead of 86.4%, and at k=3 on 18.0% instead of 89.3%.
# For 93.8% of validation pages the single nearest "neighbor" is one of the
# two empty pages, so nearly everything is filed under their categories,
# Photography and Streaming Services.
#
# **Why.** Every TF-IDF row has length 1, so its distance to the all-zero
# vector is exactly 1. Two real pages with cosine similarity $c$ are
# $\sqrt{2 - 2c}$ apart, which is more than 1 whenever $c < 0.5$. In a
# 2,000-word space most pairs of pages share few words: the histogram shows
# that 93.4% of validation pages are farther than 1 from their nearest real
# training page. An empty page is therefore "closer" to almost every page
# than any genuine neighbor is. A point that is near everything is called a
# hub, and it is a known hazard of nearest-neighbor methods in high
# dimensions.
#
# **How far the damage reaches.** With distance-weighted votes the two hubs
# dominate small neighborhoods. From k=10 the genuine neighbors outvote
# them and the two columns are within a point or two of each other (at k=15
# the version with the empty pages is the higher one, 0.912 against 0.897,
# a difference of four pages). The failure is severe only for small k, but
# nothing in a validation score at k=20 would have revealed it.
#
# **What was done about it.** Section 5 removes all-zero rows from the
# training set. That rule looks only at training features, never at labels
# or at validation or test pages. One validation page is itself empty; it
# stays in and is counted like any other.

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
# 24 of the 272 test pages are misfiled, and no single confusion
# dominates: the largest off-diagonal cells hold two pages each
# (Business/Corporate filed as Computers and Technology, Education filed as
# News). The three Forums pages go to three different categories.
#
# The examples show two different kinds of error. Some are category
# boundaries that a person might also dispute: a cricket blog labeled News
# and filed under Sports, an online role-playing community labeled Games
# and filed under Social Networking. Others are failures of the method:
# `stackoverflow.com`, a Forums page, is filed under Streaming Services,
# and `pinterest.com`, with 9 words of text that include "recipe", is filed
# under Food. The first kind reflects the one-label-per-site design of the
# data; the second reflects too little training data for a category and
# too little text on a page.

# %% [markdown]
# ### 8.3 How much do the numbers depend on the split?
#
# The whole pipeline (split, TF-IDF, PCA, both PCA models with the settings
# chosen above) is repeated for five different split seeds. Seed 0 is the
# split used everywhere else. The settings are **not** re-tuned per seed, so
# this measures sensitivity to which pages land in the test set and the
# training set, not the full variability of the procedure.


# %%
def run_split(seed: int) -> dict[str, float]:
    """Repeat split, TF-IDF, PCA and the two chosen PCA models for one seed."""
    rest, test_part = train_test_split(
        all_rows, test_size=0.20, stratify=labels, random_state=seed
    )
    train_part, _ = train_test_split(
        rest, test_size=0.25, stratify=labels[rest], random_state=seed
    )
    vec = TfidfVectorizer(
        stop_words="english", min_df=3, max_features=2000, sublinear_tf=True
    )
    features_train = vec.fit_transform(pages["text"].iloc[train_part].tolist()).astype(
        np.float64
    )
    features_test = vec.transform(pages["text"].iloc[test_part].tolist()).astype(
        np.float64
    )
    keep = features_train.any(axis=1)
    features_train, target_train, target_test = (
        features_train[keep],
        labels[train_part][keep],
        labels[test_part],
    )
    projector = PCA(n_components=max(knn_dims, lr_dims)).fit(features_train)
    scores_train, scores_test = (
        projector.transform(features_train),
        projector.transform(features_test),
    )
    knn_pred = (
        KNeighborsClassifier(n_neighbors=knn_k, weights="distance")
        .fit(scores_train[:, :knn_dims], target_train)
        .predict(scores_test[:, :knn_dims])
    )
    scale = StandardScaler().fit(scores_train[:, :lr_dims])
    lr_pred = (
        LogisticRegression(alpha=lr_alpha, learning_rate=0.5, max_iter=LR_STEPS)
        .fit(scale.transform(scores_train[:, :lr_dims]), target_train)
        .predict(scale.transform(scores_test[:, :lr_dims]))
    )
    forums = target_test == "Forums"
    return {
        "seed": seed,
        "k-NN accuracy": accuracy_score(target_test, knn_pred),
        "k-NN macro-F1": f1_score(target_test, knn_pred, average="macro"),
        "LR accuracy": accuracy_score(target_test, lr_pred),
        "LR macro-F1": f1_score(target_test, lr_pred, average="macro"),
        "Forums test pages": int(forums.sum()),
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
    ylabel="Test score",
    ylim=(0, 1),
    title="Test scores across five random splits",
)
ax.legend(loc="lower right", fontsize=8)
plt.show()

display(seed_table)
spread

# %% [markdown]
# **The split moves the scores by about as much as the models differ.**
# Across five splits k-NN accuracy ranges from 0.864 to 0.912 and logistic
# regression from 0.882 to 0.919; macro-F1 ranges from 0.812 to 0.878 and
# from 0.838 to 0.877. Which model is ahead changes with the seed: k-NN has
# the higher accuracy on seeds 0 and 2, logistic regression on seeds 1, 3
# and 4. The split used in this notebook (seed 0) is the top of k-NN's
# range and near the bottom of logistic regression's, so section 7 alone
# would have suggested an ordering that the other splits do not support.
#
# The spread across splits, about 0.04 to 0.07 from lowest to highest, is
# of the same order as the bootstrap intervals of section 7. Both say that
# these four models are indistinguishable at this sample size.
#
# **Forums stays a failure on every split.** Logistic regression finds 0 or
# 1 of the 3 Forums test pages each time. The problem is the 10 training
# pages, not an unlucky draw.

# %% [markdown]
# ### 8.4 Other limits
#
# - **One label per site.** A page can be news about sport. The data
#   force one answer, and some "errors" in section 8.2 are disagreements
#   with that single label.
# - **No sampling frame.** The sites were picked by the dataset author. The
#   accuracy measured here describes this collection. It is not an estimate
#   for the pages in a particular person's browser, which will include
#   logged-in pages, documents, search results and other kinds of page that
#   the 15 categories do not cover at all.
# - **Front-page text only, cleaned and truncated.** The model sees the
#   first 600 cleaned words of one page per site.
# - **The vocabulary dates the model.** Section 3.3 showed News recognized
#   partly through "trump", "coronavirus" and "vaccine". The table has no
#   dates, so this notebook cannot measure how fast such a model decays.
# - **PCA is fitted without labels.** It kept directions of large variance,
#   and section 7 showed that this neither helped nor hurt here. On another
#   problem the discriminating directions could be low-variance ones that
#   PCA discards first.
# - **Logistic regression was stopped on a fixed budget** of 300 steps
#   before meeting its tolerance (section 6.4).

# %% [markdown]
# ## 9. What this lets the user decide
#
# **What the result supports.** From the text of a site's front page, the
# package's models put about nine pages in ten into the right one of 15
# site categories (test accuracy 0.893 to 0.912, 272 pages, 95% intervals
# roughly 0.85 to 0.95). For sorting tabs into piles, that is a usable
# first pass for the well-populated categories with distinctive words, such
# as Travel, Law and Government, Photography and Food.
#
# **What it does not support.**
#
# - **It does not find forums.** With 16 examples in the data, Forums pages
#   are not recognized on any split tried. A sorter built on this model
#   would scatter them among other piles.
# - **It does not rank the four models.** Their differences are within the
#   noise of the test set and reverse between splits.
# - **It does not show that PCA improves classification.** PCA compressed
#   2,000 columns into 30 to 200 with no measurable loss, and a classifier
#   on the uncompressed features did equally well.
# - **It says nothing about urgency.** These categories describe the kind
#   of site. They are not a measure of how urgent a page is for a person: a
#   travel page can be idle browsing or a booking that expires tonight, and
#   the category is the same. No public dataset labels that, so nothing
#   here, or anywhere in this project, claims to predict it.
#
# **What to try next.** More Forums examples would do more than any change
# of model. Short pages could be flagged as "not enough text to sort"
# instead of forced into a pile. Notebook 07 drops the labels altogether
# and asks which saved items belong together.

# %%
# Headline test results, read by the README table and the last notebook.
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
