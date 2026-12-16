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
# # 05 · Does a neural network read the fare-rise signal better?
#
# **Method:** a multilayer perceptron trained with hand-written
# backpropagation, from `backburner.neural_networks.MLPClassifier`.
#
# **Part of Backburner**, a project about deciding what to act on now and what
# can wait. Notebook 03 predicted whether the cheapest fare for a trip will
# be higher in seven days with logistic regression, and found that it ranked
# trips well but could not beat "always book now" in dollars. It also showed
# two patterns a linear model cannot represent. This notebook asks whether a
# model that *can* represent them does better, on the same rows and with the
# same scoring.

# %% [markdown]
# ## 1. The question
#
# - **User:** a traveler looking at the cheapest one-way fare for a specific
#   route and flight day, at least eight days before departure.
# - **Decision supported:** book today, or wait seven days and book at
#   whatever the cheapest fare is then.
# - **Prediction:** the probability that the cheapest fare will be higher in
#   seven days.
# - **The question for this notebook:** does a neural network predict that
#   better than logistic regression, and does any improvement reach the
#   traveler as money saved?
# - **What a useful answer looks like:** a comparison on identical test rows
#   in which the difference between the two models is larger than the
#   difference between two runs of the same network. A network's result
#   depends on its random starting weights, so one run on its own cannot
#   settle the question.
# - **What this notebook does not answer:** the best day to book, trips
#   less than eight days out, other years or other sellers. It also does not
#   search architectures exhaustively; it compares a handful.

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
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from backburner.neural_networks import MLPClassifier, MLPRegressor
from backburner.plotting import model_color, role_color, use_style
from backburner.preprocessing import TabularPreprocessor
from backburner.reporting import save_records

use_style()  # one shared look for every notebook in the project
pd.set_option("display.float_format", "{:,.3f}".format)

# %% [markdown]
# ## 2. Data
#
# The data, label and features are exactly those of notebook 03, loaded
# through the same function so the rows are identical.
#
# **Source.** "Flight Prices" by Dillon Wong
# ([Kaggle](https://www.kaggle.com/datasets/dilwong/flightprices), CC BY 4.0):
# every one-way ticket Expedia listed between 16 large US airports from
# 2022-04-16 to 2022-10-05. `data/README.md` documents the build and limits.
#
# **What one row is.** One trip (a route and a flight day) as it looked on
# one search day, aggregated from every ticket listed for it.
#
# **Target.** `fare_rises` is 1 when the cheapest fare seven days later
# (`future_min_fare`) is strictly higher than today's (`min_fare`).
#
# **Features**, all known on the search day: today's cheapest and median
# fare and their ratio (`min_fare`, `median_fare`, `fare_spread`),
# `days_to_departure`, the number of tickets and the share that are nonstop
# or basic economy, two seat-availability summaries, `distance_miles`, the
# change in the cheapest fare over the past one and seven days,
# `is_weekend_flight`, `search_day_of_week`, and the two airports. Notebook
# 03 has the full table.
#
# **Deliberately excluded.** The outcome columns (`future_min_fare`,
# `fare_change`) are used only for the label and for scoring decisions in
# dollars. Calendar dates are not features.
#
# **Who is missing.** Only trips with a fare seven days later and fares one
# and seven days earlier have a row, so trips close to departure, newly
# listed trips and trips that disappeared within the week are absent.

# %%
# Same loader and default arguments as notebook 03: 40,000 training rows and
# 15,000 each for validation and test, subsampled with a fixed seed.
splits = load_wait_splits()
train, valid, test = splits.train, splits.valid, splits.test
PARTS = {"train": train, "valid": valid, "test": test}
print(splits.description)
split_summary = pd.DataFrame(
    {
        name: {
            "first search day": part["searchDate"].min().date(),
            "last search day": part["searchDate"].max().date(),
            "trips": len(part),
            "share rises": part["fare_rises"].mean(),
            "mean fare today (USD)": part["min_fare"].mean(),
            "mean fare in 7 days (USD)": part["future_min_fare"].mean(),
        }
        for name, part in PARTS.items()
    }
).T
split_summary

# %% [markdown]
# **The three periods differ**, as in notebook 03. Fares rose on 45.5% of
# training trips, 53.3% of validation trips and 57.6% of test trips, a
# shift of 12 percentage points from training to test. The cheapest fares
# were about 30% lower in August and September (\$119 and \$122 on average)
# than in the training months (\$171), and the average fare a week later was
# larger relative to today (\$15 and \$21 more against \$6 in training).
#
# A chronological split is meant to surface that kind of drift. The training
# base rate will be a weak constant guess for the later months, and waiting
# was a worse unconditional bet in the test month than earlier, so there is
# less money for any model to recover.

# %% [markdown]
# ## 3. Exploration
#
# All exploration uses the **training rows only**. Notebook 03 looked at the
# features one at a time. Here the question is narrower: *is there structure
# in the training data that a linear model must miss?* If not, there is
# nothing for a network to gain.
#
# ### 3.1 Where does the linear model's shape go wrong?

# %%
FLAGS = ["is_weekend_flight"]
NUMERIC = [name for name in WAIT_NUMERIC_FEATURES if name not in FLAGS]

# Preprocessing is fitted on TRAIN ONLY (details in section 5). It is created
# here because this section already needs a fitted logistic regression.
prep = TabularPreprocessor(
    numeric=NUMERIC,
    passthrough=FLAGS,
    categorical=WAIT_CATEGORICAL_FEATURES,
    drop_reference=True,
).fit(train)
X = {name: prep.transform(part) for name, part in PARTS.items()}
y = {name: part["fare_rises"].to_numpy() for name, part in PARTS.items()}

# Logistic regression with the configuration notebook 03 chose on validation.
logistic = LogisticRegression(
    alpha=1e-3, learning_rate=2.0, max_iter=600, tol=1e-7
).fit(X["train"], y["train"])
p_logistic = {name: logistic.predict_proba(X[name])[:, 1] for name in PARTS}

# Observed rise rate against the linear model's average prediction, at each
# lead time, on the rows the model was fitted to.
by_lead = (
    pd.DataFrame(
        {
            "lead": train["days_to_departure"],
            "observed": y["train"],
            "predicted": p_logistic["train"],
        }
    )
    .groupby("lead")
    .mean()
)

fig, ax = plt.subplots()
ax.plot(
    by_lead.index,
    by_lead["observed"],
    marker="o",
    markersize=3,
    color=role_color("actual"),
    label="Observed share of rises",
)
ax.plot(
    by_lead.index,
    by_lead["predicted"],
    color=model_color("Logistic regression"),
    label="Logistic regression, mean prediction",
)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Share of trips whose fare rose",
    title="Lead time: observed vs linear model (training rows)",
    ylim=(0, 1),
)
ax.legend()
plt.show()
print(
    f"Largest gap at one lead time: {(by_lead['observed'] - by_lead['predicted']).abs().max():.3f}; mean absolute gap: {(by_lead['observed'] - by_lead['predicted']).abs().mean():.3f}"
)

# %% [markdown]
# The observed rise rate falls as lead time grows, from above 0.8 within two
# weeks of departure to roughly 0.25–0.35 when the flight is a month or more
# away, with sharp steps around 13 and 28 days. Logistic regression fits
# one smooth downward curve. It sits below the observations for the shortest
# lead times (about 0.70 against 0.83 at eight days), runs above them from
# roughly 21 to 35 days, and falls below again for the longest leads. The
# largest single-day gap is 0.14; the mean absolute gap across lead times is
# 0.06. That mismatch is the "staircase" notebook 03 pointed to: a linear
# log-odds model can track the broad trend but not the bends. This plot does
# not show whether a network would fix it; it only shows that there is shape
# left on the table.
#
# ### 3.2 Do features interact?

# %%
# Rise rate for each combination of lead-time band and recent fare movement.
# In a model that is additive in log-odds the rows would differ by a shift;
# rows with different *shapes* mean the features interact.
lead_band = pd.cut(
    train["days_to_departure"],
    [7, 14, 21, 28, 60],
    labels=["8-14 days", "15-21 days", "22-28 days", "29+ days"],
)
move_band = pd.cut(
    train["fare_change_7d"],
    [-np.inf, -0.15, -0.02, 0.02, 0.15, np.inf],
    labels=["fell > 15%", "fell 2-15%", "within 2%", "rose 2-15%", "rose > 15%"],
)
rate = (
    train.groupby([lead_band, move_band], observed=True)["fare_rises"].mean().unstack()
)
count = (
    train.groupby([lead_band, move_band], observed=True)["fare_rises"].size().unstack()
)

fig, ax = plt.subplots(figsize=(7.4, 3.4))
image = ax.imshow(rate.to_numpy(), cmap="cividis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(rate.shape[1]), rate.columns)
ax.set_yticks(range(rate.shape[0]), rate.index)
for i in range(rate.shape[0]):
    for j in range(rate.shape[1]):
        value = rate.iloc[i, j]
        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if value < 0.6 else "black",
            fontsize=9,
        )
ax.grid(False)
ax.set(
    xlabel="Change in cheapest fare over the past 7 days",
    ylabel="Days to departure",
    title="Share of trips whose fare rose (training rows)",
)
fig.colorbar(image, ax=ax, label="Share that rose")
plt.show()
print(f"Smallest cell: {int(count.min().min())} trips")

# %% [markdown]
# **Lead time dominates.** In the 8–14 day band every recent-move column
# shows a rise share of 0.69–0.79 (yellow in the heatmap). In the 29+ day
# band the same columns span 0.21–0.46 (dark blue), with a low of 0.21 when
# the fare was stable within 2%. That is not a single additive shift across
# rows: the step from one lead band to the next is larger than the spread
# across fare-move columns within a band.
#
# **Recent moves still matter, in a nonlinear way.** Within each lead band,
# the highest cell is usually "fell > 15%" (for example 0.79 at 8–14 days and
# 0.46 at 29+ days), not the column where the fare had just risen. A model
# that only adds main effects cannot match both the strong lead-time gradient
# and that reversal across columns. The smallest cell holds 834 trips, so the
# rarest combinations are still populated at thousands of rows. This table
# motivates a network; it does not prove one will help on September searches.

# %% [markdown]
# ## 4. Method: a multilayer perceptron
#
# **Intuition.** Logistic regression computes one weighted sum and squashes
# it. A multilayer perceptron (MLP) first computes several weighted sums,
# bends each with a nonlinear function, and then feeds *those* into a
# logistic regression. The hidden units are features the model invents for
# itself: "close to departure **and** the fare just dropped" can become one
# unit. With no hidden layer the model is exactly multinomial logistic
# regression. The package ships both `MLPClassifier` (softmax /
# cross-entropy; the booking model below) and `MLPRegressor` (linear output /
# squared loss; section 6.7 on `fare_change`).
#
# **Notation.** A network with $L$ layers has weight matrices
# $W_1, \dots, W_L$ and bias vectors $b_1, \dots, b_L$. $W_l$ has shape
# (units in layer $l-1$) $\times$ (units in layer $l$). Rows of a matrix are
# samples.
#
# **Forward pass.** Starting from the inputs $A_0 = X$:
#
# $$Z_l = A_{l-1} W_l + b_l, \qquad A_l = f(Z_l) \quad (l < L), \qquad
#   O = Z_L .$$
#
# The last layer is linear and has one output per class. The class
# probabilities are the **softmax** of its outputs,
# $P_{ik} = e^{O_{ik}} / \sum_j e^{O_{ij}}$. For two classes this is the same
# model as a single sigmoid output.
#
# **Activations** $f$, applied element by element:
#
# | Name | $f(z)$ | $f'(z)$ in terms of $a = f(z)$ |
# | --- | --- | --- |
# | `relu` | $\max(0, z)$ | $1$ if $a > 0$, else $0$ |
# | `tanh` | $\tanh z$ | $1 - a^2$ |
# | `logistic` | $1 / (1 + e^{-z})$ | $a(1 - a)$ |
#
# Without $f$ the layers would collapse into one linear map. ReLU is the
# default: it is cheap and its gradient does not shrink for active units.
#
# **Loss.** With one-hot labels $Y$ and $n$ samples in the batch, the
# objective is the mean cross-entropy (the same log-loss as notebook 03)
# plus an L2 penalty on the weights, not the biases:
#
# $$J = -\frac{1}{n}\sum_{i=1}^{n}\sum_k Y_{ik}\log P_{ik}
#   + \frac{\alpha}{2}\sum_{l=1}^{L}\lVert W_l\rVert_F^2 .$$
#
# **Backpropagation.** The gradient is computed layer by layer from the
# output backwards, reusing the activations stored during the forward pass.
# Define $\delta_l = \partial J_{\text{data}} / \partial Z_l$. Then
#
# $$\delta_L = \frac{1}{n}(P - Y), \qquad
#   \nabla_{W_l} J = A_{l-1}^\top \delta_l + \alpha W_l, \qquad
#   \nabla_{b_l} J = \mathbf{1}^\top \delta_l, \qquad
#   \delta_{l-1} = (\delta_l W_l^\top) \odot f'(Z_{l-1}) .$$
#
# The first equation is "prediction minus label" again, exactly as in
# logistic regression. The last one is the chain rule: the error at a hidden
# unit is the error of the units it feeds, weighted by the connecting
# weights, times the slope of its own activation. These four equations are
# what `backburner.neural_networks._mlp._loss_and_gradients` implements, and
# section 6.2 checks them numerically.
#
# **Initialization.** All-zero weights would make every hidden unit compute
# the same thing forever. Weights start random, scaled so signals neither
# blow up nor die out as they pass through layers: a layer followed by ReLU
# uses **He** initialization, $W \sim \mathcal N(0, 2/\text{fan\_in})$; other
# layers use **Glorot** initialization, uniform on $\pm\sqrt{6 /
# (\text{fan\_in} + \text{fan\_out})}$. Biases start at zero.
#
# **Optimizers.** Each epoch shuffles the training rows and splits them into
# minibatches. For each minibatch the gradient $g$ of $J$ on that batch
# updates the parameters $\theta$:
#
# - **SGD with momentum:**
#   $v \leftarrow \mu v - \eta g, \quad \theta \leftarrow \theta + v$. The
#   velocity $v$ averages recent gradients, which damps the noise of small
#   batches.
# - **Adam:** keeps running averages of the gradient and of its square,
#   $m \leftarrow \beta_1 m + (1 - \beta_1) g$,
#   $s \leftarrow \beta_2 s + (1 - \beta_2) g^2$, corrects their start-up
#   bias ($\hat m = m / (1 - \beta_1^t)$, $\hat s = s / (1 - \beta_2^t)$) and
#   steps $\theta \leftarrow \theta - \eta\,\hat m / (\sqrt{\hat s} +
#   \epsilon)$. Each weight gets its own effective step size. The package
#   fixes $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.
#
# **Early stopping.** With `early_stopping=True` the model sets aside a
# random `validation_fraction` of the rows passed to `fit`, measures
# accuracy on them after every epoch, stops after `n_iter_no_change` epochs
# without improvement, and keeps the weights from the best epoch.
#
# **Fitted quantities:** `coefs_`, `intercepts_`, `loss_curve_` (mean
# training objective per epoch), `validation_scores_`, `n_epochs_`.
# **Hyperparameters:** `hidden_layer_sizes`, `activation`, `solver`, `alpha`,
# `batch_size`, `learning_rate`, `momentum`, `max_epochs`, the early-stopping
# settings and `random_state`.
#
# **Assumptions and costs.** The loss is no longer convex. Different random
# starts reach different solutions, so results vary from run to run. The
# model has many more parameters than logistic regression and can memorize
# training rows. And like every model here, it assumes the relationship it
# learns still holds in the months where it is used.

# %% [markdown]
# ## 5. Preprocessing and splits
#
# **Split rule**, shared with notebooks 03 and 04: searches up to 2022-07-24
# train, 2022-08-01 to 2022-08-24 validate, 2022-09-01 to 2022-09-28 test.
# The split is chronological because the model would be trained on the past
# and used on later searches. The seven-day gaps exist because a label looks
# seven days ahead: without them, training labels would be computed from
# fares inside the validation period.
#
# **Roles.** Training rows fit the preprocessing and the models. Validation
# rows choose the architecture, `alpha` and the decision threshold. Test
# rows are scored in section 7 after these choices are frozen. Later
# test comparisons diagnose the same models without changing them.
#
# **A second, internal hold-out.** Early stopping needs data the weights
# were not fitted to. The network takes a random 10% of the *training* rows
# for that. Those rows come from the same months as the rest of the training
# data, so early stopping guards against memorizing training rows. It cannot
# see how the model will do in a later month. This internal subset shares
# the training preprocessor. August and September rows contribute neither
# to those transformations nor to the parameter updates.
#
# **Preprocessing**, fitted on training rows only (the `prep` object created
# in section 3): numeric features standardized with training means and
# standard deviations, `is_weekend_flight` passed through, the two airport
# columns one-hot encoded with the most frequent airport as reference.
# Standardizing matters even more for a network than for logistic
# regression: the initialization assumes inputs of roughly unit scale.
# Section 8 shows what happens without it.

# %%
print(
    f"Design matrix: {X['train'].shape[0]:,} training rows x {X['train'].shape[1]} columns"
)
print(f"Reference airports (no indicator): {prep.reference_levels_}")

# %% [markdown]
# ## 6. Models
#
# ### 6.1 Baselines and the model to beat
#
# - **Training base rate:** the same probability for every trip.
# - **Always book now** and **Always wait:** the two rules that need no
#   model.
# - **Logistic regression** with the configuration notebook 03 chose
#   (`alpha = 0.001`), refitted here on the same rows. This is the model the
#   network has to beat.
#
# Metrics are those of notebook 03: ROC AUC (ranking), log-loss and Brier
# score (probabilities of the right size), accuracy at 0.5, and the mean
# saving per trip against always booking now.

# %%
base_rate = float(y["train"].mean())
constant = {name: np.full(len(y[name]), base_rate) for name in PARTS}


def probability_metrics(
    y_true: np.ndarray, probability: np.ndarray
) -> dict[str, float]:
    """The four classification metrics reported throughout notebooks 03 to 05."""
    is_constant = np.ptp(probability) == 0  # a constant score ranks nothing
    return {
        "ROC AUC": 0.5 if is_constant else roc_auc_score(y_true, probability),
        "log-loss": log_loss(y_true, probability, labels=[0, 1]),
        "Brier": brier_score(y_true, probability, pos_label=1),
        "accuracy at 0.5": accuracy_score(y_true, (probability >= 0.5).astype(int)),
    }


# For each threshold t the rule is: book now if p >= t, wait if p < t.
THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)


def saving_curve(part: pd.DataFrame, rise_probability: np.ndarray) -> pd.Series:
    """Mean saving vs booking now at every threshold in the grid."""
    savings = [
        evaluate_booking_policy(
            part["min_fare"],
            part["future_min_fare"],
            threshold_policy(rise_probability, t),
        ).mean_saving_vs_book_now
        for t in THRESHOLDS
    ]
    return pd.Series(savings, index=THRESHOLDS)


def choose_threshold(rise_probability: np.ndarray) -> float:
    """Validation threshold with the largest mean saving (lowest on ties)."""
    return float(saving_curve(valid, rise_probability).idxmax())


print(f"Training base rate: {base_rate:.3f}")
pd.DataFrame(
    {
        "Baseline: training base rate": probability_metrics(
            y["valid"], constant["valid"]
        ),
        "Logistic regression": probability_metrics(y["valid"], p_logistic["valid"]),
    }
).T

# %% [markdown]
# On validation rows the training base rate scores ROC AUC 0.500 (by
# construction), log-loss 0.703 and Brier 0.255. Logistic regression from
# notebook 03 reaches ROC AUC 0.746, log-loss 0.608, Brier 0.209 and
# accuracy 0.690 at the 0.5 cutoff. That is the bar for any network: better
# probabilities on August searches, before thresholds or test rows enter.

# %% [markdown]
# ### 6.2 Checking backpropagation against finite differences
#
# Before trusting any trained network, check the gradient. For a parameter
# $\theta_j$, the slope of the loss can be measured directly as
# $(J(\theta_j + h) - J(\theta_j - h)) / 2h$. If backpropagation is right,
# its answer agrees with that measurement for every weight and bias.

# %%
# Finite-difference check against the package's public backprop helpers
# (same routines MLPClassifier uses when it fits).
from backburner.neural_networks import init_mlp_weights, mlp_loss_and_gradients

rng = np.random.default_rng(0)
rows = rng.choice(len(y["train"]), size=64, replace=False)
X_small = X["train"][rows]
Y_small = np.eye(2)[y["train"][rows]]  # one-hot labels
STEP = 1e-6

check_rows = []
for activation in ["relu", "tanh", "logistic"]:
    coefs, intercepts = init_mlp_weights(
        [X_small.shape[1], 8, 4, 2], activation, np.random.default_rng(1)
    )
    intercepts = [
        b + 0.1 * rng.normal(size=b.shape) for b in intercepts
    ]  # non-zero biases
    _, coef_grads, intercept_grads = mlp_loss_and_gradients(
        X_small, Y_small, coefs, intercepts, activation, "cross_entropy", 0.01
    )
    worst, n_parameters = 0.0, 0
    for arrays, grads in [(coefs, coef_grads), (intercepts, intercept_grads)]:
        for array, grad in zip(arrays, grads, strict=True):
            for index in np.ndindex(array.shape):
                original = array[index]
                array[index] = original + STEP
                up = mlp_loss_and_gradients(
                    X_small,
                    Y_small,
                    coefs,
                    intercepts,
                    activation,
                    "cross_entropy",
                    0.01,
                )[0]
                array[index] = original - STEP
                down = mlp_loss_and_gradients(
                    X_small,
                    Y_small,
                    coefs,
                    intercepts,
                    activation,
                    "cross_entropy",
                    0.01,
                )[0]
                array[index] = original
                worst = max(worst, abs(grad[index] - (up - down) / (2 * STEP)))
                n_parameters += 1
    largest = max(float(np.abs(g).max()) for g in coef_grads + intercept_grads)
    check_rows.append(
        {
            "activation": activation,
            "parameters checked": n_parameters,
            "largest gradient entry": largest,
            "max |backprop - finite difference|": worst,
        }
    )
with pd.option_context("display.float_format", "{:.2e}".format):
    display(pd.DataFrame(check_rows).set_index("activation"))
# %% [markdown]
# For ReLU, tanh and logistic activations on 406 weights and biases, the
# largest backprop entry is between 0.21 and 0.41 and the worst disagreement
# with a symmetric finite-difference slope is about $10^{-10}$. The
# implementation matches the loss it prints before any networks are trained
# for real.

# %% [markdown]
# ### 6.3 A first network, and three ways to train it

# %%
# One hidden layer of 32 ReLU units, trained for 15 epochs with each
# optimizer. loss_curve_ is the mean training objective J over the
# minibatches of each epoch. Early stopping is off so all runs are the same
# length.
FIRST = dict(
    hidden_layer_sizes=(32,),
    alpha=1e-4,
    batch_size=256,
    max_epochs=15,
    tol=0.0,
    n_iter_no_change=15,
    random_state=0,
)
optimizers = {
    "SGD, no momentum (learning_rate 0.01)": dict(
        solver="sgd", momentum=0.0, learning_rate=0.01
    ),
    "SGD, momentum 0.9 (learning_rate 0.01)": dict(
        solver="sgd", momentum=0.9, learning_rate=0.01
    ),
    "Adam (learning_rate 0.001)": dict(solver="adam", learning_rate=0.001),
}
fig, ax = plt.subplots()
optimizer_rows = {}
for (name, settings), color in zip(
    optimizers.items(),
    [role_color("neutral"), role_color("valid"), model_color("Neural network")],
    strict=True,
):
    network = MLPClassifier(**FIRST, **settings).fit(X["train"], y["train"])
    ax.plot(
        np.arange(1, network.n_epochs_ + 1),
        network.loss_curve_,
        marker="o",
        markersize=3,
        color=color,
        label=name,
    )
    optimizer_rows[name] = {
        "training objective, epoch 1": network.loss_curve_[0],
        "training objective, epoch 15": network.loss_curve_[-1],
        "valid log-loss after 15 epochs": log_loss(
            y["valid"], network.predict_proba(X["valid"])[:, 1]
        ),
    }
ax.axhline(
    logistic.loss_history_[-1],
    color=model_color("Logistic regression"),
    linestyle="--",
    linewidth=1.2,
    label="Logistic regression, final training objective",
)
ax.set(
    xlabel="Epoch (one pass over the training rows)",
    ylabel="Mean training objective J",
    title="Training loss by optimizer: 32 hidden units",
)
ax.legend()
plt.show()
pd.DataFrame(optimizer_rows).T

# %% [markdown]
# All three optimizers cut the mean training objective $J$ over 15 epochs on
# one hidden layer of 32 ReLU units ($\alpha = 10^{-4}$). Plain SGD ends
# at $J = 0.604$ and validation log-loss 0.607; momentum reaches 0.570 and
# 0.597; Adam reaches 0.551 and **0.593**, just under logistic regression's
# 0.608 training objective (dashed line). The figure is only a sanity check
# on optimizers, not the model used later: early stopping and architecture
# search still come next.

# %% [markdown]
# ### 6.4 Training loss against validation loss

# %%
# The package records the training loss per epoch but scores validation
# data only through early stopping. To draw both curves on the same footing,
# train the same network for 1, 2, 3, 5, ... epochs. With a fixed seed a run
# of k epochs is exactly the first k epochs of a longer run, so each fit is
# a snapshot of one training trajectory.
ADAM = dict(solver="adam", learning_rate=1e-3, batch_size=256)
SNAPSHOTS = [1, 2, 3, 5, 8, 12, 18, 26, 40]


def loss_snapshots(epochs: list[int], **settings: object) -> pd.DataFrame:
    """Train and validation log-loss of one seeded run after each epoch count."""
    rows = []
    for n_epochs in epochs:
        network = MLPClassifier(
            max_epochs=n_epochs,
            tol=0.0,
            n_iter_no_change=n_epochs,
            random_state=0,
            **ADAM,
            **settings,
        ).fit(X["train"], y["train"])
        rows.append(
            {
                "epochs": n_epochs,
                "train": log_loss(y["train"], network.predict_proba(X["train"])[:, 1]),
                "valid": log_loss(y["valid"], network.predict_proba(X["valid"])[:, 1]),
            }
        )
    return pd.DataFrame(rows).set_index("epochs")


curves = {
    "alpha = 0.0001": loss_snapshots(SNAPSHOTS, hidden_layer_sizes=(32,), alpha=1e-4),
    "alpha = 0.01": loss_snapshots(SNAPSHOTS, hidden_layer_sizes=(32,), alpha=1e-2),
}
logistic_valid_loss = log_loss(y["valid"], p_logistic["valid"])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, (name, curve) in zip(axes, curves.items(), strict=True):
    ax.plot(
        curve.index,
        curve["train"],
        marker="o",
        markersize=4,
        color=role_color("train"),
        label="Training rows",
    )
    ax.plot(
        curve.index,
        curve["valid"],
        marker="s",
        markersize=4,
        color=role_color("valid"),
        label="Validation rows (August)",
    )
    ax.axhline(
        logistic_valid_loss,
        color=model_color("Logistic regression"),
        linestyle="--",
        linewidth=1.2,
        label="Logistic regression on validation",
    )
    ax.set(xlabel="Epochs of training", title=f"32 hidden units, {name}")
axes[0].set_ylabel("Log-loss")
axes[0].legend(loc="lower left")
plt.show()
pd.concat(curves, axis=1)

# %% [markdown]
# With the same 32-unit architecture and Adam, the weaker penalty
# ($\alpha = 10^{-4}$) drives training log-loss down to 0.527 by 40 epochs
# while validation log-loss **rises** after about 12 epochs (from a low near
# 0.590 to 0.602). The stronger penalty ($\alpha = 10^{-2}$) keeps
# validation log-loss near 0.578–0.585 through 40 epochs and still beats the
# logistic validation line. Training loss always falls; the gap between the
# curves is ordinary overfitting. Penalty strength matters as much as depth
# for when to stop.

# %% [markdown]
# ### 6.5 Choosing the architecture and `alpha` on validation data

# %%
# Every candidate uses Adam, minibatches of 256 and early stopping on an
# internal 10% hold-out (patience 8 epochs, at most 60 epochs), with seed 0.
# Selection rule, fixed before looking: lowest log-loss on the validation
# split.
TRAINING = dict(
    **ADAM,
    max_epochs=60,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=8,
    tol=0.0,
)
ARCHITECTURES = [((16,), "relu"), ((32,), "relu"), ((64, 32), "relu"), ((32,), "tanh")]
ALPHAS = [1e-4, 1e-3, 1e-2, 3e-2]

candidates, grid_rows = {}, []
for hidden, activation in ARCHITECTURES:
    for alpha in ALPHAS:
        network = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation=activation,
            alpha=alpha,
            random_state=0,
            **TRAINING,
        ).fit(X["train"], y["train"])
        p_valid = network.predict_proba(X["valid"])[:, 1]
        key = (f"{hidden} {activation}", alpha)
        candidates[key] = network
        grid_rows.append(
            {
                "architecture": key[0],
                "alpha": alpha,
                "weights": int(
                    sum(W.size for W in network.coefs_)
                    + sum(b.size for b in network.intercepts_)
                ),
                "epochs run": network.n_epochs_,
                "valid log-loss": log_loss(y["valid"], p_valid),
                "valid ROC AUC": roc_auc_score(y["valid"], p_valid),
            }
        )
grid = pd.DataFrame(grid_rows).set_index(["architecture", "alpha"])
chosen_key = grid["valid log-loss"].idxmin()
print(
    f"Lowest validation log-loss: {chosen_key[0]}, alpha = {chosen_key[1]} ({grid.loc[chosen_key, 'valid log-loss']:.4f}); logistic regression: {logistic_valid_loss:.4f}"
)
with pd.option_context("display.float_format", "{:.4f}".format):
    display(grid["valid log-loss"].unstack("alpha"))
    display(grid["valid ROC AUC"].unstack("alpha"))
grid[["weights", "epochs run"]].unstack("alpha")

# %% [markdown]
# Lowest validation log-loss is **(64, 32) ReLU with $\alpha = 0.01$** at
# 0.5773, against 0.6084 for logistic regression on the same August rows.
# That cell also has the highest validation ROC AUC in the grid (0.7709).
# Other architectures are close (for example (32,) ReLU at 0.5797), but the
# rule was fixed in advance: pick the smallest log-loss. The winner uses
# 5,026 weights and ran 21 epochs with early stopping. Tanh and the smallest
# net are competitive on some $\alpha$ values but never beat this pair.

# %% [markdown]
# ### 6.6 How much does the random seed matter?

# %%
# Refit the chosen configuration with five different seeds. The seed changes
# the initial weights, the internal hold-out and the minibatch order;
# nothing else differs. Each run gets its own validation-chosen threshold.
chosen_hidden, chosen_activation = next(
    spec for spec in ARCHITECTURES if f"{spec[0]} {spec[1]}" == chosen_key[0]
)
chosen_alpha = chosen_key[1]
SEEDS = [0, 1, 2, 3, 4]

networks, p_network, seed_rows = {}, {}, []
for seed in SEEDS:
    # Seed 0 was already fitted in the grid above.
    networks[seed] = (
        candidates[chosen_key]
        if seed == 0
        else MLPClassifier(
            hidden_layer_sizes=chosen_hidden,
            activation=chosen_activation,
            alpha=chosen_alpha,
            random_state=seed,
            **TRAINING,
        ).fit(X["train"], y["train"])
    )
    p_network[seed] = {
        name: networks[seed].predict_proba(X[name])[:, 1] for name in PARTS
    }
    threshold = choose_threshold(p_network[seed]["valid"])
    seed_rows.append(
        {
            "seed": seed,
            "epochs run": networks[seed].n_epochs_,
            "valid log-loss": log_loss(y["valid"], p_network[seed]["valid"]),
            "valid ROC AUC": roc_auc_score(y["valid"], p_network[seed]["valid"]),
            "threshold": threshold,
            "valid saving (USD)": saving_curve(valid, p_network[seed]["valid"])[
                threshold
            ],
        }
    )
seed_valid = pd.DataFrame(seed_rows).set_index("seed")
logistic_threshold = choose_threshold(p_logistic["valid"])
baseline_threshold = choose_threshold(constant["valid"])
logistic_valid_saving = saving_curve(valid, p_logistic["valid"])[logistic_threshold]
print(
    f"Logistic regression: valid log-loss {logistic_valid_loss:.4f}, ROC AUC {roc_auc_score(y['valid'], p_logistic['valid']):.4f}, threshold {logistic_threshold:.2f}, valid saving ${logistic_valid_saving:+.3f}"
)
with pd.option_context("display.float_format", "{:.4f}".format):
    display(pd.concat([seed_valid, seed_valid.agg(["mean", "std"])]))

# %% [markdown]
# Refitting the chosen architecture with five seeds moves validation log-loss
# only between 0.577 and 0.582 (mean 0.579, std 0.002), always below
# logistic regression's 0.608. Validation ROC AUC runs 0.767–0.771 (mean
# 0.769). Thresholds scatter between 0.28 and 0.34 because the saving curve
# is flat near its peak; validation saving averages \$0.98 per trip (std
# \$0.08) against \$0.70 for logistic regression at threshold 0.38. Seed
# noise is small on ranking metrics but still comparable to the extra saving
# on August—a warning that dollar gains on validation may not repeat.

# %% [markdown]
# ### 6.7 Same backprop as a regressor on `fare_change`
#
# The package also exposes `MLPRegressor`: identical forward/backward passes,
# Adam/SGD loop and early stopping, but a linear output and squared loss
# instead of softmax cross-entropy. The continuous outcome already in the
# wait table is `fare_change` $= \texttt{future\_min\_fare}/\texttt{min\_fare}
# - 1$. Predicting that relative change is a different question from ranking
# rises, and the numbers below are **not** used for the booking threshold;
# they only show that the regression path trains and generalizes on the same
# features.

# %%
y_change = {
    name: part["fare_change"].to_numpy(dtype=float) for name, part in PARTS.items()
}
mean_change = float(y_change["train"].mean())
regressor = MLPRegressor(
    hidden_layer_sizes=(32,),
    alpha=1e-4,
    solver="adam",
    learning_rate=1e-3,
    batch_size=256,
    max_epochs=40,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=8,
    random_state=0,
).fit(X["train"], y_change["train"])
median_change = float(np.median(y_change["train"]))


def change_metrics(split: str) -> dict[str, float]:
    """Compare with the training mean for squared loss and median for MAE."""
    truth = y_change[split]
    prediction = regressor.predict(X[split]).ravel()
    return {
        "MAE, MLPRegressor": mean_absolute_error(truth, prediction),
        "MAE, train mean": mean_absolute_error(truth, np.full_like(truth, mean_change)),
        "MAE, train median": mean_absolute_error(
            truth, np.full_like(truth, median_change)
        ),
        "R², MLPRegressor": r2_score(truth, prediction),
    }


print(f"MLPRegressor trained for {regressor.n_epochs_} epochs.")
pd.DataFrame({name: change_metrics(name) for name in ("train", "valid")}).T

# %% [markdown]
# Validation MAE falls from 0.238 for the training mean to 0.212 for
# the network, a drop of about 2.6 percentage points of today's fare.
# A constant median is a useful second benchmark because it minimizes
# training MAE. The classifier alone determines the booking threshold.

# %% [markdown]
# ### 6.8 Reference comparison against scikit-learn
#
# **This cell is a reference comparison only.** No number reported elsewhere
# in the notebook comes from scikit-learn. It checks that a small
# `MLPClassifier` and `MLPRegressor` trained with full-batch SGD land near
# scikit-learn's MLP on the same rows and hyperparameters.

# %%
# REFERENCE COMPARISON (scikit-learn). Not used for any reported result.
import warnings

from sklearn.neural_network import MLPClassifier as SklearnMLPClassifier
from sklearn.neural_network import MLPRegressor as SklearnMLPRegressor

REF = dict(
    hidden_layer_sizes=(16,),
    activation="relu",
    solver="sgd",
    alpha=1e-4,
    learning_rate_init=0.05,
    momentum=0.0,
    batch_size=len(y["train"]),
    max_iter=80,
    tol=0.0,
    random_state=0,
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ours_clf = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="sgd",
        alpha=1e-4,
        learning_rate=0.05,
        momentum=0.0,
        batch_size=len(y["train"]),
        max_epochs=80,
        tol=0.0,
        early_stopping=False,
        shuffle=False,
        random_state=0,
    ).fit(X["train"], y["train"])
    sk_clf = SklearnMLPClassifier(**REF).fit(X["train"], y["train"])
    ours_reg = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="relu",
        solver="sgd",
        alpha=1e-4,
        learning_rate=0.05,
        momentum=0.0,
        batch_size=len(y_change["train"]),
        max_epochs=80,
        tol=0.0,
        early_stopping=False,
        shuffle=False,
        random_state=0,
    ).fit(X["train"], y_change["train"])
    sk_reg = SklearnMLPRegressor(**REF).fit(X["train"], y_change["train"])

ref_check = pd.DataFrame(
    {
        "MLPClassifier": {
            "max |P(rise) difference| (valid)": float(
                np.abs(
                    ours_clf.predict_proba(X["valid"])[:, 1]
                    - sk_clf.predict_proba(X["valid"])[:, 1]
                ).max()
            ),
            "our valid log-loss": log_loss(
                y["valid"], ours_clf.predict_proba(X["valid"])[:, 1]
            ),
            "sklearn valid log-loss": log_loss(
                y["valid"], sk_clf.predict_proba(X["valid"])[:, 1]
            ),
        },
        "MLPRegressor": {
            "max |prediction difference| (valid)": float(
                np.abs(
                    ours_reg.predict(X["valid"]).ravel()
                    - sk_reg.predict(X["valid"]).ravel()
                ).max()
            ),
            "our valid MAE": mean_absolute_error(
                y_change["valid"], ours_reg.predict(X["valid"]).ravel()
            ),
            "sklearn valid MAE": mean_absolute_error(
                y_change["valid"], sk_reg.predict(X["valid"]).ravel()
            ),
        },
    }
).T
with pd.option_context("display.float_format", "{:.4f}".format):
    display(ref_check)

# %% [markdown]
# Full-batch SGD on a 16-unit net does **not** match scikit-learn
# digit-for-digit: the largest absolute gap in validation $P(\mathrm{rise})$
# is **0.67**, because He/Glorot init scales and the $\alpha$ penalty
# convention differ (documented on `MLPClassifier`). Still, both classifiers
# land in the same log-loss band on August rows (**0.654** ours vs **0.670**
# sklearn) and both regressors land in the same MAE band (**0.311** vs
# **0.306**) even when individual predictions diverge. The finite-difference
# check in 6.2 already verified gradients; this cell only confirms that the
# public estimators are in the same operating regime as a trusted MLP API.

# %% [markdown]
# ## 7. Evaluation
#
# Everything is now fixed: the architecture, `alpha`, and one threshold per
# model. **Seed 0 is the designated network** for the headline numbers,
# decided before the test rows were touched. The other four seeds are
# reported beside it, because the spread between them is part of the answer.

# %%
# Score the regression side experiment with the same frozen split.
pd.Series(change_metrics("test"), name="September changes").to_frame()

# %% [markdown]
# The regression model explains about 29% of test variation. Mean absolute
# error is 0.220, against 0.245 for the mean baseline. An average miss
# of 22 percentage points makes a precise individual forecast difficult.

# %%
MAIN_SEED = 0
test_metrics = pd.DataFrame(
    {
        "Baseline: training base rate": probability_metrics(
            y["test"], constant["test"]
        ),
        "Logistic regression": probability_metrics(y["test"], p_logistic["test"]),
        "Neural network (seed 0)": probability_metrics(
            y["test"], p_network[MAIN_SEED]["test"]
        ),
    }
).T
test_metrics

# %%
# Dollar outcome on the test searches with every threshold frozen.
network_threshold = float(seed_valid.loc[MAIN_SEED, "threshold"])
wait_test = {
    "Baseline: training base rate": threshold_policy(
        constant["test"], baseline_threshold
    ),
    "Logistic regression": threshold_policy(p_logistic["test"], logistic_threshold),
    "Neural network (seed 0)": threshold_policy(
        p_network[MAIN_SEED]["test"], network_threshold
    ),
}
print(
    f"Thresholds chosen on validation: logistic regression {logistic_threshold:.2f}, neural network {network_threshold:.2f}"
)
test_policies = compare_booking_policies(
    test["min_fare"], test["future_min_fare"], wait_test
)
test_policies

# %%
# All five seeds on the test searches, each with its own frozen threshold.
seed_test_rows = []
for seed in SEEDS:
    metrics = probability_metrics(y["test"], p_network[seed]["test"])
    outcome = evaluate_booking_policy(
        test["min_fare"],
        test["future_min_fare"],
        threshold_policy(p_network[seed]["test"], seed_valid.loc[seed, "threshold"]),
    )
    seed_test_rows.append(
        {
            "seed": seed,
            **metrics,
            "saving vs book now (USD)": outcome.mean_saving_vs_book_now,
            "share waiting": outcome.share_waiting,
        }
    )
seed_test = pd.DataFrame(seed_test_rows).set_index("seed")
logistic_row = {
    **test_metrics.loc["Logistic regression"].to_dict(),
    "saving vs book now (USD)": test_policies.loc[
        "Logistic regression", "mean_saving_vs_book_now"
    ],
    "share waiting": test_policies.loc["Logistic regression", "share_waiting"],
}
seed_summary = pd.concat(
    [
        seed_test,
        seed_test.agg(["mean", "std"]),
        pd.DataFrame({"logistic regression": logistic_row}).T,
    ]
)
gain = seed_test.mean() - pd.Series(logistic_row)
print(
    "Mean over seeds minus logistic regression, in units of the seed standard deviation:"
)
print((gain / seed_test.std()).round(1).to_string())
with pd.option_context("display.float_format", "{:.4f}".format):
    display(seed_summary)

# %%
# Sampling uncertainty of the test set, by resampling whole trips (the same
# trip appears on several search days). Both models are scored on the SAME
# resampled rows, so the interval is for the difference itself.
trip_id = (
    test["startingAirport"]
    + test["destinationAirport"]
    + test["flightDate"].astype(str)
).to_numpy()
both = np.column_stack([p_network[MAIN_SEED]["test"], p_logistic["test"]])


def auc_difference(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC of column 0 minus ROC AUC of column 1."""
    return roc_auc_score(y_true, scores[:, 0]) - roc_auc_score(y_true, scores[:, 1])


def mean_saving(current_fare: np.ndarray, future_and_wait: np.ndarray) -> float:
    """Mean saving vs booking now; columns are (future fare, wait decision)."""
    return evaluate_booking_policy(
        current_fare, future_and_wait[:, 0], future_and_wait[:, 1].astype(bool)
    ).mean_saving_vs_book_now


def saving_difference(current_fare: np.ndarray, future_and_waits: np.ndarray) -> float:
    """Saving of the rule in column 1 minus the rule in column 2 (column 0 = future fare)."""
    return mean_saving(current_fare, future_and_waits[:, [0, 1]]) - mean_saving(
        current_fare, future_and_waits[:, [0, 2]]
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
fares_now = test["min_fare"].to_numpy()
fares_later = test["future_min_fare"].to_numpy()
BOOT = dict(groups=trip_id, n_resamples=300, random_state=0)
network_wait, logistic_wait = (
    wait_test["Neural network (seed 0)"],
    wait_test["Logistic regression"],
)
print(
    f"Neural network test ROC AUC:                 {bootstrap_metric(roc_auc_score, y['test'], p_network[MAIN_SEED]['test'], **BOOT)}"
)
print(
    f"ROC AUC, network minus logistic regression:  {bootstrap_metric(auc_difference, y['test'], both, **BOOT)}"
)
print(
    f"Neural network saving vs book now (USD):     {saving_by_rule['Neural network (seed 0)']}"
)
print(
    f"Saving, network minus logistic regression:   {bootstrap_metric(saving_difference, fares_now, np.column_stack([fares_later, network_wait, logistic_wait]), **BOOT)}"
)

# %% [markdown]
# **Probabilities.** On September test rows the designated network (seed 0)
# reaches ROC AUC 0.776, log-loss 0.573 and Brier 0.195, against 0.762,
# 0.601 and 0.206 for logistic regression. Across five seeds the network
# mean ROC AUC is 0.777 (std 0.002); every seed beats logistic's 0.762. The
# average gain over seeds is about nine times the seed-to-seed standard
# deviation on ROC AUC and five to six times on log-loss and Brier, so the
# ranking improvement is **larger than initialization noise**. Cluster
# bootstrap on the test set gives network ROC AUC 0.776 (95% interval 0.769
# to 0.784) and a network-minus-logistic difference of 0.014 (0.010 to
# 0.019), which stays above zero.
#
# **Dollars.** Thresholds frozen at 0.38 (logistic) and 0.31 (seed 0), the
# network pays \$122.41 on average versus \$122.41 to book now—saving
# +\$0.005 per trip. Logistic regression pays \$122.51, a loss of \$0.10. The
# five-seed mean saving is +\$0.03 (std \$0.10); the mean gain over logistic
# is only about 1.3 seed standard deviations. Bootstrap intervals are wide:
# network saving +\$0.005 (-\$0.18 to +\$0.20), network minus logistic
# +\$0.10 (-\$0.05 to +\$0.25), both including zero. **The network beats
# logistic regression on scores beyond seed variability; on money it is
# still essentially tied with booking now and not clearly better than
# logistic.**

# %% [markdown]
# ### 7.1 Are the probabilities the right size?

# %%
# Calibration on the test searches, ten equal-count bands per model.
fig, ax = plt.subplots(figsize=(5.4, 5))
ax.plot(
    [0, 1],
    [0, 1],
    color=role_color("reference"),
    linestyle="--",
    label="Perfectly calibrated",
)
calibration_rows = {}
for name, probability, marker in [
    ("Logistic regression", p_logistic["test"], "o"),
    ("Neural network", p_network[MAIN_SEED]["test"], "s"),
]:
    observed, predicted = calibration_curve(
        y["test"], probability, n_bins=10, strategy="quantile"
    )
    ax.plot(
        predicted,
        observed,
        marker=marker,
        markersize=4,
        color=model_color(name),
        label=name,
    )
    calibration_rows[name] = {
        "mean predicted (test)": probability.mean(),
        "observed rise rate (test)": y["test"].mean(),
        "gap": y["test"].mean() - probability.mean(),
        "mean |band gap|": float(np.mean(np.abs(observed - predicted))),
    }
ax.set(
    xlabel="Mean predicted probability in band",
    ylabel="Observed share of rises in band",
    title="Calibration on test searches",
    xlim=(0, 1),
    ylim=(0, 1),
)
ax.legend(loc="upper left")
plt.show()
pd.DataFrame(calibration_rows).T

# %% [markdown]
# Both models underpredict how often fares rise in the test month: observed
# rate 57.6%, mean predicted 50.1% (logistic) and 50.7% (network). In
# equal-count calibration bands the network's mean absolute gap between
# predicted and observed is 0.069 versus 0.084 for logistic regression. The
# network curve sits closer to the diagonal in the middle probabilities but
# still runs below it at the high end; neither model's probabilities should be
# read as calibrated frequencies without adjustment.

# %% [markdown]
# ### 7.2 Does the network fix the lead-time shape?

# %%
# The same view as section 3.1, now on the TEST searches and for both models.
lead_test = (
    pd.DataFrame(
        {
            "lead": test["days_to_departure"],
            "observed": y["test"],
            "logistic": p_logistic["test"],
            "network": p_network[MAIN_SEED]["test"],
        }
    )
    .groupby("lead")
    .mean()
)

fig, ax = plt.subplots()
ax.plot(
    lead_test.index,
    lead_test["observed"],
    marker="o",
    markersize=3,
    color=role_color("actual"),
    label="Observed share of rises",
)
ax.plot(
    lead_test.index,
    lead_test["logistic"],
    color=model_color("Logistic regression"),
    label="Logistic regression, mean prediction",
)
ax.plot(
    lead_test.index,
    lead_test["network"],
    color=role_color("valid"),
    label="Neural network, mean prediction",
)
ax.set(
    xlabel="Days from search to departure",
    ylabel="Share of trips whose fare rose",
    title="Lead time: observed vs both models (test searches)",
    ylim=(0, 1),
)
ax.legend()
plt.show()

# Subgroup breakdown by lead time.
lead_bucket = pd.cut(
    test["days_to_departure"],
    [7, 14, 21, 35, 60],
    labels=["8-14 days", "15-21 days", "22-35 days", "36+ days"],
)
subgroup_rows = []
for bucket in lead_bucket.cat.categories:
    mask = (lead_bucket == bucket).to_numpy()
    part = test[mask]
    subgroup_rows.append(
        {
            "lead time": bucket,
            "trips": int(mask.sum()),
            "observed rise rate": y["test"][mask].mean(),
            "mean predicted, logistic": p_logistic["test"][mask].mean(),
            "mean predicted, network": p_network[MAIN_SEED]["test"][mask].mean(),
            "ROC AUC, logistic": roc_auc_score(
                y["test"][mask], p_logistic["test"][mask]
            ),
            "ROC AUC, network": roc_auc_score(
                y["test"][mask], p_network[MAIN_SEED]["test"][mask]
            ),
            "saving, logistic (USD)": evaluate_booking_policy(
                part["min_fare"], part["future_min_fare"], logistic_wait[mask]
            ).mean_saving_vs_book_now,
            "saving, network (USD)": evaluate_booking_policy(
                part["min_fare"], part["future_min_fare"], network_wait[mask]
            ).mean_saving_vs_book_now,
        }
    )
pd.DataFrame(subgroup_rows).set_index("lead time").T

# %% [markdown]
# On test searches the network tracks the steep rise rate for departures
# within two weeks more closely: observed 84.3%, network mean prediction
# 76.9% against logistic 65.4%. For 36+ days it now underpredicts (27.6%
# observed, 23.6% network, 28.5% logistic). By lead-time bucket the network
# wins on ROC AUC at 8–14 days (0.696 vs 0.660) and 36+ days (0.649 vs
# 0.602) and ties at 15–21 days (0.612). Dollar savings remain thin in every
# bucket: logistic loses heavily at short and long leads (\$0.21 and \$1.08
# per trip); the network is near zero everywhere (+\$0.03 at 8–14 days is
# the largest). Better shape on lead time did not translate into reliable
# savings.

# %% [markdown]
# ## 8. Limits and failure modes
#
# ### 8.1 Without early stopping or a penalty, a larger network memorizes

# %%
# Two hidden layers of 64 units, no L2 penalty, no early stopping: 7,170
# weights and nothing to hold them back. Snapshots of one seeded run.
overfit = loss_snapshots(
    [1, 2, 4, 8, 16, 32, 64], hidden_layer_sizes=(64, 64), alpha=0.0
)
stopped = MLPClassifier(
    hidden_layer_sizes=(64, 64), alpha=0.0, random_state=0, **TRAINING
).fit(X["train"], y["train"])
stopped_valid = log_loss(y["valid"], stopped.predict_proba(X["valid"])[:, 1])

fig, ax = plt.subplots()
ax.plot(
    overfit.index,
    overfit["train"],
    marker="o",
    markersize=4,
    color=role_color("train"),
    label="Training rows",
)
ax.plot(
    overfit.index,
    overfit["valid"],
    marker="s",
    markersize=4,
    color=role_color("valid"),
    label="Validation rows (August)",
)
ax.axhline(
    logistic_valid_loss,
    color=model_color("Logistic regression"),
    linestyle="--",
    linewidth=1.2,
    label="Logistic regression on validation",
)
ax.set(
    xlabel="Epochs of training (log scale)",
    ylabel="Log-loss",
    title="64 x 64 units, no penalty, no early stopping",
    xscale="log",
)
ax.set_xticks(overfit.index, [str(e) for e in overfit.index])
ax.minorticks_off()
ax.legend(loc="upper left")
plt.show()
print(
    f"Same network WITH early stopping: stopped after {stopped.n_epochs_} epochs, validation log-loss {stopped_valid:.4f}"
)
overfit.T

# %% [markdown]
# A 64×64 network with **no L2 penalty and no early stopping** drives
# training log-loss down to 0.440 by 64 epochs while validation log-loss
# climbs from 0.597 to **0.707**, well above logistic regression's 0.608. The
# same architecture with early stopping halts at 22 epochs and holds
# validation log-loss at 0.613. The table and plot are the evidence: without
# a stopping rule or penalty, capacity becomes memorization.

# %% [markdown]
# ### 8.2 Without feature scaling, training goes wrong from the first step

# %%
# The chosen configuration, but fed the raw feature values (fares in
# dollars, distances in miles) instead of standardized ones.
raw_prep = TabularPreprocessor(
    numeric=NUMERIC,
    passthrough=FLAGS,
    categorical=WAIT_CATEGORICAL_FEATURES,
    drop_reference=True,
    scale=False,
).fit(train)
X_raw = {name: raw_prep.transform(part) for name, part in PARTS.items()}
unscaled = MLPClassifier(
    hidden_layer_sizes=chosen_hidden,
    activation=chosen_activation,
    alpha=chosen_alpha,
    random_state=0,
    **TRAINING,
).fit(X_raw["train"], y["train"])
scaled = networks[0]
p_unscaled = unscaled.predict_proba(X_raw["valid"])[:, 1]

fig, ax = plt.subplots()
ax.plot(
    np.arange(1, scaled.n_epochs_ + 1),
    scaled.loss_curve_,
    color=model_color("Neural network"),
    label="Standardized features",
)
ax.plot(
    np.arange(1, unscaled.n_epochs_ + 1),
    unscaled.loss_curve_,
    color=role_color("reference"),
    label="Raw features",
)
ax.axhline(np.log(2), color=role_color("neutral"), linestyle=":", linewidth=1)
ax.text(1, np.log(2) * 0.93, "log 2: every trip at p = 0.5", fontsize=8, va="top")
ax.set(
    xlabel="Epoch",
    ylabel="Mean training objective J (log scale)",
    title="Same network, with and without feature scaling",
    yscale="log",
)
ax.legend()
plt.show()
print(
    f"Largest absolute input value: standardized {np.abs(X['train']).max():.1f}, raw {np.abs(X_raw['train']).max():,.0f}"
)
pd.DataFrame(
    {
        "Standardized features": {
            "epochs run": scaled.n_epochs_,
            "first-epoch objective": scaled.loss_curve_[0],
            "last-epoch objective": scaled.loss_curve_[-1],
            **probability_metrics(y["valid"], p_network[0]["valid"]),
        },
        "Raw features": {
            "epochs run": unscaled.n_epochs_,
            "first-epoch objective": unscaled.loss_curve_[0],
            "last-epoch objective": unscaled.loss_curve_[-1],
            **probability_metrics(y["valid"], p_unscaled),
        },
    }
).T

# %% [markdown]
# Fed **raw** fares and distances (largest input 3,670 versus 18.2 after
# standardizing), the same network starts at $J \approx 30$ instead of 1.35,
# stops after 10 epochs instead of 21, and reaches validation ROC AUC 0.629,
# log-loss 0.960 and Brier 0.284. The scaled run scores ROC AUC 0.771,
# log-loss 0.577 and Brier 0.196. The objective barely moves from its first
# epoch on raw features (1.53 after training versus 30.3 at the start). This
# failure mode is practical, not theoretical: skip preprocessing and the
# network never trains.

# %% [markdown]
# ### 8.3 Is the gain over logistic regression larger than the seed-to-seed spread?

# %%
# Each seed's test result against logistic regression, for the ranking
# metric and for the dollar outcome.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, column, label in [
    (axes[0], "ROC AUC", "Test ROC AUC"),
    (axes[1], "saving vs book now (USD)", "Test saving vs booking now (USD per trip)"),
]:
    ax.scatter(
        seed_test[column],
        np.zeros(len(seed_test)),
        s=60,
        color=model_color("Neural network"),
        label="Neural network, one seed each",
        zorder=3,
    )
    ax.axvline(
        logistic_row[column],
        color=model_color("Logistic regression"),
        linewidth=2,
        label="Logistic regression",
    )
    if column.startswith("saving"):
        ax.axvline(
            0.0,
            color=model_color("Baseline"),
            linestyle="--",
            linewidth=1.5,
            label="Always book now",
        )
    ax.set_yticks([])
    ax.set(xlabel=label, title=label)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(-1, 2.2)
plt.show()

spread = pd.DataFrame(
    {
        "logistic regression": pd.Series(logistic_row),
        "network: mean of 5 seeds": seed_test.mean(),
        "network: std over seeds": seed_test.std(),
        "network: min": seed_test.min(),
        "network: max": seed_test.max(),
    }
).loc[["ROC AUC", "log-loss", "Brier", "saving vs book now (USD)"]]
with pd.option_context("display.float_format", "{:.4f}".format):
    display(spread)

# %% [markdown]
# Every seed's test ROC AUC (0.775–0.779) lies above logistic regression
# (0.762), and the seed spread (std 0.002) is far smaller than the gap. Test
# saving vs booking now spans -\$0.08 to +\$0.15 across seeds (std \$0.10),
# crossing zero. Every seed beats logistic regression's mean saving
# of −0.096 dollars, but the designated network's paired advantage of
# 0.101 dollars has a 95% interval of −0.045 to +0.254. Changing the
# initialization affects the dollar result much more than the ordering.
# Selecting a seed on September results would bias the comparison.

# %% [markdown]
# ## 9. What this lets the user decide
#
# **What the results support.**
#
# - A small MLP with hidden layers (64, 32), ReLU, Adam, L2 penalty and early
#   stopping improves **probability scores** on a later month over logistic
#   regression: test ROC AUC 0.776 versus 0.762, log-loss 0.573 versus 0.601,
#   and all five random seeds beat logistic on ROC AUC by more than the
#   seed-to-seed spread. The gain is real for ranking trips by rise risk.
# - The network partly fixes the lead-time shape logistic regression missed
#   on training rows—especially for departures within two weeks—without
#   beating "always book now" in dollars on September searches.
# - **The observed saving is too small to support switching rules.**
#   Seed 0 saves \$0.005 per trip (95% interval roughly -\$0.18 to
#   +\$0.20). Logistic regression loses \$0.10. The network is not a reliable
#   way to pay less than booking today on this test month.
#
# **What they do not support.**
#
# - Treating the network as calibrated: mean predictions still sit near 50%
#   while 57.6% of fares rose.
# - Assuming nonlinear capacity pays for itself in dollars. Validation saving
#   looked better on August; it did not survive to September with confidence.
# - Claims beyond the same rows, splits and sellers as notebooks 03–04.
#
# **What to try next.**
#
# - Keep logistic regression or the network for **scoring** which trips look
#   riskier, but pair any wait rule with monitoring on recent searches.
# - Predict expected fare change in dollars, or combine rise probability with
#   typical move size, so the threshold can trade off amounts not just labels.
# - Notebook 08 aggregates these saved test results with other models on the
#   same decision.

# %%
# Save the headline test numbers for the project-level comparison. The same
# keys are written by notebooks 03 and 04.
NOTEBOOK = "05_fare_rise_neural_network"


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
        logistic_threshold,
        test_policies.loc["Logistic regression"],
    ),
    record(
        "Neural network",
        test_metrics.loc["Neural network (seed 0)"].to_dict(),
        network_threshold,
        test_policies.loc["Neural network (seed 0)"],
    ),
]
path = save_records("05_wait_models", records)
print(f"Wrote {path.name}")
pd.DataFrame(records).drop(columns="notebook")
