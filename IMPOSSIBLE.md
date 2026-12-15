# Impossible list

Bets we took seriously, the check that broke them, and when retrying is worth the cost. This is the honest backlog of **non-ships**—companion to the KILL list in [`PRODUCT.md`](PRODUCT.md).

---

## 1. Booking policy that beats always-book-now in dollars

| Field | Detail |
| --- | --- |
| **Task** | On held-out 2022 Expedia one-ways, learn a wait/book threshold so `mean_saving_vs_book_now` > 0 with 95% CI excluding 0. |
| **Check that failed** | Every tuned policy in NB03–05 pays **more** on average than book-now (logistic −$0.10/trip, GBM −$0.17/trip; see `examples/results/03_wait_models.json`, `04_wait_models.json`, `05_wait_models.json`). Neural net ≈ +$0.00/trip—no practical win. |
| **Status** | **Killed** as product advice; probabilities kept as context only. |
| **Retry when** | New label window with base-rate shift + recalibrated probabilities; or explicit cost model for false wait vs false book; or external live A/B with spend telemetry. |

---

## 2. Calibrated dollars-at-risk ranking beats rise-probability ranking

| Field | Detail |
| --- | --- |
| **Task** | Rank open flights by `P(rise) × fare` so top-20% captures more waiting cost than ranking by `P(rise)` alone (NB08). |
| **Check that failed** | Dollars-at-risk ≈ **43.5%** of cost in top 20% vs rise-probability ≈ **52.3%** vs soonest-departure ≈ **50.9%** (`examples/results/08_backlog.json`). |
| **Status** | **Killed** as default ranker; rise-probability remains ship candidate. |
| **Retry when** | Probability calibration on validation (isotonic / Platt) before multiplying by fare; or alternative cost definition (e.g. quantile fare gap). |

---

## 3. Personal page urgency without labeled data

| Field | Detail |
| --- | --- |
| **Task** | Infer which saved pages matter *to this user* from text alone or from implicit behavior. |
| **Check that failed** | No labels for personal priority; type classifier only reaches ~0.89–0.91 accuracy on category (`examples/results/06_page_models.json`). Bucket agreement ~97% is **policy ∘ type**, not learned urgency. |
| **Status** | **Not attempted** as ML; user table maps type → urgency. |
| **Retry when** | Explicit user rankings, snooze/done events, or pairwise “which first?” labels sufficient to train/eval. |

---

## 4. Sub-minute full forest training on 40k×54 without approximation

| Field | Detail |
| --- | --- |
| **Task** | Train a full random forest on ~40k rows × 54 numeric features in <60s on one core, exact impurity, deterministic ties. |
| **Check that failed** | Single-threaded NumPy tree loops in notebook 02/04 land at multi-minute runs at full data; notebooks use documented subsamples for CI-stable runtime. |
| **Status** | **Partially mitigated** via `max_train_rows` / subsampling in loaders; not mitigated for “full data, laptop, minute.” |
| **Retry when** | Histogram-based splits, BLAS batching, or optional numba/C extension with parity tests; or honest “approx forest” mode with disclosed bias. |

---

## 5. Exact sklearn tree parity with deterministic tie-breaks

| Field | Detail |
| --- | --- |
| **Task** | Bit-identical predictions vs scikit-learn `DecisionTree*` on tied features/splits across platforms. |
| **Check that failed** | Tie-breaking and floating summation order differ; tests assert **close** agreement on held shapes, not byte parity, when sklearn is available in dev. |
| **Status** | **Open engineering debt**; acceptable for teaching, not for “drop-in sklearn replacement.” |
| **Retry when** | Port sklearn split criterion and tie rules verbatim with shared test vectors; or narrow scope to “pedagogical tree” and stop claiming parity. |

---

_Add new rows when a gate fails in `uv run backburner eval` or notebook CI; link the JSON artifact and date._