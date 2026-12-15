# Backburner — product specification

**One sentence.** Backburner triages a mixed backlog (open flight searches and saved pages) so the top of the list captures waiting cost—not vanity accuracy.

This repository ships both a **decision product** (ranking + explicit kill criteria) and a **from-scratch ML teaching package** for Rice CMOR 438 / INDE 577. The product narrative lives here; algorithm pedagogy lives in `examples/` and `README.md`.

---

## Success metrics (review gates)

| Gate | Date | Criterion | If we miss |
| --- | --- | --- | --- |
| **Ship** | **2026-12-15** | Ranking metric passes on held-out flight test | Do not market backlog ordering; notebooks only |
| **Kill review** | **2027-01-15** | Re-run gates on any new data window; document kills in `IMPOSSIBLE.md` | Drop or rewrite promises that fail twice |

### 1. Ranking (flights)

**Metric:** share of measurable *waiting cost* captured in the **top 20%** of the ranked list (bootstrap 95% CI on held-out itineraries).

**Pass:** The primary ranking policy must beat the **soonest-departure-first** baseline on held-out flights (point estimate higher; CI for the margin should not clearly favor the baseline).

**Current evidence (NB08, `examples/results/08_backlog.json`):** rise-probability ranking ≈ **52.3%** vs soonest-departure ≈ **50.9%** → **SHIP ranking** as triage guidance.

**Not a ship criterion:** beating perfect foresight (~80%); closing the full oracle gap is out of scope for v1.

### 2. Booking policy (book now vs wait one week)

**Metric:** `mean_saving_vs_book_now` (USD per trip vs always booking today), with **bootstrap 95% CI**.

**Pass (KEEP as advice):** Mean saving **> 0** and 95% CI **excludes 0**.

**Fail (KILL as advice):** Mean saving ≤ 0 or CI includes 0 → **do not** recommend wait/book rules as dollar-saving policy; show rise **probability as context only** (and always disclose “book when unsure”).

**Current evidence (NB03–05):** best AUC ≈ 0.789 (gradient boosting) but savings negative for every threshold policy except noise around zero for the neural net (+$0.00/trip) → **KILL booking-policy promises** on this 2022 Expedia window.

### 3. Pages (saved URLs)

**Policy:** Page **type** → user-defined **urgency** table (act now / can wait). The type model supports the mapping; urgency is **not** learned from behavior.

**Pass:** Type/bucket pipeline accurate enough that applying the **stated** policy to predicted types agrees with applying it to true types at high rate on held-out pages.

**Kill any claim** that urgency is learned, personalized, or inferred without labels.

**Current evidence (NB06/08):** ~**97%** bucket agreement with logistic on TF-IDF vs ~71% majority-type baseline → **SHIP type→policy**, not personal urgency.

---

## What we will NOT ship (KILL list)

We will **not** promise or imply:

1. **Dollar-saving booking advice** on this dataset window until `mean_saving_vs_book_now` passes the gate above.
2. **“Dollars at risk” ranking** as default backlog order (calibrated P(rise) × fare underperformed rise-probability ranking in NB08).
3. **Learned personal page urgency** or reading order from clicks/time-on-page without labeled data.
4. **Transfer** of fare levels or rise rates to other years, carriers, or international markets without re-eval.
5. **Sub-minute exact** full random-forest training at 40k×54 on one core without approximation (subsampling / limits documented instead).
6. **Seller, day-of-week, or route expansion** product features beyond the processed sample documented in `data/README.md`.
7. **Clusters (NB07)** as “what to open first”—grouping only, not priority.

Failures belong in [`IMPOSSIBLE.md`](IMPOSSIBLE.md) with retry conditions, not in marketing copy.

---

## Verification ladder

Evidence stacks bottom-up; no layer skips the one below.

| Rung | What | Command / location |
| --- | --- | --- |
| 1 | Unit tests for estimators, metrics, `decisions.py` | `uv run pytest -q` |
| 2 | **Product eval CLI** — fits the shared wait protocol, scores ranking + policy gates, prints JSON | `uv run backburner eval` |
| 3 | Notebook CI — re-executes teaching notebooks, refreshes results JSON | `uv run pytest -m notebooks -q` |
| 4 | Human dogfood — mixed backlog triage in a real week; log mispriorities | Manual; notes in release checklist |

`backburner eval` applies the gates above. Ranking can KEEP while booking policy is KILLED (`RANKING_USEFUL_POLICY_NOT_USEFUL`). Exit code 2 only if the eval fails to run.

---

## How to run (product surface)

Install (Python 3.11+, `uv`):

```bash
cd backburner
uv sync --locked --group dev
```

**Triage** — print or export a ranked mixed backlog (flights by rise probability, pages by type→urgency policy):

```bash
uv run backburner triage
```

Options (intended): `--flights-only`, `--pages-only`, `--top N`, `--policy path/to/urgency.yaml`.

**Eval** — run ship/kill gates against `examples/results/`:

```bash
uv run backburner eval
```

**Offline dashboard** — open [`examples/product_dashboard.html`](examples/product_dashboard.html) in a browser (no server; metrics embedded from results JSON).

**Teaching path** — notebooks and rebuild:

```bash
uv run python scripts/build_notebooks.py
uv run jupyter lab examples/
```

---

## Architecture (product view)

```
User backlog (CSV / API stubs)
        │
        ▼
  triage CLI ──► flight ranker (P(rise) from wait model)
              └── page types (NB06) × user urgency table
        │
        ▼
  eval CLI ◄── examples/results/*.json (notebook-held-out metrics)
```

Core library: `src/backburner/` (no scikit-learn in `src/`). Decision helpers: `src/backburner/decisions.py` (`evaluate_booking_policy`, etc.).

---

## Documents map

| File | Role |
| --- | --- |
| `PRODUCT.md` (this file) | Ship/kill criteria, gates, CLI contract |
| `IMPOSSIBLE.md` | Attempted bets that failed or stalled |
| `examples/product_dashboard.html` | Ops-style snapshot of current gates |
| `README.md` | Install, tests, notebook↔rubric mapping |