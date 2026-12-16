# Exploring the results

The optional dashboard presents historical examples from notebooks
[03](../examples/03_fare_rise_logistic_regression.ipynb) and
[08](../examples/08_what_to_act_on_now.ipynb). Its purpose is to show
how a ranking can concentrate waiting costs even when a decision rule
fails to demonstrate savings.

## Local use

Run from the project root after [installation](../README.md).

```bash
uv run --locked backburner serve
```

Open [localhost on port 8765](http://127.0.0.1:8765/) and allow time for
the first fit. The server binds to the loopback interface by default.
It caches the fitted models until you stop it with Ctrl+C.

- **Flights** shows the first 25 September searches ordered by the estimated
  probability of a higher minimum fare exactly one week after the search.
  Each entry shows the historical fare, search date and flight date.
- **Saved pages** shows the first 25 held-out pages. A fixed policy gives
  priority to Travel, E-Commerce, News and Sports. Confidence in the predicted
  category breaks ties. The labeled type appears for comparison.
- **Reload examples** restores the public data after an import. Evaluation
  figures always describe the public test set.

The [offline report](../examples/product_dashboard.html) uses the saved
notebook results and opens without a server. The original
[interface sketch](backburner-triage-ui.jpg) is design history. Its
illustrative labels and numbers are superseded by the measured results.

## Importing a CSV

A UTF-8 CSV up to 2 MiB with the following header is sufficient for
sorting by earliest departure. These two rows illustrate the format.

```csv
startingAirport,destinationAirport,days_to_departure,min_fare
ORD,JFK,12,200
LAX,SFO,9,115
```

Use three-letter airport codes, nonnegative whole days and positive
fares in USD. Scoring with the model needs all 16 fields listed in
[notebook 03](../examples/03_fare_rise_logistic_regression.ipynb),
including the minimum fare changes from one and seven days earlier.
Use fractional changes and shares (e.g. `0.15` for 15%). Encode the
search weekday from Monday (`0`) to Sunday (`6`) and the weekend flag as
`0` or `1`. The source covers 16 airports and lead times up to 60 days,
so other routes and longer horizons involve extrapolation.

The server sorts the entire list by date if any required model column
is missing or any departure is seven days away or closer. It never fits
on the uploaded rows. CSV contents are sent to the local server in memory.
Keep real travel plans and browsing records outside this repository.

## Reproducing the comparison

```bash
uv run --locked backburner triage --top-n 5
uv run --locked backburner eval
uv run --locked backburner eval --json
```

All three interfaces use the same 40,000 training searches and 15,000
searches in each later period by default. `--max-train` and `--max-test`
can reduce the sample for a quick check. Results from a smaller sample
can differ from the published figures. A standalone wheel needs
`BACKBURNER_DATA_DIR` set to a directory containing `processed/`.

**Ranking.** The score divides net waiting cost among the first fifth
of the list by total net waiting cost. A fare decrease contributes a
negative amount, so shares can exceed one or be unstable near a zero
denominator. The exploratory ranking passes when its measured share
exceeds both random order and earliest departure by at least 0.5
percentage points. The paired 95% interval for the difference from
earliest departure includes zero. This screen alone cannot establish
that the model is better.

**Booking.** The estimated probability threshold of 0.38 was chosen
on August validation searches. The rule is credited with savings only
if both the mean and the lower 95% bound exceed zero against booking
immediately. The September estimate fails this test. Both comparisons
use 300 bootstrap draws of entire trips, including repeated searches.

`eval` returns 0 when the ranking passes, 1 when it falls short of either
margin and 2 for a run error. A successful evaluation can still reject
the booking rule.

## Limits and follow-up questions

- Multiplying probability by today's fare captured less net cost than
  using probability alone. A better comparison would separately estimate
  the sizes of rises and falls on a different season.
- Predicting a page category does not measure a reader’s urgency. A study
  of personal priorities would need consent and relevant outcome labels.
- The forest and clustering examples use bounded samples. Check memory,
  training time and the quality of approximations before increasing scale.
  Exact split ties may be resolved differently by other tree packages.
