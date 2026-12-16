# Data and provenance

The four files in [processed/](processed/) contain public observations.
The notebooks run from a clone without a download, account or API key.
The source collection was retrieved on 14 December 2026.

## Sources and licenses

| Data | Original source | Raw observations | Terms |
| --- | --- | ---: | --- |
| Flight listings | Dillon Wong, [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices) · [collection code](https://github.com/dilwong/FlightPrices) | 82,138,753 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Page text and category | Hetul Mehta, [Website Classification](https://www.kaggle.com/datasets/hetulmehta/website-classification) | 1,408 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Headlines and story identifiers | Fabio Gasparetti (2017), [News Aggregator](https://doi.org/10.24432/C5F61C), UCI Machine Learning Repository · [Kaggle mirror](https://www.kaggle.com/datasets/uciml/news-aggregator-dataset) | 422,419 in the mirror | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) at UCI |

The UCI catalog lists 422,937 instances. The build uses the Kaggle CSV,
which has 422,419 rows and a CC0 listing. We retain the original collection’s
attribution and CC BY 4.0 terms. The changes to each source are listed below.
The [MIT software license](../LICENSE) applies to project code.

## Verifying a clone

Run `shasum -a 256 --check data/SHA256SUMS` from the project root, or
`uv run --locked pytest -q tests/test_datasets.py` for a portable check.
[SHA256SUMS](SHA256SUMS) identifies the exact published Parquet files.
Writers on other platforms may produce different bytes for equivalent tables.

| Raw input | SHA-256 |
| --- | --- |
| `flightprices.zip` | `e662b08ebe58ba8cd9fa25938e7cb6476997d071949cb629fa45588aaf8dedcf` |
| `website_classification.csv` | `800c0e6fcc387ff023cf62cd3b39adc8fc1d2b74d6094675408cf6bf3e9da5cd` |
| `uci-news-aggregator.csv` | `f2ede4e52a65f36898f2a2fd522a3f5a7b0fe5f6d8fddb6e150e3316a2d0eec6` |

## What each processed table is

### `flight_route_day.parquet` (1,987,439 rows)

One row per (search date, flight date, origin, destination). Built by
aggregating all 82,138,753 ticket listings before sampling for modeling.

| Column | Meaning |
| --- | --- |
| `searchDate` | Day the fares were captured from Expedia |
| `flightDate` | Departure day |
| `startingAirport`, `destinationAirport` | IATA codes |
| `min_fare` | Cheapest total fare (USD, taxes and fees included) on offer |
| `median_fare` | Median total fare across the offered tickets |
| `n_itineraries` | Number of tickets offered |
| `n_nonstop` | Number of nonstop tickets offered |
| `min_nonstop_fare` | Cheapest nonstop fare; missing when no nonstop was offered |
| `mean_seats_remaining` | Mean of the "seats remaining" field across tickets |
| `seats_at_min_fare` | "Seats remaining" on the cheapest ticket |
| `share_basic_economy` | Fraction of tickets that were basic economy |
| `distance_miles` | Median travel distance of the tickets; missing for 11,528 rows |

### `flight_itinerary_sample.parquet` (323,389 rows, 23,640 itineraries)

Individual ticket observations for the itineraries whose `legId` (a hex
hash) starts with `00`, about 1 in 256. Sampling by itinerary keeps all
search-day observations of a sampled itinerary together. The loader keeps
the cheapest observation of each itinerary on a given flight and search
date, reducing 323,389 rows to 323,379. The sample includes routes,
dates, `totalFare`, `baseFare`, `seatsRemaining`, `isBasicEconomy`,
`isRefundable`, `isNonStop`, `distance_miles`, and fields parsed from the raw
segment strings (`duration_minutes`, `n_segments`, `first_airline`,
`n_airlines`, `departure_hour`, `all_coach`).

### `website_pages.parquet` (1,359 rows)

Each record contains `url`, `text`, `category` and `n_words_original`.
The builder excludes the 16 pages labeled Adult, drops 33 repeated texts
and keeps the first 600 words per page. This leaves 15 categories. Excluding
a category changes the task and prevents conclusions about pages in it.

The remaining pages span 1,318 hostnames after lowercasing and stripping
`www.`. Notebooks 06 and 08 keep every host in one partition. They stratify
by the most frequent category per host, breaking ties alphabetically.
The split has 815 training pages, 269 validation pages and 275 test pages.
Different subdomains can still share content. URL and hostname are excluded
from the text features.

### `news_headlines.parquet` (18,821 rows, 286 stories)

`article_id`, `title`, `publisher`, `hostname`, `topic`, `story_id`,
`published_at`. A story is kept when `md5(story_id) mod 24 == 0`, and then
all of its headlines are kept except exact duplicate titles within a story.

## Known sampling limits

- **Flights:** one-way tickets between 16 large US airports (ATL, DFW, DEN,
  ORD, LAX, CLT, MIA, JFK, EWR, SFO, DTW, BOS, PHL, LGA, IAD, OAK) as listed
  on one site, Expedia, with search dates from 2022-04-16 to 2022-10-05 and
  departures at most 60 days after the search. No search was captured on
  2022-05-15 or 2022-05-16. The data covers one summer of unusually high
  post-pandemic demand, so the fare levels and dynamics cannot be assumed to
  describe other years, other airports, international trips, or other
  sellers. Listed fares are offers, not completed purchases.
- **"Fare seven days later" labels** exist only when the same trip was listed
  again seven days later. Trips within seven days of departure and searches in
  the last week of collection are excluded. A vanished offer cannot be
  valued by this rule. Searches of the same trip can occur in successive
  time periods. The uncertainty analysis resamples whole trips.
- **Website pages:** 1,359 pages chosen and labeled by the dataset author
  with no documented sampling frame. Categories describe the kind of site,
  not what a visitor intends to do there and not how urgent the page is.
- **News headlines:** English-language news from March to August 2014 in
  four topics. The aggregator assigned the story identifiers. A disagreement
  can reflect how the aggregator defined an event. Notebook 07 uses those
  identifiers for external evaluation after choosing clustering settings.

## Privacy

The examples use public listings, pages and headlines. Public text can still
mention people or businesses. These samples describe content and offers.
They do not document anyone’s browsing history, purchases or intentions.
The submitted notebooks never read personal exports. Keep private material
outside the checkout and remember that cell outputs persist in notebook files.

## Optional rebuild from the raw downloads

Run these commands from the repository root. The output goes to an ignored
directory so the originals remain available for comparison. If Kaggle asks
for a sign-in, download the same archives from the linked dataset pages.
Keep credentials outside the repository.

### Text tables

```bash
mkdir -p data/raw/rebuilt
curl -fL https://www.kaggle.com/api/v1/datasets/download/hetulmehta/website-classification -o data/raw/websites.zip
curl -fL https://www.kaggle.com/api/v1/datasets/download/uciml/news-aggregator-dataset -o data/raw/news.zip
unzip data/raw/websites.zip -d data/raw
unzip data/raw/news.zip -d data/raw
uv run --locked python scripts/build_text_tables.py \
    --websites data/raw/website_classification.csv \
    --news data/raw/uci-news-aggregator.csv --out data/raw/rebuilt
```

### Flight tables

Allow at least 40 GB for the archive, the 31 GB CSV and working space.
The builder uses Polars streaming execution to aggregate the full panel
and extract the itinerary sample in separate passes.

```bash
mkdir -p data/raw/rebuilt
curl -fL https://www.kaggle.com/api/v1/datasets/download/dilwong/flightprices -o data/raw/flightprices.zip
unzip data/raw/flightprices.zip -d data/raw
uv run --locked --group data python scripts/build_flight_tables.py \
    --raw data/raw/itineraries.csv --out data/raw/rebuilt
```

Compare rows, column names and types with the published tables before
using a new build. Raw inputs and rebuilds remain under `data/raw/`.
