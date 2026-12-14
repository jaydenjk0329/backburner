# Data

All data in this project is public. Nothing here was generated synthetically
and nothing personal is committed. The small tables under `processed/` are
committed so the notebooks and CI run from a fresh clone with no download and
no credentials. `raw/` and `local/` are ignored by Git.

Retrieved: 2026-12-14.

## Sources

| Table(s) | Source | Author | License | Raw size |
| --- | --- | --- | --- | --- |
| `flight_route_day.parquet`, `flight_itinerary_sample.parquet` | [Flight Prices](https://www.kaggle.com/datasets/dilwong/flightprices) ([code](https://github.com/dilwong/FlightPrices)) | Dillon Wong | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 5.9 GB zip, 31 GB CSV, 82,138,753 rows |
| `website_pages.parquet` | [Website Classification](https://www.kaggle.com/datasets/hetulmehta/website-classification) | Hetul Mehta | CC0: Public Domain | 1,408 rows |
| `news_headlines.parquet` | [News Aggregator Dataset](https://www.kaggle.com/datasets/uciml/news-aggregator-dataset), UCI Machine Learning Repository | Fabio Gasparetti (donor); cite Lichman, M. (2013), UCI ML Repository | CC0: Public Domain | 422,419 rows |

The flight tables are derived works of a CC BY 4.0 dataset. They are
redistributed here with attribution, and the changes made are listed below.

SHA-256 of the raw flight archive (`flightprices.zip`) used for this build:
`e662b08ebe58ba8cd9fa25938e7cb6476997d071949cb629fa45588aaf8dedcf`.

## What each processed table is

### `flight_route_day.parquet` (1,987,439 rows)

One row per (search date, flight date, origin, destination). Built by
aggregating **every** raw ticket; no rows were sampled.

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
search-day observations of a sampled itinerary together. Columns: route,
dates, `totalFare`, `baseFare`, `seatsRemaining`, `isBasicEconomy`,
`isRefundable`, `isNonStop`, `distance_miles`, and fields parsed from the raw
segment strings (`duration_minutes`, `n_segments`, `first_airline`,
`n_airlines`, `departure_hour`, `all_coach`).

### `website_pages.parquet` (1,359 rows)

`url`, `text`, `category`, `n_words_original`. Changes from the source: 33
rows whose text duplicated an earlier row were dropped; the 16 sites in the
"Adult" category were left out; text was cut to the first 600 words.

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
  the last week of collection have no such follow-up and are excluded.
- **Website pages:** 1,359 sites chosen and labeled by the dataset author
  with no documented sampling frame. Categories describe the kind of site,
  not what a visitor intends to do there and not how urgent the page is.
- **News headlines:** English-language news from March to August 2014 in
  four topics. The story identifier was assigned by the aggregator that
  collected the data.

## Privacy

None of the tables contains personal data. The optional personal-history
demo in the last notebook reads a file from `data/local/`, which Git ignores;
a browser history must never be committed.

## Rebuilding from the raw sources

The Kaggle downloads below worked without an account on the retrieval date.

```bash
mkdir -p data/raw && cd data/raw
curl -L -o flightprices.zip https://www.kaggle.com/api/v1/datasets/download/dilwong/flightprices
curl -L -o websites.zip https://www.kaggle.com/api/v1/datasets/download/hetulmehta/website-classification
curl -L -o news.zip https://www.kaggle.com/api/v1/datasets/download/uciml/news-aggregator-dataset
unzip flightprices.zip && unzip websites.zip && unzip news.zip   # needs ~37 GB free
cd ../..

uv run --group data python scripts/build_flight_tables.py \
    --raw data/raw/itineraries.csv --out data/processed
uv run python scripts/build_text_tables.py \
    --websites data/raw/website_classification.csv \
    --news data/raw/uci-news-aggregator.csv --out data/processed
```

The flight build reads the 31 GB CSV in a streaming pass and took about two
minutes on an 8-core machine.
