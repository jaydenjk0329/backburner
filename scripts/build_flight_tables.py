"""Reduce the raw 31 GB Expedia itineraries CSV to two small modeling tables.

Source
------
"Flight Prices" by Dillon Wong, CC BY 4.0,
https://www.kaggle.com/datasets/dilwong/flightprices
(one row per purchasable one-way ticket found on Expedia, search dates
2022-04-16 to 2022-10-05, 16 US airports).

Outputs (written to ``--out``, default ``data/processed``)
----------------------------------------------------------
``flight_route_day.parquet``
    One row per (searchDate, flightDate, origin, destination): the cheapest
    fare a traveler could have seen for that trip on that search day, plus
    summaries of what else was on offer. Built from **every** raw row; no
    sampling. This is the panel behind "will the cheapest fare rise?".
``flight_itinerary_sample.parquet``
    Individual tickets for a deterministic ~1/256 sample of itineraries:
    those whose ``legId`` (a hex hash) starts with ``"00"``. Sampling by
    itinerary rather than by row keeps every search-day observation of a
    sampled itinerary, so fare paths stay intact.

Nothing here is model code: it only filters, parses, and aggregates. Labels
and features are built later by tested functions in ``backburner.datasets``.

Usage
-----
    uv run --group data python scripts/build_flight_tables.py \
        --raw data/raw/itineraries.csv --out data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROUTE_DAY_KEYS = ["searchDate", "flightDate", "startingAirport", "destinationAirport"]

RAW_SCHEMA = {
    "legId": pl.String,
    "searchDate": pl.Date,
    "flightDate": pl.Date,
    "startingAirport": pl.String,
    "destinationAirport": pl.String,
    "fareBasisCode": pl.String,
    "travelDuration": pl.String,
    "elapsedDays": pl.Int32,
    "isBasicEconomy": pl.Boolean,
    "isRefundable": pl.Boolean,
    "isNonStop": pl.Boolean,
    "baseFare": pl.Float64,
    "totalFare": pl.Float64,
    "seatsRemaining": pl.Int32,
    "totalTravelDistance": pl.Float64,
    "segmentsDepartureTimeEpochSeconds": pl.String,
    "segmentsDepartureTimeRaw": pl.String,
    "segmentsArrivalTimeEpochSeconds": pl.String,
    "segmentsArrivalTimeRaw": pl.String,
    "segmentsArrivalAirportCode": pl.String,
    "segmentsDepartureAirportCode": pl.String,
    "segmentsAirlineName": pl.String,
    "segmentsAirlineCode": pl.String,
    "segmentsEquipmentDescription": pl.String,
    "segmentsDurationInSeconds": pl.String,
    "segmentsDistance": pl.String,
    "segmentsCabinCode": pl.String,
}


def scan_raw(path: Path) -> pl.LazyFrame:
    """Lazily scan the raw CSV with an explicit schema."""
    return pl.scan_csv(path, schema_overrides=RAW_SCHEMA, null_values=["", "None"])


def build_route_day(raw: pl.LazyFrame) -> pl.LazyFrame:
    """Aggregate every ticket to one row per route, flight day and search day."""
    nonstop_fare = pl.when(pl.col("isNonStop")).then(pl.col("totalFare"))
    return (
        raw.group_by(ROUTE_DAY_KEYS)
        .agg(
            min_fare=pl.col("totalFare").min(),
            median_fare=pl.col("totalFare").median(),
            n_itineraries=pl.len(),
            n_nonstop=pl.col("isNonStop").sum(),
            min_nonstop_fare=nonstop_fare.min(),
            mean_seats_remaining=pl.col("seatsRemaining").mean(),
            # Seats left on the ticket that is currently cheapest.
            seats_at_min_fare=pl.col("seatsRemaining").sort_by("totalFare").first(),
            share_basic_economy=pl.col("isBasicEconomy").mean(),
            distance_miles=pl.col("totalTravelDistance").median(),
        )
        # Fares have cents precision and counts are small, so 32-bit storage
        # loses nothing that matters and halves the committed file.
        .with_columns(
            pl.col(
                "min_fare",
                "median_fare",
                "min_nonstop_fare",
                "mean_seats_remaining",
                "share_basic_economy",
                "distance_miles",
            ).cast(pl.Float32),
            pl.col("n_itineraries", "n_nonstop").cast(pl.Int32),
        )
        .sort(ROUTE_DAY_KEYS)
    )


def build_itinerary_sample(raw: pl.LazyFrame, prefix: str = "00") -> pl.LazyFrame:
    """Keep all rows of itineraries whose legId starts with ``prefix``."""
    hours = pl.col("travelDuration").str.extract(r"(\d+)H", 1).cast(pl.Int32)
    minutes = pl.col("travelDuration").str.extract(r"(\d+)M", 1).cast(pl.Int32)
    days = pl.col("travelDuration").str.extract(r"P(\d+)D", 1).cast(pl.Int32)
    first_departure = pl.col("segmentsDepartureTimeRaw").str.split("||").list.first()
    return (
        raw.filter(pl.col("legId").str.starts_with(prefix))
        .select(
            "legId",
            "searchDate",
            "flightDate",
            "startingAirport",
            "destinationAirport",
            "isBasicEconomy",
            "isRefundable",
            "isNonStop",
            "baseFare",
            "totalFare",
            "seatsRemaining",
            pl.col("totalTravelDistance").alias("distance_miles"),
            (
                days.fill_null(0) * 1440
                + hours.fill_null(0) * 60
                + minutes.fill_null(0)
            ).alias("duration_minutes"),
            pl.col("segmentsAirlineCode")
            .str.split("||")
            .list.len()
            .alias("n_segments"),
            pl.col("segmentsAirlineCode")
            .str.split("||")
            .list.first()
            .alias("first_airline"),
            pl.col("segmentsAirlineCode")
            .str.split("||")
            .list.n_unique()
            .alias("n_airlines"),
            # Local wall-clock hour of the first departure ("2022-04-17T12:57...").
            first_departure.str.slice(11, 2).cast(pl.Int32).alias("departure_hour"),
            pl.col("segmentsCabinCode")
            .str.split("||")
            .list.eval(pl.element() == "coach")
            .list.all()
            .alias("all_coach"),
        )
        .sort("legId", "searchDate")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, default=Path("data/raw/itineraries.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    raw = scan_raw(args.raw)
    route_day = build_route_day(raw).collect(engine="streaming")
    route_day.write_parquet(args.out / "flight_route_day.parquet", compression="zstd")
    print(f"route-day rows: {route_day.height:,}")
    print(f"raw tickets aggregated: {int(route_day['n_itineraries'].sum()):,}")
    print(route_day.describe())

    sample = build_itinerary_sample(raw).collect(engine="streaming")
    sample.write_parquet(
        args.out / "flight_itinerary_sample.parquet", compression="zstd"
    )
    print(f"itinerary-sample rows: {sample.height:,}")
    print(f"distinct itineraries: {sample['legId'].n_unique():,}")
    print(sample.describe())


if __name__ == "__main__":
    main()
