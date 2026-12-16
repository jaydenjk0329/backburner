"""Dataset loaders, label construction, and split protocols."""

from backburner.datasets._flights import (
    FARE_BINARY_FEATURES,
    FARE_CATEGORICAL_FEATURES,
    FARE_MARKET_FEATURES,
    FARE_NUMERIC_FEATURES,
    WAIT_CATEGORICAL_FEATURES,
    WAIT_NUMERIC_FEATURES,
    DatasetSplits,
    add_market_context,
    fill_distance_from_training_routes,
    load_fare_splits,
    load_flight_itineraries,
    load_flight_route_days,
    load_wait_splits,
    make_fare_table,
    make_wait_table,
    split_by_date,
)
from backburner.datasets._paths import data_dir, processed_path
from backburner.datasets._text import (
    load_news_headlines,
    load_website_pages,
    split_website_pages,
    website_hosts,
)

__all__ = [
    "FARE_BINARY_FEATURES",
    "FARE_CATEGORICAL_FEATURES",
    "FARE_MARKET_FEATURES",
    "FARE_NUMERIC_FEATURES",
    "WAIT_CATEGORICAL_FEATURES",
    "WAIT_NUMERIC_FEATURES",
    "DatasetSplits",
    "add_market_context",
    "data_dir",
    "fill_distance_from_training_routes",
    "load_fare_splits",
    "load_flight_itineraries",
    "load_flight_route_days",
    "load_news_headlines",
    "load_wait_splits",
    "load_website_pages",
    "make_fare_table",
    "make_wait_table",
    "processed_path",
    "split_by_date",
    "split_website_pages",
    "website_hosts",
]
