"""Tests for label construction, split boundaries, and the data loaders.

The small frames built here are hand-made fixtures for checking arithmetic.
They are not presented anywhere as real data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backburner.datasets import (
    FARE_CATEGORICAL_FEATURES,
    FARE_MARKET_FEATURES,
    FARE_NUMERIC_FEATURES,
    WAIT_CATEGORICAL_FEATURES,
    WAIT_NUMERIC_FEATURES,
    add_market_context,
    data_dir,
    fill_distance_from_training_routes,
    load_fare_splits,
    load_flight_itineraries,
    load_flight_route_days,
    load_news_headlines,
    load_wait_splits,
    load_website_pages,
    make_fare_table,
    make_wait_table,
    processed_path,
    split_by_date,
    split_website_pages,
    website_hosts,
)


def _route_days(fares: dict[str, float], flight: str = "2022-06-30") -> pd.DataFrame:
    """One trip (ATL to BOS on ``flight``) observed on the given search days."""
    n = len(fares)
    return pd.DataFrame(
        {
            "searchDate": pd.to_datetime(list(fares)),
            "flightDate": pd.Timestamp(flight),
            "startingAirport": "ATL",
            "destinationAirport": "BOS",
            "min_fare": list(fares.values()),
            "median_fare": [2 * f for f in fares.values()],
            "n_itineraries": 10,
            "n_nonstop": 4,
            "mean_seats_remaining": 5.0,
            "seats_at_min_fare": 3,
            "share_basic_economy": 0.2,
            "distance_miles": [947.0] * n,
        }
    )


def test_wait_label_is_computed_from_the_fare_seven_days_later() -> None:
    days = pd.date_range("2022-06-01", "2022-06-15").strftime("%Y-%m-%d")
    fares = dict.fromkeys(days, 100.0)
    fares["2022-06-01"] = 80.0  # 7 days before 06-08
    fares["2022-06-07"] = 125.0  # 1 day before 06-08
    fares["2022-06-15"] = 150.0  # 7 days after 06-08
    table = make_wait_table(_route_days(fares))

    row = table[table["searchDate"] == "2022-06-08"].iloc[0]
    assert row["min_fare"] == 100.0
    assert row["future_min_fare"] == 150.0
    assert row["fare_change"] == pytest.approx(0.5)
    assert row["fare_rises"] == 1
    assert row["fare_change_1d"] == pytest.approx(100 / 125 - 1)
    assert row["fare_change_7d"] == pytest.approx(100 / 80 - 1)
    assert row["days_to_departure"] == 22
    assert row["fare_spread"] == pytest.approx(1.0)
    assert row["share_nonstop"] == pytest.approx(0.4)
    # 2022-06-30 is a Thursday; 2022-06-08 is a Wednesday (dayofweek 2).
    assert row["is_weekend_flight"] == 0.0
    assert row["search_day_of_week"] == 2.0


def test_wait_table_keeps_only_rows_with_history_and_followup() -> None:
    days = pd.date_range("2022-06-01", "2022-06-15").strftime("%Y-%m-%d")
    table = make_wait_table(_route_days(dict.fromkeys(days, 100.0)))
    # 15 search days: only 06-08 has both a 7-day look-back and a follow-up.
    assert table["searchDate"].dt.strftime("%Y-%m-%d").tolist() == ["2022-06-08"]
    assert table.attrs["n_route_days"] == 15
    assert table.attrs["n_without_followup"] == 7  # 06-09 .. 06-15
    assert table.attrs["n_without_history"] == 7  # 06-01 .. 06-07
    assert table["fare_rises"].tolist() == [0]  # an unchanged fare is not a rise


def test_wait_rise_threshold_and_horizon() -> None:
    days = pd.date_range("2022-06-01", "2022-06-12").strftime("%Y-%m-%d")
    fares = dict.fromkeys(days, 100.0)
    fares["2022-06-11"] = 104.0
    strict = make_wait_table(_route_days(fares), horizon=3, rise_threshold=0.0)
    loose = make_wait_table(_route_days(fares), horizon=3, rise_threshold=0.05)
    assert strict.loc[strict["searchDate"] == "2022-06-08", "fare_rises"].item() == 1
    assert loose.loc[loose["searchDate"] == "2022-06-08", "fare_rises"].item() == 0
    assert strict.attrs["horizon"] == 3


def test_wait_features_never_use_future_fares() -> None:
    days = pd.date_range("2022-06-01", "2022-06-20").strftime("%Y-%m-%d")
    base = dict.fromkeys(days, 100.0)
    changed = dict(base)
    for day in days[10:]:  # alter every fare after 06-10
        changed[day] = 999.0
    features = [*WAIT_NUMERIC_FEATURES, *WAIT_CATEGORICAL_FEATURES]
    before = make_wait_table(_route_days(base))
    after = make_wait_table(_route_days(changed))
    mask_b = before["searchDate"] <= "2022-06-10"
    mask_a = after["searchDate"] <= "2022-06-10"
    pd.testing.assert_frame_equal(
        before.loc[mask_b, features].reset_index(drop=True),
        after.loc[mask_a, features].reset_index(drop=True),
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"horizon": 0}, "horizon"),
        ({"horizon": 1.5}, "horizon"),
        ({"rise_threshold": -0.1}, "rise_threshold"),
    ],
)
def test_wait_table_rejects_bad_arguments(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        make_wait_table(_route_days({"2022-06-01": 1.0}), **kwargs)


def test_wait_table_rejects_missing_columns_and_duplicate_keys() -> None:
    frame = _route_days({"2022-06-01": 1.0, "2022-06-02": 1.0})
    with pytest.raises(ValueError, match="min_fare"):
        make_wait_table(frame.drop(columns="min_fare"))
    with pytest.raises(ValueError, match="duplicate"):
        make_wait_table(pd.concat([frame, frame]))


def test_split_by_date_is_disjoint_ordered_and_gapped() -> None:
    frame = pd.DataFrame({"d": pd.date_range("2022-01-01", periods=30), "v": 1})
    splits = split_by_date(
        frame, "d", "2022-01-10", "2022-01-13", "2022-01-18", "2022-01-21", "2022-01-25"
    )
    assert len(splits.train) == 10 and len(splits.valid) == 6 and len(splits.test) == 5
    assert splits.train["d"].max() < splits.valid["d"].min()
    assert splits.valid["d"].max() < splits.test["d"].min()
    assert (splits.valid["d"].min() - splits.train["d"].max()).days == 3
    assert "train <= 2022-01-10" in splits.description


def test_split_by_date_rejects_bad_order_and_empty_periods() -> None:
    frame = pd.DataFrame({"d": pd.date_range("2022-01-01", periods=5)})
    with pytest.raises(ValueError, match="train_end < valid_start"):
        split_by_date(
            frame, "d", "2022-01-03", "2022-01-02", "2022-01-04", "2022-01-05"
        )
    with pytest.raises(ValueError, match="test period contains no rows"):
        split_by_date(
            frame, "d", "2022-01-01", "2022-01-02", "2022-01-03", "2022-02-01"
        )


def test_distance_fill_uses_training_rows_only() -> None:
    train = pd.DataFrame(
        {
            "startingAirport": ["ATL", "ATL", "LAX", "LAX"],
            "destinationAirport": ["BOS", "BOS", "SFO", "SFO"],
            "distance_miles": [900.0, 1000.0, 340.0, np.nan],
        }
    )
    test = pd.DataFrame(
        {
            "startingAirport": ["ATL", "LAX", "DEN"],
            "destinationAirport": ["BOS", "SFO", "ORD"],
            # The observed 5000 must stay; it must not influence any fill.
            "distance_miles": [np.nan, 5000.0, np.nan],
        }
    )
    filled_train, filled_test = fill_distance_from_training_routes(train, test)
    assert filled_train["distance_miles"].tolist() == [900.0, 1000.0, 340.0, 340.0]
    # ATL-BOS median 950; unseen route DEN-ORD falls back to the train median 900.
    assert filled_test["distance_miles"].tolist() == [950.0, 5000.0, 900.0]
    assert train["distance_miles"].isna().sum() == 1  # input not mutated


def test_make_fare_table_features_and_leakage_guard() -> None:
    itineraries = pd.DataFrame(
        {
            "legId": ["a"],
            "searchDate": pd.to_datetime(["2022-06-01"]),
            "flightDate": pd.to_datetime(["2022-06-11"]),  # a Saturday
            "startingAirport": ["ATL"],
            "destinationAirport": ["BOS"],
            "isBasicEconomy": [True],
            "baseFare": [180.0],
            "totalFare": [200.0],
            "seatsRemaining": [4],
            "distance_miles": [947.0],
            "duration_minutes": [150],
            "n_segments": [1],
            "first_airline": ["DL"],
            "departure_hour": [9],
        }
    )
    table = make_fare_table(itineraries)
    assert table.loc[0, "days_to_departure"] == 10
    assert table.loc[0, "is_weekend_flight"] == 1.0
    assert table.loc[0, "is_basic_economy"] == 1.0
    assert "baseFare" not in table.columns  # pre-tax fare would leak the target
    itineraries.loc[0, "flightDate"] = pd.Timestamp("2022-05-01")
    with pytest.raises(ValueError, match="before its search date"):
        make_fare_table(itineraries)


def _ticket(search: str, flight: str = "2022-06-30") -> dict:
    return {
        "legId": "a",
        "searchDate": pd.Timestamp(search),
        "flightDate": pd.Timestamp(flight),
        "startingAirport": "ATL",
        "destinationAirport": "BOS",
        "totalFare": 500.0,
    }


def test_market_context_uses_the_most_recent_strictly_earlier_day() -> None:
    panel = _route_days({"2022-06-01": 100.0, "2022-06-03": 110.0, "2022-06-10": 999.0})
    tickets = pd.DataFrame(
        [
            _ticket(
                "2022-06-10"
            ),  # panel has 06-10 itself (must NOT be used) and 06-03
            _ticket("2022-06-02"),  # previous day 06-01
            _ticket("2022-06-01"),  # nothing earlier -> dropped
            _ticket("2022-06-20"),  # nearest earlier day is 10 days old -> dropped
        ]
    )
    out = add_market_context(tickets, panel)
    assert out["searchDate"].dt.strftime("%m-%d").tolist() == ["06-10", "06-02"]
    assert out["market_min_fare"].tolist() == [110.0, 100.0]
    assert out["market_median_fare"].tolist() == [220.0, 200.0]
    assert out["market_age_days"].tolist() == [7, 1]
    assert out.attrs["n_without_market_context"] == 2
    # A wider window rescues the 06-20 ticket, using 06-10 (10 days earlier).
    wide = add_market_context(tickets, panel, max_age_days=10)
    assert (
        wide.loc[wide["searchDate"] == "2022-06-20", "market_min_fare"].item() == 999.0
    )


def test_market_context_never_crosses_trips() -> None:
    panel = _route_days({"2022-06-01": 100.0})
    other_flight = pd.DataFrame([_ticket("2022-06-02", flight="2022-07-15")])
    other_route = pd.DataFrame([{**_ticket("2022-06-02"), "destinationAirport": "LAX"}])
    assert add_market_context(other_flight, panel).empty
    assert add_market_context(other_route, panel).empty
    with pytest.raises(ValueError, match="max_age_days"):
        add_market_context(other_route, panel, max_age_days=0)


def test_data_override_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = tmp_path / "external"
    monkeypatch.setenv("BACKBURNER_DATA_DIR", str(override))
    with pytest.raises(FileNotFoundError, match="BACKBURNER_DATA_DIR"):
        data_dir()
    (override / "processed").mkdir(parents=True)
    fixture = override / "processed" / "example.csv"
    fixture.write_text("fare\n150\n", encoding="utf-8")
    assert processed_path("example.csv") == fixture


def test_data_search_from_nested_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    work = project / "examples" / "generated"
    work.mkdir(parents=True)
    (project / "data" / "processed").mkdir(parents=True)
    monkeypatch.delenv("BACKBURNER_DATA_DIR", raising=False)
    monkeypatch.chdir(work)
    assert data_dir() == (project / "data").resolve()


def test_processed_path_reports_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        processed_path("does_not_exist.parquet")


# --- integration checks on the committed processed tables -------------------


def test_route_day_panel_contract() -> None:
    panel = load_flight_route_days()
    assert len(panel) == 1_987_439
    assert panel["n_itineraries"].sum() == 82_138_753
    assert (panel["n_nonstop"] <= panel["n_itineraries"]).all()
    key = ["startingAirport", "destinationAirport", "flightDate", "searchDate"]
    assert not panel.duplicated(subset=key).any()
    assert (panel["min_fare"] > 0).all()
    assert (panel["min_fare"] <= panel["median_fare"]).all()
    assert (panel["flightDate"] > panel["searchDate"]).all()
    assert panel["searchDate"].min() == pd.Timestamp("2022-04-16")
    assert panel["searchDate"].max() == pd.Timestamp("2022-10-05")
    assert panel["startingAirport"].nunique() == 16


def test_itinerary_sample_contract() -> None:
    sample = load_flight_itineraries()
    assert len(sample) == 323_379  # 10 duplicate captures collapsed on load
    assert sample["legId"].nunique() == 23_640
    assert not sample.duplicated(subset=["legId", "flightDate", "searchDate"]).any()
    assert sample["legId"].str.startswith("00").all()
    assert (sample["totalFare"] > 0).all()
    assert sample["departure_hour"].between(0, 23).all()


def test_fare_splits_respect_boundaries_and_have_no_missing_features() -> None:
    splits = load_fare_splits()
    features = [
        *FARE_NUMERIC_FEATURES,
        *FARE_CATEGORICAL_FEATURES,
        *FARE_MARKET_FEATURES,
    ]
    for part in (splits.train, splits.valid, splits.test):
        assert not part[features].isna().any().any()
        # Market context is always from an earlier day, at most a week old.
        assert part["market_age_days"].between(1, 7).all()
        assert (part["market_min_fare"] <= part["market_median_fare"]).all()
    assert splits.train["flightDate"].max() < splits.valid["flightDate"].min()
    assert splits.valid["flightDate"].max() < splits.test["flightDate"].min()
    # No itinerary-and-flight-day pair is scored after being trained on.
    train_keys = set(
        zip(splits.train["legId"], splits.train["flightDate"], strict=True)
    )
    test_keys = set(zip(splits.test["legId"], splits.test["flightDate"], strict=True))
    assert train_keys.isdisjoint(test_keys)
    assert len(splits.train) == 40_000


def test_wait_splits_leave_a_gap_at_least_as_long_as_the_horizon() -> None:
    splits = load_wait_splits()
    features = [*WAIT_NUMERIC_FEATURES, *WAIT_CATEGORICAL_FEATURES]
    for part in (splits.train, splits.valid, splits.test):
        assert not part[features].isna().any().any()
        assert set(part["fare_rises"].unique()) <= {0, 1}
    gap_1 = (splits.valid["searchDate"].min() - splits.train["searchDate"].max()).days
    gap_2 = (splits.test["searchDate"].min() - splits.valid["searchDate"].max()).days
    assert gap_1 >= 7 and gap_2 >= 7


def test_splits_are_deterministic() -> None:
    first = load_wait_splits(max_train_rows=500, max_eval_rows=200)
    second = load_wait_splits(max_train_rows=500, max_eval_rows=200)
    pd.testing.assert_frame_equal(first.train, second.train)
    pd.testing.assert_frame_equal(first.test, second.test)


def test_text_tables_contract() -> None:
    pages = load_website_pages()
    assert {"url", "text", "category", "n_words_original"} <= set(pages.columns)
    assert "Adult" not in set(pages["category"])
    assert not pages["text"].duplicated().any()
    assert pages["text"].str.split().str.len().max() <= 600

    news = load_news_headlines()
    assert news["topic"].notna().all()
    assert set(news["topic"]) == {
        "business",
        "science and technology",
        "entertainment",
        "health",
    }
    assert not news.duplicated(subset=["story_id", "title"]).any()


def test_wait_label_excludes_an_exact_threshold_tie() -> None:
    days = pd.date_range("2022-06-01", periods=15).strftime("%Y-%m-%d")
    fares = dict.fromkeys(days, 100.0)
    fares[days[-1]] = 105.0
    table = make_wait_table(_route_days(fares), rise_threshold=0.05)
    assert table["fare_rises"].tolist() == [0]


@pytest.mark.parametrize(
    "column, bad", [("min_fare", 0), ("min_fare", np.inf), ("n_itineraries", 0)]
)
def test_wait_features_reject_invalid_denominators(column, bad) -> None:
    frame = _route_days({"2022-06-01": 100.0})
    frame[column] = bad
    with pytest.raises(ValueError, match=column):
        make_wait_table(frame)


@pytest.mark.parametrize("horizon", [1, 7, 14, 30])
def test_wait_periods_keep_all_outcomes_inside_their_windows(
    monkeypatch, horizon
) -> None:
    # A complete toy panel makes every off-by-one error observable.
    days = pd.date_range("2022-06-01", "2022-10-05").strftime("%Y-%m-%d")
    panel = _route_days(dict.fromkeys(days, 100.0), flight="2022-10-31")
    monkeypatch.setattr(
        "backburner.datasets._flights.load_flight_route_days", lambda: panel
    )
    parts = load_wait_splits(horizon=horizon)
    offset = pd.Timedelta(days=horizon)
    assert parts.train.searchDate.max() + offset < parts.valid.searchDate.min()
    assert parts.valid.searchDate.max() + offset < parts.test.searchDate.min()
    assert parts.test.searchDate.max() + offset == pd.Timestamp("2022-10-05")


def test_processed_tables_match_publication_checksums() -> None:
    root = Path(__file__).resolve().parents[1]
    entries = (root / "data" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    verified = set()
    for entry in entries:
        digest, name = entry.split(maxsplit=1)
        path = root / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        assert actual == digest, name
        verified.add(path)
    assert verified == set((root / "data" / "processed").glob("*.parquet"))


def test_website_split_preserves_every_page_and_separates_hosts() -> None:
    pages = load_website_pages()
    split = split_website_pages(pages)
    parts = (split.train, split.valid, split.test)
    assert [len(part) for part in parts] == [815, 269, 275]
    assert all(set(part.category) == set(pages.category) for part in parts)
    hosts = [set(website_hosts(part)) for part in parts]
    assert [len(group) for group in hosts] == [790, 264, 264]
    assert sum(map(len, hosts)) == len(set.union(*hosts)) == 1318
    pd.testing.assert_frame_equal(pd.concat(parts).sort_index(), pages)
    repeat = split_website_pages(pages, validation_seed=1)
    pd.testing.assert_frame_equal(split.test, repeat.test)
    assert not split.train.index.equals(repeat.train.index)
    shuffled = split_website_pages(pages.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(split.test, shuffled.test.sort_index())


def test_hostname_key_ignores_case_port_path_and_www() -> None:
    pages = pd.DataFrame(
        {
            "url": [
                "https://www.Example.org:443/about",
                "http://example.org/?a=1",
                "https://support.example.org/",
            ]
        }
    )
    assert website_hosts(pages).tolist() == [
        "example.org",
        "example.org",
        "support.example.org",
    ]


@pytest.mark.parametrize("url", [None, "", "relative/path"])
def test_web_split_rejects_missing_hosts(url) -> None:
    with pytest.raises(ValueError, match="hostname|url"):
        split_website_pages(pd.DataFrame({"url": [url], "category": ["News"]}))
    with pytest.raises(ValueError, match="category"):
        split_website_pages(pd.DataFrame({"url": ["https://example.org/"]}))
