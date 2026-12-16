"""Flight-fare tables: loading, feature and label construction, and splits.

Everything a notebook needs to turn the processed Expedia tables into
model-ready frames lives here so that label definitions and split boundaries
are written once, tested, and shared by every notebook.

Two modeling tables are derived:

*Fare table* (one row per ticket observation)
    "What should this flight cost?" Target ``totalFare`` in US dollars.
*Wait table* (one row per route, flight day and search day)
    "Will the cheapest fare for my trip be higher in ``horizon`` days?"
    Target ``fare_rises`` built from the fare actually observed
    ``horizon`` days later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backburner.datasets._paths import processed_path
from backburner.validation import check_scalar

__all__ = [
    "FARE_BINARY_FEATURES",
    "FARE_CATEGORICAL_FEATURES",
    "FARE_MARKET_FEATURES",
    "FARE_NUMERIC_FEATURES",
    "WAIT_CATEGORICAL_FEATURES",
    "WAIT_NUMERIC_FEATURES",
    "DatasetSplits",
    "add_market_context",
    "fill_distance_from_training_routes",
    "load_fare_splits",
    "load_flight_itineraries",
    "load_flight_route_days",
    "load_wait_splits",
    "make_fare_table",
    "make_wait_table",
    "split_by_date",
]

FARE_NUMERIC_FEATURES: list[str] = [
    "days_to_departure",
    "distance_miles",
    "duration_minutes",
    "n_segments",
    "seatsRemaining",
    "departure_hour",
    "is_basic_economy",
    "is_weekend_flight",
]
FARE_CATEGORICAL_FEATURES: list[str] = [
    "first_airline",
    "startingAirport",
    "destinationAirport",
]
#: The 0/1 members of ``FARE_NUMERIC_FEATURES``. Linear models can pass these
#: through unscaled so a weight reads as the effect of switching the flag on.
FARE_BINARY_FEATURES: list[str] = ["is_basic_economy", "is_weekend_flight"]
#: What tickets for the same trip cost on the most recent earlier search day.
#: Strictly past information, so it never contains the ticket being priced.
FARE_MARKET_FEATURES: list[str] = ["market_median_fare", "market_min_fare"]

WAIT_NUMERIC_FEATURES: list[str] = [
    "min_fare",
    "median_fare",
    "fare_spread",
    "days_to_departure",
    "n_itineraries",
    "share_nonstop",
    "mean_seats_remaining",
    "seats_at_min_fare",
    "share_basic_economy",
    "distance_miles",
    "fare_change_1d",
    "fare_change_7d",
    "is_weekend_flight",
    "search_day_of_week",
]
WAIT_CATEGORICAL_FEATURES: list[str] = ["startingAirport", "destinationAirport"]


@dataclass(frozen=True)
class DatasetSplits:
    """Train, validation and test frames produced by one split protocol.

    Attributes
    ----------
    train, valid, test : pandas.DataFrame
        Disjoint row sets. Fit preprocessing and models on ``train`` only,
        choose hyperparameters and thresholds on ``valid``, and report final
        numbers once on ``test``.
    description : str
        Human-readable statement of the split rule, for notebooks to print.
    """

    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    description: str


def load_flight_route_days() -> pd.DataFrame:
    """Load the route-day panel built by ``scripts/build_flight_tables.py``.

    Returns
    -------
    pandas.DataFrame
        One row per (searchDate, flightDate, startingAirport,
        destinationAirport) with the cheapest and median fare on offer and
        summaries of availability. Built from every raw ticket.

    Raises
    ------
    FileNotFoundError
        If the processed file is missing (see ``data/README.md``).
    """
    frame = pd.read_parquet(processed_path("flight_route_day.parquet"))
    for column in ("searchDate", "flightDate"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def load_flight_itineraries() -> pd.DataFrame:
    """Load the deterministic 1/256 sample of individual ticket observations.

    A few itineraries were captured more than once on the same search day;
    those duplicates are collapsed to the cheapest capture so that
    (legId, flightDate, searchDate) is unique.

    Returns
    -------
    pandas.DataFrame
        One row per sampled itinerary, flight day and search day.

    Raises
    ------
    FileNotFoundError
        If the processed file is missing (see ``data/README.md``).
    """
    frame = pd.read_parquet(processed_path("flight_itinerary_sample.parquet"))
    for column in ("searchDate", "flightDate"):
        frame[column] = pd.to_datetime(frame[column])
    frame = frame.sort_values("totalFare", kind="stable").drop_duplicates(
        subset=["legId", "flightDate", "searchDate"], keep="first"
    )
    return frame.sort_values(
        ["legId", "flightDate", "searchDate"], kind="stable"
    ).reset_index(drop=True)


def make_fare_table(itineraries: pd.DataFrame) -> pd.DataFrame:
    """Add the features used to estimate a ticket's fare.

    Only information a traveler can read off the search result is used: no
    column derived from the fare itself (``baseFare`` is the fare before
    taxes, so it is excluded as target leakage).

    Parameters
    ----------
    itineraries : pandas.DataFrame
        Output of :func:`load_flight_itineraries`.

    Returns
    -------
    pandas.DataFrame
        The input identifiers and target ``totalFare`` plus the columns in
        ``FARE_NUMERIC_FEATURES`` and ``FARE_CATEGORICAL_FEATURES``.
        ``distance_miles`` keeps its missing values; fill them with
        :func:`fill_distance_from_training_routes` after splitting.

    Raises
    ------
    ValueError
        If a required column is missing or a flight departs before its
        search date.
    """
    required = {
        "legId",
        "searchDate",
        "flightDate",
        "startingAirport",
        "destinationAirport",
        "isBasicEconomy",
        "totalFare",
        "seatsRemaining",
        "distance_miles",
        "duration_minutes",
        "n_segments",
        "first_airline",
        "departure_hour",
    }
    _require_columns(itineraries, required)
    table = itineraries.copy()
    table["days_to_departure"] = (table["flightDate"] - table["searchDate"]).dt.days
    if (table["days_to_departure"] < 0).any():
        raise ValueError("Found a flight dated before its search date.")
    table["is_basic_economy"] = table["isBasicEconomy"].astype(float)
    table["is_weekend_flight"] = (table["flightDate"].dt.day_of_week >= 5).astype(float)
    keep = [
        "legId",
        "searchDate",
        "flightDate",
        "totalFare",
        *FARE_NUMERIC_FEATURES,
        *FARE_CATEGORICAL_FEATURES,
    ]
    return table[keep].reset_index(drop=True)


def add_market_context(
    fare_table: pd.DataFrame,
    route_days: pd.DataFrame,
    max_age_days: int = 7,
) -> pd.DataFrame:
    """Attach the recent price level of each ticket's trip.

    For a ticket seen on search day :math:`t`, look up the route-day panel
    for the same route and flight date on the most recent search day
    :math:`s` with :math:`t - \\text{max\\_age\\_days} \\le s < t` and attach
    that day's median and cheapest fare. The strict inequality matters: the
    panel row for day :math:`t` itself was computed from tickets that include
    the one being priced, so using it would leak part of the target.

    Tickets with no panel row in that window (the first day a flight date was
    listed, or after a gap in collection) are dropped and counted in
    ``attrs["n_without_market_context"]``.

    Parameters
    ----------
    fare_table : pandas.DataFrame
        Output of :func:`make_fare_table`.
    route_days : pandas.DataFrame
        Output of :func:`load_flight_route_days`.
    max_age_days : int, default=7
        Oldest earlier search day that may supply the context.

    Returns
    -------
    pandas.DataFrame
        ``fare_table`` rows that have context, plus the columns in
        ``FARE_MARKET_FEATURES`` and ``market_age_days`` (how many days old
        the context is; always between 1 and ``max_age_days``).

    Raises
    ------
    ValueError
        If ``max_age_days`` is not a positive integer or a column is missing.
    """
    if not isinstance(max_age_days, (int, np.integer)) or max_age_days < 1:
        raise ValueError(
            f"max_age_days must be a positive integer; got {max_age_days!r}."
        )
    trip = ["startingAirport", "destinationAirport", "flightDate"]
    _require_columns(fare_table, {*trip, "searchDate"})
    _require_columns(route_days, {*trip, "searchDate", "median_fare", "min_fare"})

    left = fare_table.copy()
    right = route_days[[*trip, "searchDate", "median_fare", "min_fare"]].rename(
        columns={"median_fare": "market_median_fare", "min_fare": "market_min_fare"}
    )
    # merge_asof needs identical dtypes on the ordering key and both frames
    # sorted by it.
    for frame in (left, right):
        for column in ("searchDate", "flightDate"):
            frame[column] = frame[column].astype("datetime64[ns]")
    right = right.assign(market_date=right["searchDate"]).sort_values("searchDate")
    left = left.assign(_row=np.arange(len(left))).sort_values("searchDate")

    merged = pd.merge_asof(
        left,
        right,
        on="searchDate",
        by=trip,
        direction="backward",
        allow_exact_matches=False,  # strictly earlier search days only
        tolerance=pd.Timedelta(days=max_age_days),
    )
    merged = merged.sort_values("_row").drop(columns="_row")
    has_context = merged["market_median_fare"].notna()
    result = merged[has_context].copy()
    result["market_age_days"] = (result["searchDate"] - result["market_date"]).dt.days
    for column in FARE_MARKET_FEATURES:
        result[column] = result[column].astype(float)
    result = result.drop(columns="market_date").reset_index(drop=True)
    result.attrs["n_without_market_context"] = int((~has_context).sum())
    return result


def make_wait_table(
    route_days: pd.DataFrame,
    horizon: int = 7,
    rise_threshold: float = 0.0,
) -> pd.DataFrame:
    """Build the "will the cheapest fare rise?" table with measured labels.

    For a trip (route and flight day) looked up on search day :math:`t` with
    cheapest fare :math:`p_t`, the label uses the cheapest fare actually
    observed for the same trip on day :math:`t + h`:

    .. math::

        \\text{fare\\_change} = \\frac{p_{t+h}}{p_t} - 1, \\qquad
        \\text{fare\\_rises} = \\mathbb{1}[\\text{fare\\_change} >
        \\text{rise\\_threshold}] .

    Features use only days :math:`\\le t` (the current offer and the changes
    since :math:`t-1` and :math:`t-7`), so nothing from the future leaks in.

    Rows are dropped, and counted in ``DataFrame.attrs``, when

    * no fare was recorded for the trip on day :math:`t + h` (the flight
      departs sooner, the collection window ended, or that day was not
      scraped): ``attrs["n_without_followup"]``;
    * the 1-day or 7-day look-back fare is missing:
      ``attrs["n_without_history"]``.

    The surviving trips were listed at all four observation times. There
    may still be gaps between these dates.

    Parameters
    ----------
    route_days : pandas.DataFrame
        Output of :func:`load_flight_route_days`.
    horizon : int, default=7
        Days the traveler considers waiting.
    rise_threshold : float, default=0.0
        Relative increase above which the fare counts as having risen.

    Returns
    -------
    pandas.DataFrame
        Identifiers, ``WAIT_NUMERIC_FEATURES``, ``WAIT_CATEGORICAL_FEATURES``
        and the outcome columns ``future_min_fare``, ``fare_change``,
        ``fare_rises`` (0/1).

    Raises
    ------
    ValueError
        If ``horizon`` is not a positive integer, ``rise_threshold`` is
        negative, a column is missing, or the trip key is not unique.
    """
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError(f"horizon must be a positive integer; got {horizon!r}.")
    check_scalar(rise_threshold, "rise_threshold", target_type=float, min_val=0.0)
    required = {
        "searchDate",
        "flightDate",
        "startingAirport",
        "destinationAirport",
        "min_fare",
        "median_fare",
        "n_itineraries",
        "n_nonstop",
        "mean_seats_remaining",
        "seats_at_min_fare",
        "share_basic_economy",
        "distance_miles",
    }
    _require_columns(route_days, required)
    for column in ("min_fare", "n_itineraries"):
        values = route_days[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"{column} must contain finite positive values.")
    key = ["startingAirport", "destinationAirport", "flightDate"]
    if route_days.duplicated(subset=[*key, "searchDate"]).any():
        raise ValueError("route_days has duplicate (route, flightDate, searchDate).")

    table = route_days.copy()
    fares = table[[*key, "searchDate", "min_fare"]]

    def fare_on_shifted_day(offset_days: int, name: str) -> pd.DataFrame:
        # A row dated d becomes visible to the row dated d - offset_days, so a
        # positive offset looks into the future and a negative one into the past.
        shifted = fares.rename(columns={"min_fare": name}).copy()
        shifted["searchDate"] = shifted["searchDate"] - pd.Timedelta(days=offset_days)
        return shifted

    for offset, name in [
        (horizon, "future_min_fare"),
        (-1, "min_fare_1d_ago"),
        (-7, "min_fare_7d_ago"),
    ]:
        table = table.merge(
            fare_on_shifted_day(offset, name),
            on=[*key, "searchDate"],
            how="left",
            validate="one_to_one",
        )

    n_total = len(table)
    has_followup = table["future_min_fare"].notna()
    has_history = table["min_fare_1d_ago"].notna() & table["min_fare_7d_ago"].notna()
    table = table[has_followup & has_history].copy()

    table["days_to_departure"] = (table["flightDate"] - table["searchDate"]).dt.days
    table["fare_spread"] = table["median_fare"] / table["min_fare"] - 1.0
    table["share_nonstop"] = table["n_nonstop"] / table["n_itineraries"]
    table["fare_change_1d"] = table["min_fare"] / table["min_fare_1d_ago"] - 1.0
    table["fare_change_7d"] = table["min_fare"] / table["min_fare_7d_ago"] - 1.0
    table["is_weekend_flight"] = (table["flightDate"].dt.day_of_week >= 5).astype(float)
    table["search_day_of_week"] = table["searchDate"].dt.day_of_week.astype(float)
    table["fare_change"] = table["future_min_fare"] / table["min_fare"] - 1.0
    # Compare the change in dollars, avoiding cancellation in e.g.
    # 105 / 100 - 1 > 0.05, which is true in binary floating point.
    current = table["min_fare"].astype(float)
    change = table["future_min_fare"].astype(float) - current
    table["fare_rises"] = (change > rise_threshold * current).astype(int)

    keep = [
        "searchDate",
        "flightDate",
        *WAIT_NUMERIC_FEATURES,
        *WAIT_CATEGORICAL_FEATURES,
        "future_min_fare",
        "fare_change",
        "fare_rises",
    ]
    result = table[keep].reset_index(drop=True)
    result.attrs["n_route_days"] = int(n_total)
    result.attrs["n_without_followup"] = int((~has_followup).sum())
    result.attrs["n_without_history"] = int((has_followup & ~has_history).sum())
    result.attrs["horizon"] = int(horizon)
    result.attrs["rise_threshold"] = float(rise_threshold)
    return result


def split_by_date(
    frame: pd.DataFrame,
    date_column: str,
    train_end: str,
    valid_start: str,
    valid_end: str,
    test_start: str,
    test_end: str | None = None,
) -> DatasetSplits:
    """Split rows into chronological train, validation and test periods.

    Dates between the periods (``train_end`` to ``valid_start`` and
    ``valid_end`` to ``test_start``) are discarded. Leaving such a gap at
    least as long as the label horizon keeps a training label, which peeks
    ``horizon`` days ahead, from overlapping the evaluation period.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows to split.
    date_column : str
        Name of a datetime column that orders the rows.
    train_end : str
        Last date (inclusive) of the training period, ``YYYY-MM-DD``.
    valid_start, valid_end : str
        First and last date (inclusive) of the validation period.
    test_start : str
        First date (inclusive) of the test period.
    test_end : str, optional
        Last date (inclusive) of the test period; open-ended if omitted.

    Returns
    -------
    DatasetSplits

    Raises
    ------
    ValueError
        If the dates are not strictly ordered or a period is empty.
    """
    _require_columns(frame, {date_column})
    t_end, v_start, v_end, s_start = (
        pd.Timestamp(d) for d in (train_end, valid_start, valid_end, test_start)
    )
    if not (t_end < v_start <= v_end < s_start):
        raise ValueError(
            "Dates must satisfy train_end < valid_start <= valid_end < test_start."
        )
    dates = frame[date_column]
    test_mask = dates >= s_start
    if test_end is not None:
        test_mask &= dates <= pd.Timestamp(test_end)
    parts = {
        "train": frame[dates <= t_end],
        "valid": frame[(dates >= v_start) & (dates <= v_end)],
        "test": frame[test_mask],
    }
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"The {name} period contains no rows.")
    description = (
        f"Chronological split on {date_column}: train <= {train_end}; "
        f"validation {valid_start} to {valid_end}; test >= {test_start}"
        + (f" and <= {test_end}" if test_end else "")
        + ". Dates in the gaps are discarded."
    )
    return DatasetSplits(
        train=parts["train"].reset_index(drop=True),
        valid=parts["valid"].reset_index(drop=True),
        test=parts["test"].reset_index(drop=True),
        description=description,
    )


def fill_distance_from_training_routes(
    train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[pd.DataFrame, ...]:
    """Fill missing ``distance_miles`` using medians learned on ``train`` only.

    A route's distance is a physical constant, so the median distance of the
    same route in the training rows is a faithful fill. Routes never seen with
    a distance in training fall back to the overall training median.

    Parameters
    ----------
    train : pandas.DataFrame
        Training rows; the only rows statistics are computed from.
    *others : pandas.DataFrame
        Validation and/or test rows to fill with the training statistics.

    Returns
    -------
    tuple of pandas.DataFrame
        Copies of ``train`` and each frame in ``others`` with no missing
        ``distance_miles``.

    Raises
    ------
    ValueError
        If a required column is missing or no training row has a distance.
    """
    route = ["startingAirport", "destinationAirport"]
    for frame in (train, *others):
        _require_columns(frame, {*route, "distance_miles"})
    if train["distance_miles"].notna().sum() == 0:
        raise ValueError("No training row has a distance to learn from.")
    route_median = (
        train.groupby(route)["distance_miles"].median().rename("_route_distance")
    )
    overall = float(train["distance_miles"].median())

    def fill(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.merge(route_median, left_on=route, right_index=True, how="left")
        out["distance_miles"] = (
            out["distance_miles"].fillna(out["_route_distance"]).fillna(overall)
        )
        return out.drop(columns="_route_distance")

    return tuple(fill(frame) for frame in (train, *others))


def _subsample(
    frame: pd.DataFrame, max_rows: int | None, random_state: int
) -> pd.DataFrame:
    """Deterministically thin a frame to at most ``max_rows`` rows."""
    if max_rows is None or len(frame) <= max_rows:
        return frame
    rng = np.random.default_rng(random_state)
    chosen = np.sort(rng.choice(len(frame), size=max_rows, replace=False))
    return frame.iloc[chosen].reset_index(drop=True)


def load_fare_splits(
    max_train_rows: int | None = 40_000,
    max_eval_rows: int | None = 15_000,
    random_state: int = 0,
) -> DatasetSplits:
    """Return the fare table split by flight date, ready for modeling.

    Split rule: flights departing on or before 2022-07-31 train the model,
    August flights validate it, flights from 2022-09-01 test it. Splitting on
    the flight date keeps every search-day observation of one itinerary on a
    single side, so the model is never scored on a ticket it already saw at a
    different lead time.

    Parameters
    ----------
    max_train_rows, max_eval_rows : int or None
        Caps applied by uniform random subsampling after the split, because
        the from-scratch estimators are not built for hundreds of thousands
        of rows. ``None`` keeps everything.
    random_state : int, default=0
        Seed for the subsampling.

    Returns
    -------
    DatasetSplits
        Frames with no missing values in the feature columns.
    """
    table = add_market_context(
        make_fare_table(load_flight_itineraries()), load_flight_route_days()
    )
    n_dropped = table.attrs["n_without_market_context"]
    splits = split_by_date(
        table,
        "flightDate",
        train_end="2022-07-31",
        valid_start="2022-08-01",
        valid_end="2022-08-31",
        test_start="2022-09-01",
    )
    train = _subsample(splits.train, max_train_rows, random_state)
    valid = _subsample(splits.valid, max_eval_rows, random_state + 1)
    test = _subsample(splits.test, max_eval_rows, random_state + 2)
    train, valid, test = fill_distance_from_training_routes(train, valid, test)
    description = (
        f"{splits.description} {n_dropped:,} ticket rows with no earlier price "
        "for the same trip in the previous 7 days were removed before splitting."
    )
    return DatasetSplits(train, valid, test, description)


def load_wait_splits(
    horizon: int = 7,
    rise_threshold: float = 0.0,
    max_train_rows: int | None = 40_000,
    max_eval_rows: int | None = 15_000,
    random_state: int = 0,
) -> DatasetSplits:
    """Return the wait table split by search date, ready for modeling.

    Split rule: searches up to 2022-07-24 train, 2022-08-01 to 2022-08-24
    validate, 2022-09-01 to 2022-09-28 test for the seven-day default.
    The gap before each new period is exactly ``horizon`` days, so no label
    uses an observation from the following period. At most 30 days are
    supported to leave at least one validation date in August.

    Parameters
    ----------
    horizon : int, default=7
        Days the traveler considers waiting.
    rise_threshold : float, default=0.0
        Relative increase above which the fare counts as having risen.
    max_train_rows, max_eval_rows : int or None
        Caps applied by uniform random subsampling after the split.
    random_state : int, default=0
        Seed for the subsampling.

    Returns
    -------
    DatasetSplits
        Frames with no missing values in the feature columns.
    """
    check_scalar(horizon, "horizon", target_type=int, min_val=1, max_val=30)
    table = make_wait_table(load_flight_route_days(), horizon, rise_threshold)
    # Each period can only use outcomes observed by its last day.
    offset = pd.Timedelta(days=int(horizon))
    splits = split_by_date(
        table,
        "searchDate",
        train_end=(pd.Timestamp("2022-07-31") - offset).date().isoformat(),
        valid_start="2022-08-01",
        valid_end=(pd.Timestamp("2022-08-31") - offset).date().isoformat(),
        test_start="2022-09-01",
        test_end=(pd.Timestamp("2022-10-05") - offset).date().isoformat(),
    )
    train, valid, test = fill_distance_from_training_routes(
        splits.train, splits.valid, splits.test
    )
    return DatasetSplits(
        _subsample(train, max_train_rows, random_state),
        _subsample(valid, max_eval_rows, random_state + 1),
        _subsample(test, max_eval_rows, random_state + 2),
        splits.description,
    )


def _require_columns(frame: pd.DataFrame, required: set[str]) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required column(s): {missing}.")
