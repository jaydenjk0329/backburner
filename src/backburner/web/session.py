"""Thread-safe lazy product session for the web dashboard."""

from __future__ import annotations

import io
import threading
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from backburner import __version__
from backburner.datasets import (
    WAIT_CATEGORICAL_FEATURES,
    WAIT_NUMERIC_FEATURES,
    load_wait_splits,
    load_website_pages,
    split_website_pages,
)
from backburner.evals.fare_rise import FareRiseEvalReport, evaluate_fare_rise_bundle
from backburner.linear_models import LogisticRegression
from backburner.preprocessing import TfidfVectorizer
from backburner.product.triage import TriageReport, _triage_from_bundle
from backburner.product.wait_protocol import (
    BOOK_NOW_THRESHOLD,
    FareRiseBundle,
    fit_fare_rise_logistic,
    flight_route_label,
)

# Use the same sample sizes as notebooks 03 and 08.
DEFAULT_MAX_TRAIN_ROWS = 40_000
DEFAULT_MAX_EVAL_ROWS = 15_000

TIME_SENSITIVE_TYPES = frozenset({"Travel", "E-Commerce", "News", "Sports"})

_PAGE_ALPHA = 1e-5  # Notebook 08, selected by validation accuracy.
_PAGE_LOGISTIC_KW = {"alpha": _PAGE_ALPHA, "learning_rate": 5.0, "max_iter": 300}
_VECTORIZER_KW = {
    "stop_words": "english",
    "min_df": 3,
    "max_features": 2000,
    "sublinear_tf": True,
}

__all__ = [
    "DEFAULT_MAX_EVAL_ROWS",
    "DEFAULT_MAX_TRAIN_ROWS",
    "ProductSession",
    "TIME_SENSITIVE_TYPES",
    "get_product_session",
]


def _json_float(value: float) -> float:
    rounded = round(float(value), 6)
    if rounded == -0.0:
        return 0.0
    return rounded


def _dataframe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        cleaned: dict[str, Any] = {}
        for key, val in row.items():
            if isinstance(val, (float, np.floating)):
                cleaned[key] = None if pd.isna(val) else _json_float(val)
            else:
                cleaned[key] = val
        records.append(cleaned)
    return records


def _triage_dict(report: TriageReport, *, top_n: int) -> dict[str, Any]:
    return {
        "top_n": top_n,
        "n_test": report.n_test,
        "threshold": BOOK_NOW_THRESHOLD,
        "rows": _dataframe_records(report.table),
        "attention_top20": {
            "rise_probability": _json_float(report.attention_top20_rise_prob),
            "soonest_departure": _json_float(report.attention_top20_soonest),
            "random_expected": _json_float(report.attention_top20_random),
        },
        "mean_saving_vs_book_now": _json_float(report.mean_saving_vs_book_now),
        "policy_claims_savings": report.policy_claims_savings,
    }


def _fit_page_backlog() -> dict[str, Any]:
    split = split_website_pages(load_website_pages())
    train_pages, pages = split.train, split.test
    vectorizer = TfidfVectorizer(**_VECTORIZER_KW)
    x_train = vectorizer.fit_transform(train_pages["text"].tolist()).astype(np.float64)
    y_train = train_pages["category"].to_numpy()
    page_model = LogisticRegression(**_PAGE_LOGISTIC_KW).fit(x_train, y_train)

    x_test = vectorizer.transform(pages["text"].tolist()).astype(np.float64)
    probabilities = page_model.predict_proba(x_test)
    predicted = page_model.classes_[probabilities.argmax(axis=1)]
    pred_prob = probabilities.max(axis=1)
    actual = pages["category"].to_numpy()
    actual_bucket = np.isin(actual, list(TIME_SENSITIVE_TYPES))
    time_sensitive = np.isin(predicted, list(TIME_SENSITIVE_TYPES))
    advice = np.where(time_sensitive, "act now", "can wait")
    order = np.lexsort((-pred_prob, -time_sensitive.astype(np.int8)))

    rows: list[dict[str, Any]] = []
    for idx in order:
        rows.append(
            {
                "url": pages["url"].iloc[idx],
                "category": pages["category"].iloc[idx],
                "predicted_type": predicted[idx],
                "p_predicted_type": _json_float(pred_prob[idx]),
                "time_sensitive": bool(time_sensitive[idx]),
                "advice": advice[idx],
            }
        )
    return {
        "time_sensitive_types": sorted(TIME_SENSITIVE_TYPES),
        "n_pages": len(pages),
        "n_train": len(train_pages),
        "n_valid": len(split.valid),
        "type_accuracy": _json_float(np.mean(predicted == actual)),
        "bucket_agreement": _json_float(np.mean(time_sensitive == actual_bucket)),
        "rows": rows,
    }


def _check_flight_features(frame: pd.DataFrame) -> None:
    """Check the domains of the extra fields required for model scoring."""
    for name in ("share_nonstop", "share_basic_economy"):
        if not frame[name].between(0, 1).all():
            raise ValueError(f"{name} must be a fraction between 0 and 1.")
    if not frame["is_weekend_flight"].isin((0, 1)).all():
        raise ValueError("is_weekend_flight must be 0 or 1.")
    if not frame["search_day_of_week"].isin(range(7)).all():
        raise ValueError("search_day_of_week must be an integer from 0 to 6.")
    counts = frame["n_itineraries"]
    if ((counts < 1) | (counts % 1 != 0)).any():
        raise ValueError("n_itineraries must be a positive integer.")
    if (frame["median_fare"] < frame["min_fare"]).any():
        raise ValueError("median_fare must be at least min_fare.")
    if (frame["distance_miles"] <= 0).any():
        raise ValueError("distance_miles must be positive.")
    for name in ("mean_seats_remaining", "seats_at_min_fare", "fare_spread"):
        if (frame[name] < 0).any():
            raise ValueError(f"{name} must be non-negative.")
    for name in ("fare_change_1d", "fare_change_7d"):
        if (frame[name] <= -1).any():
            raise ValueError(f"{name} must be greater than -1.")


class ProductSession:
    """Fitted fare-rise model, triage/eval payloads, and ranked page backlog."""

    def __init__(
        self,
        *,
        max_train_rows: int | None = DEFAULT_MAX_TRAIN_ROWS,
        max_eval_rows: int | None = DEFAULT_MAX_EVAL_ROWS,
        random_state: int = 0,
    ) -> None:
        self._max_train_rows = max_train_rows
        self._max_eval_rows = max_eval_rows
        self._random_state = random_state
        self._lock = threading.Lock()
        self._bundle: FareRiseBundle | None = None
        self._eval: FareRiseEvalReport | None = None
        self._pages: dict[str, Any] | None = None

    def _ensure_flight(self) -> FareRiseBundle:
        if self._bundle is not None:
            return self._bundle
        with self._lock:
            if self._bundle is None:
                splits = load_wait_splits(
                    max_train_rows=self._max_train_rows,
                    max_eval_rows=self._max_eval_rows,
                    random_state=self._random_state,
                )
                self._bundle = fit_fare_rise_logistic(splits)
            return self._bundle

    def _ensure_eval(self) -> FareRiseEvalReport:
        if self._eval is not None:
            return self._eval
        # Fitting uses the same lock. Resolve that dependency before acquiring it.
        bundle = self._ensure_flight()
        with self._lock:
            if self._eval is None:
                self._eval = evaluate_fare_rise_bundle(bundle)
            return self._eval

    def _ensure_pages(self) -> dict[str, Any]:
        if self._pages is not None:
            return self._pages
        with self._lock:
            if self._pages is None:
                self._pages = _fit_page_backlog()
            return self._pages

    def triage_payload(self, *, top_n: int = 25) -> dict[str, Any]:
        bundle = self._ensure_flight()
        report = _triage_from_bundle(
            bundle, top_n=top_n, evaluation=self._ensure_eval()
        )
        return _triage_dict(report, top_n=top_n)

    def eval_payload(self) -> dict[str, Any]:
        return self._ensure_eval().to_json_dict()

    def pages_payload(self) -> dict[str, Any]:
        return self._ensure_pages()

    def gates_payload(self) -> dict[str, Any]:
        return asdict(self._ensure_eval().ship_decision)

    def to_dashboard_dict(self, *, top_n: int = 25) -> dict[str, Any]:
        """JSON-serializable dashboard bundle for the web UI."""
        return {
            "version": __version__,
            "max_train_rows": self._max_train_rows,
            "max_eval_rows": self._max_eval_rows,
            "triage": self.triage_payload(top_n=top_n),
            "eval": self.eval_payload(),
            "pages": self.pages_payload(),
            "gates": self.gates_payload(),
        }

    def import_flights_csv(self, text: str) -> dict[str, Any]:
        """Rank rows from a user-uploaded flight CSV."""
        frame = pd.read_csv(io.StringIO(text))
        if frame.empty:
            raise ValueError("CSV must include at least one flight.")
        required_minimum = {
            "startingAirport",
            "destinationAirport",
            "days_to_departure",
            "min_fare",
        }
        missing_minimum = required_minimum - set(frame.columns)
        if missing_minimum:
            raise ValueError(
                f"CSV must include columns: {sorted(required_minimum)}; "
                f"missing {sorted(missing_minimum)}."
            )

        for name in WAIT_CATEGORICAL_FEATURES:
            codes = frame[name].astype("string").str.strip().str.upper()
            if not codes.str.fullmatch("[A-Z]{3}", na=False).all():
                raise ValueError(f"{name} must contain three-letter airport codes.")
            frame[name] = codes
        if (frame["startingAirport"] == frame["destinationAirport"]).any():
            raise ValueError("Origin and destination must be different.")
        can_score = set(WAIT_NUMERIC_FEATURES).issubset(frame.columns)
        numeric = (
            WAIT_NUMERIC_FEATURES if can_score else ["min_fare", "days_to_departure"]
        )
        for name in numeric:
            if pd.api.types.is_bool_dtype(frame[name]) and name != "is_weekend_flight":
                raise ValueError(f"{name} must contain numbers.")
            values = pd.to_numeric(frame[name], errors="coerce")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"{name} must contain only finite numbers.")
            frame[name] = values
        days = frame["days_to_departure"]
        if ((days < 0) | (days % 1 != 0)).any():
            raise ValueError("days_to_departure must be a non-negative whole number.")
        if (frame["min_fare"] <= 0).any():
            raise ValueError("min_fare must be positive.")

        if can_score:
            _check_flight_features(frame)
        frame["route"] = flight_route_label(frame)
        note: str | None = None
        if can_score and (days > 7).all():
            bundle = self._ensure_flight()
            design = bundle.preprocessor.transform(frame)
            frame["p_rise"] = bundle.model.predict_proba(design)[:, 1]
            ranked = frame.sort_values("p_rise", ascending=False, kind="stable")
        else:
            can_score = False
            reason = (
                "Some flights depart within the seven-day forecast window."
                if (days <= 7).any()
                else "The CSV lacks some model features."
            )
            note = f"{reason} Sorted all rows by earliest departure."
            frame["p_rise"] = np.nan
            ranked = frame.sort_values("days_to_departure", kind="stable")

        rows = _dataframe_records(
            ranked[
                [
                    "route",
                    *WAIT_CATEGORICAL_FEATURES,
                    "days_to_departure",
                    "min_fare",
                    "p_rise",
                ]
            ]
        )
        payload: dict[str, Any] = {
            "n_rows": len(rows),
            "rows": rows,
            "scored_with_model": can_score,
        }
        if note is not None:
            payload["note"] = note
        return payload


_session_lock = threading.Lock()
_session: ProductSession | None = None
_session_key: tuple[Any, ...] | None = None


def get_product_session(
    *,
    max_train_rows: int | None = DEFAULT_MAX_TRAIN_ROWS,
    max_eval_rows: int | None = DEFAULT_MAX_EVAL_ROWS,
    random_state: int = 0,
    reset: bool = False,
) -> ProductSession:
    """Return a process-wide session (recreated when caps change or ``reset``)."""
    global _session, _session_key
    key = (max_train_rows, max_eval_rows, random_state)
    with _session_lock:
        if reset or _session is None or _session_key != key:
            _session = ProductSession(
                max_train_rows=max_train_rows,
                max_eval_rows=max_eval_rows,
                random_state=random_state,
            )
            _session_key = key
        return _session
