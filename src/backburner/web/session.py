"""Thread-safe lazy product session for the web dashboard."""

from __future__ import annotations

import io
import threading
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from backburner import __version__
from backburner.datasets import load_wait_splits, load_website_pages
from backburner.decisions import evaluate_booking_policy, threshold_policy
from backburner.evals.criteria import ShipDecision, decide_ship
from backburner.evals.fare_rise import FareRiseEvalReport, _load_notebook_logistic_row
from backburner.linear_models import LogisticRegression
from backburner.metrics import roc_auc_score
from backburner.model_selection import train_test_split
from backburner.preprocessing import TfidfVectorizer
from backburner.product.triage import TriageReport, _triage_from_bundle
from backburner.product.wait_protocol import (
    BOOK_NOW_THRESHOLD,
    TOP_ATTENTION_FRACTION,
    FareRiseBundle,
    attention_share_at_top,
    fit_fare_rise_logistic,
    flight_route_label,
    soonest_departure_priority,
    waiting_cost,
)

# UI defaults: smaller than notebook caps for snappier first load (see README).
DEFAULT_MAX_TRAIN_ROWS = 20_000
DEFAULT_MAX_EVAL_ROWS = 8_000

TIME_SENSITIVE_TYPES = frozenset({"Travel", "E-Commerce", "News", "Sports"})

_PAGE_ALPHA = 1e-4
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


def _required_wait_columns(bundle: FareRiseBundle) -> tuple[str, ...]:
    prep = bundle.preprocessor
    return tuple(prep.numeric + prep.passthrough + prep.categorical)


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


def _eval_from_bundle(
    bundle: FareRiseBundle,
    *,
    threshold: float = BOOK_NOW_THRESHOLD,
    results_stem: str | None = "03_wait_models",
) -> FareRiseEvalReport:
    test = bundle.splits.test
    if test.empty:
        raise ValueError("Test split is empty; cannot run fare-rise eval.")
    probability = bundle.rise_probability["test"]
    labels = test["fare_rises"].to_numpy()
    cost = waiting_cost(test)
    roc = float(roc_auc_score(labels, probability))
    wait = threshold_policy(probability, threshold)
    policy = evaluate_booking_policy(
        test["min_fare"].to_numpy(),
        test["future_min_fare"].to_numpy(),
        wait,
    )
    rise_share = attention_share_at_top(probability, cost, TOP_ATTENTION_FRACTION)
    soonest_share = attention_share_at_top(
        soonest_departure_priority(test), cost, TOP_ATTENTION_FRACTION
    )
    ship = decide_ship(
        mean_saving_vs_book_now=policy.mean_saving_vs_book_now,
        attention_top20_rise_prob=rise_share,
        attention_top20_soonest=soonest_share,
    )
    reference = _load_notebook_logistic_row(results_stem)
    return FareRiseEvalReport(
        roc_auc=roc,
        mean_saving_vs_book_now=policy.mean_saving_vs_book_now,
        attention_top20_rise_prob=rise_share,
        attention_top20_soonest=soonest_share,
        attention_top20_random=TOP_ATTENTION_FRACTION,
        n_test=len(test),
        threshold=threshold,
        ship_decision=ship,
        notebook_reference=reference,
    )


def _gates_dict(ship: ShipDecision) -> dict[str, Any]:
    payload = asdict(ship)
    return payload


def _fit_page_backlog() -> dict[str, Any]:
    pages = load_website_pages()
    labels = pages["category"].to_numpy()
    all_rows = np.arange(len(pages))
    train_rows, _test_rows = train_test_split(
        all_rows, test_size=0.20, stratify=labels, random_state=0
    )
    train_pages = pages.iloc[train_rows]
    vectorizer = TfidfVectorizer(**_VECTORIZER_KW)
    x_train = vectorizer.fit_transform(train_pages["text"].tolist()).astype(np.float64)
    y_train = train_pages["category"].to_numpy()
    page_model = LogisticRegression(**_PAGE_LOGISTIC_KW).fit(x_train, y_train)

    x_all = vectorizer.transform(pages["text"].tolist()).astype(np.float64)
    probabilities = page_model.predict_proba(x_all)
    predicted = page_model.predict(x_all)
    class_index = {label: idx for idx, label in enumerate(page_model.classes_)}
    pred_prob = np.array(
        [probabilities[i, class_index[predicted[i]]] for i in range(len(predicted))],
        dtype=np.float64,
    )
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
        "rows": rows,
    }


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
        self._wait_columns: tuple[str, ...] | None = None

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
                self._wait_columns = _required_wait_columns(self._bundle)
            return self._bundle

    def _ensure_eval(self) -> FareRiseEvalReport:
        if self._eval is not None:
            return self._eval
        with self._lock:
            if self._eval is None:
                bundle = self._ensure_flight()
                self._eval = _eval_from_bundle(bundle)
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
        report = _triage_from_bundle(bundle, top_n=top_n, threshold=BOOK_NOW_THRESHOLD)
        return _triage_dict(report, top_n=top_n)

    def eval_payload(self) -> dict[str, Any]:
        return self._ensure_eval().to_json_dict()

    def pages_payload(self) -> dict[str, Any]:
        return self._ensure_pages()

    def gates_payload(self) -> dict[str, Any]:
        return _gates_dict(self._ensure_eval().ship_decision)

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

        bundle = self._ensure_flight()
        wait_columns = self._wait_columns or _required_wait_columns(bundle)
        can_score = set(wait_columns).issubset(frame.columns)
        note: str | None = None
        ranked = frame.copy()

        if can_score:
            design = bundle.preprocessor.transform(ranked)
            p_rise = bundle.model.predict_proba(design)[:, 1]
            wait = threshold_policy(p_rise, BOOK_NOW_THRESHOLD)
            ranked["route"] = flight_route_label(ranked)
            ranked["p_rise"] = p_rise
            ranked["advice"] = np.where(wait, "wait", "book")
            ranked = ranked.sort_values("p_rise", ascending=False, kind="stable")
        else:
            note = (
                "Full wait-model features were not present; ranked by "
                "soonest departure (days_to_departure ascending)."
            )
            if (
                "startingAirport" in frame.columns
                and "destinationAirport" in frame.columns
            ):
                ranked["route"] = flight_route_label(ranked)
            else:
                ranked["route"] = ""
            ranked["p_rise"] = np.nan
            ranked["advice"] = "unknown"
            ranked = ranked.sort_values(
                "days_to_departure", ascending=True, kind="stable"
            )

        rows = _dataframe_records(
            ranked[
                [
                    c
                    for c in (
                        "route",
                        "startingAirport",
                        "destinationAirport",
                        "days_to_departure",
                        "min_fare",
                        "p_rise",
                        "advice",
                    )
                    if c in ranked.columns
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
