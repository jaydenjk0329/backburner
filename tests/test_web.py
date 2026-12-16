"""Tests for the Backburner web session and HTTP server."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator
from textwrap import dedent

import pytest

from backburner.web.server import MAX_IMPORT_BYTES, make_server
from backburner.web.session import ProductSession, get_product_session

FAST_TRAIN = 400
FAST_EVAL = 150


@pytest.fixture
def fast_session() -> ProductSession:
    return get_product_session(
        max_train_rows=FAST_TRAIN,
        max_eval_rows=FAST_EVAL,
        reset=True,
    )


def test_dashboard_dict_serializable(fast_session: ProductSession) -> None:
    payload = fast_session.to_dashboard_dict(top_n=5)
    text = json.dumps(payload)
    data = json.loads(text)
    assert data["version"]
    assert data["triage"]["top_n"] == 5
    assert len(data["triage"]["rows"]) <= 5
    assert "gates" in data
    assert data["gates"]["ranking"] in {"KEEP", "KILL"}
    assert data["eval"]["ship_decision"]["ranking"] == data["gates"]["ranking"]
    pages = data["pages"]
    assert (pages["n_train"], pages["n_valid"], pages["n_pages"]) == (815, 269, 275)
    assert len(pages["rows"]) == 275
    assert pages["bucket_agreement"] == pytest.approx(268 / 275, abs=5e-7)
    assert pages["type_accuracy"] == pytest.approx(246 / 275, abs=5e-7)
    assert "advice" not in data["triage"]["rows"][0]
    assert data["triage"]["policy_claims_savings"] == (
        data["gates"]["policy"] == "KEEP"
    )
    first_page = data["pages"]["rows"][0]
    assert first_page["time_sensitive"] is True
    assert first_page["advice"] == "act now"


def test_import_flights_full_and_fallback(fast_session: ProductSession) -> None:
    minimal = dedent(
        """\
        startingAirport,destinationAirport,days_to_departure,min_fare
        ORD,JFK,9,146.0
        SFO,OAK,18,162.0
        """
    )
    partial = fast_session.import_flights_csv(minimal)
    assert partial["scored_with_model"] is False
    assert partial["note"]
    assert fast_session._bundle is None
    assert partial["rows"][0]["p_rise"] is None
    assert partial["rows"][0]["days_to_departure"] == 9

    bundle = fast_session._ensure_flight()
    test_row = bundle.splits.test.iloc[0]
    columns = bundle.preprocessor.numeric + bundle.preprocessor.passthrough
    columns += bundle.preprocessor.categorical
    header = ",".join(columns)
    values = ",".join(str(test_row[col]) for col in columns)
    full_csv = header + "\n" + values + "\n"
    scored = fast_session.import_flights_csv(full_csv)
    assert scored["scored_with_model"] is True
    assert "advice" not in scored["rows"][0]
    close = bundle.splits.test.iloc[:1][columns].copy()
    close["days_to_departure"] = 5
    fallback = fast_session.import_flights_csv(close.to_csv(index=False))
    assert not fallback["scored_with_model"]
    assert "forecast window" in fallback["note"]
    assert scored["rows"][0]["p_rise"] == pytest.approx(
        bundle.rise_probability["test"][0], rel=0, abs=5e-7
    )


@pytest.fixture
def http_address(fast_session: ProductSession) -> Iterator[tuple[str, int]]:
    httpd = make_server("127.0.0.1", 0, session=fast_session)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_address
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def _http_json(
    address: tuple[str, int],
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(*address, timeout=120)
    try:
        method = "GET" if body is None else "POST"
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        assert response.getheader("Content-Type").startswith("application/json")
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def test_http_health_and_dashboard(http_address: tuple[str, int]) -> None:
    status, health = _http_json(http_address, "/api/health")
    assert status == 200
    assert health["ok"] is True

    for bad in ("0", "-1", "501", "abc"):
        status, error = _http_json(http_address, f"/api/triage?top_n={bad}")
        assert status == 400 and "top_n" in error["error"]
    for path in ("/", "/static/app.js", "/static/app.css"):
        conn = http.client.HTTPConnection(*http_address, timeout=10)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            assert response.status == 200
            assert response.read()
        finally:
            conn.close()

    status, dash = _http_json(http_address, "/api/dashboard")
    assert status == 200
    assert "triage" in dash and "eval" in dash
    status, triage = _http_json(http_address, "/api/triage?top_n=3")
    assert status == 200 and triage["rows"] == dash["triage"]["rows"][:3]
    status, evaluation = _http_json(http_address, "/api/eval")
    assert status == 200 and evaluation == dash["eval"]

    csv_body = (
        b"startingAirport,destinationAirport,days_to_departure,min_fare\n"
        b"ORD,JFK,12,200\n"
    )
    status, imported = _http_json(
        http_address,
        "/api/import/flights",
        body=csv_body,
        headers={"Content-Type": "Text/CSV; charset=utf-8"},
    )
    assert status == 200 and imported["n_rows"] == 1


def test_http_errors_are_json_without_training(
    http_address: tuple[str, int], fast_session: ProductSession
) -> None:
    for path in ("/api/unknown", "/static/missing.css"):
        status, result = _http_json(http_address, path)
        assert status == 404 and "error" in result
    status, result = _http_json(http_address, "/api/unknown", body=b"")
    assert status == 404 and "error" in result
    for body, headers, expected in [
        (b"", {}, 400),
        (b"\xff", {}, 400),
        (b"missing,columns\nx,y\n", {}, 400),
        (b"{}", {"Content-Type": "application/json"}, 415),
        (b"x", {"Content-Type": "text/csv-invalid"}, 415),
        (b"", {"Content-Length": str(MAX_IMPORT_BYTES + 1)}, 413),
        (b"", {"Content-Length": "-1"}, 400),
        (b"", {"Content-Length": "invalid"}, 400),
    ]:
        status, result = _http_json(
            http_address, "/api/import/flights", body=body, headers=headers
        )
        assert status == expected and result["error"]
    assert fast_session._bundle is None


def test_evaluation_can_be_first_request(fast_session: ProductSession) -> None:
    # A startup deadlock should fail the test instead of hanging CI.
    result = {}
    thread = threading.Thread(
        target=lambda: result.update(fast_session.eval_payload()), daemon=True
    )
    thread.start()
    thread.join(timeout=60)
    assert not thread.is_alive()
    assert result["n_test"] == FAST_EVAL
    assert result == fast_session.eval_payload()
    assert result["ship_decision"] == fast_session.gates_payload()


@pytest.mark.parametrize(
    "row",
    [
        "",
        "ORD,JFK,-1,146",
        "ORD,JFK,1.5,146",
        "ORD,JFK,3,0",
        "ORD,JFK,3,inf",
        "ORD,JFK,True,146",
        "ORD,JFK,8,True",
        "ORD,JFK,3,",
        "ORD,JFK,unknown,5",
        ",JFK,20,10",
        "ORD,ORD,20,10",
        "<tag>,JFK,20,10",
        "ORD,JF,2,20",
    ],
)
def test_csv_rejects_malformed_records(fast_session: ProductSession, row: str) -> None:
    header = "startingAirport,destinationAirport,days_to_departure,min_fare\n"
    with pytest.raises(ValueError):
        fast_session.import_flights_csv(header + row)
    assert fast_session._bundle is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("median_fare", 99),
        ("fare_spread", -1),
        ("n_itineraries", 0),
        ("n_itineraries", 2.5),
        ("share_nonstop", 1.01),
        ("share_basic_economy", -0.1),
        ("mean_seats_remaining", -1),
        ("seats_at_min_fare", -2),
        ("distance_miles", 0),
        ("fare_change_1d", -1.4),
        ("fare_change_7d", -1),
        ("is_weekend_flight", 2),
        ("search_day_of_week", 7),
        ("search_day_of_week", 0.5),
    ],
)
def test_csv_rejects_out_of_domain_features_before_fit(
    fast_session: ProductSession, name: str, value: float
) -> None:
    flight = {
        "startingAirport": "LAX",
        "destinationAirport": "SFO",
        "days_to_departure": 12,
        "min_fare": 100,
        "median_fare": 150,
        "fare_spread": 0.5,
        "n_itineraries": 10,
        "share_nonstop": 0.4,
        "share_basic_economy": 0.2,
        "mean_seats_remaining": 3,
        "seats_at_min_fare": 2,
        "distance_miles": 337,
        "fare_change_1d": 0.0,
        "fare_change_7d": -0.1,
        "is_weekend_flight": 0,
        "search_day_of_week": 4,
    }
    flight[name] = value
    text = ",".join(flight) + "\n" + ",".join(map(str, flight.values()))
    with pytest.raises(ValueError, match=name):
        fast_session.import_flights_csv(text)
    assert fast_session._bundle is None
