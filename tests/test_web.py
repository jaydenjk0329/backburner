"""Tests for the Backburner web session and HTTP server."""

from __future__ import annotations

import http.client
import json
import threading
from textwrap import dedent

import pytest

from backburner.web.server import make_server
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
    assert (pages["n_train"], pages["n_valid"], pages["n_pages"]) == (815, 272, 272)
    assert len(pages["rows"]) == 272
    assert pages["bucket_agreement"] == pytest.approx(263 / 272, abs=5e-7)
    assert pages["type_accuracy"] == pytest.approx(248 / 272, abs=5e-7)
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


def _http_json(host: str, port: int, path: str) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=120)
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read()
    conn.close()
    return response.status, json.loads(body.decode("utf-8"))


def test_http_health_and_dashboard(fast_session: ProductSession) -> None:
    httpd = make_server("127.0.0.1", 0, session=fast_session)
    host, port = httpd.server_address
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        status, health = _http_json(host, port, "/api/health")
        assert status == 200
        assert health["ok"] is True

        for bad in ("0", "-1", "501", "abc"):
            status, error = _http_json(host, port, f"/api/triage?top_n={bad}")
            assert status == 400 and "top_n" in error["error"]
        for path in ("/", "/static/app.js", "/static/app.css"):
            conn = http.client.HTTPConnection(host, port, timeout=10)
            conn.request("GET", path)
            response = conn.getresponse()
            assert response.status == 200
            assert response.read()
            conn.close()

        status, dash = _http_json(host, port, "/api/dashboard")
        assert status == 200
        assert "triage" in dash and "eval" in dash

        csv_body = (
            "startingAirport,destinationAirport,days_to_departure,min_fare\n"
            "ORD,JFK,12,200\n"
        )
        conn = http.client.HTTPConnection(host, port, timeout=120)
        conn.request(
            "POST",
            "/api/import/flights",
            body=csv_body.encode("utf-8"),
            headers={"Content-Type": "text/csv", "Content-Length": str(len(csv_body))},
        )
        response = conn.getresponse()
        import_payload = json.loads(response.read().decode("utf-8"))
        conn.close()
        assert response.status == 200
        assert import_payload["n_rows"] == 1
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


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
