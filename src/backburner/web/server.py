"""stdlib HTTP server for the Backburner web UI."""

from __future__ import annotations

import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from backburner import __version__
from backburner.web.session import (
    DEFAULT_MAX_EVAL_ROWS,
    DEFAULT_MAX_TRAIN_ROWS,
    ProductSession,
    get_product_session,
)

MAX_IMPORT_BYTES = 2 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"

__all__ = ["MAX_IMPORT_BYTES", "BackburnerHTTPServer", "serve"]


class BackburnerHTTPServer(ThreadingHTTPServer):
    """HTTP server carrying the shared product session."""

    session: ProductSession


class BackburnerHandler(BaseHTTPRequestHandler):
    """Routes static assets and JSON API handlers."""

    server: BackburnerHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        """Suppress default request logging."""

    def _send_json(
        self,
        payload: dict[str, Any],
        *,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(
            payload, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, *, status: HTTPStatus) -> None:
        self._send_json({"error": message}, status=status)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            raise ValueError("Content-Length must be non-negative.")
        if length > MAX_IMPORT_BYTES:
            raise OverflowError(f"Request body exceeds {MAX_IMPORT_BYTES} bytes.")
        return self.rfile.read(length)

    def _serve_static(self, relative: str) -> None:
        path = (STATIC_DIR / relative).resolve()
        if not path.is_relative_to(STATIC_DIR.resolve()):
            self._send_error_json("Forbidden.", status=HTTPStatus.FORBIDDEN)
            return
        if not path.is_file():
            self._send_error_json("Not found.", status=HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        content_type, _ = mimetypes.guess_type(str(path))
        if content_type is None:
            content_type = "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        session = self.server.session

        if path == "/":
            self._serve_static("index.html")
            return

        if path.startswith("/static/"):
            self._serve_static(path.removeprefix("/static/"))
            return

        if path == "/api/health":
            self._send_json({"ok": True, "version": __version__})
            return

        if path == "/api/dashboard":
            self._send_json(session.to_dashboard_dict(top_n=25))
            return

        if path == "/api/triage":
            query = parse_qs(parsed.query)
            top_raw = query.get("top_n", ["25"])[0]
            try:
                top_n = int(top_raw)
            except ValueError:
                self._send_error_json(
                    "top_n must be an integer.",
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            if top_n < 1 or top_n > 500:
                self._send_error_json(
                    "top_n must be between 1 and 500.",
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            self._send_json(session.triage_payload(top_n=top_n))
            return

        if path == "/api/eval":
            self._send_json(session.eval_payload())
            return

        self._send_error_json("Not found.", status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/import/flights":
            self._send_error_json("Not found.", status=HTTPStatus.NOT_FOUND)
            return

        content_type = self.headers.get("Content-Type", "")
        allowed_type = (
            "text/csv" in content_type
            or "application/octet-stream" in content_type
            or content_type.startswith("text/plain")
        )
        if not allowed_type and content_type:
            self._send_error_json(
                "Expected Content-Type text/csv.",
                status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            )
            return

        try:
            raw = self._read_body()
        except ValueError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
            return
        except OverflowError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        if not raw:
            self._send_error_json("Empty body.", status=HTTPStatus.BAD_REQUEST)
            return

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            self._send_error_json("CSV must be UTF-8.", status=HTTPStatus.BAD_REQUEST)
            return

        try:
            payload = self.server.session.import_flights_csv(text)
        except ValueError as exc:
            self._send_error_json(str(exc), status=HTTPStatus.BAD_REQUEST)
            return
        except (KeyError, TypeError) as exc:
            self._send_error_json(
                f"Could not parse CSV: {exc}",
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        self._send_json(payload)


def make_server(
    host: str,
    port: int,
    *,
    session: ProductSession | None = None,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
) -> BackburnerHTTPServer:
    """Build a :class:`ThreadingHTTPServer` bound to ``host:port``."""
    if session is None:
        session = get_product_session(
            max_train_rows=(
                DEFAULT_MAX_TRAIN_ROWS if max_train_rows is None else max_train_rows
            ),
            max_eval_rows=(
                DEFAULT_MAX_EVAL_ROWS if max_eval_rows is None else max_eval_rows
            ),
        )
    httpd = BackburnerHTTPServer((host, port), BackburnerHandler)
    httpd.session = session
    return httpd


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
) -> None:
    """Start the web server and block until interrupted."""
    httpd = make_server(
        host,
        port,
        max_train_rows=max_train_rows,
        max_eval_rows=max_eval_rows,
    )
    url = f"http://{host}:{port}/"
    print(f"Backburner web UI at {url}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", file=sys.stderr, flush=True)
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    serve()
