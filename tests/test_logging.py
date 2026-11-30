import json
import logging

from fastapi.testclient import TestClient

from citerag.main import app, logger


def test_request_is_logged_as_json_with_timing_headers(caplog):
    logger.addHandler(caplog.handler)  # the logger does not propagate to root
    try:
        with caplog.at_level(logging.INFO, logger="citerag.access"):
            r = TestClient(app).get("/health")
    finally:
        logger.removeHandler(caplog.handler)

    entry = json.loads(caplog.records[-1].getMessage())
    assert entry["method"] == "GET" and entry["path"] == "/health" and entry["status"] == 200
    assert entry["duration_ms"] >= 0
    assert r.headers["X-Request-ID"] == entry["request_id"]
    assert float(r.headers["X-Process-Time-Ms"]) == entry["duration_ms"]


def test_unhandled_error_is_logged_as_500(caplog):
    @app.get("/_boom")
    def boom():
        raise RuntimeError("boom")

    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="citerag.access"):
            client = TestClient(app, raise_server_exceptions=False)
            assert client.get("/_boom").status_code == 500
    finally:
        logger.removeHandler(caplog.handler)
        app.router.routes.pop()

    assert json.loads(caplog.records[-1].getMessage())["status"] == 500
