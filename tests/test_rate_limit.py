import pytest
from fastapi.testclient import TestClient

from citerag import main
from citerag.config import settings

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def limit(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit", 2)
    main._hits.clear()
    yield
    main._hits.clear()


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def test_over_limit_is_429_with_retry_after():
    assert client.get("/documents").status_code == 200
    assert client.get("/documents").status_code == 200
    r = client.get("/documents")
    assert r.status_code == 429
    assert r.json()["detail"] == "Rate limit exceeded: 2 requests per minute"
    assert 1 <= int(r.headers["Retry-After"]) <= 60


def test_limit_is_shared_across_endpoints():
    client.get("/documents")
    client.post("/search", json={"query": "x"})
    assert client.delete("/documents/x").status_code == 429


def test_window_slides():
    client.get("/documents")
    client.get("/documents")
    (hits,) = main._hits.values()
    for i in range(len(hits)):  # pretend both requests were 61 seconds ago
        hits[i] -= 61
    assert client.get("/documents").status_code == 200


def test_rejected_requests_do_not_count():
    for _ in range(5):
        client.get("/documents")
    (hits,) = main._hits.values()
    assert len(hits) == 2


def test_each_key_has_its_own_budget(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "alpha,beta")
    for _ in range(2):
        assert client.get("/documents", headers=bearer("alpha")).status_code == 200
    assert client.get("/documents", headers=bearer("alpha")).status_code == 429
    assert client.get("/documents", headers=bearer("beta")).status_code == 200


def test_disabled_when_zero(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit", 0)
    for _ in range(5):
        assert client.get("/documents").status_code == 200


def test_health_is_not_limited():
    for _ in range(5):
        assert client.get("/health").status_code == 200
