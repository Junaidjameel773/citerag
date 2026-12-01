import pytest
from fastapi.testclient import TestClient

from citerag.config import settings
from citerag.main import app

client = TestClient(app)


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "alpha, beta")


def test_auth_disabled_by_default(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "")
    assert client.get("/documents").status_code == 200


@pytest.mark.usefixtures("keys")
def test_missing_key_is_401():
    r = client.get("/documents")
    assert r.status_code == 401
    assert r.json()["detail"] == "Missing API key"
    assert r.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.usefixtures("keys")
@pytest.mark.parametrize("header", ["Bearer gamma", "Bearer alph", "Basic alpha"])
def test_wrong_key_or_scheme_is_401(header):
    r = client.get("/documents", headers={"Authorization": header})
    assert r.status_code == 401


@pytest.mark.usefixtures("keys")
@pytest.mark.parametrize("key", ["alpha", "beta"])
def test_any_configured_key_is_accepted(key):
    r = client.get("/documents", headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200


@pytest.mark.usefixtures("keys")
@pytest.mark.parametrize(
    "method,path",
    [
        ("post", "/documents"),
        ("post", "/search"),
        ("post", "/ask"),
        ("delete", "/documents/x"),
    ],
)
def test_every_endpoint_is_protected(method, path):
    assert getattr(client, method)(path).status_code == 401


@pytest.mark.usefixtures("keys")
def test_health_stays_open():
    assert client.get("/health").status_code == 200
