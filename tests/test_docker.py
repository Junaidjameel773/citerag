from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_is_multistage_with_healthcheck():
    text = (ROOT / "Dockerfile").read_text()
    assert text.count("FROM ") == 2
    assert "HEALTHCHECK" in text and "/health" in text
    assert "USER app" in text
    assert "citerag.main:app" in text


def test_compose_persists_chroma_and_checks_health():
    text = (ROOT / "docker-compose.yml").read_text()
    assert "chroma:/data" in text
    assert "CITERAG_CHROMA_PATH: /data/chroma" in text
    assert "healthcheck:" in text and "/health" in text


def test_dockerignore_excludes_secrets_and_data():
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    assert {".env", ".git", "data/"} <= set(lines)
