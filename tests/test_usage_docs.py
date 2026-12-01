import re
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from citerag.main import app, get_cached_llm

ROOT = Path(__file__).resolve().parent.parent


class CitingLLM:
    def complete(self, messages):
        return "From the documents [1]."

    def stream(self, messages):
        yield from ["From ", "the ", "documents ", "[1]."]


def test_usage_guide_python_examples_run(monkeypatch, capsys):
    """Run every Python block in docs/usage.md, in order, against the app in-process."""
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "docs/usage.md").read_text(), re.S)
    assert len(blocks) >= 8
    monkeypatch.chdir(ROOT)  # examples open eval/docs/*.md
    monkeypatch.setattr(httpx, "Client", lambda **kw: TestClient(app, headers=kw.get("headers")))
    app.dependency_overrides[get_cached_llm] = CitingLLM

    namespace: dict = {}
    for block in blocks:
        exec(block, namespace)

    out = capsys.readouterr().out
    assert "From the documents [1]." in out  # ask, follow-up and streaming examples answered
    assert "[1] solar.md" in out  # streaming example printed the done event's citations
    assert namespace["r"]["citations"][0]["filename"] == "sourdough.md"  # collections example
    assert namespace["client"].get("/documents").json() == []  # delete example ran last
