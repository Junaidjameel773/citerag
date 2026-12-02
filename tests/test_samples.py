from pathlib import Path

from fastapi.testclient import TestClient

from citerag.main import app

ROOT = Path(__file__).resolve().parent.parent
QUICK_TRIAL = [ROOT / "samples/bike-care.pdf", *sorted((ROOT / "eval/docs").glob("*.md"))]

client = TestClient(app)


def test_readme_quick_trial_documents_upload_and_cite_pages():
    """The README quick trial: upload the sample docs, then find answers with their page."""
    for path in QUICK_TRIAL:
        r = client.post(
            "/documents",
            params={"collection": "demo"},
            files={"file": (path.name, path.read_bytes())},
        )
        assert r.status_code == 201, (path.name, r.text)
        assert r.json()["chunks"] > 0

    listed = client.get("/documents", params={"collection": "demo"}).json()
    assert sorted(d["filename"] for d in listed) == sorted(p.name for p in QUICK_TRIAL)

    for query, page in [("disc brake pads", 3), ("lube the chain", 1), ("road tires psi", 2)]:
        body = {"query": query, "k": 1, "mode": "keyword", "collection": "demo"}
        top = client.post("/search", json=body).json()[0]
        assert (top["filename"], top["page"]) == ("bike-care.pdf", page), query
