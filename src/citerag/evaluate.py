"""Evaluation runner: upload the dataset's documents, ask every question via /ask, save JSON.

Usage: uv run python -m citerag.evaluate [--url http://localhost:8000] [--out eval/results.json]
"""

import argparse
import json
import time
from pathlib import Path

import httpx  # installed with openai; TestClient is an httpx.Client too, so tests run in-process

DATASET = Path("eval/dataset.json")
COLLECTION = "eval"


def load_dataset(path: Path) -> dict:
    data = json.loads(path.read_text())
    for q in data["questions"]:
        if not q.get("question"):
            raise ValueError(f"Question without text in {path}: {q}")
    return data


def ingest(client: httpx.Client, dataset: dict, base: Path, collection: str) -> None:
    """Empty the collection, then upload the dataset's documents, so reruns start clean."""
    params = {"collection": collection}
    for doc in client.get("/documents", params=params).raise_for_status().json():
        client.delete(f"/documents/{doc['id']}", params=params).raise_for_status()
    for rel in dataset["documents"]:
        path = base / rel
        files = {"file": (path.name, path.read_bytes(), "application/octet-stream")}
        client.post("/documents", params=params, files=files).raise_for_status()


def ask_all(client: httpx.Client, dataset: dict, collection: str, k: int = 5) -> list[dict]:
    results = []
    for q in dataset["questions"]:
        start = time.perf_counter()
        body = {"question": q["question"], "k": k, "collection": collection}
        resp = client.post("/ask", json=body).raise_for_status().json()
        cited = sorted({c["filename"] for c in resp["citations"]})
        source = q.get("source")
        results.append(
            {
                "question": q["question"],
                "expected": q.get("expected"),
                "source": source,
                "answer": resp["answer"],
                "refused": resp["refused"],
                "cited_files": cited,
                # Unanswerable questions (no source) pass by refusing; others by citing the source.
                "source_hit": resp["refused"] if source is None else source in cited,
                "seconds": round(time.perf_counter() - start, 3),
            }
        )
    return results


def summary(results: list[dict]) -> str:
    hits = sum(r["source_hit"] for r in results)
    refused = sum(r["refused"] for r in results)
    return f"{len(results)} questions, {hits} source hits, {refused} refused"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the citerag evaluation dataset")
    parser.add_argument("--url", default="http://localhost:8000", help="citerag API base URL")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    with httpx.Client(base_url=args.url, timeout=120) as client:
        ingest(client, dataset, args.dataset.parent, args.collection)
        results = ask_all(client, dataset, args.collection, args.k)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"{summary(results)}; results in {args.out}")


if __name__ == "__main__":
    main()
