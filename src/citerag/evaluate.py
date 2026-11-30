"""Evaluation runner: upload the dataset's documents, ask every question via /ask, save JSON.

Usage: uv run python -m citerag.evaluate [--url http://localhost:8000] [--out eval/results.json]
"""

import argparse
import json
import re
import time
from pathlib import Path

import httpx  # installed with openai; TestClient is an httpx.Client too, so tests run in-process

DATASET = Path("eval/dataset.json")
COLLECTION = "eval"

FAITHFULNESS = (
    "Rate from 1 to 5 how well the sources support every claim in the answer "
    "(1 = unsupported or contradicted, 5 = fully supported)."
)
RELEVANCE = (
    "Rate from 1 to 5 how directly the answer addresses the question "
    "(1 = off topic, 5 = fully answers it)."
)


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
        passages = [c["text"] for c in resp["citations"]]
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
                "passages": passages,
            }
        )
    return results


def judge_score(llm, instruction: str, material: str) -> float | None:
    """Ask the LLM for a 1-5 rating, scaled to 0-1; None if the reply holds no 1-5 digit."""
    messages = [
        {"role": "system", "content": f"{instruction} Reply with the digit only."},
        {"role": "user", "content": material},
    ]
    match = re.search(r"[1-5]", llm.complete(messages))
    return (int(match.group()) - 1) / 4 if match else None


def judge_all(llm, results: list[dict]) -> None:
    """Add faithfulness and answer_relevance (0-1) to each result, in place.

    Refusals have nothing to ground or answer, so they score None.
    """
    for r in results:
        r["faithfulness"] = r["answer_relevance"] = None
        if r["refused"]:
            continue
        sources = "\n\n".join(r["passages"]) or "(no sources cited)"
        r["faithfulness"] = judge_score(
            llm, FAITHFULNESS, f"Sources:\n{sources}\n\nAnswer: {r['answer']}"
        )
        r["answer_relevance"] = judge_score(
            llm, RELEVANCE, f"Question: {r['question']}\n\nAnswer: {r['answer']}"
        )


def mean(results: list[dict], key: str) -> float | None:
    scores = [r[key] for r in results if r.get(key) is not None]
    return sum(scores) / len(scores) if scores else None


def summary(results: list[dict]) -> str:
    hits = sum(r["source_hit"] for r in results)
    refused = sum(r["refused"] for r in results)
    text = f"{len(results)} questions, {hits} source hits, {refused} refused"
    rows = {
        "faithfulness": mean(results, "faithfulness"),
        "answer relevance": mean(results, "answer_relevance"),
    }
    if results and "faithfulness" in results[0]:  # only after judge_all
        text += "\n\n| Metric | Mean (0-1) |\n|---|---|"
        for name, value in rows.items():
            text += f"\n| {name} | {'n/a' if value is None else f'{value:.2f}'} |"
    return text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the citerag evaluation dataset")
    parser.add_argument("--url", default="http://localhost:8000", help="citerag API base URL")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--collection", default=COLLECTION)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument(
        "--judge", action="store_true", help="score faithfulness and relevance with the LLM"
    )
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    with httpx.Client(base_url=args.url, timeout=120) as client:
        ingest(client, dataset, args.dataset.parent, args.collection)
        results = ask_all(client, dataset, args.collection, args.k)
    if args.judge:
        from citerag.llm import get_llm

        judge_all(get_llm(), results)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"{summary(results)}\n\nresults in {args.out}")


if __name__ == "__main__":
    main()
