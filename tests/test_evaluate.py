import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citerag.answer import REFUSAL
from citerag.evaluate import (
    DATASET,
    ask_all,
    ingest,
    judge_all,
    judge_score,
    load_dataset,
    main,
    summary,
)
from citerag.main import app, get_cached_llm

ROOT = Path(__file__).parent.parent


class SourceOneLLM:
    """Cites source [1] for every question, refuses the unanswerable one."""

    def complete(self, messages):
        return REFUSAL if "photovoltaic" in messages[-1]["content"] else "From the docs [1]."


@pytest.fixture
def client():
    app.dependency_overrides[get_cached_llm] = SourceOneLLM
    return TestClient(app)


def test_bundled_dataset_is_valid():
    dataset = load_dataset(ROOT / DATASET)
    for rel in dataset["documents"]:
        assert (ROOT / "eval" / rel).is_file()
    names = {Path(rel).name for rel in dataset["documents"]}
    assert {q["source"] for q in dataset["questions"]} <= names | {None}


def test_load_dataset_rejects_blank_question(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"documents": [], "questions": [{"question": ""}]}))
    with pytest.raises(ValueError, match="without text"):
        load_dataset(path)


def test_runner_asks_every_question_and_scores_refusals(client):
    dataset = load_dataset(ROOT / DATASET)
    ingest(client, dataset, ROOT / "eval", "eval")
    results = ask_all(client, dataset, "eval")

    assert len(results) == len(dataset["questions"])
    unanswerable = [r for r in results if r["source"] is None]
    assert unanswerable and all(r["refused"] and r["source_hit"] for r in unanswerable)
    for r in results:
        if r["source"] is not None:
            assert not r["refused"]
            assert len(r["cited_files"]) == 1
            assert r["source_hit"] == (r["source"] in r["cited_files"])
        assert r["seconds"] >= 0
    assert summary(results).startswith(f"{len(results)} questions")


def test_ingest_is_idempotent(client):
    dataset = load_dataset(ROOT / DATASET)
    ingest(client, dataset, ROOT / "eval", "eval")
    ingest(client, dataset, ROOT / "eval", "eval")
    docs = client.get("/documents", params={"collection": "eval"}).json()
    assert sorted(d["filename"] for d in docs) == ["solar.md", "sourdough.md"]


class JudgeLLM:
    """Scores 5 for faithfulness prompts, 3 for relevance prompts; records what it was sent."""

    def __init__(self):
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        return "5" if "support" in messages[0]["content"] else "Score: 3"


def test_judge_scores_answers_and_skips_refusals(client):
    dataset = load_dataset(ROOT / DATASET)
    ingest(client, dataset, ROOT / "eval", "eval")
    results = ask_all(client, dataset, "eval")
    llm = JudgeLLM()
    judge_all(llm, results)

    for r in results:
        if r["refused"]:
            assert r["faithfulness"] is None and r["answer_relevance"] is None
        else:
            assert r["faithfulness"] == 1.0
            assert r["answer_relevance"] == 0.5
    answered = [r for r in results if not r["refused"]]
    assert len(llm.calls) == 2 * len(answered)
    assert answered[0]["passages"][0] in llm.calls[0][1]["content"]
    assert "| faithfulness | 1.00 |" in summary(results)
    assert "| answer relevance | 0.50 |" in summary(results)


def test_judge_score_unparseable_reply_is_none():
    class Rambler:
        def complete(self, messages):
            return "I cannot say"

    assert judge_score(Rambler(), "Rate it.", "x") is None


def test_summary_without_judge_has_no_table():
    results = [{"source_hit": True, "refused": False}]
    assert "Metric" not in summary(results)


def test_main_judge_flag(client, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("citerag.evaluate.httpx.Client", lambda **_: client)
    monkeypatch.setattr("citerag.llm.get_llm", JudgeLLM)
    out = tmp_path / "results.json"
    main(["--dataset", str(ROOT / DATASET), "--out", str(out), "--judge"])
    assert any(r["faithfulness"] == 1.0 for r in json.loads(out.read_text()))
    assert "| Metric | Mean (0-1) |" in capsys.readouterr().out


def test_main_writes_results_json(client, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("citerag.evaluate.httpx.Client", lambda **_: client)
    out = tmp_path / "results.json"
    main(["--dataset", str(ROOT / DATASET), "--out", str(out)])
    results = json.loads(out.read_text())
    assert len(results) == len(load_dataset(ROOT / DATASET)["questions"])
    assert "results in" in capsys.readouterr().out
