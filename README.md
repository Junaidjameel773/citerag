<div align="center">

# citerag

**Ask questions over your documents. Get answers with exact citations.**

[![CI](https://github.com/Junaidjameel773/citerag/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaidjameel773/citerag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3670A0?logo=python&logoColor=ffdd54)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Version](https://img.shields.io/badge/version-1.0.0-blue)

</div>

---

citerag is a self-hostable REST API for retrieval-augmented generation (RAG) over PDFs, Markdown and text files. Every answer is grounded in your documents and returns the source file, page and passage it came from, so you can verify instead of trust.

## Demo

![citerag demo: upload a PDF, ask a question, get an answer with a page citation, and a refusal for an out-of-scope question](docs/demo.gif)

A real session against a running citerag API (OpenAI provider) with `samples/bike-care.pdf`: the answer cites page 3, and a question the document does not cover is refused instead of guessed.

## Features

| | Status |
|---|---|
| Upload PDF, Markdown and TXT files | Done |
| Smart chunking with page-level metadata | Done |
| Hybrid search (vector + BM25) with reranking | Done |
| Answers with inline citations `[1]` mapped to source passages | Done |
| Pluggable LLMs: OpenAI, Gemini, Groq, Ollama (local) | Done |
| Streaming responses (SSE) | Done |
| Collections to separate document sets | Done |
| Follow-up questions rewritten from chat history | Done |
| Evaluation dataset and runner | Done |
| Evaluation metrics (faithfulness, answer relevance) | Done |
| Docker image and one-command deploy | Done |
| Optional API key authentication | Done |
| Per-key rate limiting | Done |
| Docker image published to GHCR on release | Done |
| [Usage guide](docs/usage.md) with curl and Python examples | Done |
| [Sample documents](#try-it-with-sample-documents) for a quick trial | Done |
| [Demo GIF](#demo) | Done |

Progress is tracked in [milestones](https://github.com/Junaidjameel773/citerag/milestones); shipped changes are listed in the [changelog](CHANGELOG.md).

## Architecture

```mermaid
flowchart LR
    U[Client] -->|upload| API[FastAPI]
    API --> P[Parser<br/>PDF / MD / TXT]
    P --> C[Chunker]
    C --> E[Embedder]
    E --> V[(ChromaDB)]
    U -->|ask| API
    API --> R[Retriever<br/>vector + BM25]
    R --> V
    R --> RR[Reranker]
    RR --> L[LLM<br/>OpenAI / Gemini / Groq / Ollama]
    L -->|answer + citations| U
```

## Quick start

```bash
git clone https://github.com/Junaidjameel773/citerag.git
cd citerag
cp .env.example .env        # add your API key
uv sync
uv run uvicorn citerag.main:app --reload
```

Open http://localhost:8000/docs for the interactive API, or follow the [usage guide](docs/usage.md) for `curl` and Python examples covering upload, ask, streaming, collections and providers.

### Try it with sample documents

The repo ships small documents to try citerag on: `samples/bike-care.pdf` (a 3-page bike maintenance handbook, so citations carry page numbers) and the two Markdown files in `eval/docs/`. With the API running:

```bash
for f in samples/bike-care.pdf eval/docs/*.md; do
  curl -F "file=@$f" "http://localhost:8000/documents?collection=demo"; echo
done

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "When should disc brake pads be replaced?", "collection": "demo"}'
```

The answer cites `bike-care.pdf`, page 3. Other questions to try: "How often should I lube the chain?", "What pressure for 25 mm road tires?", "How often should a sourdough starter in the fridge be fed?", and one the documents cannot answer, such as "Who invented the bicycle?", which comes back with `refused: true`.

### Docker

```bash
cp .env.example .env        # add your API key
docker compose up -d
```

The API listens on port 8000. The Chroma store lives in the `chroma` named volume, so documents survive restarts, and the container healthcheck polls `/health`.

Each GitHub release also publishes a prebuilt image to GHCR, tagged with the version (`1.0.0`, `1.0`) and `latest` (prereleases do not move `latest`):

```bash
docker run -p 8000:8000 --env-file .env -v citerag-data:/data ghcr.io/junaidjameel773/citerag:latest
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `CITERAG_LLM_PROVIDER` | `openai` | `openai`, `gemini`, `groq` or `ollama` |
| `CITERAG_LLM_MODEL` | provider default | Chat model; defaults to `gpt-4o-mini` (OpenAI), `gemini-2.5-flash` (Gemini), `llama-3.3-70b-versatile` (Groq), `llama3.2` (Ollama) |
| `CITERAG_OLLAMA_URL` | `http://localhost:11434` | Ollama server for the `ollama` provider |
| `CITERAG_CHROMA_PATH` | `./data/chroma` | Where the vector store is persisted |
| `CITERAG_MAX_UPLOAD_MB` | `20` | Maximum upload size in MB |
| `CITERAG_EMBEDDINGS` | `openai` | `openai`, or `local` for offline `all-MiniLM-L6-v2` (needs `uv sync --extra local`) |
| `CITERAG_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `CITERAG_EMBEDDING_RETRIES` | `5` | Retries (with backoff) on rate limits and server errors |
| `CITERAG_HYBRID_VECTOR_WEIGHT` | `1.0` | Weight of the vector ranking in `hybrid` search |
| `CITERAG_HYBRID_KEYWORD_WEIGHT` | `1.0` | Weight of the BM25 ranking in `hybrid` search |
| `CITERAG_RERANK` | `false` | `true` to rerank `/ask` sources with a cross-encoder (needs `uv sync --extra local`) |
| `CITERAG_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used when reranking |
| `CITERAG_API_KEYS` | | Comma-separated API keys; when set, every endpoint except `/health` requires `Authorization: Bearer <key>` |
| `CITERAG_RATE_LIMIT` | `0` | Requests per minute per API key (per client IP when auth is off); `0` disables |
| `OPENAI_API_KEY` | | Required for the OpenAI provider |
| `GEMINI_API_KEY` | | Required for the Gemini provider |
| `GROQ_API_KEY` | | Required for the Groq provider |

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status and version |
| `POST` | `/documents` | Upload a `.pdf`, `.md` or `.txt` file (multipart field `file`); returns document id and chunk count |
| `POST` | `/search` | Top-k search: `{"query": "...", "k": 5, "mode": "vector"}` (`k` 1-50; `mode` `vector` for cosine similarity, `keyword` for BM25, which only returns chunks sharing a query term, or `hybrid` to fuse both with reciprocal rank fusion, where `score` is the fused RRF score); returns chunks with `score`, `document_id`, `filename`, `page` and `metadata` |
| `POST` | `/ask` | Grounded answer: `{"question": "...", "k": 5}`; returns `answer` with inline `[n]` markers, `refused` (true when the documents lack the answer), `uncited` (true when the answer cites no valid source) and `citations` for the cited sources only (`n`, `filename`, `page`, passage `text`, ...). Markers pointing at no source are removed. With `CITERAG_RERANK=true`, the top `4k` vector hits are reordered by a cross-encoder and the best `k` are used, with `score` set to the cross-encoder score. With `?stream=true`, responds with Server-Sent Events: `token` events (`{"text": "..."}`) then one `done` event holding the full response. Optional `history` (up to 50 `{"role": "user" \| "assistant", "content": "..."}` turns, oldest first) makes follow-ups like "and dogs?" work: the LLM first rewrites the question into a standalone query, which is used for retrieval and answering |
| `GET` | `/documents` | List stored documents with their chunk counts |
| `DELETE` | `/documents/{id}` | Delete a document and its vectors (`404` if unknown) |

**Collections:** every endpoint except `/health` takes an optional collection to keep document sets apart: a `collection` field in the `/search` and `/ask` JSON body, a `?collection=` query parameter on the `/documents` endpoints. Names are 1-61 letters, digits, `.`, `_` or `-`, starting and ending with a letter or digit. Omit it to use the default collection; an unknown collection is simply empty.

**Authentication:** off by default. Set `CITERAG_API_KEYS` and send `Authorization: Bearer <key>` on every request except `GET /health`; a missing or unknown key gets `401`. The `/docs` page has an **Authorize** button for this.

**Rate limiting:** off by default. With `CITERAG_RATE_LIMIT=N`, each API key (or client IP when auth is off) may make `N` requests in any 60-second window to every endpoint except `GET /health`. Further requests get `429` with a `Retry-After` header in seconds; rejected requests do not count. Counters live in memory, so each worker process limits on its own.

**Logging:** every request writes one JSON line to stderr (`request_id`, `method`, `path`, `status`, `duration_ms`), and every response carries `X-Request-ID` and `X-Process-Time-Ms` headers.

More endpoints land as milestones complete.

## Evaluation

`eval/dataset.json` holds a small QA set over the sample documents in `eval/docs/`, including one question the documents cannot answer. With the API running:

```bash
uv run python -m citerag.evaluate --url http://localhost:8000 --out eval/results.json
```

The runner empties and refills the `eval` collection, sends every question to `/ask`, and writes one JSON record per question (`answer`, `refused`, `cited_files`, `source_hit`, `seconds`). `source_hit` is true when the answer cites the expected file, or, for the unanswerable question, when it refuses.

Add `--judge` to also score each non-refused answer with the configured LLM (same `CITERAG_LLM_*` settings as the API): `faithfulness` (are the claims supported by the cited passages) and `answer_relevance` (does it address the question), each 0-1. Refusals score `null`. The runner prints the means as a table.

## Development

```bash
uv sync
uv run pytest            # tests
uv run ruff check .      # lint
uv run ruff format .     # format
```

## Roadmap

- **v0.1 Core ingestion:** parsing, chunking, embeddings, vector store
- **v0.2 Retrieval & answers:** search, citations, LLM providers, streaming
- **v0.3 Quality:** hybrid search, reranking, evaluation suite
- **v0.4 Ship it:** Docker, auth, rate limiting, docs, released as **v1.0.0**

## License

[MIT](LICENSE)
