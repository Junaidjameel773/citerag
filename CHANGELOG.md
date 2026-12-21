# Changelog

All notable changes to citerag are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-21

v1.0 "Ship it" (milestone v0.4): deploy, secure and document the API.

### Added

- Dockerfile and `docker-compose.yml`: one-command deploy, Chroma data in a named volume, healthcheck on `/health` (#58).
- Optional API key authentication via `CITERAG_API_KEYS` (`Authorization: Bearer <key>`); `/health` stays open (#59).
- Per-key rate limiting via `CITERAG_RATE_LIMIT` (requests per minute, per client IP when auth is off); `429` with `Retry-After` (#60).
- Docker image published to `ghcr.io/junaidjameel773/citerag` on every GitHub release (#61).
- [Usage guide](docs/usage.md) with `curl` and Python examples (#62).
- Sample documents (`samples/bike-care.pdf`) and a quick-trial section in the README (#63).
- Demo GIF in the README, recorded from a real session (#31).

## [0.3.0] - 2026-11-30

v0.3 "Quality": better retrieval and a way to measure answers.

### Added

- BM25 keyword search: `/search` with `"mode": "keyword"` (#51).
- Hybrid search fusing vector and BM25 rankings with reciprocal rank fusion, weights via `CITERAG_HYBRID_*_WEIGHT` (#52).
- Optional cross-encoder reranking of `/ask` sources via `CITERAG_RERANK` (#53).
- Follow-up questions: `/ask` takes a chat `history` and rewrites the question into a standalone query (#54).
- Evaluation dataset over `eval/docs/` and runner, `python -m citerag.evaluate` (#55).
- LLM-judged faithfulness and answer relevance scores with `--judge` (#56).
- Structured JSON request logs, plus `X-Request-ID` and `X-Process-Time-Ms` response headers (#57).

## [0.2.0] - 2026-11-26

v0.2 "Retrieval & answers": search the documents and answer from them.

### Added

- `POST /search` vector similarity search (#42).
- LLM providers: OpenAI (#43), Gemini (#44), Groq (#45) and Ollama for local models (#46), chosen via `CITERAG_LLM_PROVIDER`.
- `POST /ask`: grounded answers with inline `[n]` citations mapped to source passages, and `refused` when the documents lack the answer (#47).
- Citation validation: markers pointing at no source are removed, `uncited` flags answers that cite nothing valid (#48).
- Streaming answers with Server-Sent Events via `/ask?stream=true` (#49).
- Collections to keep document sets apart (#50).

## [0.1.0] - 2026-11-26

v0.1 "Core ingestion": get documents in and stored.

### Added

- FastAPI app with `GET /health`, CI and README.
- Document and chunk models (#33).
- Text and Markdown parsing with line and section metadata (#34).
- PDF parsing per page with pypdf, keeping page numbers (#35).
- Sentence-aware recursive chunker with overlap and page/section metadata (#36).
- `POST /documents` upload with size and content-type validation (#37).
- Batched OpenAI embeddings with rate-limit retries (#38), or local `all-MiniLM-L6-v2` embeddings via `CITERAG_EMBEDDINGS=local` (#39).
- ChromaDB persistence of chunks, embeddings and metadata (#40).
- `GET /documents` and `DELETE /documents/{id}` (#41).
