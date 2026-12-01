import json
import logging
import math
import secrets
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from functools import lru_cache
from pathlib import PurePath
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from citerag import __version__
from citerag.answer import (
    REFUSAL,
    build_messages,
    build_rewrite_messages,
    is_refusal,
    validate_citations,
)
from citerag.chunking import chunk_passages
from citerag.config import settings
from citerag.embeddings import Embedder, get_embedder
from citerag.llm import LLM, get_llm
from citerag.models import Document
from citerag.parsing import parse
from citerag.rerank import POOL, CrossEncoderReranker, get_reranker
from citerag.store import ChunkStore

# Accepted content types per extension; octet-stream is what many clients send for unknown types.
CONTENT_TYPES = {
    ".pdf": {"application/pdf"},
    ".txt": {"text/plain"},
    ".md": {"text/markdown", "text/x-markdown", "text/plain"},
    ".markdown": {"text/markdown", "text/x-markdown", "text/plain"},
}

app = FastAPI(
    title="citerag",
    version=__version__,
    description="Document Q&A API with grounded, cited answers.",
)


logger = logging.getLogger("citerag.access")
if not logger.handlers:  # one JSON object per line on stderr, independent of uvicorn's logging
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    logger.propagate = False


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log method, path, status and duration as JSON; echo the id and duration as headers."""
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    status = 500  # reported if the handler raises
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": ms,
                }
            )
        )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(ms)
    return response


@lru_cache
def get_store() -> ChunkStore:
    return ChunkStore()


@lru_cache
def get_cached_embedder() -> Embedder:
    return get_embedder()


@lru_cache
def get_cached_llm() -> LLM:
    return get_llm()


@lru_cache
def get_cached_reranker() -> CrossEncoderReranker | None:
    return get_reranker()


bearer = HTTPBearer(auto_error=False)


def require_api_key(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str | None:
    """Return the caller's API key; 401 unless it is in CITERAG_API_KEYS (if any are set)."""
    keys = [k.strip() for k in settings.api_keys.split(",") if k.strip()]
    if not keys:
        return None
    if credentials is None:
        raise HTTPException(401, "Missing API key", headers={"WWW-Authenticate": "Bearer"})
    token = credentials.credentials.encode()
    if not any(secrets.compare_digest(token, k.encode()) for k in keys):
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})
    return credentials.credentials


# ponytail: in-memory and per process; every worker counts on its own and idle callers are only
# dropped when they return. Move to Redis if you run several workers or see many distinct IPs.
_hits: dict[str, deque[float]] = {}
_hits_lock = threading.Lock()


def rate_limit(request: Request, key: Annotated[str | None, Depends(require_api_key)]) -> None:
    """429 once a caller (API key, or client IP without auth) exceeds CITERAG_RATE_LIMIT
    requests in the last 60 seconds."""
    limit = settings.rate_limit
    if limit <= 0:
        return
    caller = f"key:{key}" if key else f"ip:{request.client.host if request.client else '?'}"
    now = time.monotonic()
    with _hits_lock:
        hits = _hits.setdefault(caller, deque())
        while hits and hits[0] <= now - 60:
            hits.popleft()
        if len(hits) >= limit:
            retry = math.ceil(hits[0] + 60 - now)
            raise HTTPException(
                429,
                f"Rate limit exceeded: {limit} requests per minute",
                headers={"Retry-After": str(max(retry, 1))},
            )
        hits.append(now)


GUARDS = [Depends(rate_limit)]  # rate_limit runs require_api_key first


class DocumentInfo(BaseModel):
    id: str
    filename: str
    chunks: int


# 1-61 chars of letters, digits, '.', '_', '-', alphanumeric at both ends (fits Chroma's
# naming rules once the store adds its prefix).
COLLECTION_PATTERN = r"^[a-zA-Z0-9]([a-zA-Z0-9._-]{0,59}[a-zA-Z0-9])?$"
COLLECTION_HELP = "Document set to use; omit for the default collection"
CollectionQuery = Annotated[
    str | None, Query(pattern=COLLECTION_PATTERN, description=COLLECTION_HELP)
]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(5, ge=1, le=50)
    mode: Literal["vector", "keyword", "hybrid"] = Field(
        "vector",
        description="vector: cosine similarity; keyword: BM25; hybrid: both, fused by RRF",
    )
    collection: str | None = Field(None, pattern=COLLECTION_PATTERN, description=COLLECTION_HELP)


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    text: str
    score: float
    metadata: dict[str, Any]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int = Field(5, ge=1, le=50)
    collection: str | None = Field(None, pattern=COLLECTION_PATTERN, description=COLLECTION_HELP)
    history: list[Turn] = Field(
        default_factory=list,
        max_length=50,
        description="Earlier turns, oldest first; follow-ups are rewritten into standalone queries",
    )


class Citation(SearchHit):
    n: int  # the [n] marker used in the answer


class AskResponse(BaseModel):
    answer: str
    refused: bool  # true when the documents do not contain the answer
    uncited: bool = False  # true when an answer cites no valid source; treat it as unverified
    citations: list[Citation]  # only the sources the answer actually cites


def _search(
    store: ChunkStore,
    embedder: Embedder,
    query: str,
    k: int,
    collection: str | None,
    mode: str = "vector",
) -> list[SearchHit]:
    if not query.strip():
        raise HTTPException(422, "Query must not be blank")
    if mode == "keyword":
        raw = store.keyword_search(query, k, collection)
    elif mode == "hybrid":
        raw = store.hybrid_search(query, embedder.embed([query])[0], k, collection)
    else:
        raw = store.search(embedder.embed([query])[0], k, collection)
    hits = []
    for h in raw:
        meta = dict(h["metadata"])
        hits.append(
            SearchHit(
                chunk_id=h["id"],
                document_id=meta.pop("document_id"),
                filename=meta.pop("filename"),
                page=meta.pop("page", None),
                text=h["text"],
                score=h["score"],
                metadata=meta,
            )
        )
    return hits


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/documents", status_code=201, dependencies=GUARDS)
async def upload_document(
    file: UploadFile,
    store: Annotated[ChunkStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_cached_embedder)],
    collection: CollectionQuery = None,
) -> DocumentInfo:
    filename = file.filename or ""
    ext = PurePath(filename).suffix.lower()
    if ext not in CONTENT_TYPES:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Use .pdf, .md or .txt")
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in CONTENT_TYPES[ext] | {"application/octet-stream", ""}:
        raise HTTPException(415, f"Content type '{content_type}' does not match '{ext}'")

    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")

    try:
        passages = parse(filename, data)
    except ValueError as e:  # includes UnicodeDecodeError
        raise HTTPException(400, f"Could not parse file: {e}") from e
    if not passages:
        raise HTTPException(422, "No text could be extracted from the file")

    doc = Document(filename=filename)
    chunks = chunk_passages(doc, passages)
    store.upsert(chunks, embedder.embed([c.text for c in chunks]), collection)
    return DocumentInfo(id=doc.id, filename=filename, chunks=len(chunks))


@app.post("/search", dependencies=GUARDS)
def search(
    req: SearchRequest,
    store: Annotated[ChunkStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_cached_embedder)],
) -> list[SearchHit]:
    return _search(store, embedder, req.query, req.k, req.collection, req.mode)


def _finish(answer: str, hits: list[SearchHit]) -> AskResponse:
    if is_refusal(answer):
        return AskResponse(answer=answer, refused=True, citations=[])
    answer, cited = validate_citations(answer, len(hits))
    citations = [Citation(n=n, **hits[n - 1].model_dump()) for n in cited]
    return AskResponse(answer=answer, refused=False, uncited=not cited, citations=citations)


def _sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


@app.post("/ask", response_model=AskResponse, dependencies=GUARDS)
def ask(
    req: AskRequest,
    store: Annotated[ChunkStore, Depends(get_store)],
    embedder: Annotated[Embedder, Depends(get_cached_embedder)],
    llm: Annotated[LLM, Depends(get_cached_llm)],
    reranker: Annotated[CrossEncoderReranker | None, Depends(get_cached_reranker)],
    stream: bool = False,
):
    """With `?stream=true`, responds with Server-Sent Events: `token` events carrying
    `{"text": ...}` as the model writes, then one `done` event with the full AskResponse
    (cleaned answer and citations)."""
    question = req.question
    if req.history and question.strip():
        history = [t.model_dump() for t in req.history]
        # Fall back to the original question if the model returns nothing usable.
        question = llm.complete(build_rewrite_messages(question, history)).strip() or question
    if reranker is None:
        hits = _search(store, embedder, question, req.k, req.collection)
    else:
        hits = _search(store, embedder, question, req.k * POOL, req.collection)
        for hit, score in zip(hits, reranker.score(question, [h.text for h in hits]), strict=True):
            hit.score = score
        hits = sorted(hits, key=lambda h: h.score, reverse=True)[: req.k]
    messages = build_messages(question, [h.model_dump() for h in hits])
    if not stream:
        if not hits:  # nothing to ground an answer in; don't pay for an LLM call
            return AskResponse(answer=REFUSAL, refused=True, citations=[])
        return _finish(llm.complete(messages), hits)

    def events() -> Iterator[str]:
        if not hits:
            done = AskResponse(answer=REFUSAL, refused=True, citations=[])
            yield _sse("done", done.model_dump_json())
            return
        parts = []
        for token in llm.stream(messages):
            parts.append(token)
            yield _sse("token", json.dumps({"text": token}))
        yield _sse("done", _finish("".join(parts), hits).model_dump_json())

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/documents", dependencies=GUARDS)
def list_documents(
    store: Annotated[ChunkStore, Depends(get_store)], collection: CollectionQuery = None
) -> list[DocumentInfo]:
    return [DocumentInfo(**d) for d in store.documents(collection)]


@app.delete("/documents/{document_id}", status_code=204, dependencies=GUARDS)
def delete_document(
    document_id: str,
    store: Annotated[ChunkStore, Depends(get_store)],
    collection: CollectionQuery = None,
) -> None:
    if not store.delete_document(document_id, collection):
        raise HTTPException(404, "Document not found")
