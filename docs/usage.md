# Usage guide

Walk-through of the citerag API with `curl` and Python. Examples use the sample documents in
`eval/docs/` and assume the API runs at `http://localhost:8000` (see the
[README](../README.md#quick-start) to start it). The interactive reference lives at
http://localhost:8000/docs.

Python examples use [httpx](https://www.python-httpx.org/) (`pip install httpx`).

```python
import httpx

client = httpx.Client(base_url="http://localhost:8000", timeout=120)
```

If `CITERAG_API_KEYS` is set, every request except `GET /health` needs a bearer token:

```bash
export AUTH="Authorization: Bearer my-secret-key"
curl -H "$AUTH" http://localhost:8000/documents
```

```python
client = httpx.Client(
    base_url="http://localhost:8000",
    headers={"Authorization": "Bearer my-secret-key"},
    timeout=120,
)
```

The `curl` examples below leave the header out; add `-H "$AUTH"` when auth is on.

## Check the service

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0"}
```

## Upload documents

Send a `.pdf`, `.md` or `.txt` file as the multipart field `file`. The response holds the
document id (needed to delete it) and the number of chunks stored.

```bash
curl -F "file=@eval/docs/solar.md" http://localhost:8000/documents
# {"id":"3f2b...","filename":"solar.md","chunks":4}
```

```python
with open("eval/docs/solar.md", "rb") as f:
    doc = client.post("/documents", files={"file": ("solar.md", f)}).raise_for_status().json()
print(doc["id"], doc["chunks"])
```

Errors: `415` for other file types, `413` above `CITERAG_MAX_UPLOAD_MB` (default 20),
`400` if the file cannot be parsed, `422` if it holds no text (for example a scanned PDF).

## Search

`/search` returns the top `k` chunks (1-50, default 5) without calling the LLM. Pick a `mode`:

- `vector` (default): cosine similarity of embeddings; finds paraphrases.
- `keyword`: BM25; only returns chunks sharing a word with the query. Good for names and codes.
- `hybrid`: both rankings fused with reciprocal rank fusion; `score` is the fused score.

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how to clean panels", "k": 3, "mode": "hybrid"}'
```

```python
hits = client.post("/search", json={"query": "how to clean panels", "k": 3, "mode": "hybrid"})
for h in hits.json():
    print(round(h["score"], 3), h["filename"], h["page"], h["text"][:80])
```

Each hit has `chunk_id`, `document_id`, `filename`, `page` (PDFs only, otherwise `null`),
`text`, `score` and any extra `metadata`.

## Ask

`/ask` retrieves the top `k` chunks and has the LLM answer from them alone, with `[n]` markers
pointing at the sources.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How should solar panels be cleaned?"}'
```

```json
{
  "answer": "Rinse them with water twice a year; avoid abrasive brushes and high-pressure washers [1].",
  "refused": false,
  "uncited": false,
  "citations": [
    {"n": 1, "filename": "solar.md", "page": null, "text": "Panels need little maintenance. ...", "score": 0.62, "...": "..."}
  ]
}
```

```python
r = client.post("/ask", json={"question": "How should solar panels be cleaned?"}).json()
if r["refused"]:
    print("Not in the documents.")
else:
    print(r["answer"])
    for c in r["citations"]:
        print(f"[{c['n']}] {c['filename']} p.{c['page']}: {c['text'][:80]}")
    if r["uncited"]:
        print("Warning: the answer cites no source; treat it as unverified.")
```

How to read the response:

- `refused` is `true` when the documents do not contain the answer; `citations` is then empty.
- `citations` lists only the sources the answer cites. Markers that point at no source are
  removed from `answer`.
- `uncited` is `true` when an answer that is not a refusal cites nothing valid.

With `CITERAG_RERANK=true` the top `4k` vector hits are reordered by a cross-encoder before
answering, and `score` becomes the cross-encoder score.

### Follow-up questions

Pass earlier turns (oldest first, up to 50) as `history`. The LLM first rewrites the new
question into a standalone one, which is used for retrieval and answering.

```python
history = []
for question in ["What does an inverter do?", "and microinverters?"]:
    r = client.post("/ask", json={"question": question, "history": history}).json()
    print(r["answer"])
    history += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": r["answer"]},
    ]
```

### Streaming

Add `?stream=true` to get Server-Sent Events: `token` events with `{"text": "..."}` as the
model writes, then one `done` event holding the full response in the same shape as above
(with the cleaned answer and citations). A question with no matching chunks sends only `done`.

```bash
curl -N -X POST "http://localhost:8000/ask?stream=true" \
  -H "Content-Type: application/json" \
  -d '{"question": "What does an inverter do?"}'
# event: token
# data: {"text": "The"}
#
# event: token
# data: {"text": " inverter"}
# ...
# event: done
# data: {"answer": "...", "refused": false, "uncited": false, "citations": [...]}
```

```python
import json

body = {"question": "What does an inverter do?"}
with client.stream("POST", "/ask", params={"stream": "true"}, json=body) as resp:
    resp.raise_for_status()
    event = None
    for line in resp.iter_lines():
        if line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            data = json.loads(line.removeprefix("data: "))
            if event == "token":
                print(data["text"], end="", flush=True)
            elif event == "done":
                print()
                for c in data["citations"]:
                    print(f"[{c['n']}] {c['filename']}")
```

## Collections

Collections keep document sets apart, for example one per project or customer. Pass
`?collection=` on the `/documents` endpoints and a `collection` field in the `/search` and
`/ask` bodies. Names are 1-61 letters, digits, `.`, `_` or `-`, starting and ending with a
letter or digit. Omit it for the default collection; an unknown collection is simply empty.

```bash
curl -F "file=@eval/docs/sourdough.md" "http://localhost:8000/documents?collection=baking"
curl "http://localhost:8000/documents?collection=baking"
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How often should I feed the starter?", "collection": "baking"}'
```

```python
with open("eval/docs/sourdough.md", "rb") as f:
    client.post("/documents", params={"collection": "baking"}, files={"file": f})
body = {"question": "How often should I feed the starter?", "collection": "baking"}
r = client.post("/ask", json=body).json()
```

## List and delete documents

```bash
curl http://localhost:8000/documents
# [{"id":"3f2b...","filename":"solar.md","chunks":4}]

curl -X DELETE http://localhost:8000/documents/3f2b...   # 204, or 404 if unknown
```

```python
for d in client.get("/documents").json():
    print(d["id"], d["filename"], d["chunks"])

client.delete(f"/documents/{doc['id']}").raise_for_status()
```

## LLM providers

The provider is chosen at startup through environment variables (in `.env` or the shell);
requests do not change it.

| Provider | Settings |
|---|---|
| OpenAI (default) | `CITERAG_LLM_PROVIDER=openai`, `OPENAI_API_KEY=sk-...` |
| Gemini | `CITERAG_LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` |
| Groq | `CITERAG_LLM_PROVIDER=groq`, `GROQ_API_KEY=...` |
| Ollama (local) | `CITERAG_LLM_PROVIDER=ollama`, optional `CITERAG_OLLAMA_URL` (default `http://localhost:11434`) |

`CITERAG_LLM_MODEL` overrides the provider's default model. Embeddings are configured
separately: OpenAI by default (needs `OPENAI_API_KEY`), or `CITERAG_EMBEDDINGS=local` for the
offline `all-MiniLM-L6-v2` model (`uv sync --extra local`). A fully offline setup:

```bash
uv sync --extra local
CITERAG_LLM_PROVIDER=ollama CITERAG_EMBEDDINGS=local uv run uvicorn citerag.main:app
```

Switching the embedding model changes vector sizes, so use a fresh `CITERAG_CHROMA_PATH` or
re-upload your documents.

## Errors and limits

| Status | When |
|---|---|
| `401` | `CITERAG_API_KEYS` is set and the key is missing or unknown |
| `404` | Deleting an unknown document |
| `413` | Upload larger than `CITERAG_MAX_UPLOAD_MB` |
| `415` | Unsupported file type or mismatched content type |
| `422` | Invalid body (blank query, `k` out of range, bad collection name) or no text in the file |
| `429` | Over `CITERAG_RATE_LIMIT` requests per minute; wait `Retry-After` seconds |

Every response carries an `X-Request-ID` header that matches the JSON access log line on the
server, which helps when reporting a problem.
