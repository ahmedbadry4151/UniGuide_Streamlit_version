# SVU & SVNU Admissions Retrieval API

Bilingual (Arabic/English) retrieval API for admissions information at **South Valley University (SVU - الحكومية)** and **South Valley National University (SVNU - الأهلية)**, including the Study in Egypt international tracks.

The API performs **retrieval only**: it returns the most relevant admission chunks for a question, with similarity scores and metadata filters. It does **not** call any LLM and needs **no API key**.

## Pipeline

1. **Load** (`rag/stage1_loader.py`): read the SVU/SVNU/Study-in-Egypt JSON documents from `data/`.
2. **Chunk** (`rag/stage2_chunker.py`): split text while keeping college, university type and student type metadata.
3. **Embed** (`rag/stage3_embedder.py`): optional local `intfloat/multilingual-e5-base`. When the model is absent (default), the service runs model-free on the persisted ChromaDB chunks.
4. **Index** (`rag/stage4_indexer.py`): persist vectors in **ChromaDB** (`chroma_db/`).
5. **Retrieve** (`rag/stage5_retriever.py`): top-k search with a similarity threshold and metadata filters.
6. **Generate** (`rag/stage6_generator.py`): optional Gemini answer generation. **Not exposed by this API.**

## Layout

```
app.py                Vercel / ASGI FastAPI entrypoint (exports api.app)
api.py                FastAPI application (/health, /stats, /retrieve)
rag/                  Six-stage RAG library (with read-only SQLite fallback)
data/                 SVU / SVNU / Study-in-Egypt JSON datasets (EN + AR)
chroma_db/            Persisted ChromaDB index (shipped, no rebuild needed)
test_api.py           Endpoint tests (pytest + FastAPI TestClient)
test_ui/              Streamlit UI + test_ui/requirements.txt
build_index.py        Rebuild the ChromaDB index from data/
cli_test.py           CLI sanity check for retrieval (and optional generation)
verify_api.py         Live-server smoke test
start_server.bat/sh   Local launchers
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
cp .env.example .env           # optional: edit paths / thresholds
```

The heavy embedding model is optional: `pip install -r requirements-full.txt` only if you want local vector embeddings.

## Run

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Windows: `start_server.bat`. Interactive docs: <http://localhost:8000/docs>.

## Endpoints

### `GET /health`
```json
{"status": "ok", "indexed_chunks": 198, "embedding_model": "none (using persisted ChromaDB chunks without local embedding model)"}
```

### `GET /stats`
Collection name, total chunks and the indexed colleges.

### `POST /retrieve`
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"question": "ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟", "top_k": 3}'
```

Request body:

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | yes | Arabic or English |
| `top_k` | int 1–20 | no | default `TOP_K` (6) |
| `min_similarity` | float 0–1 | no | default `MIN_SIMILARITY_SCORE` (0.69) |
| `university_type` | string | no | `National`, `Public`, `Public / National` |
| `student_type` | string | no | `Regular`, `International` |

Response:
```json
{
  "question": "...",
  "count": 2,
  "chunks": [
    {
      "chunk_id": "...",
      "similarity": 0.9999,
      "metadata": {"college": "...", "university_type": "National", "student_type": "International", "source_file": "..."},
      "text": "..."
    }
  ]
}
```

Python client:
```python
import requests

resp = requests.post(
    "http://localhost:8000/retrieve",
    json={"question": "How do I apply to Faculty of Engineering (SVU) as a regular student?", "top_k": 3},
)
for chunk in resp.json()["chunks"]:
    print(chunk["similarity"], chunk["metadata"]["college"], chunk["text"][:120])
```

## Tests

```bash
pytest test_api.py -v
```

The tests start the app in-process with FastAPI's `TestClient` (no server, no API key) and cover health, stats, retrieval, filters, validation and the absence of any Gemini dependency at startup.

## Configuration

See `.env.example`: embedding model, ChromaDB path/collection, chunking, `TOP_K`, `MIN_SIMILARITY_SCORE`, host and port.

## Vercel deployment (FastAPI public endpoint)

`app.py` exposes the FastAPI `app` for Vercel's Zero-Config Python/FastAPI runtime, and `rag/stage4_indexer.py` automatically reads `chroma_db/chroma.sqlite3` in read-only SQLite mode when `chromadb` is absent or the filesystem is read-only (keeping the serverless bundle lightweight).

1. Import this repository in [Vercel](https://vercel.com/new) (branch `main`, Root Directory `.`).
2. Deploy — Vercel detects `app.py` + `requirements.txt` automatically and gives you a public URL like `https://<your-app>.vercel.app`.
3. Share these endpoints with the frontend team:
   - `POST https://<your-app>.vercel.app/retrieve`
   - `GET https://<your-app>.vercel.app/health`
   - `GET https://<your-app>.vercel.app/docs`

## Streamlit Cloud deployment

The Streamlit UI lives at `test_ui/streamlit_app.py` (with its dependencies in `test_ui/requirements.txt`) and can either call your deployed Vercel FastAPI endpoint or run in-process:

1. Push this branch to GitHub.
2. In <https://share.streamlit.io> choose **New app** → repo → branch `main` → main file `test_ui/streamlit_app.py`.
3. In **App settings → Secrets**, set your Vercel API URL so the UI uses the live FastAPI server instead of `http://127.0.0.1:8000`:
   ```toml
   API_BASE_URL = "https://<your-app>.vercel.app"
   ```
   (Leave `API_BASE_URL` unset to run retrieval in-process.)
