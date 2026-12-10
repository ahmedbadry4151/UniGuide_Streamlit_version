"""Endpoint tests for the SVU & SVNU retrieval API.

Runs entirely in-process with FastAPI's TestClient: no server, no API key, no Gemini.
    pytest test_api.py -v
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# --- Service metadata ----------------------------------------------------


def test_root_lists_only_retrieval_endpoints(client):
    response = client.get("/")
    assert response.status_code == 200
    endpoints = response.json()["endpoints"]
    assert set(endpoints) == {"health", "stats", "retrieve"}


def test_ask_endpoint_is_not_exposed(client):
    response = client.post("/ask", json={"question": "أي سؤال"})
    assert response.status_code == 404


# --- Health & stats ------------------------------------------------------


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 0
    assert "embedding_model" in body


def test_stats(client):
    response = client.get("/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["total_chunks"] > 0
    assert body["collection_name"]
    assert body["colleges"]


# --- Retrieval -----------------------------------------------------------


def test_retrieve_returns_chunks(client):
    response = client.post(
        "/retrieve",
        json={"question": "كيف يقدم الطالب المصري في كلية الهندسة؟", "top_k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["question"]
    assert 0 < body["count"] <= 2
    chunk = body["chunks"][0]
    assert {"chunk_id", "similarity", "metadata", "text"} <= set(chunk)
    assert 0.0 <= chunk["similarity"] <= 1.0
    assert chunk["text"]


def test_retrieve_applies_metadata_filters(client):
    response = client.post(
        "/retrieve",
        json={
            "question": "ازاي اقدم في كلية الطب الأهلية كطالب وافد",
            "top_k": 5,
            "min_similarity": 0.0,
            "university_type": "National",
            "student_type": "International",
        },
    )
    assert response.status_code == 200
    chunks = response.json()["chunks"]
    assert chunks
    for chunk in chunks:
        assert chunk["metadata"]["university_type"] in ("National", "أهلية")
        assert chunk["metadata"]["student_type"] in ("International", "وافد / أجنبي")


def test_retrieve_out_of_scope_returns_empty(client):
    response = client.post("/retrieve", json={"question": "ما هي عاصمة فرنسا؟"})
    assert response.status_code == 200
    assert response.json()["count"] == 0


# --- Validation ----------------------------------------------------------


def test_retrieve_rejects_empty_question(client):
    response = client.post("/retrieve", json={"question": ""})
    assert response.status_code == 422


def test_retrieve_rejects_top_k_out_of_range(client):
    response = client.post("/retrieve", json={"question": "سؤال", "top_k": 99})
    assert response.status_code == 422


def test_retrieve_rejects_invalid_min_similarity(client):
    response = client.post("/retrieve", json={"question": "سؤال", "min_similarity": 2.5})
    assert response.status_code == 422


# --- No Gemini in the endpoint's import graph -----------------------------


def test_api_imports_without_gemini():
    code = "import sys; import api; print('google.genai' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "api.py must not import Gemini at startup"


# --- Vercel / read-only SQLite fallback ----------------------------------


def test_vercel_entrypoint_exports_app():
    from app import app as vercel_app

    assert vercel_app is app


def test_lazy_pipeline_init_without_lifespan():
    import api

    original = api._pipeline
    api._pipeline = None
    try:
        # Call without TestClient context manager so lifespan is not invoked
        no_lifespan_client = TestClient(app)
        response = no_lifespan_client.get("/health")
        assert response.status_code == 200
        assert response.json()["indexed_chunks"] > 0
    finally:
        api._pipeline = original


def test_sqlite_readonly_fallback_without_chromadb():
    """Simulate Vercel environment where chromadb is not installed."""
    code = (
        "import sys; sys.modules['chromadb'] = None; "
        "from fastapi.testclient import TestClient; "
        "from app import app; "
        "c = TestClient(app); "
        "h = c.get('/health').json(); "
        "r = c.post('/retrieve', json={'question': 'ازاي اقدم في كلية الطب الأهلية كطالب وافد', "
        "'university_type': 'National', 'student_type': 'International', 'top_k': 3, 'min_similarity': 0.0}).json(); "
        "print(h['indexed_chunks'], r['count'], r['chunks'][0]['metadata']['university_type'], r['chunks'][0]['metadata']['student_type'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    parts = result.stdout.strip().split()
    assert int(parts[0]) == 198
    assert int(parts[1]) > 0


def test_cors_allows_external_frontend(client):
    response = client.options(
        "/retrieve",
        headers={
            "Origin": "https://frontend-example.vercel.app",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code in (200, 204)
    assert "access-control-allow-origin" in response.headers
