"""FastAPI REST API exposing the SVU & SVNU Bilingual RAG retrieval system."""

from __future__ import annotations

from contextlib import asynccontextmanager
import threading
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.pipeline import SVURagPipeline

_pipeline: SVURagPipeline | None = None
_pipeline_lock = threading.Lock()


def _init_pipeline() -> SVURagPipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                settings = get_settings()
                pipeline = SVURagPipeline(settings=settings)
                stats = pipeline.indexer.get_stats()
                if stats["total_chunks"] == 0:
                    # Auto-build if index directory is empty
                    pipeline.build_index(reset=False)
                _pipeline = pipeline
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_pipeline()
    yield


app = FastAPI(
    title="SVU & SVNU Admissions Retrieval API",
    description=(
        "Bilingual (Arabic/English) retrieval API for South Valley University (Public - SVU) & "
        "South Valley National University (National - SVNU) admissions using ChromaDB + "
        "multilingual-e5-base. Returns the most relevant admission chunks for a question."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

# Enable CORS so any external frontend, mobile app, or tool can call this endpoint from anywhere
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User query in Arabic or English")
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    university_type: str | None = Field(
        default=None,
        description="Optional filter: 'National', 'Public', or 'Public / National'",
    )
    student_type: str | None = Field(
        default=None,
        description="Optional filter: 'Regular' or 'International'",
    )


def _get_pipeline() -> SVURagPipeline:
    return _init_pipeline()


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "SVU & SVNU Admissions Retrieval API",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "stats": "GET /stats",
            "retrieve": "POST /retrieve",
        },
    }


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = _get_pipeline()
    stats = pipeline.indexer.get_stats()
    return {
        "status": "ok",
        "indexed_chunks": stats["total_chunks"],
        "embedding_model": pipeline.embedder.loaded_from,
    }


@app.get("/stats")
def stats() -> dict[str, Any]:
    return _get_pipeline().indexer.get_stats()


@app.post("/retrieve")
def retrieve(req: RetrieveRequest) -> dict[str, Any]:
    pipeline = _get_pipeline()
    chunks = pipeline.retrieve(
        query=req.question,
        top_k=req.top_k,
        min_similarity=req.min_similarity,
        university_type=req.university_type,
        student_type=req.student_type,
    )
    return {
        "question": req.question,
        "count": len(chunks),
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "similarity": c.similarity,
                "metadata": c.metadata,
                "text": c.text,
            }
            for c in chunks
        ],
    }


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run("api:app", host=settings.host, port=settings.port, reload=False)
