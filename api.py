"""FastAPI REST API exposing the SVU & SVNU Bilingual RAG System."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.pipeline import SVURagPipeline

_pipeline: SVURagPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    settings = get_settings()
    _pipeline = SVURagPipeline(settings=settings)
    stats = _pipeline.indexer.get_stats()
    if stats["total_chunks"] == 0:
        # Auto-build if index directory is empty
        _pipeline.build_index(reset=False)
    yield


app = FastAPI(
    title="SVU & SVNU Admissions RAG API",
    description=(
        "Bilingual (Arabic/English) Retrieval-Augmented Generation API for South Valley University "
        "(Public - SVU) & South Valley National University (National - SVNU) admissions using "
        "ChromaDB + multilingual-e5-base + Google AI Studio (Gemini)."
    ),
    version="1.0.0",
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


class AskRequest(RetrieveRequest):
    pass


def _get_pipeline() -> SVURagPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized yet.")
    return _pipeline


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "SVU & SVNU Admissions RAG API",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "stats": "GET /stats",
            "retrieve": "POST /retrieve",
            "ask": "POST /ask",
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
        "gemini_model": pipeline.settings.gemini_model,
        "gemini_api_key_configured": pipeline.generator.is_api_key_configured(),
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


@app.post("/ask")
def ask(
    req: AskRequest,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
) -> dict[str, Any]:
    pipeline = _get_pipeline()
    try:
        return pipeline.ask(
            query=req.question,
            top_k=req.top_k,
            min_similarity=req.min_similarity,
            university_type=req.university_type,
            student_type=req.student_type,
            api_key_override=x_gemini_api_key,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc


if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run("api:app", host=settings.host, port=settings.port, reload=False)
