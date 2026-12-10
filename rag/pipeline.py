"""End-to-end 6-stage RAG orchestrator."""

from __future__ import annotations

from typing import Any

from .config import Settings, get_settings
from .stage1_loader import load_documents
from .stage2_chunker import chunk_documents
from .stage3_embedder import Embedder
from .stage4_indexer import ChromaIndexer
from .stage5_retriever import RetrievedChunk, Retriever


class SVURagPipeline:
    """Connects Stages 1-6 (Load -> Chunk -> Embed -> Index -> Retrieve -> Generate)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = Embedder(
            model_name=self.settings.embedding_model_name,
            model_dir=self.settings.embedding_model_dir,
            allow_download=self.settings.allow_model_download,
        )
        self.indexer = ChromaIndexer(
            db_dir=self.settings.chroma_db_dir,
            collection_name=self.settings.chroma_collection_name,
        )
        self.retriever = Retriever(
            embedder=self.embedder,
            indexer=self.indexer,
            default_top_k=self.settings.top_k,
            min_similarity=self.settings.min_similarity_score,
        )
        self._generator = None

    @property
    def generator(self):
        """Lazily create the Gemini generator; retrieval never imports it."""
        if self._generator is None:
            from .stage6_generator import GeminiGenerator

            self._generator = GeminiGenerator(
                default_api_key=self.settings.gemini_api_key,
                model_name=self.settings.gemini_model,
            )
        return self._generator

    def build_index(self, reset: bool = True) -> dict[str, Any]:
        """Execute Stages 1 -> 2 -> 3 -> 4 and persist the ChromaDB index."""
        docs = load_documents(self.settings.data_dir)
        chunks = chunk_documents(
            docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = self.embedder.embed_passages([c.text for c in chunks])
        indexed_count = self.indexer.build_index(chunks, embeddings, reset=reset)
        return {
            "documents_loaded": len(docs),
            "chunks_created": len(chunks),
            "chunks_indexed": indexed_count,
            "embedding_model": self.embedder.loaded_from,
            "chroma_db_dir": str(self.settings.chroma_db_dir),
        }

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        university_type: str | None = None,
        student_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Execute Stage 5: Retrieve top-k matching chunks from persisted ChromaDB."""
        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            university_type=university_type,
            student_type=student_type,
        )

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        university_type: str | None = None,
        student_type: str | None = None,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        """Execute Stages 5 -> 6: Retrieve context and generate grounded bilingual answer."""
        from .stage6_generator import detect_language, not_found_message

        lang = detect_language(query)
        chunks = self.retrieve(
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            university_type=university_type,
            student_type=student_type,
        )

        if not chunks:
            return {
                "question": query,
                "answer": not_found_message(lang),
                "language": lang,
                "grounded": False,
                "reason": "no_relevant_chunks",
                "sources": [],
                "pipeline_stages": [
                    "1_load_docs(pre-loaded)",
                    "2_chunk(pre-chunked)",
                    "3_embed_query",
                    "4_index(chromadb_loaded)",
                    "5_retrieve(0_matches_above_threshold)",
                    "6_generate(fallback_no_match)",
                ],
            }

        gen_result = self.generator.generate(
            query=query,
            chunks=chunks,
            api_key_override=api_key_override,
        )

        sources = [
            {
                "chunk_id": c.chunk_id,
                "similarity": c.similarity,
                "college": c.metadata.get("college", ""),
                "university_type": c.metadata.get("university_type", ""),
                "student_type": c.metadata.get("student_type", ""),
                "source_file": c.metadata.get("source_file", ""),
                "text": c.text,
            }
            for c in chunks
        ]

        retrieve_stage = (
            f"5_retrieve({len(chunks)}_chunks_vector)"
            if self.embedder.available
            else f"5_retrieve({len(chunks)}_chunks_chromadb_modelfree)"
        )
        return {
            "question": query,
            "answer": gen_result["answer"],
            "language": gen_result["language"],
            "grounded": gen_result["grounded"],
            "reason": gen_result["reason"],
            "sources": sources,
            "pipeline_stages": [
                "1_load_docs(pre-loaded)",
                "2_chunk(pre-chunked)",
                "3_embed_query" if self.embedder.available else "3_embed_query(skipped_model_free_mode)",
                "4_index(chromadb_loaded)",
                retrieve_stage,
                f"6_generate({self.settings.gemini_model})",
            ],
        }
