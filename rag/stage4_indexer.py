"""Stage 4: Index — Persist and load chunk vectors in ChromaDB (with read-only SQLite fallback)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .stage2_chunker import TextChunk


def _matches_where(meta: dict[str, Any], where: dict[str, Any] | None) -> bool:
    """Evaluate a Chroma-style metadata filter against a metadata dict."""
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and":
            if not all(_matches_where(meta, clause) for clause in condition):
                return False
        elif key == "$or":
            if not any(_matches_where(meta, clause) for clause in condition):
                return False
        elif isinstance(condition, dict):
            val = meta.get(key)
            for op, target in condition.items():
                if op == "$in" and val not in target:
                    return False
                elif op == "$nin" and val in target:
                    return False
                elif op == "$eq" and val != target:
                    return False
                elif op == "$ne" and val == target:
                    return False
        else:
            if meta.get(key) != condition:
                return False
    return True


class _SQLiteCollection:
    """Read-only Collection adapter reading persisted Chroma SQLite without chromadb installed."""

    def __init__(self, sqlite_path: Path, collection_name: str) -> None:
        self.sqlite_path = sqlite_path
        self.collection_name = collection_name
        self._rows: list[tuple[str, str, dict[str, Any]]] = self._load_rows()

    def _load_rows(self) -> list[tuple[str, str, dict[str, Any]]]:
        uri = f"{self.sqlite_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            col_row = conn.execute(
                "SELECT id FROM collections WHERE name = ?",
                (self.collection_name,),
            ).fetchone()
            if not col_row:
                return []
            collection_id = col_row[0]

            emb_rows = conn.execute(
                "SELECT DISTINCT e.id, e.embedding_id "
                "FROM embeddings e "
                "JOIN segments s ON e.segment_id = s.id "
                "WHERE s.collection = ? "
                "ORDER BY e.id",
                (collection_id,),
            ).fetchall()
            if not emb_rows:
                return []

            meta_by_id: dict[int, dict[str, Any]] = {}
            doc_by_id: dict[int, str] = {}
            for row_id, key, s_val, i_val, f_val, b_val in conn.execute(
                "SELECT id, key, string_value, int_value, float_value, bool_value "
                "FROM embedding_metadata"
            ):
                if key == "chroma:document":
                    doc_by_id[row_id] = s_val or ""
                    continue
                if s_val is not None:
                    val: Any = s_val
                elif i_val is not None:
                    val = i_val
                elif f_val is not None:
                    val = f_val
                elif b_val is not None:
                    val = bool(b_val)
                else:
                    continue
                meta_by_id.setdefault(row_id, {})[key] = val

            return [
                (emb_id, doc_by_id.get(row_id, ""), meta_by_id.get(row_id, {}))
                for row_id, emb_id in emb_rows
            ]
        finally:
            conn.close()

    def count(self) -> int:
        return len(self._rows)

    def get(
        self,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for emb_id, doc, meta in self._rows:
            if _matches_where(meta, where):
                ids.append(emb_id)
                documents.append(doc)
                metadatas.append(dict(meta))
        return {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }

    def query(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(
            "Vector query requires chromadb and a local embedding model."
        )


class ChromaIndexer:
    """Manages persistent ChromaDB storage with automatic read-only SQLite fallback."""

    def __init__(self, db_dir: Path, collection_name: str = "svu_admissions") -> None:
        self.db_dir = db_dir
        self.collection_name = collection_name
        self.client: Any = None
        self._readonly_collection: _SQLiteCollection | None = None
        self.backend = "chromadb"

        sqlite_path = self.db_dir / "chroma.sqlite3"
        try:
            import chromadb

            self.db_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.db_dir))
        except Exception as exc:
            if sqlite_path.exists():
                self._readonly_collection = _SQLiteCollection(
                    sqlite_path=sqlite_path,
                    collection_name=self.collection_name,
                )
                self.backend = "sqlite-readonly"
            else:
                raise RuntimeError(
                    f"Cannot initialize ChromaDB at {self.db_dir} and no chroma.sqlite3 found: {exc}"
                ) from exc

    def get_collection(self) -> Any:
        if self._readonly_collection is not None:
            return self._readonly_collection
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        reset: bool = True,
    ) -> int:
        if self._readonly_collection is not None or self.client is None:
            raise RuntimeError(
                "Index building requires writable storage and chromadb installed."
            )
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")

        if reset:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        collection = self.get_collection()
        collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )
        return collection.count()

    def get_stats(self) -> dict[str, Any]:
        collection = self.get_collection()
        count = collection.count()
        if count == 0:
            return {
                "collection_name": self.collection_name,
                "total_chunks": 0,
                "colleges": [],
                "university_types": [],
                "student_types": [],
                "source_files": [],
            }

        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        colleges = sorted({m.get("college", "") for m in metadatas if m.get("college")})
        univ_types = sorted({m.get("university_type", "") for m in metadatas if m.get("university_type")})
        student_types = sorted({m.get("student_type", "") for m in metadatas if m.get("student_type")})
        sources = sorted({m.get("source_file", "") for m in metadatas if m.get("source_file")})

        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "unique_colleges": len(colleges),
            "colleges": colleges,
            "university_types": univ_types,
            "student_types": student_types,
            "source_files": sources,
        }
