from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from config import get_settings
from models import Chunk, SearchResult
from retrieval.embedder import CachedEmbedder
from utils.helpers import ensure_parent_dir, read_json
from utils.text_processing import cosine_similarity


class VectorStore:
    def __init__(self, embedder: CachedEmbedder | None = None) -> None:
        self.settings = get_settings()
        self.embedder = embedder or CachedEmbedder()
        self.index_path = Path(self.settings.vector_index_path)
        self.db_path = Path(self.settings.vector_store_db_path)
        ensure_parent_dir(self.db_path)
        self._initialize()
        self._migrate_from_json_if_needed()

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        embeddings = self.embedder.embed([chunk.content for chunk in chunks]) if chunks else []
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO vector_entries (
                    chunk_id,
                    chunk_payload,
                    embedding_payload,
                    company_name,
                    fiscal_period,
                    source_file,
                    chunk_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    chunk_payload=excluded.chunk_payload,
                    embedding_payload=excluded.embedding_payload,
                    company_name=excluded.company_name,
                    fiscal_period=excluded.fiscal_period,
                    source_file=excluded.source_file,
                    chunk_type=excluded.chunk_type
                """,
                [
                    (
                        chunk.chunk_id,
                        json.dumps(chunk.to_dict(), ensure_ascii=False),
                        json.dumps(embedding),
                        chunk.metadata.company_name,
                        chunk.metadata.fiscal_period,
                        chunk.metadata.source_file,
                        chunk.metadata.chunk_type,
                    )
                    for chunk, embedding in zip(chunks, embeddings)
                ],
            )
            conn.commit()

    def query(
        self,
        query_text: str,
        n_results: int = 20,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        query_embedding = self.embedder.embed_query(query_text)
        candidates: list[SearchResult] = []
        for chunk, embedding in self._iter_entries(filters=filters):
            score = cosine_similarity(query_embedding, embedding)
            candidates.append(SearchResult(chunk=chunk, score=score, source="vector"))
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[:n_results]

    def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._iter_entries(filters=None)]

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_entries (
                    chunk_id TEXT PRIMARY KEY,
                    chunk_payload TEXT NOT NULL,
                    embedding_payload TEXT NOT NULL,
                    company_name TEXT,
                    fiscal_period TEXT,
                    source_file TEXT NOT NULL,
                    chunk_type TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _iter_entries(self, filters: dict | None) -> list[tuple[Chunk, list[float]]]:
        query = """
            SELECT chunk_payload, embedding_payload
            FROM vector_entries
        """
        clauses: list[str] = []
        params: list[str] = []
        if filters:
            for key, value in filters.items():
                if value in (None, "", [], ()):
                    continue
                if key not in {"company_name", "fiscal_period", "source_file", "chunk_type"}:
                    continue
                clauses.append(f"{key} = ?")
                params.append(str(value))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        entries: list[tuple[Chunk, list[float]]] = []
        for chunk_payload, embedding_payload in rows:
            chunk = Chunk.from_dict(json.loads(chunk_payload))
            embedding = json.loads(embedding_payload)
            entries.append((chunk, embedding))
        return entries

    def _migrate_from_json_if_needed(self) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM vector_entries").fetchone()
        existing_rows = int(row[0] or 0) if row else 0
        if existing_rows > 0 or not self.index_path.exists():
            return
        payload = read_json(self.index_path, default={})
        if not isinstance(payload, dict) or not payload:
            return
        migrated: list[tuple[str, str, str, str, str, str, str]] = []
        for chunk_id, entry in payload.items():
            chunk_payload = entry.get("chunk")
            embedding = entry.get("embedding")
            if not isinstance(chunk_payload, dict) or not isinstance(embedding, list):
                continue
            chunk = Chunk.from_dict(chunk_payload)
            migrated.append(
                (
                    chunk_id,
                    json.dumps(chunk.to_dict(), ensure_ascii=False),
                    json.dumps(embedding),
                    chunk.metadata.company_name,
                    chunk.metadata.fiscal_period,
                    chunk.metadata.source_file,
                    chunk.metadata.chunk_type,
                )
            )
        if not migrated:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO vector_entries (
                    chunk_id,
                    chunk_payload,
                    embedding_payload,
                    company_name,
                    fiscal_period,
                    source_file,
                    chunk_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                migrated,
            )
            conn.commit()
