from __future__ import annotations

import sqlite3
from pathlib import Path

from config import get_settings
from models import ExtractedMetadata, ParsedDocument


class DocumentRegistry:
    def __init__(self, db_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.db_path = db_path or self.settings.registry_db_path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    markdown_path TEXT NOT NULL,
                    company_name TEXT,
                    ticker_symbol TEXT,
                    fiscal_year TEXT,
                    fiscal_quarter TEXT,
                    report_type TEXT,
                    filing_date TEXT,
                    currency TEXT,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_document(
        self,
        parsed_document: ParsedDocument,
        metadata: ExtractedMetadata,
        chunk_count: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_file, markdown_path, company_name, ticker_symbol,
                    fiscal_year, fiscal_quarter, report_type, filing_date, currency,
                    page_count, chunk_count, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_file=excluded.source_file,
                    markdown_path=excluded.markdown_path,
                    company_name=excluded.company_name,
                    ticker_symbol=excluded.ticker_symbol,
                    fiscal_year=excluded.fiscal_year,
                    fiscal_quarter=excluded.fiscal_quarter,
                    report_type=excluded.report_type,
                    filing_date=excluded.filing_date,
                    currency=excluded.currency,
                    page_count=excluded.page_count,
                    chunk_count=excluded.chunk_count,
                    ingested_at=excluded.ingested_at
                """,
                (
                    parsed_document.doc_id,
                    parsed_document.source_file,
                    parsed_document.markdown_path,
                    metadata.company_name,
                    metadata.ticker_symbol,
                    metadata.fiscal_year,
                    metadata.fiscal_quarter,
                    metadata.report_type,
                    metadata.filing_date,
                    metadata.currency,
                    parsed_document.page_count,
                    chunk_count,
                    parsed_document.parse_timestamp,
                ),
            )
            conn.commit()

    def list_documents(self) -> list[dict[str, object]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT *
                FROM documents
                ORDER BY ingested_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total_docs, total_chunks = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM documents"
            ).fetchone()
        return {"documents": int(total_docs or 0), "chunks": int(total_chunks or 0)}

