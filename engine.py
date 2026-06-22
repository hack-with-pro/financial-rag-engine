from __future__ import annotations

from pathlib import Path

from document_registry import DocumentRegistry
from generation.generator import Generator
from generation.guardrails import InputGuardrail, OutputGuardrail
from generation.query_engine import QueryEngine
from ingestion.chunker import FinancialMarkdownChunker
from ingestion.metadata_extractor import MetadataExtractor
from ingestion.parser import DocumentParser
from observability.audit_log import AuditLogger
from observability.tracer import PipelineTracer
from retrieval.bm25_store import BM25Store
from retrieval.embedder import CachedEmbedder
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CohereReranker
from retrieval.vector_store import VectorStore


class FinancialRAGEngine:
    def __init__(self) -> None:
        self.registry = DocumentRegistry()
        self.parser = DocumentParser()
        self.metadata_extractor = MetadataExtractor()
        self.chunker = FinancialMarkdownChunker()
        self.embedder = CachedEmbedder()
        self.vector_store = VectorStore(self.embedder)
        self.bm25_store = BM25Store()
        self.reranker = CohereReranker()
        self.generator = Generator(OutputGuardrail())
        self.query_engine = QueryEngine(
            retriever=HybridRetriever(self.vector_store, self.bm25_store, self.reranker),
            generator=self.generator,
            input_guardrail=InputGuardrail(),
        )
        self.audit_logger = AuditLogger()

    def ingest_document(self, file_path: str | Path) -> dict[str, object]:
        tracer = PipelineTracer()
        with tracer.step("PARSE") as meta:
            parsed = self.parser.parse(file_path)
            meta["pages"] = parsed.page_count
        with tracer.step("METADATA") as meta:
            metadata = self.metadata_extractor.extract(parsed.markdown, parsed.source_file)
            meta["company_name"] = metadata.company_name
        with tracer.step("CHUNK") as meta:
            chunks = self.chunker.chunk_document(parsed, metadata)
            meta["chunks_created"] = len(chunks)
            meta["table_chunks"] = len([chunk for chunk in chunks if chunk.metadata.chunk_type == "table"])
        with tracer.step("INDEX") as meta:
            self.vector_store.upsert_chunks(chunks)
            self.bm25_store.add_chunks(chunks)
            self.registry.upsert_document(parsed, metadata, len(chunks))
            meta["indexed_chunks"] = len(chunks)
        return {
            "doc_id": parsed.doc_id,
            "source_file": parsed.source_file,
            "metadata": metadata.to_dict(),
            "chunk_count": len(chunks),
            "trace": tracer.to_dict(),
        }

    def query(self, query: str, filters: dict | None = None) -> dict[str, object]:
        tracer = PipelineTracer()
        with tracer.step("QUERY") as meta:
            meta["filters"] = filters or {}
            answer = self.query_engine.answer(query, filters=filters, tracer=tracer)
        self.audit_logger.log_query(query, answer, filters=filters)
        return {"answer": answer, "trace": tracer.to_dict()}

    def list_documents(self) -> list[dict[str, object]]:
        return self.registry.list_documents()

    def stats(self) -> dict[str, int]:
        return self.registry.stats()

