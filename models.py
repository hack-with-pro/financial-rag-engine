from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ParsedDocument:
    doc_id: str
    source_file: str
    markdown: str
    markdown_path: str
    page_count: int
    parse_timestamp: str
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedMetadata:
    company_name: str = ""
    ticker_symbol: str = ""
    fiscal_year: str = ""
    fiscal_quarter: str = ""
    report_type: str = "unknown"
    filing_date: str = ""
    currency: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def fiscal_period(self) -> str:
        return " ".join(part for part in (self.fiscal_year, self.fiscal_quarter) if part).strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkMetadata:
    chunk_id: str
    doc_id: str
    source_file: str
    section_hierarchy: list[str] = field(default_factory=list)
    page_numbers: list[int] = field(default_factory=list)
    chunk_type: str = "prose"
    parent_chunk_id: str | None = None
    token_count: int = 0
    company_name: str = ""
    fiscal_period: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    content: str
    metadata: ChunkMetadata

    @property
    def chunk_id(self) -> str:
        return self.metadata.chunk_id

    def to_dict(self) -> dict[str, Any]:
        return {"content": self.content, "metadata": self.metadata.to_dict()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Chunk":
        return cls(content=payload["content"], metadata=ChunkMetadata(**payload["metadata"]))


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    source: str
    rank: int | None = None

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


@dataclass
class SourceReference:
    document: str
    section: str
    pages: list[int]
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SubQuery:
    text: str
    query_type: str = "factual"
    target_entity: str = ""
    metric: str = ""
    time_period: str = ""
    recommended_k: int = 5


@dataclass
class GuardrailIssue:
    severity: str
    type: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    passed: bool
    issues: list[GuardrailIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "issues": [issue.to_dict() for issue in self.issues]}


@dataclass
class Answer:
    text: str
    sources: list[SourceReference]
    confidence: str
    trace_id: str
    validation: ValidationResult
    retrieved_chunks: list[Chunk] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "sources": [source.to_dict() for source in self.sources],
            "confidence": self.confidence,
            "trace_id": self.trace_id,
            "validation": self.validation.to_dict(),
            "retrieved_chunks": [chunk.to_dict() for chunk in self.retrieved_chunks],
        }

