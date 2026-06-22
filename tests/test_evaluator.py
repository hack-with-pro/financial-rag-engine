from __future__ import annotations

import json

from evaluation.evaluator import RAGEvaluator
from models import Answer, Chunk, ChunkMetadata, SourceReference, ValidationResult


class StubEngine:
    def __init__(self, answer: Answer) -> None:
        self.answer = answer

    def query(self, query: str):
        return {"answer": self.answer}


def test_evaluator_reports_exact_partial_and_groundedness(isolated_settings):
    chunk = Chunk(
        content="Revenue was $100B in Q1.",
        metadata=ChunkMetadata(
            chunk_id="chunk-1",
            doc_id="doc-1",
            source_file="apple.md",
            section_hierarchy=["Revenue"],
            page_numbers=[1],
        ),
    )
    answer = Answer(
        text="### Answer\nRevenue was $100B in Q1. [Source: apple.md, Section: Revenue, Page: 1]",
        sources=[SourceReference(document="apple.md", section="Revenue", pages=[1], excerpt="Revenue was $100B in Q1.")],
        confidence="HIGH",
        trace_id="trace-1",
        validation=ValidationResult(passed=True, issues=[]),
        retrieved_chunks=[chunk],
    )
    queries_path = isolated_settings.base_dir / "queries.json"
    queries_path.write_text(
        json.dumps(
            [
                {
                    "query": "What was revenue?",
                    "expected_answer": "$100B in Q1",
                    "expected_sources": ["apple.md"],
                    "expected_sections": ["Revenue"],
                }
            ]
        ),
        encoding="utf-8",
    )

    report = RAGEvaluator(engine=StubEngine(answer)).evaluate(queries_path)

    assert report["summary"]["exact_match"] == 1.0
    assert report["summary"]["partial_match"] == 1.0
    assert report["summary"]["retrieval_hit_rate"] == 1.0
    assert report["summary"]["citation_validity_rate"] == 1.0
    assert report["summary"]["groundedness_rate"] == 1.0
