from __future__ import annotations

from generation.generator import Generator
from generation.guardrails import OutputGuardrail
from models import Chunk, ChunkMetadata


def _chunk(content: str) -> Chunk:
    return Chunk(
        content=content,
        metadata=ChunkMetadata(
            chunk_id="chunk-1",
            doc_id="doc-1",
            source_file="apple.md",
            section_hierarchy=["Revenue"],
            page_numbers=[2],
            company_name="Apple",
            fiscal_period="FY2025 Q1",
        ),
    )


def test_generator_local_fallback_uses_grounded_snippet(isolated_settings):
    generator = Generator(OutputGuardrail())
    answer = generator.generate("What was revenue?", [_chunk("Revenue was $100B in Q1.")], trace_id="trace-1")

    assert "Revenue was $100B in Q1." in answer.text
    assert "[Source: apple.md, Section: Revenue, Page: 2]" in answer.text
    assert answer.validation.passed is True


def test_generator_returns_grounded_no_context_fallback(isolated_settings):
    generator = Generator(OutputGuardrail())
    answer = generator.generate("What was revenue?", [], trace_id="trace-2")

    assert "do not contain sufficient information" in answer.text
    assert answer.sources == []
    assert answer.confidence == "LOW"
