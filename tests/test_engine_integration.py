from __future__ import annotations

from engine import FinancialRAGEngine


APPLE_DOC = """# Apple
FY2025 Q1 results

<!-- PAGE: 1 -->
## Revenue
Revenue was $100B in Q1.

| Segment | Amount |
|---------|--------|
| iPhone | $60B |
| Services | $20B |
"""

MICROSOFT_DOC = """# Microsoft
FY2025 Q2 results

<!-- PAGE: 1 -->
## Revenue
Revenue was $90B in Q2.
"""


def test_ingest_query_and_filters_work(isolated_settings):
    apple_path = isolated_settings.raw_data_dir / "apple.md"
    microsoft_path = isolated_settings.raw_data_dir / "microsoft.md"
    apple_path.write_text(APPLE_DOC, encoding="utf-8")
    microsoft_path.write_text(MICROSOFT_DOC, encoding="utf-8")

    engine = FinancialRAGEngine()
    engine.ingest_document(apple_path)
    engine.ingest_document(microsoft_path)

    apple_only = engine.query("What was revenue?", filters={"company_name": "Apple", "fiscal_period": "FY2025 Q1"})
    apple_answer = apple_only["answer"]
    assert any(source.document == "apple.md" for source in apple_answer.sources)
    assert "microsoft.md" not in {source.document for source in apple_answer.sources}

    table_query = engine.query("What does the revenue table say about iPhone?", filters={"company_name": "Apple"})
    assert any(chunk.metadata.chunk_type == "table" for chunk in table_query["answer"].retrieved_chunks)


def test_no_context_query_returns_grounded_fallback(isolated_settings):
    engine = FinancialRAGEngine()
    result = engine.query("What was revenue?")

    assert "do not contain sufficient information" in result["answer"].text
    assert result["answer"].validation.passed is True
