from ingestion.chunker import FinancialMarkdownChunker
from models import ExtractedMetadata, ParsedDocument


def test_chunker_keeps_markdown_table_together():
    markdown = """# Revenue
<!-- PAGE: 5 -->
Revenue by segment

| Segment | Amount |
|---------|--------|
| iPhone | $40B |
| Services | $20B |

Some follow-up narrative."""
    parsed = ParsedDocument(
        doc_id="doc123",
        source_file="sample.pdf",
        markdown=markdown,
        markdown_path="sample.md",
        page_count=1,
        parse_timestamp="2026-01-01T00:00:00+00:00",
    )
    chunker = FinancialMarkdownChunker()
    chunks = chunker.chunk_document(parsed, ExtractedMetadata(company_name="Apple"))
    table_chunks = [chunk for chunk in chunks if chunk.metadata.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert "| Segment | Amount |" in table_chunks[0].content
    assert "| Services | $20B |" in table_chunks[0].content

