from generation.guardrails import OutputGuardrail
from models import Chunk, ChunkMetadata


def test_output_guardrail_detects_phantom_citation():
    chunk = Chunk(
        content="Revenue was $100B.",
        metadata=ChunkMetadata(
            chunk_id="chunk1",
            doc_id="doc1",
            source_file="real.pdf",
            section_hierarchy=["Revenue"],
            page_numbers=[5],
        ),
    )
    guardrail = OutputGuardrail()
    result = guardrail.validate(
        "Revenue was $100B. [Source: fake.pdf, Section: Revenue, Page: 5]",
        [chunk],
    )
    assert result.passed is False
    assert any(issue.type == "phantom_citation" for issue in result.issues)


def test_output_guardrail_warns_on_missing_citation():
    chunk = Chunk(
        content="Revenue was $100B.",
        metadata=ChunkMetadata(
            chunk_id="chunk1",
            doc_id="doc1",
            source_file="real.pdf",
            section_hierarchy=["Revenue"],
            page_numbers=[5],
        ),
    )
    guardrail = OutputGuardrail()
    result = guardrail.validate("Revenue was $100B.", [chunk])

    assert result.passed is True
    assert any(issue.type == "missing_citations" for issue in result.issues)


def test_output_guardrail_warns_on_ungrounded_number():
    chunk = Chunk(
        content="Revenue was $100B.",
        metadata=ChunkMetadata(
            chunk_id="chunk1",
            doc_id="doc1",
            source_file="real.pdf",
            section_hierarchy=["Revenue"],
            page_numbers=[5],
        ),
    )
    guardrail = OutputGuardrail()
    result = guardrail.validate(
        "Revenue was $120B. [Source: real.pdf, Section: Revenue, Page: 5]",
        [chunk],
    )

    assert result.passed is True
    assert any(issue.type == "ungrounded_number" for issue in result.issues)
