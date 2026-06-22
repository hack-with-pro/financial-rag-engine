from __future__ import annotations

from models import Chunk, ChunkMetadata, SearchResult
from retrieval.reranker import CohereReranker


def _result(chunk_id: str, content: str, base_score: float = 0.1, chunk_type: str = "prose") -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            content=content,
            metadata=ChunkMetadata(
                chunk_id=chunk_id,
                doc_id=f"doc-{chunk_id}",
                source_file="sample.md",
                section_hierarchy=["Revenue"],
                page_numbers=[1],
                chunk_type=chunk_type,
            ),
        ),
        score=base_score,
        source="rrf",
    )


def test_local_reranker_prefers_higher_overlap(isolated_settings):
    reranker = CohereReranker()
    results = reranker.rerank(
        "apple revenue growth",
        [
            _result("1", "apple revenue growth accelerated in services", base_score=0.1),
            _result("2", "inventory remained stable", base_score=0.1),
        ],
        top_n=2,
    )

    assert [item.chunk_id for item in results] == ["1", "2"]
