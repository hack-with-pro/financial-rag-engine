from __future__ import annotations

from models import Chunk, ChunkMetadata
from retrieval.embedder import CachedEmbedder
from retrieval.vector_store import VectorStore
from utils.helpers import write_json


def _chunk(chunk_id: str, text: str, company_name: str = "", fiscal_period: str = "") -> Chunk:
    return Chunk(
        content=text,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            source_file=f"{company_name or 'sample'}.md",
            section_hierarchy=["Revenue"],
            page_numbers=[1],
            chunk_type="table" if "table" in text.lower() else "prose",
            company_name=company_name,
            fiscal_period=fiscal_period,
        ),
    )


def test_vector_store_persists_and_filters(isolated_settings):
    store = VectorStore(CachedEmbedder())
    apple = _chunk("apple-1", "Apple revenue reached $100B in Q1.", company_name="Apple", fiscal_period="FY2025 Q1")
    microsoft = _chunk(
        "msft-1",
        "Microsoft cloud revenue reached $90B in Q2.",
        company_name="Microsoft",
        fiscal_period="FY2025 Q2",
    )
    store.upsert_chunks([apple, microsoft])

    reloaded = VectorStore(CachedEmbedder())
    assert {chunk.chunk_id for chunk in reloaded.all_chunks()} == {"apple-1", "msft-1"}

    filtered = reloaded.query("Apple revenue", filters={"company_name": "Apple", "fiscal_period": "FY2025 Q1"})
    assert filtered
    assert all(result.chunk.metadata.company_name == "Apple" for result in filtered)
    assert filtered[0].chunk.chunk_id == "apple-1"


def test_vector_store_migrates_legacy_json_index(isolated_settings):
    legacy_chunk = _chunk("legacy-1", "Legacy table revenue was $42B.", company_name="Legacy", fiscal_period="FY2024 Q4")
    embedder = CachedEmbedder()
    embedding = embedder.embed([legacy_chunk.content])[0]
    write_json(
        isolated_settings.vector_index_path,
        {
            legacy_chunk.chunk_id: {
                "chunk": legacy_chunk.to_dict(),
                "embedding": embedding,
            }
        },
    )

    migrated = VectorStore(embedder)
    results = migrated.query("legacy revenue", filters={"company_name": "Legacy"})

    assert results
    assert results[0].chunk.chunk_id == "legacy-1"
    assert migrated.db_path.exists()
