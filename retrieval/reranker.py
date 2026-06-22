from __future__ import annotations

from config import get_settings
from models import SearchResult
from utils.text_processing import financial_tokenize

try:  # pragma: no cover - optional dependency
    import cohere
except ImportError:  # pragma: no cover - optional dependency
    cohere = None


class CohereReranker:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = None
        if cohere is not None and self.settings.cohere_api_key and self.settings.use_remote_rerank:
            try:
                self.client = cohere.ClientV2(api_key=self.settings.cohere_api_key)
            except Exception:
                self.client = None

    def rerank(self, query: str, chunks: list[SearchResult], top_n: int = 10) -> list[SearchResult]:
        if self.client is not None and chunks:
            try:
                response = self.client.rerank(
                    model="rerank-v3.5",
                    query=query,
                    documents=[item.chunk.content for item in chunks],
                    top_n=top_n,
                )
                reranked: list[SearchResult] = []
                for item in getattr(response, "results", []):
                    result = chunks[item.index]
                    reranked.append(
                        SearchResult(
                            chunk=result.chunk,
                            score=float(item.relevance_score),
                            source="rerank",
                            rank=item.index,
                        )
                    )
                if reranked:
                    return reranked
            except Exception:
                pass
        return self._local_rerank(query, chunks, top_n)

    def _local_rerank(self, query: str, chunks: list[SearchResult], top_n: int) -> list[SearchResult]:
        query_tokens = set(financial_tokenize(query))
        reranked: list[SearchResult] = []
        for index, result in enumerate(chunks):
            chunk_tokens = set(financial_tokenize(result.chunk.content))
            overlap = len(query_tokens & chunk_tokens) / max(len(query_tokens), 1)
            table_bonus = 0.05 if result.chunk.metadata.chunk_type == "table" else 0.0
            score = result.score + overlap + table_bonus
            reranked.append(SearchResult(chunk=result.chunk, score=score, source="rerank", rank=index))
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_n]

