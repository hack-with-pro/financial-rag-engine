from __future__ import annotations

from collections import defaultdict

from config import get_settings
from models import SearchResult
from retrieval.bm25_store import BM25Store
from retrieval.reranker import CohereReranker
from retrieval.vector_store import VectorStore


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        reranker: CohereReranker,
    ) -> None:
        self.settings = get_settings()
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: dict | None = None,
        tracer=None,
    ) -> list[SearchResult]:
        vector_results = self.vector_store.query(
            query_text=query,
            n_results=self.settings.retrieval_candidate_pool,
            filters=filters,
        )
        bm25_results = self.bm25_store.query(
            query=query,
            top_k=self.settings.retrieval_candidate_pool,
            filters=filters,
        )
        if tracer is not None:
            tracer.record("VECTOR", {"candidates": len(vector_results)})
            tracer.record("BM25", {"candidates": len(bm25_results)})
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results, k=self.settings.rrf_k)
        if tracer is not None:
            tracer.record("FUSION", {"unique_candidates": len(fused)})
        candidates = fused[: self.settings.rerank_candidate_pool]
        reranked = self.reranker.rerank(query, candidates, top_n=top_k)
        if tracer is not None:
            tracer.record("RERANK", {"returned": len(reranked)})
        return reranked

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[SearchResult],
        bm25_results: list[SearchResult],
        k: int = 60,
    ) -> list[SearchResult]:
        scores: dict[str, float] = defaultdict(float)
        result_map: dict[str, SearchResult] = {}
        for result_list in (vector_results, bm25_results):
            for rank, result in enumerate(result_list, start=1):
                scores[result.chunk_id] += 1.0 / (k + rank)
                result_map[result.chunk_id] = result
        ordered_ids = sorted(scores, key=scores.get, reverse=True)
        return [
            SearchResult(chunk=result_map[chunk_id].chunk, score=scores[chunk_id], source="rrf")
            for chunk_id in ordered_ids
        ]
