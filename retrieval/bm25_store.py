from __future__ import annotations

import math
import pickle
from pathlib import Path

from config import get_settings
from models import Chunk, SearchResult
from utils.text_processing import financial_tokenize


class BM25Store:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.index_path = Path(self.settings.bm25_index_path)
        self.chunk_map: dict[str, Chunk] = {}
        self.tokenized_docs: list[list[str]] = []
        self.doc_frequencies: dict[str, int] = {}
        self.avg_doc_length: float = 0.0
        self.k1 = 1.5
        self.b = 0.75
        self._load()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self.chunk_map[chunk.chunk_id] = chunk
        self._rebuild()

    def query(self, query: str, top_k: int = 20, filters: dict | None = None) -> list[SearchResult]:
        tokens = financial_tokenize(query)
        if not tokens or not self.chunk_map:
            return []
        scored: list[SearchResult] = []
        chunks = list(self.chunk_map.values())
        for index, chunk in enumerate(chunks):
            if not self._matches_filters(chunk, filters):
                continue
            document_tokens = self.tokenized_docs[index]
            score = self._score_document(tokens, document_tokens)
            if score > 0:
                scored.append(SearchResult(chunk=chunk, score=score, source="bm25"))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def _score_document(self, query_tokens: list[str], document_tokens: list[str]) -> float:
        score = 0.0
        doc_length = len(document_tokens) or 1
        for token in query_tokens:
            tf = document_tokens.count(token)
            if tf == 0:
                continue
            idf = self._idf(token)
            denom = tf + self.k1 * (1 - self.b + self.b * doc_length / max(self.avg_doc_length, 1.0))
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    def _idf(self, term: str) -> float:
        num_docs = len(self.tokenized_docs)
        df = self.doc_frequencies.get(term, 0)
        return math.log(1 + (num_docs - df + 0.5) / (df + 0.5))

    def _rebuild(self) -> None:
        chunks = list(self.chunk_map.values())
        self.tokenized_docs = [financial_tokenize(chunk.content) for chunk in chunks]
        self.doc_frequencies = {}
        lengths = []
        for document_tokens in self.tokenized_docs:
            lengths.append(len(document_tokens))
            for token in set(document_tokens):
                self.doc_frequencies[token] = self.doc_frequencies.get(token, 0) + 1
        self.avg_doc_length = sum(lengths) / len(lengths) if lengths else 0.0
        self._persist()

    def _matches_filters(self, chunk: Chunk, filters: dict | None) -> bool:
        if not filters:
            return True
        for key, value in filters.items():
            if value in (None, "", [], ()):
                continue
            actual = getattr(chunk.metadata, key, None)
            if isinstance(actual, list):
                if value not in actual:
                    return False
                continue
            if actual != value:
                return False
        return True

    def _persist(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("wb") as handle:
            pickle.dump(
                {
                    "chunks": [chunk.to_dict() for chunk in self.chunk_map.values()],
                    "tokenized_docs": self.tokenized_docs,
                    "doc_frequencies": self.doc_frequencies,
                    "avg_doc_length": self.avg_doc_length,
                },
                handle,
            )

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        with self.index_path.open("rb") as handle:
            payload = pickle.load(handle)
        chunks = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
        self.chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
        self.tokenized_docs = payload.get("tokenized_docs", [])
        self.doc_frequencies = payload.get("doc_frequencies", {})
        self.avg_doc_length = payload.get("avg_doc_length", 0.0)

