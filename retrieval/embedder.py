from __future__ import annotations

import math
import shelve
from pathlib import Path

from config import get_settings
from utils.helpers import sha256_text
from utils.text_processing import financial_tokenize

try:  # pragma: no cover - optional dependency
    from google import genai
except ImportError:  # pragma: no cover - optional dependency
    genai = None


class CachedEmbedder:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.cache_path = Path(str(self.settings.embedding_cache_path))
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.client = None
        if genai is not None and self.settings.google_api_key and self.settings.use_remote_embeddings:
            try:
                self.client = genai.Client(api_key=self.settings.google_api_key)
            except Exception:
                self.client = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        uncached: list[str] = []
        uncached_indices: list[int] = []
        with shelve.open(str(self.cache_path)) as cache:
            for index, text in enumerate(texts):
                key = sha256_text(text)
                if key in cache:
                    results[index] = cache[key]
                    self.hits += 1
                else:
                    uncached.append(text)
                    uncached_indices.append(index)
                    self.misses += 1
            fresh = self._embed_uncached(uncached) if uncached else []
            for index, embedding in zip(uncached_indices, fresh):
                key = sha256_text(texts[index])
                cache[key] = embedding
                results[index] = embedding
        return [item or self._local_embedding("") for item in results]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _embed_uncached(self, texts: list[str]) -> list[list[float]]:
        if self.client is not None:
            try:
                response = self.client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=texts,
                )
                embeddings = getattr(response, "embeddings", None) or []
                if embeddings:
                    return [list(item.values) for item in embeddings]
            except Exception:
                pass
        return [self._local_embedding(text) for text in texts]

    def _local_embedding(self, text: str) -> list[float]:
        dimensions = self.settings.embedding_dimensions
        vector = [0.0] * dimensions
        tokens = financial_tokenize(text)
        if not tokens:
            return vector
        for token in tokens:
            digest = sha256_text(token)
            index = int(digest[:8], 16) % dimensions
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

