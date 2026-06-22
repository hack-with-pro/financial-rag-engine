from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    storage_dir: Path = BASE_DIR / "storage"
    vector_store_dir: Path = BASE_DIR / "storage" / "chroma_db"
    bm25_store_dir: Path = BASE_DIR / "storage" / "bm25_index"
    cache_dir: Path = BASE_DIR / "storage" / "cache"
    registry_db_path: Path = BASE_DIR / "storage" / "document_registry.db"
    audit_log_path: Path = BASE_DIR / "storage" / "audit_log.jsonl"
    evaluation_report_path: Path = BASE_DIR / "storage" / "evaluation_report.json"
    embedding_cache_path: Path = BASE_DIR / "storage" / "cache" / "embeddings"
    vector_index_path: Path = BASE_DIR / "storage" / "chroma_db" / "vectors.json"
    vector_store_db_path: Path = BASE_DIR / "storage" / "chroma_db" / "vectors.db"
    bm25_index_path: Path = BASE_DIR / "storage" / "bm25_index" / "bm25.pkl"
    llm_model: str = os.getenv("RAG_GENERATION_MODEL", "gemini-2.5-flash")
    embedding_model: str = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-004")
    embedding_dimensions: int = int(os.getenv("RAG_EMBEDDING_DIMENSIONS", "256"))
    max_chunk_tokens: int = int(os.getenv("RAG_MAX_CHUNK_TOKENS", "1500"))
    soft_chunk_tokens: int = int(os.getenv("RAG_SOFT_CHUNK_TOKENS", "900"))
    retrieval_top_k: int = int(os.getenv("RAG_RETRIEVAL_TOP_K", "8"))
    retrieval_candidate_pool: int = int(os.getenv("RAG_RETRIEVAL_CANDIDATES", "30"))
    rerank_candidate_pool: int = int(os.getenv("RAG_RERANK_CANDIDATES", "20"))
    rrf_k: int = int(os.getenv("RAG_RRF_K", "60"))
    use_remote_parsing: bool = os.getenv("RAG_USE_REMOTE_PARSING", "true").lower() == "true"
    use_remote_generation: bool = os.getenv("RAG_USE_REMOTE_GENERATION", "true").lower() == "true"
    use_remote_embeddings: bool = os.getenv("RAG_USE_REMOTE_EMBEDDINGS", "true").lower() == "true"
    use_remote_rerank: bool = os.getenv("RAG_USE_REMOTE_RERANK", "true").lower() == "true"
    llama_cloud_api_key: str = os.getenv("LLAMA_CLOUD_API_KEY", "")
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.storage_dir,
            self.vector_store_dir,
            self.bm25_store_dir,
            self.cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        (self.raw_data_dir / ".gitkeep").touch(exist_ok=True)
        (self.processed_data_dir / ".gitkeep").touch(exist_ok=True)


def _base_dir_from_env() -> Path:
    override = os.getenv("RAG_BASE_DIR", "").strip()
    return Path(override).resolve() if override else BASE_DIR


def _env_flag(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() == "true"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    if load_dotenv is not None:
        load_dotenv()
    base_dir = _base_dir_from_env()
    settings = Settings(
        base_dir=base_dir,
        data_dir=base_dir / "data",
        raw_data_dir=base_dir / "data" / "raw",
        processed_data_dir=base_dir / "data" / "processed",
        storage_dir=base_dir / "storage",
        vector_store_dir=base_dir / "storage" / "chroma_db",
        bm25_store_dir=base_dir / "storage" / "bm25_index",
        cache_dir=base_dir / "storage" / "cache",
        registry_db_path=base_dir / "storage" / "document_registry.db",
        audit_log_path=base_dir / "storage" / "audit_log.jsonl",
        evaluation_report_path=base_dir / "storage" / "evaluation_report.json",
        embedding_cache_path=base_dir / "storage" / "cache" / "embeddings",
        vector_index_path=base_dir / "storage" / "chroma_db" / "vectors.json",
        vector_store_db_path=base_dir / "storage" / "chroma_db" / "vectors.db",
        bm25_index_path=base_dir / "storage" / "bm25_index" / "bm25.pkl",
        # Re-read all environment-derived values here so that variables loaded
        # from a `.env` file (loaded above) and runtime overrides are honored.
        # The dataclass field defaults are only evaluated at import time, before
        # `.env` is loaded, so they cannot be relied on for these values.
        llm_model=os.getenv("RAG_GENERATION_MODEL", "gemini-2.5-flash"),
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-004"),
        embedding_dimensions=int(os.getenv("RAG_EMBEDDING_DIMENSIONS", "256")),
        max_chunk_tokens=int(os.getenv("RAG_MAX_CHUNK_TOKENS", "1500")),
        soft_chunk_tokens=int(os.getenv("RAG_SOFT_CHUNK_TOKENS", "900")),
        retrieval_top_k=int(os.getenv("RAG_RETRIEVAL_TOP_K", "8")),
        retrieval_candidate_pool=int(os.getenv("RAG_RETRIEVAL_CANDIDATES", "30")),
        rerank_candidate_pool=int(os.getenv("RAG_RERANK_CANDIDATES", "20")),
        rrf_k=int(os.getenv("RAG_RRF_K", "60")),
        use_remote_parsing=_env_flag("RAG_USE_REMOTE_PARSING", True),
        use_remote_generation=_env_flag("RAG_USE_REMOTE_GENERATION", True),
        use_remote_embeddings=_env_flag("RAG_USE_REMOTE_EMBEDDINGS", True),
        use_remote_rerank=_env_flag("RAG_USE_REMOTE_RERANK", True),
        llama_cloud_api_key=os.getenv("LLAMA_CLOUD_API_KEY", ""),
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        cohere_api_key=os.getenv("COHERE_API_KEY", ""),
    )
    settings.ensure_directories()
    return settings
