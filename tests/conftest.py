from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from config import get_settings


@pytest.fixture()
def isolated_settings(monkeypatch: pytest.MonkeyPatch):
    temp_root = Path.cwd() / ".test_tmp"
    temp_root.mkdir(exist_ok=True)
    base_dir = temp_root / f"case_{uuid.uuid4().hex}"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("RAG_BASE_DIR", str(base_dir))
    monkeypatch.setenv("RAG_USE_REMOTE_PARSING", "false")
    monkeypatch.setenv("RAG_USE_REMOTE_GENERATION", "false")
    monkeypatch.setenv("RAG_USE_REMOTE_EMBEDDINGS", "false")
    monkeypatch.setenv("RAG_USE_REMOTE_RERANK", "false")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY", raising=False)
    get_settings.cache_clear()
    settings = get_settings()
    yield settings
    get_settings.cache_clear()
    shutil.rmtree(base_dir, ignore_errors=True)
