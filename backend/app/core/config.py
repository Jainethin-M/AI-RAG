from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from backend.app.core.security import mask_secrets


def _env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None else str(v)


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return int(v)


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return float(v)


def _env_bool_onoff(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    s = v.strip().lower()
    if s in {"on", "true", "1", "yes", "y"}:
        return True
    if s in {"off", "false", "0", "no", "n"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    APP_NAME: str = "RAG Knowledge Assistant"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000

    DATA_DIR: Path = Path("data")

    # Logging
    LOGGING: str = "off"  # on/off

    # Chunking (word-based)
    CHUNK_SIZE: int = 220
    CHUNK_OVERLAP: int = 40

    # Retrieval
    TOP_K: int = 5
    HYBRID_SEARCH: str = "on"  # on/off
    HYBRID_VECTOR_WEIGHT: float = 0.65
    HYBRID_KEYWORD_WEIGHT: float = 0.35
    MIN_CHUNKS: int = 2
    MIN_RETRIEVAL_SCORE: float = 0.20
    QUERY_REWRITE: str = "on"  # on/off

    # Embeddings
    EMBEDDING_PROVIDER: str = "sentence_transformers"  # sentence_transformers|hash
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Vector store
    VECTOR_STORE: str = "faiss"  # faiss|pgvector
    PGVECTOR_DATABASE_URL: str = ""

    # LLM
    LLM_PROVIDER: str = "extractive"  # extractive|openai|local
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.openai.com/v1"
    LOCAL_LLM_BASE_URL: str = "http://localhost:1234/v1"
    LLM_TEMPERATURE: float = 0.2

    # Gemini-specific (if LLM_PROVIDER=gemini)
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"

    # citation: minimum fraction of retrieved chunks that must have a source_id to be included in generation (to ensure citations)
    CITATION_COVERAGE_MIN: float = 0.3

    # Optional UI convenience
    BACKEND_URL: str = "http://localhost:8000"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(override=False)

        data_dir = Path(_env_str("DATA_DIR", "data"))

        return cls(
            APP_HOST=_env_str("APP_HOST", "0.0.0.0"),
            APP_PORT=_env_int("APP_PORT", 8000),
            DATA_DIR=data_dir,
            LOGGING=_env_str("LOGGING", "off"),
            CHUNK_SIZE=_env_int("CHUNK_SIZE", 220),
            CHUNK_OVERLAP=_env_int("CHUNK_OVERLAP", 40),
            TOP_K=_env_int("TOP_K", 5),
            HYBRID_SEARCH=_env_str("HYBRID_SEARCH", "on"),
            HYBRID_VECTOR_WEIGHT=_env_float("HYBRID_VECTOR_WEIGHT", 0.65),
            HYBRID_KEYWORD_WEIGHT=_env_float("HYBRID_KEYWORD_WEIGHT", 0.35),
            MIN_CHUNKS=_env_int("MIN_CHUNKS", 2),
            MIN_RETRIEVAL_SCORE=_env_float("MIN_RETRIEVAL_SCORE", 0.20),
            QUERY_REWRITE=_env_str("QUERY_REWRITE", "on"),
            EMBEDDING_PROVIDER=_env_str("EMBEDDING_PROVIDER", "sentence_transformers"),
            EMBEDDING_MODEL=_env_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            VECTOR_STORE=_env_str("VECTOR_STORE", "faiss"),
            PGVECTOR_DATABASE_URL=_env_str("PGVECTOR_DATABASE_URL", ""),
            LLM_PROVIDER=_env_str("LLM_PROVIDER", "extractive"),
            LLM_MODEL=_env_str("LLM_MODEL", "gpt-4o-mini"),
            LLM_API_KEY=_env_str("LLM_API_KEY", ""),
            LLM_BASE_URL=_env_str("LLM_BASE_URL", "https://api.openai.com/v1"),
            LOCAL_LLM_BASE_URL=_env_str("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1"),
            LLM_TEMPERATURE=_env_float("LLM_TEMPERATURE", 0.2),
            GEMINI_API_KEY=_env_str("GEMINI_API_KEY", ""),
            GEMINI_MODEL=_env_str("GEMINI_MODEL", "gemini-2.0-flash"),
            CITATION_COVERAGE_MIN=_env_float("CITATION_COVERAGE_MIN", 0.1),
            BACKEND_URL=_env_str("BACKEND_URL", "http://localhost:8000"),
        )

    def logging_enabled(self) -> bool:
        return str(self.LOGGING).strip().lower() == "on"

    def hybrid_enabled(self) -> bool:
        return str(self.HYBRID_SEARCH).strip().lower() == "on"

    def query_rewrite_enabled(self) -> bool:
        return str(self.QUERY_REWRITE).strip().lower() == "on"

    def vector_store_kind(self) -> str:
        return str(self.VECTOR_STORE).strip().lower()

    def llm_provider_kind(self) -> str:
        return str(self.LLM_PROVIDER).strip().lower()

    # Paths
    def upload_dir(self) -> Path:
        return self.DATA_DIR / "uploads"

    def docstore_dir(self) -> Path:
        return self.DATA_DIR / "docstore"

    def faiss_dir(self) -> Path:
        return self.DATA_DIR / "faiss"

    def keyword_dir(self) -> Path:
        return self.DATA_DIR / "keyword"

    def feedback_dir(self) -> Path:
        return self.DATA_DIR / "feedback"

    def safe_for_logging(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "APP_HOST": self.APP_HOST,
            "APP_PORT": self.APP_PORT,
            "DATA_DIR": str(self.DATA_DIR),
            "LOGGING": self.LOGGING,
            "CHUNK_SIZE": self.CHUNK_SIZE,
            "CHUNK_OVERLAP": self.CHUNK_OVERLAP,
            "TOP_K": self.TOP_K,
            "HYBRID_SEARCH": self.HYBRID_SEARCH,
            "HYBRID_VECTOR_WEIGHT": self.HYBRID_VECTOR_WEIGHT,
            "HYBRID_KEYWORD_WEIGHT": self.HYBRID_KEYWORD_WEIGHT,
            "MIN_CHUNKS": self.MIN_CHUNKS,
            "MIN_RETRIEVAL_SCORE": self.MIN_RETRIEVAL_SCORE,
            "QUERY_REWRITE": self.QUERY_REWRITE,
            "EMBEDDING_PROVIDER": self.EMBEDDING_PROVIDER,
            "EMBEDDING_MODEL": self.EMBEDDING_MODEL,
            "VECTOR_STORE": self.VECTOR_STORE,
            "PGVECTOR_DATABASE_URL": self.PGVECTOR_DATABASE_URL,
            "LLM_PROVIDER": self.LLM_PROVIDER,
            "LLM_MODEL": self.LLM_MODEL,
            "LLM_API_KEY": self.LLM_API_KEY,
            "LLM_BASE_URL": self.LLM_BASE_URL,
            "LOCAL_LLM_BASE_URL": self.LOCAL_LLM_BASE_URL,
            "LLM_TEMPERATURE": self.LLM_TEMPERATURE,
            "GEMINI_API_KEY": self.GEMINI_API_KEY,
            "GEMINI_MODEL": self.GEMINI_MODEL,
            "CITATION_COVERAGE_MIN": self.CITATION_COVERAGE_MIN,


        }
        return mask_secrets(d)


_SETTINGS: Optional[Settings] = None


def get_settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings.from_env()
    return _SETTINGS
