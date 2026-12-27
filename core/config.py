"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the RAG application."""
    public_demo_mode: bool = Field(default=False, alias="PUBLIC_DEMO_MODE")
    guardrails_enabled: bool = True
    query_log_enabled: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    llm_model: str = Field(default="gemini-2.5-flash", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )

    chunk_size: int = Field(default=1000, ge=1, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, ge=0, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=5, ge=1, alias="TOP_K")
    max_query_length: int = Field(default=2000, ge=1, alias="MAX_QUERY_LENGTH")

    retrieval_mode: Literal["vector", "bm25", "hybrid", "hybrid_rerank"] = Field(
        default="vector",
        alias="RETRIEVAL_MODE",
    )
    retrieval_pool_size: int = Field(default=20, ge=1, alias="RETRIEVAL_POOL_SIZE")
    rrf_k: int = Field(default=60, ge=1, alias="RRF_K")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RERANKER_MODEL",
    )

    agent_max_attempts: int = Field(default=2, ge=0, alias="AGENT_MAX_ATTEMPTS")
    agent_history_window: int = Field(default=4, ge=0, alias="AGENT_HISTORY_WINDOW")
    agent_retrieval_mode: Literal["vector", "bm25", "hybrid", "hybrid_rerank"] = Field(
        default="hybrid_rerank",
        alias="AGENT_RETRIEVAL_MODE",
    )
    ragas_judge_model: str = Field(
        default="gemini-2.5-flash",
        alias="RAGAS_JUDGE_MODEL",
    )

    vectorstore_dir: str = Field(default="vectorstore", alias="VECTORSTORE_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def faiss_index_path(self) -> str:
        """Path to the persisted FAISS index binary."""
        return str(Path(self.vectorstore_dir) / "faiss_index.bin")

    @property
    def chunks_path(self) -> str:
        """Path to the persisted chunks metadata file."""
        return str(Path(self.vectorstore_dir) / "chunks.json")

    @property
    def legacy_chunks_path(self) -> str:
        """Path to the legacy pickled chunks file."""
        return str(Path(self.vectorstore_dir) / "chunks.pkl")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    if settings.public_demo_mode:
        settings = settings.model_copy(
            update={"guardrails_enabled": True, "query_log_enabled": False}
        )
    return settings
