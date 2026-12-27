"""Tests for core.config.Settings defaults and environment overrides."""

from core.config import Settings, get_settings


def test_config_defaults(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.delenv("CHUNK_OVERLAP", raising=False)
    monkeypatch.delenv("TOP_K", raising=False)
    monkeypatch.delenv("VECTORSTORE_DIR", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    settings = Settings(_env_file=None)
    assert settings.llm_model == "gemini-2.5-flash"
    assert settings.llm_temperature == 0.0
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200
    assert settings.top_k == 5
    assert settings.vectorstore_dir == "vectorstore"
    assert settings.log_level == "INFO"


def test_config_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("CHUNK_SIZE", "512")
    monkeypatch.setenv("TOP_K", "8")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.llm_model == "gemini-2.5-pro"
        assert settings.chunk_size == 512
        assert settings.top_k == 8
        assert settings.log_level == "DEBUG"
    finally:
        get_settings.cache_clear()
